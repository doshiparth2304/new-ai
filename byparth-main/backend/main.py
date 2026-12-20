from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query, Body
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window
from io import BytesIO
from pathlib import Path
from typing import Optional
import math
from collections import OrderedDict
import threading
import os
import json
import asyncio
import io
import base64
import httpx
import ast
import re
import uuid
import subprocess
import sys
import zipfile



app = FastAPI(title="ISRO Remote Sensing Image Viewer API")

# GeoAI: Ollama chat with optional compressed viewport/ROI image input.
PROJECT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "project.json"
try:
    with PROJECT_CONFIG_PATH.open("r", encoding="utf-8") as _config_file:
        PROJECT_CONFIG = json.load(_config_file)
except Exception:
    PROJECT_CONFIG = {}
GEOAI_CONFIG = PROJECT_CONFIG.get("geoai", {})
RASTER_CONFIG = PROJECT_CONFIG.get("raster", {})
BACKEND_CONFIG = PROJECT_CONFIG.get("backend", {})
UPLOAD_CONFIG = PROJECT_CONFIG.get("upload", {})
TILE_SIZE = int(os.getenv("TILE_SIZE", RASTER_CONFIG.get("tile_size", 512)))
THUMBNAIL_MAX_SIZE = int(os.getenv("THUMBNAIL_MAX_SIZE", RASTER_CONFIG.get("thumbnail_max_size", 180)))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", RASTER_CONFIG.get("jpeg_quality", 82)))
PREVIEW_MEMORY_FRACTION = float(os.getenv("PREVIEW_MEMORY_FRACTION", RASTER_CONFIG.get("preview_memory_fraction", 0.02)))
PREVIEW_MEMORY_BUDGET_MB = int(os.getenv("PREVIEW_MEMORY_BUDGET_MB", RASTER_CONFIG.get("preview_memory_budget_mb", 512)))
PREVIEW_BYTES_PER_PIXEL = int(os.getenv("PREVIEW_BYTES_PER_PIXEL", RASTER_CONFIG.get("preview_bytes_per_pixel", 64)))
PREVIEW_MIN_PIXELS = int(os.getenv("PREVIEW_MIN_PIXELS", RASTER_CONFIG.get("preview_min_pixels", 65536)))
PREVIEW_MAX_PIXELS = int(os.getenv("PREVIEW_MAX_PIXELS", RASTER_CONFIG.get("preview_max_pixels", 8000000)))
GDAL_CACHE_MB = int(os.getenv("GDAL_CACHE_MB", RASTER_CONFIG.get("gdal_cache_mb", 512)))
GDAL_THREADS = int(os.getenv("GDAL_THREADS", RASTER_CONFIG.get("gdal_threads", 2)))
PROCESSING_WINDOW_SIZE = max(128, int(os.getenv("PROCESSING_WINDOW_SIZE", RASTER_CONFIG.get("processing_window_size", 1024))))
STATISTICS_SAMPLE_SIZE = max(1000, int(os.getenv("STATISTICS_SAMPLE_SIZE", RASTER_CONFIG.get("statistics_sample_size", 100000))))
DEFAULT_HISTOGRAM_BINS = max(8, min(256, int(RASTER_CONFIG.get("histogram_bins", 32))))
STORAGE_CONFIG = PROJECT_CONFIG.get("storage", {})
MAX_STORAGE_FILES = int(STORAGE_CONFIG.get("max_files", 15))
MAX_STORAGE_GB = float(os.getenv("MAX_STORAGE_GB", STORAGE_CONFIG.get("max_total_gb", 30)))
OLLAMA_URL = os.getenv("OLLAMA_URL", GEOAI_CONFIG.get("ollama_url", "http://10.61.247.142:11435")).rstrip("/")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", GEOAI_CONFIG.get("keep_alive", "5m"))
GEOAI_API_MODE = os.getenv("GEOAI_API_MODE", GEOAI_CONFIG.get("api_mode", "auto")).strip().lower()
OLLAMA_MODEL = os.getenv(
    "OLLAMA_CHAT_MODEL",
    os.getenv("OLLAMA_MODEL", GEOAI_CONFIG.get("chat_model", "qwen3-vl:32b-instruct")),
).strip()
GEOAI_MAX_HISTORY_ITEMS = int(os.getenv("MAX_HISTORY_ITEMS", GEOAI_CONFIG.get("max_history_items", 20)))
GEOAI_MODEL_LOCK = asyncio.Lock()
os.environ.setdefault("GDAL_CACHEMAX", str(GDAL_CACHE_MB))
os.environ.setdefault("GDAL_NUM_THREADS", str(GDAL_THREADS))


async def _geoai_unload_other_models(selected_model: str) -> None:
    """Best-effort single-model-at-a-time behavior from the Docker reference."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(f"{OLLAMA_URL}/api/ps")
            response.raise_for_status()
            running = response.json().get("models", [])
        except Exception:
            return
        for item in running:
            name = item.get("name") or item.get("model")
            if name and name != selected_model:
                try:
                    await client.post(
                        f"{OLLAMA_URL}/api/generate",
                        json={"model": name, "keep_alive": 0},
                    )
                except Exception:
                    pass


async def _geoai_chat_completion(messages: list) -> tuple[str, str]:
    """Use Ollama native chat or vLLM's OpenAI-compatible chat API."""
    async with httpx.AsyncClient(timeout=600.0) as client:
        async def ollama_call():
            await _geoai_unload_other_models(OLLAMA_MODEL)
            response = await client.post(f"{OLLAMA_URL}/api/chat", json={
                "model": OLLAMA_MODEL, "messages": messages, "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
            })
            response.raise_for_status()
            return response.json().get("message", {}).get("content", ""), "Ollama"

        async def openai_call():
            converted = []
            for item in messages:
                content = item.get("content", "")
                if item.get("images"):
                    parts = [{"type": "text", "text": content}]
                    parts.extend({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}} for encoded in item["images"])
                    content = parts
                converted.append({"role": item["role"], "content": content})
            response = await client.post(f"{OLLAMA_URL}/v1/chat/completions", json={
                "model": OLLAMA_MODEL, "messages": converted, "stream": False,
            })
            response.raise_for_status()
            answer = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            if isinstance(answer, list):
                answer = "\n".join(part.get("text", "") for part in answer if isinstance(part, dict))
            return answer, "vLLM/OpenAI-compatible"

        if GEOAI_API_MODE in {"vllm", "openai", "openai-compatible"}:
            return await openai_call()
        if GEOAI_API_MODE == "ollama":
            return await ollama_call()
        try:
            return await ollama_call()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in {404, 405}:
                raise
            return await openai_call()


@app.get("/api/geoai/config")
async def geoai_config():
    return {
        "provider": "auto (Ollama or vLLM/OpenAI-compatible)",
        "api_mode": GEOAI_API_MODE,
        "model": OLLAMA_MODEL,
        "ollama_url": OLLAMA_URL,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "attachments_enabled": True,
        "file_upload_enabled": False,
    }


@app.get("/api/geoai/health")
async def geoai_health():
    reachable = False
    error = None
    running_models = []
    provider = "unknown"
    if OLLAMA_URL:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                tags = await client.get(f"{OLLAMA_URL}/api/tags")
                if tags.is_success:
                    reachable = True
                    provider = "Ollama"
                    running_models = [item.get("name") or item.get("model") for item in tags.json().get("models", [])]
                    try:
                        ps = await client.get(f"{OLLAMA_URL}/api/ps")
                        if ps.is_success:
                            running_models = [item.get("name") or item.get("model") for item in ps.json().get("models", [])] or running_models
                    except Exception:
                        pass
                else:
                    models = await client.get(f"{OLLAMA_URL}/v1/models")
                    models.raise_for_status()
                    reachable = True
                    provider = "vLLM/OpenAI-compatible"
                    running_models = [item.get("id") for item in models.json().get("data", []) if item.get("id")]
        except Exception as exc:
            error = str(exc)
    return {"status": "ok", "provider": provider, "ollama_url_configured": bool(OLLAMA_URL),
            "ollama_reachable": reachable, "model": OLLAMA_MODEL or None,
            "running_models": running_models, "ollama_error": error}


@app.post("/api/geoai/chat")
async def geoai_chat(payload: dict = Body(...)):
    if not OLLAMA_URL:
        raise HTTPException(status_code=503, detail="OLLAMA_URL is not configured.")
    if not OLLAMA_MODEL:
        raise HTTPException(status_code=503, detail="OLLAMA_CHAT_MODEL is not configured.")

    message = str(payload.get("message", "")).strip()
    context = str(payload.get("context", ""))
    prior = payload.get("history", [])
    if not isinstance(prior, list):
        raise HTTPException(status_code=400, detail="Chat history must be a list.")
    if not message:
        raise HTTPException(status_code=400, detail="Enter a message.")

    prompt = message
    if context.strip():
        prompt += (
            "\n\nGEOTIFF STUDIO VIEWER CONTEXT (metadata and computed measurements only; "
            "not raw calibrated imagery):\n" + context[:20000]
        )

    clean_history = []
    for item in prior[-GEOAI_MAX_HISTORY_ITEMS:]:
        if (
            isinstance(item, dict)
            and item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
        ):
            clean_history.append({"role": item["role"], "content": item["content"]})

    system_message = {
        "role": "system",
        "content": (
            "You are GeoAI, an offline geospatial and remote-sensing assistant inside GeoTIFF Studio. "
            "Use the supplied viewer metadata and computed Rasterio/NumPy statistics as evidence. "
            "The viewer context is not the complete GeoTIFF and a display preview is not calibrated "
            "scientific data. Do not invent sensor calibration, wavelengths, radiance, reflectance, "
            "land-cover classes, or measurements. Distinguish observed evidence from hypotheses. "
            "Do not call an empirical mean/std ratio calibrated sensor SNR. If a calculation requires "
            "data not supplied, explain which GeoTIFF Studio analysis tool or calibration values are needed."
        ),
    }
    image_data = payload.get("image")
    decoded_image = None
    user_message = {"role": "user", "content": prompt}
    if image_data:
        if not isinstance(image_data, str) or not image_data.startswith("data:image/jpeg;base64,"):
            raise HTTPException(status_code=400, detail="Visual context must be a JPEG data URL.")
        encoded_image = image_data.split(",", 1)[1]
        if len(encoded_image) > 8 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Viewport image is too large. Reduce the viewport size and retry.")
        try:
            decoded_image = base64.b64decode(encoded_image, validate=True)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid viewport image encoding.")
        if len(decoded_image) > 6 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Viewport image exceeds the 6 MB limit.")
        user_message["images"] = [base64.b64encode(decoded_image).decode("ascii")]
        prompt += (
            "\n\nVISUAL INPUT: The attached image is a compressed capture of the current "
            "on-screen viewport, or the selected rectangular ROI crop when one is active. "
            "It is a display rendering, not calibrated source-raster data. Do not infer "
            "radiance, reflectance, wavelength, or quantitative measurements from its colors."
        )
        user_message["content"] = prompt

    messages = [system_message] + clean_history + [user_message]

    async with GEOAI_MODEL_LOCK:
        try:
            answer, provider = await _geoai_chat_completion(messages)
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:1500] or f"GeoAI model returned HTTP {exc.response.status_code}"
            raise HTTPException(status_code=502, detail=detail)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not contact GeoAI model: {exc}")

    if not answer:
        raise HTTPException(status_code=502, detail="Ollama returned an empty response.")
    return {"answer": answer, "model": OLLAMA_MODEL, "provider": provider, "visual_input": bool(image_data), "visual_input_bytes": len(decoded_image) if image_data else 0}

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=BACKEND_CONFIG.get("cors_origin_regex", r"https://.*\.app\.github\.dev|http://localhost:\d+|http://127\.0\.0\.1:\d+"),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("GEOTIFF_STORAGE_DIR", str(BASE_DIR / STORAGE_CONFIG.get("directory", "storage")))).resolve()
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

MAX_STRETCH_CACHE = int(RASTER_CONFIG.get("stretch_cache_items", 30))
auto_stretch_cache: OrderedDict = OrderedDict()
cache_lock = threading.Lock()
RASTER_READ_LIMIT = max(1, int(RASTER_CONFIG.get("read_concurrency", 4)))
raster_read_semaphore = threading.BoundedSemaphore(RASTER_READ_LIMIT)
stretch_compute_lock = threading.Lock()
UPLOAD_CHUNK_SIZE = int(UPLOAD_CONFIG.get("chunk_size_bytes", 2 * 1024 * 1024))
upload_chunks = {}
upload_lock = threading.Lock()


# AI-generated custom Python tools. Definitions are persisted under storage/custom_tools.
CUSTOM_TOOLS_DIR = STORAGE_DIR / "custom_tools"
CUSTOM_TOOL_CODE_DIR = CUSTOM_TOOLS_DIR / "definitions"
CUSTOM_TOOL_REGISTRY = CUSTOM_TOOLS_DIR / "tools.json"
CUSTOM_TOOLS_DIR.mkdir(parents=True, exist_ok=True)
CUSTOM_TOOL_CODE_DIR.mkdir(parents=True, exist_ok=True)
CUSTOM_TOOL_LOCK = threading.RLock()
CUSTOM_PACKAGE_DIR = CUSTOM_TOOLS_DIR / "packages"
CUSTOM_PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
if str(CUSTOM_PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(CUSTOM_PACKAGE_DIR))

# Only these distributions can be installed through GeoAI. Package names and
# installer arguments are server-controlled; the model can never choose a pip command.
CUSTOM_LIBRARY_CATALOG = {
    "pandas": {"distribution": "pandas", "import": "pandas", "description": "Tabular data and metadata analysis"},
    "scipy": {"distribution": "scipy", "import": "scipy", "description": "Scientific computing, filters and statistics"},
    "scikit-learn": {"distribution": "scikit-learn", "import": "sklearn", "description": "Classification, clustering and machine learning"},
    "scikit-image": {"distribution": "scikit-image", "import": "skimage", "description": "Scientific image processing and segmentation"},
    "opencv-python-headless": {"distribution": "opencv-python-headless", "import": "cv2", "description": "Image processing without GUI dependencies"},
    "matplotlib": {"distribution": "matplotlib", "import": "matplotlib", "description": "Scientific plotting and visualization"},
}
CUSTOM_LIBRARY_STATE = CUSTOM_TOOLS_DIR / "libraries.json"
CUSTOM_LIBRARY_LOCK = threading.RLock()

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "range": lambda *args: range(*args) if len(range(*args)) <= 1000 else (_ for _ in ()).throw(ValueError("range is limited to 1,000 values")), "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip,
}
_SAFE_NUMPY_NAMES = {
    "abs", "absolute", "all", "any", "arange", "array", "asarray", "clip",
    "concatenate", "count_nonzero", "diff", "divide", "exp", "histogram",
    "isfinite", "isnan", "log", "log10", "maximum", "mean", "median",
    "minimum", "nanmax", "nanmean", "nanmin", "nanstd", "nan_to_num",
    "percentile", "reshape", "round", "sqrt", "stack", "std", "sum", "unique",
    "var", "where", "zeros", "ones",
}
_SAFE_MATH_NAMES = {"ceil", "floor", "isfinite", "log", "log10", "pi", "sqrt"}
_SAFE_NUMPY_CONSTANTS = {"nan"}
_SAFE_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Expr,
    ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If, ast.For,
    ast.Pass, ast.Import, ast.ImportFrom, ast.alias, ast.keyword, ast.Name,
    ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
    ast.Attribute, ast.Subscript, ast.Slice, ast.ListComp, ast.SetComp,
    ast.DictComp, ast.comprehension, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Not, ast.And, ast.BitAnd,
    ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In,
    ast.NotIn, ast.Is, ast.IsNot, ast.Pow,
)


def _validate_custom_tool_code(code: str) -> ast.Module:
    if not isinstance(code, str) or len(code) > 30000:
        raise HTTPException(status_code=400, detail="Tool code is empty or exceeds the 30 KB limit.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise HTTPException(status_code=400, detail=f"Generated Python has a syntax error: {exc.msg}.")
    walked_nodes = list(ast.walk(tree))
    if (len(walked_nodes) > 1000 or sum(isinstance(node, ast.For) for node in walked_nodes) > 2
            or sum(isinstance(node, ast.comprehension) for node in walked_nodes) > 2):
        raise HTTPException(status_code=400, detail="Tool code is too complex (maximum 1,000 syntax nodes and two loops/comprehensions).")
    for node in walked_nodes:
        if not isinstance(node, _SAFE_AST_NODES):
            raise HTTPException(status_code=400, detail=f"Unsupported or unsafe Python syntax: {type(node).__name__}.")
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and abs(node.value) > 1_000_000_000:
            raise HTTPException(status_code=400, detail="Integer literals above one billion are not permitted.")
        if isinstance(node, ast.Import):
            allowed_imports = {("numpy", "np"), ("math", "math"), ("pandas", "pd"),
                ("scipy", "scipy"), ("sklearn", "sklearn"), ("skimage", "skimage"),
                ("cv2", "cv2"), ("matplotlib", "matplotlib")}
            for alias in node.names:
                if (alias.name, alias.asname) not in allowed_imports:
                    raise HTTPException(status_code=400, detail=f"Import '{alias.name}' is not in the approved library list or uses an unsupported alias.")
                catalog_key = next((key for key, value in CUSTOM_LIBRARY_CATALOG.items() if value["import"] == alias.name), None)
                if catalog_key and not _custom_library_is_installed(catalog_key):
                    raise HTTPException(status_code=409, detail=f"Library '{catalog_key}' must be installed and approved before this tool can use it.")
        if isinstance(node, ast.ImportFrom):
            raise HTTPException(status_code=400, detail="Use an approved top-level import (for example, import pandas as pd); from-import statements are not supported.")
        if isinstance(node, ast.Attribute):
            safe_object_attributes = {"get", "keys", "values", "items", "shape", "size", "ndim", "dtype", "T", "tolist", "item", "reshape", "flatten", "ravel", "astype", "read_window", "metadata", "mean", "sum", "min", "max", "std", "median", "describe", "to_dict", "to_numpy", "values", "columns", "index", "dropna", "fillna", "astype", "groupby", "sort_values", "reset_index", "head", "tail", "shape", "copy", "clip", "round", "GaussianBlur", "medianBlur", "bilateralFilter", "Canny", "threshold", "normalize", "resize", "cvtColor", "COLOR_BGR2GRAY", "COLOR_RGB2GRAY"}
            if node.attr.startswith("_"):
                raise HTTPException(status_code=400, detail="Private/dunder attribute access is not allowed.")
            if isinstance(node.value, ast.Name) and node.value.id == "np":
                if node.attr not in _SAFE_NUMPY_NAMES and node.attr not in _SAFE_NUMPY_CONSTANTS:
                    raise HTTPException(status_code=400, detail=f"NumPy operation or constant '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Name) and node.value.id == "pd":
                if node.attr not in {"DataFrame", "Series", "isna", "notna", "to_numeric", "to_datetime", "concat", "merge", "unique", "cut", "qcut", "crosstab", "NA"}:
                    raise HTTPException(status_code=400, detail=f"Pandas operation '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Name) and node.value.id == "cv2":
                if node.attr not in {"GaussianBlur", "medianBlur", "bilateralFilter", "Canny", "threshold", "normalize", "resize", "cvtColor", "COLOR_BGR2GRAY", "COLOR_RGB2GRAY", "INTER_LINEAR", "INTER_NEAREST", "THRESH_BINARY", "NORM_MINMAX"}:
                    raise HTTPException(status_code=400, detail=f"OpenCV operation '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Name) and node.value.id == "scipy":
                if node.attr not in {"ndimage", "stats", "signal"}:
                    raise HTTPException(status_code=400, detail=f"SciPy module '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Name) and node.value.id == "sklearn":
                if node.attr not in {"cluster", "decomposition", "preprocessing", "metrics"}:
                    raise HTTPException(status_code=400, detail=f"Scikit-learn module '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Name) and node.value.id == "skimage":
                if node.attr not in {"filters", "morphology", "measure", "segmentation", "exposure", "feature"}:
                    raise HTTPException(status_code=400, detail=f"Scikit-image module '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Name) and node.value.id == "matplotlib":
                if node.attr != "pyplot":
                    raise HTTPException(status_code=400, detail=f"Matplotlib module '{node.attr}' is not permitted.")
            elif isinstance(node.value, ast.Attribute) and node.attr in {
                "gaussian_filter", "median_filter", "uniform_filter", "sobel", "prewitt", "gaussian_gradient_magnitude",
                "mean", "median", "mode", "zscore", "pearsonr", "spearmanr", "savgol_filter", "convolve",
                "KMeans", "MiniBatchKMeans", "DBSCAN", "PCA", "StandardScaler", "MinMaxScaler", "RobustScaler",
                "accuracy_score", "confusion_matrix", "classification_report", "silhouette_score",
                "sobel", "prewitt", "canny", "threshold_otsu", "threshold_yen", "remove_small_objects",
                "remove_small_holes", "label", "regionprops", "slic", "felzenszwalb", "quickshift", "equalize_hist",
                "equalize_adapthist", "hog", "corner_harris", "corner_peaks"
            }:
                pass
            elif isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr not in _SAFE_MATH_NAMES:
                    raise HTTPException(status_code=400, detail=f"Math operation '{node.attr}' is not permitted.")
            elif node.attr not in safe_object_attributes:
                raise HTTPException(status_code=400, detail=f"Object attribute '{node.attr}' is not permitted.")
        if isinstance(node, ast.FunctionDef) and node.name != "run_tool":
            raise HTTPException(status_code=400, detail="Only the run_tool function may be defined.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _SAFE_BUILTINS:
                raise HTTPException(status_code=400, detail=f"Function call '{node.func.id}' is not permitted.")
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_tool"]
    if len(functions) != 1:
        raise HTTPException(status_code=400, detail="Tool code must define exactly one run_tool(context, params) function.")
    args = functions[0].args.args
    if len(args) != 2 or [arg.arg for arg in args] != ["context", "params"]:
        raise HTTPException(status_code=400, detail="run_tool must have the signature run_tool(context, params).")
    if any(isinstance(node, (ast.AsyncFunctionDef, ast.Lambda)) for node in ast.walk(tree)):
        raise HTTPException(status_code=400, detail="Async functions and lambdas are not permitted.")
    return tree


def _custom_tool_registry() -> list:
    try:
        data = json.loads(CUSTOM_TOOL_REGISTRY.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def _write_custom_tool_registry(items: list) -> None:
    temp_path = CUSTOM_TOOL_REGISTRY.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    temp_path.replace(CUSTOM_TOOL_REGISTRY)


class _RasterToolAccess:
    """Read-only, bounded access to the active raster; no arbitrary path arguments."""
    def __init__(self, filename: str):
        self._path = validate_file_exists(filename)

    def metadata(self):
        with rasterio.open(self._path) as src:
            return {"width": src.width, "height": src.height, "bands": src.count,
                    "dtype": src.dtypes[0] if src.dtypes else None, "crs": str(src.crs) if src.crs else None,
                    "nodata": src.nodata, "transform": list(src.transform)[:6]}

    def read_window(self, band=1, x=0, y=0, width=512, height=512):
        values = [int(band), int(x), int(y), int(width), int(height)]
        band, x, y, width, height = values
        if band < 1 or width < 1 or height < 1 or width * height > 1_000_000:
            raise ValueError("read_window requires a valid band and a window of at most 1,000,000 pixels.")
        with rasterio.open(self._path) as src:
            if band > src.count or x < 0 or y < 0 or x + width > src.width or y + height > src.height:
                raise ValueError("Requested raster window is outside the active image.")
            data = src.read(band, window=Window(x, y, width, height), masked=True)
            return np.asarray(np.ma.filled(data, np.nan), dtype=np.float64)


def _bounded_numpy_function(function, max_elements=1_000_000):
    def wrapped(*args, **kwargs):
        if function.__name__ in {"zeros", "ones"} and args:
            shape = args[0] if isinstance(args[0], (tuple, list)) else (args[0],)
            count = math.prod(int(value) for value in shape)
            if count > max_elements:
                raise ValueError("Generated NumPy arrays are limited to 1,000,000 elements.")
        if function.__name__ == "arange" and args:
            start, stop, step = (0, args[0], 1) if len(args) == 1 else ((args[0], args[1], 1) if len(args) == 2 else args[:3])
            if step == 0 or abs((stop - start) / step) > max_elements:
                raise ValueError("NumPy arange is limited to 1,000,000 elements.")
        if function.__name__ == "histogram":
            bins = kwargs.get("bins", args[1] if len(args) > 1 else 10)
            if isinstance(bins, (int, np.integer)) and int(bins) > 2048:
                raise ValueError("Histogram bins are limited to 2,048.")
        result = function(*args, **kwargs)
        if isinstance(result, np.ndarray) and result.size > max_elements:
            raise ValueError("Generated NumPy arrays are limited to 1,000,000 elements.")
        return result
    return wrapped


class _SafeNumpy:
    pass


for _numpy_name in _SAFE_NUMPY_NAMES:
    setattr(_SafeNumpy, _numpy_name, staticmethod(_bounded_numpy_function(getattr(np, _numpy_name))))
for _numpy_constant in _SAFE_NUMPY_CONSTANTS:
    setattr(_SafeNumpy, _numpy_constant, getattr(np, _numpy_constant))


def _tool_safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    modules = {"numpy": _SafeNumpy, "math": math}
    for package_key, item in CUSTOM_LIBRARY_CATALOG.items():
        if _custom_library_is_installed(package_key):
            try:
                modules[item["import"]] = __import__(item["import"])
            except Exception:
                pass
    if level != 0 or fromlist or name not in modules:
        raise ImportError("This generated tool attempted a prohibited or unavailable import.")
    return modules[name]


def _execute_custom_tool_code(code: str, context: dict, params: dict, raster_access=None):
    tree = _validate_custom_tool_code(code)
    safe_globals = {
        "__builtins__": {**_SAFE_BUILTINS, "__import__": _tool_safe_import},
        "np": _SafeNumpy,
        "math": math,
        "pd": __import__("pandas") if _custom_library_is_installed("pandas") else None,
        "scipy": __import__("scipy") if _custom_library_is_installed("scipy") else None,
        "sklearn": __import__("sklearn") if _custom_library_is_installed("scikit-learn") else None,
        "skimage": __import__("skimage") if _custom_library_is_installed("scikit-image") else None,
        "cv2": __import__("cv2") if _custom_library_is_installed("opencv-python-headless") else None,
        "matplotlib": __import__("matplotlib") if _custom_library_is_installed("matplotlib") else None,
        "raster": raster_access,
    }
    exec(compile(tree, "<geoai-custom-tool>", "exec"), safe_globals, safe_globals)
    result = safe_globals["run_tool"](context, params)
    try:
        encoded = json.dumps(result, allow_nan=False)
        if len(encoded) > 1_000_000:
            raise HTTPException(status_code=413, detail="Custom tool output exceeds 1 MB.")
        return json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Tool output must be JSON-serializable and finite: {exc}.")


def _custom_library_records():
    try:
        saved = json.loads(CUSTOM_LIBRARY_STATE.read_text(encoding="utf-8"))
        return saved if isinstance(saved, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _custom_library_is_installed(package_name: str) -> bool:
    record = _custom_library_records().get(package_name, {})
    if record.get("status") == "installed":
        return True
    module_name = CUSTOM_LIBRARY_CATALOG.get(package_name, {}).get("import")
    if not module_name:
        return False
    try:
        return __import__(module_name) is not None
    except Exception:
        return False


@app.get("/api/geoai/libraries")
async def list_geoai_libraries():
    saved = _custom_library_records()
    return {"libraries": [{"name": key, "import_name": value["import"], "description": value["description"],
        "status": "installed" if _custom_library_is_installed(key) else saved.get(key, {}).get("status", "available")}
        for key, value in CUSTOM_LIBRARY_CATALOG.items()]}


@app.post("/api/geoai/libraries/{package_name}/install")
async def install_geoai_library(package_name: str):
    if package_name not in CUSTOM_LIBRARY_CATALOG:
        raise HTTPException(status_code=400, detail="This package is not in GeoAI's approved package catalogue.")
    with CUSTOM_LIBRARY_LOCK:
        if _custom_library_is_installed(package_name):
            return {"installed": True, "name": package_name, "already_installed": True}
        distribution = CUSTOM_LIBRARY_CATALOG[package_name]["distribution"]
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--only-binary=:all:", "--target", str(CUSTOM_PACKAGE_DIR), distribution]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False,
                env={**os.environ, "PIP_NO_INPUT": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=504, detail="Package installation timed out after 5 minutes.")
        if result.returncode != 0:
            raise HTTPException(status_code=502, detail=(result.stderr or result.stdout)[-2500:] or "Package installation failed.")
        if str(CUSTOM_PACKAGE_DIR) not in sys.path:
            sys.path.insert(0, str(CUSTOM_PACKAGE_DIR))
        import importlib
        importlib.invalidate_caches()
        record = _custom_library_records()
        record[package_name] = {"status": "installed", "installed_at": __import__("datetime").datetime.now().astimezone().isoformat(), "source": "approved-catalog"}
        CUSTOM_LIBRARY_STATE.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"installed": True, "name": package_name, "message": "Library installed. Restart GeoAI generation if it was waiting for this dependency."}


@app.post("/api/geoai/libraries/upload")
async def upload_geoai_library(file: UploadFile = File(...)):
    # Only pure-Python wheels matching the curated catalogue are accepted. Arbitrary
    # archives, native extensions and .pth startup hooks are rejected.
    filename = Path(file.filename or "").name
    if not filename.endswith(".whl") or len(filename) > 240:
        raise HTTPException(status_code=400, detail="Upload a Python .whl file only.")
    payload = await file.read(25 * 1024 * 1024 + 1)
    if len(payload) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Wheel upload exceeds 25 MB.")
    try:
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            names = archive.namelist()
            if not names or len(names) > 2000 or any(name.startswith("/") or ".." in Path(name).parts for name in names):
                raise ValueError("unsafe archive paths")
            if any(name.endswith((".so", ".pyd", ".dll", ".dylib", ".pth")) for name in names):
                raise ValueError("native extensions and .pth startup hooks are not accepted")
            metadata_files = [name for name in names if name.endswith(".dist-info/METADATA")]
            if len(metadata_files) != 1:
                raise ValueError("wheel metadata is missing or ambiguous")
            metadata = archive.read(metadata_files[0]).decode("utf-8", "replace")
            match = re.search(r"(?m)^Name:\s*(.+)$", metadata)
            package = match.group(1).strip().lower().replace("_", "-") if match else ""
            if package not in CUSTOM_LIBRARY_CATALOG:
                raise ValueError("package is not in GeoAI's approved library catalogue")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Wheel inspection failed: {exc}")
    temp_path = CUSTOM_TOOLS_DIR / f"upload-{uuid.uuid4().hex}.whl"
    temp_path.write_bytes(payload)
    try:
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-deps", "--target", str(CUSTOM_PACKAGE_DIR), str(temp_path)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
        if result.returncode != 0:
            raise HTTPException(status_code=502, detail=(result.stderr or result.stdout)[-2500:] or "Wheel installation failed.")
        import importlib
        importlib.invalidate_caches()
        record = _custom_library_records()
        record[package] = {"status": "installed", "installed_at": __import__("datetime").datetime.now().astimezone().isoformat(), "source": "user-wheel"}
        CUSTOM_LIBRARY_STATE.write_text(json.dumps(record, indent=2), encoding="utf-8")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Wheel installation timed out.")
    finally:
        temp_path.unlink(missing_ok=True)
    return {"installed": True, "name": package, "message": "Approved wheel installed."}


@app.get("/api/geoai/tools")
async def list_geoai_tools():
    with CUSTOM_TOOL_LOCK:
        return {"tools": _custom_tool_registry()}


@app.post("/api/geoai/tools/generate")
async def generate_geoai_tool(payload: dict = Body(...)):
    request_text = str(payload.get("request", "")).strip()
    context = payload.get("context", "")
    if not request_text or len(request_text) > 4000:
        raise HTTPException(status_code=400, detail="Describe the custom tool (maximum 4,000 characters).")
    if not OLLAMA_URL or not OLLAMA_MODEL:
        raise HTTPException(status_code=503, detail="GeoAI model is not configured.")
    system = (
        "You generate small Python analysis tools for GeoTIFF Studio. Return ONLY valid JSON with keys "
        "name, description, code, parameters, and optional reuse_tool_id. If one existing tool already does "
        "the requested job, return its exact reuse_tool_id and do not generate duplicate code. code must define exactly def run_tool(context, params):. "
        "The context argument is a dictionary containing active_raster, container, raster_metadata, "
        "selected_roi_statistics, selected_pixel_sample, selected_band, and view_mode when available. "
        "A read-only global helper named raster is available: raster.metadata() returns active raster metadata; "
        "raster.read_window(band=1, x=0, y=0, width=512, height=512) returns a NumPy array for a bounded "
        "window (maximum 1,000,000 pixels). Only the currently active raster is accessible; never request "
        "arbitrary file paths. Convert arrays to lists before returning them. "
        "Approved optional libraries (only after user approval and installation): pandas as pd, scipy as scipy, sklearn as sklearn, skimage as skimage, cv2 as cv2, matplotlib as matplotlib. "
        "Use pandas only for in-memory tables, and OpenCV only for in-memory arrays. Never use package file/network/process APIs. "
        "Use only builtins abs, all, any, bool, dict, enumerate, float, int, len, list, max, min, range, "
        "round, set, sorted, str, sum, tuple, zip; import numpy as np and/or import math only. "
        "Allowed NumPy functions: abs, absolute, all, any, arange, array, asarray, clip, concatenate, "
        "count_nonzero, diff, divide, exp, histogram, isfinite, isnan, log, log10, maximum, mean, median, "
        "minimum, nanmax, nanmean, nanmin, nanstd, nan_to_num, percentile, reshape, round, sqrt, stack, "
        "std, sum, unique, var, where, zeros, ones. No file, network, OS, subprocess, dynamic execution, "
        "classes, decorators, or private attributes. Return a JSON-serializable dict with result and units "
        "where relevant. Never claim calibrated radiance/reflectance/SNR unless context contains required calibration. "
        "parameters must be a JSON object describing optional user inputs. Every parameter must have a safe default via params.get(key, default), so the tool can run from the dropdown without a separate form. Keep code concise and safe. "
        "REMOTE-SENSING NDVI RULE: If asked for NDVI, generate a real raster calculation, not a metadata-only answer. "
        "Use import numpy as np; get raster dimensions from raster.metadata(); choose red_band and nir_band from params.get('red_band', 4) and params.get('nir_band', 8), "
        "but explicitly report that these are configurable defaults and band mapping must be verified for the sensor. "
        "Use x, y, width, height parameters with safe defaults (0, 0, min(512, raster width), min(512, raster height)); "
        "read red and NIR using raster.read_window(band=..., x=..., y=..., width=..., height=...). "
        "Compute denominator = nir + red, valid = np.isfinite(nir) & np.isfinite(red) & (denominator != 0), "
        "ndvi = np.where(valid, (nir - red) / np.where(denominator == 0, 1, denominator), np.nan). "
        "Return JSON-safe summary values such as mean, min, max, valid_pixel_count, total_pixel_count, selected bands, and window; "
        "convert NumPy scalar values with float() or int(). Do not return the entire NDVI array. "
        "CRITICAL VALIDATOR RULE: Python try, except, finally, raise, with, while, and assert statements are NOT supported. "
        "Do not emit try/except/finally under any circumstances. Do not wrap the function body in error handling. "
        "Use simple if checks and return a descriptive result dictionary for invalid inputs. NumPy boolean-array masks may use the bitwise AND operator (&), for example (red > 0) & (nir > 0); this operation is permitted. Avoid bitwise OR, shifts, and other bitwise operators. The only function definition is run_tool."
    )
    existing_tools = [{"id": item.get("id"), "name": item.get("name"), "description": item.get("description")} for item in _custom_tool_registry()]
    base_user = f"Create a reusable viewer analysis tool for this request:\n{request_text}\n\nExisting custom tools (reuse if equivalent):\n{json.dumps(existing_tools)}\n\nCurrent viewer context (reference only):\n{str(context)[:12000]}"
    last_validation_error = None
    definition = None
    # Ask the model to repair its own output when the strict AST validator rejects it.
    # This keeps the security policy unchanged instead of permitting unsafe syntax.
    for attempt in range(3):
        user = base_user
        if last_validation_error:
            user += (
                "\n\nYour previous code was rejected by the application validator: "
                + last_validation_error
                + ". Regenerate the complete JSON definition with corrected Python. "
                "Do not use try, except, finally, raise, with, while, or assert. "
                "Return only JSON; do not explain the correction."
            )
        try:
            async with GEOAI_MODEL_LOCK:
                content, _provider = await _geoai_chat_completion([
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ])
            match = re.search(r"\{[\s\S]*\}", content)
            if not match:
                raise ValueError("Model did not return the required JSON tool definition.")
            candidate = json.loads(match.group(0))
            reuse_id = candidate.get("reuse_tool_id")
            if reuse_id and any(item.get("id") == reuse_id for item in existing_tools):
                reused = next(item for item in existing_tools if item.get("id") == reuse_id)
                return {"existing": True, "tool": reused, "saved": True}
            code = candidate.get("code", "")
            try:
                _validate_custom_tool_code(code)
            except HTTPException as validation_exc:
                last_validation_error = str(validation_exc.detail)
                if validation_exc.status_code == 409:
                    package_match = re.search(r"Library '([^']+)' must be installed", last_validation_error)
                    if package_match:
                        return {"needs_libraries": [package_match.group(1)], "reason": last_validation_error}
                continue
            definition = candidate
            break
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status_code=502, detail=exc.response.text[:1200] or "GeoAI model request failed.")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            last_validation_error = str(exc)
            continue
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not generate a valid custom tool: {exc}")

    if definition is None:
        raise HTTPException(
            status_code=502,
            detail=("GeoAI generated Python that did not pass the safety validator after 3 attempts. "
                    f"Last validation feedback: {last_validation_error or 'No valid JSON definition returned.'}"),
        )
    code = definition.get("code", "")
    name = str(definition.get("name", "Custom analysis tool")).strip()[:80]
    description = str(definition.get("description", "Generated by GeoAI")).strip()[:300]
    parameters = definition.get("parameters", {})
    if not isinstance(parameters, dict):
        parameters = {}
    return {"name": name, "description": description, "code": code, "parameters": parameters, "validation": "passed", "saved": False}


@app.post("/api/geoai/tools")
async def save_geoai_tool(payload: dict = Body(...)):
    name = str(payload.get("name", "")).strip()[:80]
    description = str(payload.get("description", "")).strip()[:300]
    code = payload.get("code", "")
    _validate_custom_tool_code(code)
    if not name:
        raise HTTPException(status_code=400, detail="Tool name is required.")
    tool_id = uuid.uuid4().hex[:12]
    code_path = CUSTOM_TOOL_CODE_DIR / f"{tool_id}.py"
    parameters = payload.get("parameters", {})
    if not isinstance(parameters, dict):
        parameters = {}
    entry = {"id": tool_id, "name": name, "description": description, "parameters": parameters, "filename": code_path.name, "created_at": __import__("datetime").datetime.now().astimezone().isoformat()}
    with CUSTOM_TOOL_LOCK:
        items = _custom_tool_registry()
        if any(item.get("name", "").casefold() == name.casefold() for item in items):
            raise HTTPException(status_code=409, detail="A custom tool with this name already exists. Rename it before saving.")
        code_path.write_text(code, encoding="utf-8")
        items.append(entry)
        _write_custom_tool_registry(items)
    return {"tool": {k: v for k, v in entry.items() if k != "filename"}, "tools": _custom_tool_registry()}


@app.post("/api/geoai/tools/{tool_id}/run")
async def run_geoai_tool(tool_id: str, payload: dict = Body(...)):
    if not re.fullmatch(r"[a-f0-9]{12}", tool_id):
        raise HTTPException(status_code=400, detail="Invalid custom tool ID.")
    with CUSTOM_TOOL_LOCK:
        entry = next((item for item in _custom_tool_registry() if item.get("id") == tool_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail="Custom tool not found.")
        if not re.fullmatch(r"[a-f0-9]{12}\.py", str(entry.get("filename", ""))):
            raise HTTPException(status_code=500, detail="Custom tool registry contains an invalid filename.")
        code_path = CUSTOM_TOOL_CODE_DIR / entry["filename"]
        code = code_path.read_text(encoding="utf-8")
    context = payload.get("context", {})
    params = payload.get("params", {})
    if len(json.dumps(context, default=str)) > 100000 or len(json.dumps(params, default=str)) > 20000:
        raise HTTPException(status_code=413, detail="Custom tool context or parameters exceed the allowed size.")
    if not isinstance(context, dict) or not isinstance(params, dict):
        raise HTTPException(status_code=400, detail="Tool context and parameters must be JSON objects.")
    try:
        active_raster = context.get("active_raster")
        raster_access = _RasterToolAccess(str(active_raster)) if active_raster else None
        result = _execute_custom_tool_code(code, context, params, raster_access=raster_access)
        return {"tool_id": tool_id, "name": entry["name"], "result": result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Custom tool execution failed: {exc}")


@app.delete("/api/geoai/tools/{tool_id}")
async def delete_geoai_tool(tool_id: str):
    if not re.fullmatch(r"[a-f0-9]{12}", tool_id):
        raise HTTPException(status_code=400, detail="Invalid custom tool ID.")
    with CUSTOM_TOOL_LOCK:
        items = _custom_tool_registry()
        entry = next((item for item in items if item.get("id") == tool_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail="Custom tool not found.")
        if not re.fullmatch(r"[a-f0-9]{12}\.py", str(entry.get("filename", ""))):
            raise HTTPException(status_code=500, detail="Custom tool registry contains an invalid filename.")
        (CUSTOM_TOOL_CODE_DIR / entry["filename"]).unlink(missing_ok=True)
        _write_custom_tool_registry([item for item in items if item.get("id") != tool_id])
    return {"deleted": tool_id}


def _cache_set(cache: OrderedDict, key, value, max_items: int):
    with cache_lock:
        if key in cache:
            cache.move_to_end(key)
        cache[key] = value
        while len(cache) > max_items:
            cache.popitem(last=False)


def _cache_get(cache: OrderedDict, key):
    with cache_lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None


def clear_analysis_cache():
    with cache_lock:
        auto_stretch_cache.clear()


def ensure_storage_capacity(incoming_path: Path, destination_path: Path) -> None:
    """Reject over-quota uploads; never evict or silently delete source rasters."""
    raster_files = [
        path for path in STORAGE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ]
    existing_size = sum(path.stat().st_size for path in raster_files)
    replacing_size = destination_path.stat().st_size if destination_path.exists() else 0
    incoming_size = incoming_path.stat().st_size
    resulting_count = len(raster_files) + (0 if destination_path.exists() else 1)
    resulting_size = existing_size - replacing_size + incoming_size
    if MAX_STORAGE_FILES > 0 and resulting_count > MAX_STORAGE_FILES:
        raise HTTPException(413, f"Storage file limit reached ({MAX_STORAGE_FILES}). Delete a file explicitly before uploading another.")
    if MAX_STORAGE_GB > 0 and resulting_size > int(MAX_STORAGE_GB * 1024 ** 3):
        raise HTTPException(413, f"Storage quota exceeded ({MAX_STORAGE_GB:g} GB). Free disk space or adjust the configured quota.")


def get_file_path(filename: str) -> Path:
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    filename = filename.replace("+", " ").strip().lstrip("/")
    storage_root = STORAGE_DIR.resolve()
    storage_path = (STORAGE_DIR / filename).resolve()
    if storage_root in storage_path.parents and storage_path.exists():
        return storage_path
    clean_name = Path(filename).name
    root_path = (BASE_DIR / clean_name).resolve()
    if (
        root_path.parent == BASE_DIR
        and root_path.suffix.lower() in {".tif", ".tiff"}
        and root_path.exists()
        and root_path.is_file()
    ):
        return root_path
    return storage_path


def validate_file_exists(filename: str) -> Path:
    file_path = get_file_path(filename)
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    return file_path


def available_memory_bytes() -> int:
    """Return conservative available memory, accounting for Linux cgroup limits."""
    available = None
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        pass

    # Containers often see host RAM in /proc/meminfo; honor their actual limit.
    for limit_path, current_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            raw_limit = Path(limit_path).read_text().strip()
            if raw_limit == "max":
                continue
            limit = int(raw_limit)
            current = int(Path(current_path).read_text().strip())
            if limit > 0:
                cgroup_available = max(0, limit - current)
                available = cgroup_available if available is None else min(available, cgroup_available)
                break
        except (OSError, ValueError):
            continue

    if available is None:
        try:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            available = 1024 * 1024 * 1024
    return max(16 * 1024 * 1024, int(available))


def adaptive_preview_pixel_budget() -> int:
    """Choose preview pixels from available RAM; the ceiling protects memory use."""
    available = available_memory_bytes()
    budget_bytes = min(PREVIEW_MEMORY_BUDGET_MB * 1024 * 1024,
                       max(16 * 1024 * 1024, int(available * PREVIEW_MEMORY_FRACTION)))
    pixels = budget_bytes // max(PREVIEW_BYTES_PER_PIXEL, 1)
    return max(1, min(PREVIEW_MAX_PIXELS, max(PREVIEW_MIN_PIXELS, int(pixels))))


def preview_dimensions(width: int, height: int, max_size: Optional[int] = None, max_pixels: Optional[int] = None):
    """Return dimensions preserving aspect ratio; adaptive mode uses a memory-based pixel budget."""
    width = max(int(width), 1)
    height = max(int(height), 1)
    if max_pixels is None or int(max_pixels) <= 0:
        max_pixels = adaptive_preview_pixel_budget()
    max_pixels = max(1, min(int(max_pixels), PREVIEW_MAX_PIXELS))
    if max_size is not None and int(max_size) > 0:
        # Kept only for explicit legacy callers such as the small thumbnail.
        scale = min(1.0, int(max_size) / max(width, height))
    else:
        scale = min(1.0, math.sqrt(max_pixels / float(width * height)))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def read_preview_band(src, band=1, max_size=None, max_pixels=None):
    out_w, out_h = preview_dimensions(src.width, src.height, max_size=max_size, max_pixels=max_pixels)
    return src.read(band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)


def brighten_preview(data, nodata=None, low_percentile=2, high_percentile=98):
    original_mask = np.ma.getmaskarray(data)
    arr = np.asarray(np.ma.filled(data, np.nan), dtype=np.float32)
    valid_mask = np.isfinite(arr) & ~original_mask
    if nodata is not None:
        valid_mask &= arr != nodata
    nonzero_mask = valid_mask & (arr != 0)
    valid_values = arr[nonzero_mask]
    if valid_values.size == 0:
        valid_values = arr[valid_mask]
    if valid_values.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    if valid_values.size > 200_000:
        idx = np.random.choice(valid_values.size, 80_000, replace=False)
        sample = valid_values[idx]
    else:
        sample = valid_values
    low, high = np.percentile(sample, [low_percentile, high_percentile])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(valid_values.min())
        high = float(valid_values.max())
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)
    output = (arr - low) * 255.0 / (high - low)
    output[~np.isfinite(output)] = 0
    output[~valid_mask] = 0
    if nodata is not None:
        output[arr == nodata] = 0
    return np.clip(output, 0, 255).astype(np.uint8)


def get_global_stretch_limits(src, band=1):
    cache_key = f"{src.name}:{band}:{src.width}:{src.height}:{src.files[0] if src.files else ''}"
    cached = _cache_get(auto_stretch_cache, cache_key)
    if cached is not None:
        return cached
    with stretch_compute_lock:
        cached = _cache_get(auto_stretch_cache, cache_key)
        if cached is not None:
            return cached
        preview = read_preview_band(src, band=band, max_pixels=250_000)
        original_mask = np.ma.getmaskarray(preview)
        arr = np.asarray(np.ma.filled(preview, np.nan), dtype=np.float32)
        valid_mask = np.isfinite(arr) & ~original_mask
        if src.nodata is not None:
            valid_mask &= arr != src.nodata
        nonzero_mask = valid_mask & (arr != 0)
        values = arr[nonzero_mask]
        if values.size == 0:
            values = arr[valid_mask]
        if values.size == 0:
            limits = (0.0, 1.0)
        else:
            if values.size > 200_000:
                idx = np.random.choice(values.size, 80_000, replace=False)
                values = values[idx]
            low, high = np.percentile(values, [2, 98])
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                low = float(values.min())
                high = float(values.max())
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                limits = (0.0, 1.0)
            else:
                limits = (float(low), float(high))
        _cache_set(auto_stretch_cache, cache_key, limits, MAX_STRETCH_CACHE)
        return limits


def manual_or_auto_stretch(data, nodata=None, min_val=None, max_val=None):
    if min_val is None or max_val is None or max_val <= min_val:
        return brighten_preview(data, nodata=nodata)
    original_mask = np.ma.getmaskarray(data)
    arr = np.asarray(np.ma.filled(data, np.nan), dtype=np.float32)
    valid_mask = np.isfinite(arr) & ~original_mask
    if nodata is not None:
        valid_mask &= arr != nodata
    output = (np.clip(arr, min_val, max_val) - min_val) * 255.0 / (max_val - min_val)
    output[~np.isfinite(output)] = 0
    output[~valid_mask] = 0
    return np.clip(output, 0, 255).astype(np.uint8)


def jpeg_response(image, quality=JPEG_QUALITY, extra_headers=None):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True, progressive=True)
    headers = {"Cache-Control": "public, max-age=3600"}
    if extra_headers:
        headers.update(extra_headers)
    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
        headers=headers,
    )


def raster_read_window(read_fn):
    with raster_read_semaphore:
        return read_fn()


@app.post("/api/upload-chunk")
async def upload_chunk(file: UploadFile = File(...), upload_id: str = Form(...), chunk_index: int = Form(...)):
    if chunk_index < 0:
        raise HTTPException(status_code=400, detail="Invalid chunk index")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty chunk")
    with upload_lock:
        state = upload_chunks.get(upload_id)
        if state is None:
            temp_path = STORAGE_DIR / f".upload_{upload_id}.part"
            state = {"path": temp_path, "indices": set()}
            upload_chunks[upload_id] = state
        else:
            temp_path = state["path"]
        mode = "r+b" if temp_path.exists() else "w+b"
        with open(temp_path, mode) as output:
            output.seek(chunk_index * UPLOAD_CHUNK_SIZE)
            output.write(data)
            output.flush()
        state["indices"].add(chunk_index)
    return {"status": "ok", "chunk_index": chunk_index}


@app.post("/api/upload-complete")
def upload_complete(upload_id: str = Form(...), filename: str = Form(...), total_chunks: int = Form(...), container_name: str = Form(...)):
    if total_chunks <= 0:
        raise HTTPException(status_code=400, detail="Invalid chunk count")
    with upload_lock:
        state = upload_chunks.get(upload_id)
        if state is None:
            raise HTTPException(status_code=400, detail="Upload ID not found")
        indices = state["indices"]
        if len(indices) != total_chunks or any(i not in indices for i in range(total_chunks)):
            raise HTTPException(status_code=400, detail="Missing chunks")
        temp_path = Path(state["path"])
    safe_filename = Path(filename).name
    safe_container = Path(container_name).name
    container_dir = STORAGE_DIR / safe_container
    container_dir.mkdir(exist_ok=True)
    final_path = container_dir / safe_filename
    status_key = f"{safe_container}/{safe_filename}"
    try:
        ensure_storage_capacity(temp_path, final_path)
        temp_path.replace(final_path)
        return {"status": "ok", "file_path": status_key, "filename": safe_filename, "container": safe_container, "preview_ready": False}
    except Exception as e:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        with upload_lock:
            upload_chunks.pop(upload_id, None)


@app.delete("/api/files/{filename:path}")
def delete_file(filename: str):
    file_path = validate_file_exists(filename)
    file_path.unlink(missing_ok=True)
    clear_analysis_cache()
    return {"status": "deleted", "filename": filename}


@app.get("/api/health")
def health_check():
    return {"status": "healthy", "storage": str(STORAGE_DIR), "cached_stretch": len(auto_stretch_cache)}


@app.get("/api/formats")
def list_supported_formats():
    """Return raster drivers available in this exact Rasterio/GDAL runtime."""
    try:
        with rasterio.Env() as env:
            drivers = env.drivers()
        return {"count": len(drivers), "drivers": sorted(drivers.keys())}
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Could not inspect GDAL drivers: {error}")


@app.get("/api/files")
def list_files():
    containers = {}
    for item in STORAGE_DIR.iterdir():
        if item.is_dir():
            files = sorted(f"{item.name}/{f.name}" for f in item.iterdir() if f.is_file() and f.suffix.lower() in {".tif", ".tiff"})
            if files:
                containers[item.name] = files
        elif item.is_file() and item.suffix.lower() in {".tif", ".tiff"}:
            containers.setdefault("_root", []).append(item.name)
    return JSONResponse(content={"containers": containers})


@app.get("/api/metadata")
def get_metadata(filename: str = Query(...)):
    file_path = validate_file_exists(filename)
    try:
        with rasterio.open(file_path) as src:
            return {
                "filename": filename,
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "dtype": src.dtypes[0],
                "nodata": src.nodata,
                "crs": str(src.crs) if src.crs else None,
                "transform": list(src.transform) if src.transform else None,
            }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/fast-overview")
def get_fast_overview(filename: str = Query(...), band: int = Query(1), max_pixels: int = Query(0)):
    max_pixels = int(max_pixels) if int(max_pixels or 0) > 0 else adaptive_preview_pixel_budget()
    file_path = validate_file_exists(filename)
    try:
        def _read():
            with rasterio.Env(GDAL_NUM_THREADS=str(GDAL_THREADS), GDAL_CACHEMAX=GDAL_CACHE_MB):
                with rasterio.open(file_path) as src:
                    if band < 1 or band > src.count:
                        raise HTTPException(status_code=400, detail="Invalid band")
                    out_w, out_h = preview_dimensions(src.width, src.height, max_pixels=max_pixels)
                    data = src.read(band, out_shape=(out_h, out_w), resampling=Resampling.cubic, masked=True)
                    display_data = brighten_preview(data, nodata=src.nodata)
                    return Image.fromarray(display_data, mode="L").convert("RGB")
        image = raster_read_window(_read)
        return jpeg_response(image, quality=50)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/overview")
def get_overview(filename: str = Query(...), band: int = Query(1), min_val: Optional[float] = Query(None), max_val: Optional[float] = Query(None), max_pixels: int = Query(0)):
    max_pixels = int(max_pixels) if int(max_pixels or 0) > 0 else adaptive_preview_pixel_budget()
    try:
        file_path = validate_file_exists(filename)
        with rasterio.open(file_path) as src:
            if band < 1 or band > src.count:
                raise HTTPException(status_code=400, detail="Invalid band")
            data = read_preview_band(src, band=band, max_pixels=max_pixels)
            if min_val is None or max_val is None or max_val <= min_val:
                display_data = brighten_preview(data, nodata=src.nodata)
            else:
                display_data = manual_or_auto_stretch(data, src.nodata, min_val, max_val)
            image = Image.fromarray(display_data, mode="L").convert("RGB")
            return jpeg_response(image, quality=65)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/thumbnail")
def get_thumbnail(filename: str = Query(...), band: int = Query(1)):
    try:
        file_path = validate_file_exists(filename)
        with rasterio.open(file_path) as src:
            data = read_preview_band(src, band=band, max_size=THUMBNAIL_MAX_SIZE)
            display_data = brighten_preview(data, nodata=src.nodata)
            image = Image.fromarray(display_data, mode="L").convert("RGB")
            return jpeg_response(image, quality=60)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/image")
def get_image(filename: str = Query(...), band: int = Query(1), min_val: Optional[float] = Query(None), max_val: Optional[float] = Query(None), max_pixels: int = Query(0)):
    try:
        file_path = validate_file_exists(filename)
        with rasterio.open(file_path) as src:
            if band < 1 or band > src.count:
                raise HTTPException(status_code=400, detail="Invalid band")
            data = read_preview_band(src, band=band, max_pixels=max_pixels or None)
            display_data = manual_or_auto_stretch(data, src.nodata, min_val, max_val)
            image = Image.fromarray(display_data, mode="L").convert("RGB")
            return jpeg_response(image, quality=JPEG_QUALITY)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/tile")
def get_tile(
    filename: str = Query(...),
    z: int = Query(...),
    x: int = Query(...),
    y: int = Query(...),
    band: int = Query(1),
    min_val: Optional[float] = Query(None),
    max_val: Optional[float] = Query(None),
):
    file_path = validate_file_exists(filename)
    try:
        with rasterio.open(file_path) as src:
            if band < 1 or band > src.count:
                raise HTTPException(status_code=400, detail="Invalid band")
            if z < 0 or x < 0 or y < 0:
                raise HTTPException(status_code=400, detail="Invalid tile coordinates")

            max_dim = max(src.width, src.height, 1)
            max_level = max(0, int(math.ceil(math.log2(max(max_dim / TILE_SIZE, 1)))))
            if z > max_level:
                return Response(status_code=204)

            source_scale = 2 ** (max_level - z)
            tile_width = TILE_SIZE * source_scale
            tile_height = TILE_SIZE * source_scale
            left = x * tile_width
            top = y * tile_height
            right = min(src.width, left + tile_width)
            bottom = min(src.height, top + tile_height)

            if left >= src.width or top >= src.height or right <= left or bottom <= top:
                return Response(status_code=204)

            window = Window(
                col_off=left,
                row_off=top,
                width=right - left,
                height=bottom - top,
            )
            # ---------- Normal path (or fallback) ----------
            # Read ONLY this requested tile window. The complete GeoTIFF is
            # never read into memory or transferred to the browser.
            
            # ---------- Read requested tile ----------
            resampling = (
                Resampling.nearest
                if source_scale == 1
                else Resampling.average
            )

            data = src.read(
                band,
                window=window,
                out_shape=(TILE_SIZE, TILE_SIZE),
                resampling=resampling,
                masked=True,
            )
            # Stretch
            if min_val is None or max_val is None or max_val <= min_val:
                low, high = get_global_stretch_limits(src, band=band)
                display_data = manual_or_auto_stretch(data, src.nodata, low, high)
            else:
                display_data = manual_or_auto_stretch(data, src.nodata, min_val, max_val)

            output = BytesIO()
            Image.fromarray(display_data, mode="L").save(
                output, format="JPEG", quality=92, subsampling=0, optimize=False
            )
            return Response(
                content=output.getvalue(),
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "public, max-age=3600",
                    "X-Tile-Level": str(z),
                    "X-Tile-Source-Scale": str(source_scale),
                },
            )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to render tile: {str(error)}")


@app.get("/api/rgb-overview")
def get_rgb_overview(r_file: str = Query(...), g_file: str = Query(...), b_file: str = Query(...), r_band: int = Query(1), g_band: int = Query(1), b_band: int = Query(1), r_min: Optional[float] = Query(None), r_max: Optional[float] = Query(None), g_min: Optional[float] = Query(None), g_max: Optional[float] = Query(None), b_min: Optional[float] = Query(None), b_max: Optional[float] = Query(None), max_pixels: int = Query(0)):
    max_pixels = int(max_pixels) if int(max_pixels or 0) > 0 else adaptive_preview_pixel_budget()
    try:
        r_path = validate_file_exists(r_file.split("::band")[0] if "::band" in r_file else r_file)
        g_path = validate_file_exists(g_file.split("::band")[0] if "::band" in g_file else g_file)
        b_path = validate_file_exists(b_file.split("::band")[0] if "::band" in b_file else b_file)
        with rasterio.open(r_path) as r_src, rasterio.open(g_path) as g_src, rasterio.open(b_path) as b_src:
            if r_band < 1 or r_band > r_src.count: raise HTTPException(status_code=400, detail="Invalid red band")
            if g_band < 1 or g_band > g_src.count: raise HTTPException(status_code=400, detail="Invalid green band")
            if b_band < 1 or b_band > b_src.count: raise HTTPException(status_code=400, detail="Invalid blue band")
            out_w, out_h = preview_dimensions(r_src.width, r_src.height, max_pixels=max_pixels)
            r_data = r_src.read(r_band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
            g_data = g_src.read(g_band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
            b_data = b_src.read(b_band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
            red = brighten_preview(r_data, r_src.nodata) if (r_min is None or r_max is None or r_max <= r_min) else manual_or_auto_stretch(r_data, r_src.nodata, r_min, r_max)
            green = brighten_preview(g_data, g_src.nodata) if (g_min is None or g_max is None or g_max <= g_min) else manual_or_auto_stretch(g_data, g_src.nodata, g_min, g_max)
            blue = brighten_preview(b_data, b_src.nodata) if (b_min is None or b_max is None or b_max <= b_min) else manual_or_auto_stretch(b_data, b_src.nodata, b_min, b_max)
            image = Image.fromarray(np.dstack((red, green, blue)), mode="RGB")
            return jpeg_response(image, quality=60)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/rgb-tile")
def get_rgb_tile(r_file: str = Query(...), g_file: str = Query(...), b_file: str = Query(...), r_band: int = Query(1), g_band: int = Query(1), b_band: int = Query(1), z: int = Query(...), x: int = Query(...), y: int = Query(...), r_min: Optional[float] = Query(None), r_max: Optional[float] = Query(None), g_min: Optional[float] = Query(None), g_max: Optional[float] = Query(None), b_min: Optional[float] = Query(None), b_max: Optional[float] = Query(None)):
    r_path = validate_file_exists(r_file.split("::band")[0] if "::band" in r_file else r_file)
    g_path = validate_file_exists(g_file.split("::band")[0] if "::band" in g_file else g_file)
    b_path = validate_file_exists(b_file.split("::band")[0] if "::band" in b_file else b_file)
    try:
        with rasterio.open(r_path) as r_src, rasterio.open(g_path) as g_src, rasterio.open(b_path) as b_src:
            if r_band < 1 or r_band > r_src.count: raise HTTPException(status_code=400, detail="Invalid red band")
            if g_band < 1 or g_band > g_src.count: raise HTTPException(status_code=400, detail="Invalid green band")
            if b_band < 1 or b_band > b_src.count: raise HTTPException(status_code=400, detail="Invalid blue band")
            if z < 0 or x < 0 or y < 0:
                raise HTTPException(status_code=400, detail="Invalid tile coordinates")
            max_dim = max(r_src.width, r_src.height, 1)
            max_level = max(0, int(math.ceil(math.log2(max(max_dim / TILE_SIZE, 1)))))
            if z > max_level:
                return Response(status_code=204)
            source_scale = 2 ** (max_level - z)
            tile_width = TILE_SIZE * source_scale
            tile_height = TILE_SIZE * source_scale
            left = x * tile_width
            top = y * tile_height
            right = min(r_src.width, left + tile_width)
            bottom = min(r_src.height, top + tile_height)
            if left >= r_src.width or top >= r_src.height or right <= left or bottom <= top:
                return Response(status_code=204)

            def read_ch(src, band):
                window = Window(col_off=left, row_off=top, width=min(right, src.width) - left, height=min(bottom, src.height) - top)
                resampling = Resampling.nearest if source_scale == 1 else Resampling.cubic
                return src.read(band, window=window, out_shape=(TILE_SIZE, TILE_SIZE), resampling=resampling, masked=True)

            def stretch_ch(data, src, band, lo, hi):
                if lo is None or hi is None or hi <= lo:
                    lo, hi = get_global_stretch_limits(src, band=band)
                return manual_or_auto_stretch(data, src.nodata, lo, hi)

            red = stretch_ch(read_ch(r_src, r_band), r_src, r_band, r_min, r_max)
            green = stretch_ch(read_ch(g_src, g_band), g_src, g_band, g_min, g_max)
            blue = stretch_ch(read_ch(b_src, b_band), b_src, b_band, b_min, b_max)
            output = BytesIO()
            Image.fromarray(np.dstack((red, green, blue)), mode="RGB").save(output, format="JPEG", quality=95, subsampling=0, optimize=False)
            return Response(content=output.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600", "X-Tile-Level": str(z), "X-Tile-Source-Scale": str(source_scale)})
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/rgb-composite")
def get_rgb_composite(r_file: str = Query(...), g_file: str = Query(...), b_file: str = Query(...), r_band: int = Query(1), g_band: int = Query(1), b_band: int = Query(1), r_min: Optional[float] = Query(None), r_max: Optional[float] = Query(None), g_min: Optional[float] = Query(None), g_max: Optional[float] = Query(None), b_min: Optional[float] = Query(None), b_max: Optional[float] = Query(None), max_pixels: int = Query(0)):
    try:
        r_path = validate_file_exists(r_file.split("::band")[0] if "::band" in r_file else r_file)
        g_path = validate_file_exists(g_file.split("::band")[0] if "::band" in g_file else g_file)
        b_path = validate_file_exists(b_file.split("::band")[0] if "::band" in b_file else b_file)
        with rasterio.open(r_path) as r_src, rasterio.open(g_path) as g_src, rasterio.open(b_path) as b_src:
            if r_band < 1 or r_band > r_src.count: raise HTTPException(status_code=400, detail="Invalid red band")
            if g_band < 1 or g_band > g_src.count: raise HTTPException(status_code=400, detail="Invalid green band")
            if b_band < 1 or b_band > b_src.count: raise HTTPException(status_code=400, detail="Invalid blue band")
            out_w, out_h = preview_dimensions(r_src.width, r_src.height, max_pixels=max_pixels or None)
            r_data = r_src.read(r_band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
            g_data = g_src.read(g_band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
            b_data = b_src.read(b_band, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
            red = manual_or_auto_stretch(r_data, r_src.nodata, r_min, r_max)
            green = manual_or_auto_stretch(g_data, g_src.nodata, g_min, g_max)
            blue = manual_or_auto_stretch(b_data, b_src.nodata, b_min, b_max)
            image = Image.fromarray(np.dstack((red, green, blue)), mode="RGB")
            return jpeg_response(image, quality=JPEG_QUALITY)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))



def iter_processing_windows(x: int, y: int, width: int, height: int, chunk_size: int = PROCESSING_WINDOW_SIZE):
    """Yield bounded windows so large ROIs are never loaded as one array."""
    chunk_size = max(128, int(chunk_size))
    for row in range(y, y + height, chunk_size):
        for col in range(x, x + width, chunk_size):
            yield Window(col_off=col, row_off=row, width=min(chunk_size, x + width - col),
                         height=min(chunk_size, y + height - row))


def update_uniform_reservoir(reservoir, values, seen, capacity, rng):
    """Keep a uniform, bounded-size sample from a potentially huge raster."""
    values = np.asarray(values)
    if values.size == 0: return reservoir, seen
    new_seen = int(seen + values.size)
    sample_n = min(int(capacity), new_seen)
    if seen == 0:
        reservoir = values[rng.choice(values.size, sample_n, replace=False)].copy() if values.size > sample_n else values.copy()
        return reservoir, new_seen
    old_n = 0 if reservoir is None else int(reservoir.size)
    keep_old = int(rng.hypergeometric(ngood=int(seen), nbad=int(values.size), nsample=sample_n))
    keep_old = min(keep_old, old_n)
    take_new = sample_n - keep_old
    pieces = []
    if keep_old: pieces.append(reservoir[rng.choice(old_n, keep_old, replace=False)])
    if take_new:
        pieces.append(values if take_new >= values.size else values[rng.choice(values.size, take_new, replace=False)])
    return (np.concatenate(pieces) if pieces else np.empty(0, dtype=values.dtype)), new_seen


def raster_band_summary(src, band: int, window: Window, polygon=None,
                        sample_size: int = STATISTICS_SAMPLE_SIZE, bins: int = DEFAULT_HISTOGRAM_BINS):
    """Exact count/min/max/mean/population std; sampled median and histogram."""
    x0, y0 = int(window.col_off), int(window.row_off)
    width, height = int(window.width), int(window.height)
    rng = np.random.default_rng(2026 + int(band))
    reservoir, seen = None, 0
    count, mean, m2 = 0, 0.0, 0.0
    minimum, maximum = float("inf"), float("-inf")
    polygon_pixels = 0
    from rasterio.features import geometry_mask as make_geometry_mask
    for chunk in iter_processing_windows(x0, y0, width, height):
        data = src.read(band, window=chunk, masked=True)
        raw = np.asarray(np.ma.getdata(data))
        valid = ~np.ma.getmaskarray(data) & np.isfinite(raw)
        if polygon is not None:
            chunk_mask = make_geometry_mask(
                [{"type":"Polygon","coordinates":[polygon + [polygon[0]]]}],
                out_shape=(int(chunk.height),int(chunk.width)),
                transform=Affine.translation(float(chunk.col_off),float(chunk.row_off)), invert=True)
            if band == 1: polygon_pixels += int(chunk_mask.sum())
            valid &= chunk_mask
        values = np.asarray(raw[valid], dtype=np.float64)
        if not values.size: continue
        n = int(values.size); chunk_mean = float(values.mean())
        chunk_m2 = float(np.square(values-chunk_mean).sum(dtype=np.float64))
        combined = count+n; delta = chunk_mean-mean
        m2 += chunk_m2 + delta*delta*count*n/combined
        mean += delta*n/combined; count=combined
        minimum=min(minimum,float(values.min())); maximum=max(maximum,float(values.max()))
        reservoir,seen=update_uniform_reservoir(reservoir,values,seen,sample_size,rng)
    if count == 0:
        return {"count":0,"min":None,"max":None,"mean":None,"median":None,"std":None,
                "snr_mean_over_std":None,"histogram":{"counts":[0]*bins,"binEdges":[]},
                "median_is_sampled":False,"histogram_is_sampled":False,
                "statistics_sample_count":0,"polygon_pixels":polygon_pixels}
    sample=np.asarray(reservoir,dtype=np.float64)
    if maximum>minimum: hist,edges=np.histogram(sample,bins=bins,range=(minimum,maximum))
    else:
        edges=np.linspace(minimum-0.5,maximum+0.5,bins+1); hist,edges=np.histogram(sample,bins=edges)
    std=math.sqrt(max(m2/count,0.0))
    return {"count":int(count),"min":minimum,"max":maximum,"mean":float(mean),
            "median":float(np.median(sample)) if sample.size else None,"std":float(std),
            "snr_mean_over_std":float(mean/std) if std>0 else None,
            "histogram":{"counts":hist.tolist(),"binEdges":edges.tolist()},
            "median_is_sampled":bool(sample.size<count),"histogram_is_sampled":bool(sample.size<count),
            "statistics_sample_count":int(sample.size),"polygon_pixels":polygon_pixels}


@app.get("/api/histogram")
def get_histogram(filename: str = Query(...), band: int = Query(1), bins: int = Query(32)):
    file_path=validate_file_exists(filename)
    try:
        bins=max(8,min(256,int(bins)))
        with rasterio.Env(GDAL_NUM_THREADS=str(GDAL_THREADS),GDAL_CACHEMAX=GDAL_CACHE_MB):
            with rasterio.open(file_path) as src:
                if band<1 or band>src.count: raise HTTPException(status_code=400,detail="Invalid band")
                summary=raster_band_summary(src,band,Window(0,0,src.width,src.height),
                                             sample_size=STATISTICS_SAMPLE_SIZE,bins=bins)
                if summary["count"]==0: raise HTTPException(status_code=400,detail="No valid pixels")
                return {"filename":filename,"band":band,"bins":bins,
                        "counts":summary["histogram"]["counts"],"min":summary["min"],"max":summary["max"],
                        "mean":summary["mean"],"std":summary["std"],"binEdges":summary["histogram"]["binEdges"],
                        "valid_pixel_count":summary["count"],"histogram_sampled":summary["histogram_is_sampled"],
                        "statistics_sample_count":summary["statistics_sample_count"]}
    except HTTPException: raise
    except Exception as error: raise HTTPException(status_code=500,detail=str(error))


@app.post("/api/roi-analysis")
def analyze_roi(payload: dict = Body(...)):
    filename=str(payload.get("filename","")); file_path=validate_file_exists(filename)
    try:
        polygon=payload.get("polygon")
        if polygon is not None:
            if (not isinstance(polygon,list) or len(polygon)<3 or
                any(not isinstance(point,(list,tuple)) or len(point)!=2 for point in polygon)):
                raise HTTPException(status_code=400,detail="A polygon ROI must contain at least three [x, y] points.")
            polygon=[[float(point[0]),float(point[1])] for point in polygon]
            if not all(math.isfinite(v) for point in polygon for v in point):
                raise HTTPException(status_code=400,detail="Polygon coordinates must be finite.")
            x=math.floor(min(p[0] for p in polygon)); y=math.floor(min(p[1] for p in polygon))
            right=math.ceil(max(p[0] for p in polygon)); bottom=math.ceil(max(p[1] for p in polygon))
            width,height=right-x,bottom-y
        else:
            x,y=int(payload.get("x",-1)),int(payload.get("y",-1))
            width,height=int(payload.get("width",0)),int(payload.get("height",0))
        if x<0 or y<0 or width<=0 or height<=0:
            raise HTTPException(status_code=400,detail="ROI coordinates and dimensions must be positive")
        with rasterio.Env(GDAL_NUM_THREADS=str(GDAL_THREADS),GDAL_CACHEMAX=GDAL_CACHE_MB):
            with rasterio.open(file_path) as src:
                if x+width>src.width or y+height>src.height:
                    raise HTTPException(status_code=400,detail="ROI extends beyond raster bounds")
                roi_window=Window(col_off=x,row_off=y,width=width,height=height)
                band_stats=[]; histograms=[]; polygon_pixel_count=None
                for band in range(1,src.count+1):
                    summary=raster_band_summary(src,band,roi_window,polygon=polygon,
                                                sample_size=STATISTICS_SAMPLE_SIZE,bins=DEFAULT_HISTOGRAM_BINS)
                    if polygon is not None and band==1: polygon_pixel_count=summary["polygon_pixels"]
                    band_stats.append({"band":band,"count":summary["count"],"min":summary["min"],
                        "max":summary["max"],"mean":summary["mean"],"median":summary["median"],
                        "std":summary["std"],"snr_mean_over_std":summary["snr_mean_over_std"],
                        "median_is_sampled":summary["median_is_sampled"],
                        "statistics_sample_count":summary["statistics_sample_count"]})
                    histograms.append({"band":band,"counts":summary["histogram"]["counts"],
                        "binEdges":summary["histogram"]["binEdges"],"sampled":summary["histogram_is_sampled"],
                        "sample_count":summary["statistics_sample_count"]})
                extent=rasterio.windows.bounds(roi_window,src.transform); geographic_extent=None
                if src.crs:
                    try:
                        from rasterio.warp import transform_bounds
                        geographic_extent=transform_bounds(src.crs,"EPSG:4326",*extent,densify_pts=21)
                    except Exception: geographic_extent=None
                return {"filename":filename,
                    "roi":{"x":x,"y":y,"width":width,"height":height,
                           "pixel_count":polygon_pixel_count if polygon is not None else width*height,
                           "polygon":polygon},
                    "extent":{"crs":str(src.crs) if src.crs else None,"bounds":list(extent),
                              "geographic_bounds":list(geographic_extent) if geographic_extent else None},
                    "bands":band_stats,"histograms":histograms,
                    "processing":{"method":"chunked","window_size":PROCESSING_WINDOW_SIZE,
                        "exact":["count","min","max","mean","std"],"sampled":["median","histogram"],
                        "sample_size_per_band":STATISTICS_SAMPLE_SIZE}}
    except HTTPException: raise
    except Exception as error: raise HTTPException(status_code=500,detail=str(error))


@app.get("/api/pixel-value")
def get_pixel_value(filename: str = Query(...), x: float = Query(...), y: float = Query(...), band: int = Query(1)):
    file_path = validate_file_exists(filename)
    try:
        with rasterio.open(file_path) as src:
            if band < 1 or band > src.count:
                raise HTTPException(status_code=400, detail="Invalid band")
            col = int(np.clip(x, 0, src.width - 1))
            row = int(np.clip(y, 0, src.height - 1))
            window = Window(col_off=col, row_off=row, width=1, height=1)
            data = src.read(band, window=window, masked=True)
            value = float(data[0, 0]) if data.size > 0 else None
            try:
                lon, lat = src.xy(row, col)
            except Exception:
                lon, lat = None, None
            return {"filename": filename, "band": band, "x": col, "y": row, "value": value, "longitude": lon, "latitude": lat, "crs": str(src.crs) if src.crs else None}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/pixel-spectrum")
def get_pixel_spectrum(filename: str = Query(...), x: float = Query(...), y: float = Query(...)):
    file_path = validate_file_exists(filename)
    try:
        with rasterio.open(file_path) as src:
            col = int(np.clip(x, 0, src.width - 1))
            row = int(np.clip(y, 0, src.height - 1))
            data = src.read(window=Window(col_off=col, row_off=row, width=1, height=1), masked=True)
            values = [None if np.ma.is_masked(value) or not np.isfinite(value) else float(value)
                      for value in data[:, 0, 0]]
            try:
                longitude, latitude = src.xy(row, col)
            except Exception:
                longitude, latitude = None, None
            return {
                "filename": filename, "x": col, "y": row, "values": values,
                "longitude": longitude, "latitude": latitude,
                "crs": str(src.crs) if src.crs else None,
            }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/profile-plot")
def get_profile_plot(filename: str = Query(...), x0: float = Query(...), y0: float = Query(...), x1: float = Query(...), y1: float = Query(...), band: int = Query(1), gain: Optional[float] = Query(None), offset: Optional[float] = Query(None), units: str = Query("radiance")):
    file_path = validate_file_exists(filename)
    try:
        if (gain is None) != (offset is None):
            raise HTTPException(status_code=400, detail="Provide both radiance gain and offset, or leave both empty.")
        if gain is not None and (not math.isfinite(gain) or not math.isfinite(offset)):
            raise HTTPException(status_code=400, detail="Radiance calibration values must be finite.")
        with rasterio.open(file_path) as src:
            if band < 1 or band > src.count:
                raise HTTPException(status_code=400, detail="Invalid band")
            distance = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            num_points = max(10, min(int(distance), 400))
            x_values = np.linspace(x0, x1, num_points)
            y_values = np.linspace(y0, y1, num_points)
            sample_points = []
            for x, y in zip(x_values, y_values):
                col = int(np.clip(x, 0, src.width - 1))
                row = int(np.clip(y, 0, src.height - 1))
                lon, lat = src.xy(row, col)
                sample_points.append((lon, lat))
            values = [float(item[0]) for item in src.sample(sample_points, indexes=band)]
            result = {"filename": filename, "band": band, "start": {"x": x0, "y": y0}, "end": {"x": x1, "y": y1}, "values": values, "min": float(min(values)), "max": float(max(values))}
            if gain is not None:
                radiance_values = [value * gain + offset for value in values]
                result.update({
                    "radiance_values": radiance_values,
                    "radiance_units": units.strip() or "radiance",
                    "calibration": {"gain": gain, "offset": offset},
                })
            return result
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/scatter-plot")
def get_scatter_plot(filename: str = Query(...), x_band: int = Query(1), y_file: str = Query(...), y_band: int = Query(1)):
    try:
        x_path = validate_file_exists(filename)
        y_path = validate_file_exists(y_file)
        with rasterio.open(x_path) as x_src, rasterio.open(y_path) as y_src:
            if x_band < 1 or x_band > x_src.count or y_band < 1 or y_band > y_src.count:
                raise HTTPException(status_code=400, detail="Invalid band")
            out_w, out_h = preview_dimensions(x_src.width, x_src.height, 700)
            x_data = x_src.read(x_band, out_shape=(out_h, out_w), resampling=Resampling.nearest, masked=True)
            y_data = y_src.read(y_band, out_shape=(out_h, out_w), resampling=Resampling.nearest, masked=True)
            x_values = np.asarray(np.ma.filled(x_data, np.nan)).flatten()
            y_values = np.asarray(np.ma.filled(y_data, np.nan)).flatten()
            valid = np.isfinite(x_values) & np.isfinite(y_values)
            x_values, y_values = x_values[valid], y_values[valid]
            if x_values.size == 0:
                raise HTTPException(status_code=400, detail="No valid pixels")
            if x_values.size > 800:
                idx = np.random.choice(x_values.size, 800, replace=False)
                x_values, y_values = x_values[idx], y_values[idx]
            points = [{"x": float(x), "y": float(y)} for x, y in zip(x_values, y_values)]
            return {"x_file": filename, "y_file": y_file, "x_band": x_band, "y_band": y_band, "points": points, "xMin": float(x_values.min()), "xMax": float(x_values.max()), "yMin": float(y_values.min()), "yMax": float(y_values.max())}
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))




if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("GEOTIFF_INTERNAL_API_PORT", "8001")))