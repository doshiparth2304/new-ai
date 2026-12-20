"""Offline smoke tests for core GeoTIFF Studio API behavior."""
import base64
import tempfile
import unittest
from unittest import mock
import httpx
from PIL import Image
from io import BytesIO
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from fastapi.testclient import TestClient

from backend.main import app, STORAGE_DIR, MAX_STORAGE_FILES, ensure_storage_capacity, _execute_custom_tool_code, _validate_custom_tool_code, _RasterToolAccess


class GeoTIFFStudioSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="smoke_", dir=STORAGE_DIR)
        cls.raster_path = Path(cls.temp_dir.name) / "sample_8band_uint16.tif"
        data = np.arange(8 * 64 * 64, dtype=np.uint16).reshape(8, 64, 64)
        with rasterio.open(
            cls.raster_path,
            "w",
            driver="GTiff",
            width=64,
            height=64,
            count=8,
            dtype="uint16",
            transform=from_origin(500000, 4100000, 10, 10),
            crs="EPSG:32643",
            tiled=True,
            blockxsize=16,
            blockysize=16,
        ) as dst:
            dst.write(data)
        cls.filename = f"{Path(cls.temp_dir.name).name}/{cls.raster_path.name}"

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_formats_endpoint(self):
        response = self.client.get("/api/formats")
        self.assertEqual(response.status_code, 200)
        self.assertIn("GTiff", response.json()["drivers"])

    def test_metadata_for_eight_band_raster(self):
        response = self.client.get("/api/metadata", params={"filename": self.filename})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual((body["width"], body["height"], body["bands"]), (64, 64, 8))
        self.assertEqual(body["dtype"], "uint16")

    def test_roi_analysis_is_chunked(self):
        response = self.client.post("/api/roi-analysis", json={
            "filename": self.filename, "x": 4, "y": 5, "width": 20, "height": 18
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(len(body["bands"]), 8)
        self.assertEqual(body["roi"]["pixel_count"], 360)
        self.assertEqual(body["processing"]["method"], "chunked")

    def test_storage_quota_rejects_new_upload_without_deleting_sources(self):
        existing = sorted(Path(self.temp_dir.name).glob("*.tif"))
        filler_paths = []
        for index in range(max(0, MAX_STORAGE_FILES - len(existing))):
            filler = Path(self.temp_dir.name) / f"existing_{index}.tif"
            filler.write_bytes(b"source raster placeholder")
            filler_paths.append(filler)
        incoming = Path(self.temp_dir.name) / "incoming.part"
        incoming.write_bytes(b"new raster")
        destination = Path(self.temp_dir.name) / "new_upload.tif"
        with self.assertRaises(Exception) as raised:
            ensure_storage_capacity(incoming, destination)
        self.assertEqual(getattr(raised.exception, "status_code", None), 413)
        self.assertTrue(all(path.exists() for path in existing + filler_paths))
        for path in filler_paths:
            path.unlink(missing_ok=True)
        incoming.unlink(missing_ok=True)

    def test_geoai_rejects_invalid_visual_payload_before_network_call(self):
        response = self.client.post("/api/geoai/chat", json={
            "message": "Describe this image",
            "image": "data:image/jpeg;base64,not-valid-base64!",
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid viewport image", response.json()["detail"])

    def test_geoai_forwards_captured_viewport_image_to_ollama(self):
        image_buffer = BytesIO()
        Image.new("RGB", (2, 2), (20, 80, 120)).save(image_buffer, format="JPEG")
        image_data = "data:image/jpeg;base64," + base64.b64encode(image_buffer.getvalue()).decode("ascii")
        captured = {}

        def mock_handler(request):
            if request.url.path == "/api/chat":
                payload = __import__("json").loads(request.content)
                captured.update(payload)
                return httpx.Response(200, json={"message": {"content": "mocked visual response"}})
            return httpx.Response(200, json={"models": []})

        original_client = httpx.AsyncClient
        transport = httpx.MockTransport(mock_handler)
        with mock.patch("backend.main.httpx.AsyncClient", side_effect=lambda **kwargs: original_client(transport=transport, **kwargs)), \
             mock.patch("backend.main._geoai_unload_other_models", new=mock.AsyncMock()):
            response = self.client.post("/api/geoai/chat", json={
                "message": "Describe this viewport",
                "context": "sample raster context",
                "history": [],
                "image": image_data,
            })

        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["visual_input"])
        self.assertEqual(response.json()["answer"], "mocked visual response")
        sent_image = captured["messages"][-1]["images"][0]
        self.assertEqual(base64.b64decode(sent_image), image_buffer.getvalue())

    def test_geoai_config_matches_supplied_project_config(self):
        response = self.client.get("/api/geoai/config")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["ollama_url"], "http://10.61.247.142:11435")
        self.assertEqual(body["model"], "qwen3-vl:32b-instruct")
        self.assertEqual(body["keep_alive"], "5m")
        self.assertTrue(body["attachments_enabled"])
        self.assertFalse(body["file_upload_enabled"])

    def test_custom_python_tool_runs_with_viewer_context(self):
        code = """import numpy as np
def run_tool(context, params):
    bands = context.get('selected_roi_statistics', {}).get('bands', [])
    means = [item.get('mean') for item in bands if item.get('mean') is not None]
    return {'band_count': len(means), 'average_band_mean': float(np.mean(means)) if means else None}
"""
        result = _execute_custom_tool_code(code, {"selected_roi_statistics": {"bands": [{"mean": 10}, {"mean": 20}]}}, {})
        self.assertEqual(result["band_count"], 2)
        self.assertEqual(result["average_band_mean"], 15.0)

    def test_custom_python_tool_rejects_file_and_process_access(self):
        unsafe = "def run_tool(context, params):\n    return open('/etc/passwd').read()\n"
        with self.assertRaises(Exception):
            _validate_custom_tool_code(unsafe)

    def test_custom_python_tool_rejects_unsafe_numpy_file_writer(self):
        unsafe = "import numpy as np\ndef run_tool(context, params):\n    np.array([1]).tofile('/tmp/x')\n    return {}\n"
        with self.assertRaises(Exception):
            _validate_custom_tool_code(unsafe)

    def test_custom_tool_save_list_run_and_delete_api(self):
        from backend import main as backend_main
        with tempfile.TemporaryDirectory(prefix="custom_tools_test_") as directory:
            root = Path(directory)
            code_dir = root / "definitions"
            code_dir.mkdir()
            registry = root / "tools.json"
            with mock.patch.object(backend_main, "CUSTOM_TOOL_CODE_DIR", code_dir), \
                 mock.patch.object(backend_main, "CUSTOM_TOOL_REGISTRY", registry):
                code = "def run_tool(context, params):\n    return {'answer': context.get('value', 0) + params.get('offset', 0)}\n"
                saved = self.client.post("/api/geoai/tools", json={"name": "Test calculator", "description": "Test tool", "code": code})
                self.assertEqual(saved.status_code, 200, saved.text)
                tool_id = saved.json()["tool"]["id"]
                listed = self.client.get("/api/geoai/tools")
                self.assertEqual(len(listed.json()["tools"]), 1)
                ran = self.client.post(f"/api/geoai/tools/{tool_id}/run", json={"context": {"value": 5}, "params": {"offset": 2}})
                self.assertEqual(ran.status_code, 200, ran.text)
                self.assertEqual(ran.json()["result"]["answer"], 7)
                deleted = self.client.delete(f"/api/geoai/tools/{tool_id}")
                self.assertEqual(deleted.status_code, 200, deleted.text)
                self.assertEqual(self.client.get("/api/geoai/tools").json()["tools"], [])

    def test_geoai_supports_vllm_openai_compatible_chat_fallback(self):
        captured = {}
        def mock_handler(request):
            if request.url.path in {"/api/ps", "/api/chat"}:
                return httpx.Response(404, json={"detail": "not found"})
            if request.url.path == "/v1/chat/completions":
                captured.update(__import__("json").loads(request.content))
                return httpx.Response(200, json={"choices": [{"message": {"content": "vLLM response"}}]})
            return httpx.Response(200, json={"models": []})
        original_client = httpx.AsyncClient
        transport = httpx.MockTransport(mock_handler)
        with mock.patch("backend.main.httpx.AsyncClient", side_effect=lambda **kwargs: original_client(transport=transport, **kwargs)):
            response = self.client.post("/api/geoai/chat", json={"message": "Explain this raster", "context": "metadata", "history": []})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["provider"], "vLLM/OpenAI-compatible")
        self.assertEqual(response.json()["answer"], "vLLM response")
        self.assertEqual(captured["model"], "qwen3-vl:32b-instruct")

    def test_geoai_health_detects_vllm_model_endpoint(self):
        def mock_handler(request):
            if request.url.path == "/api/tags":
                return httpx.Response(404, json={"detail": "not found"})
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "qwen3-vl:32b-instruct"}]})
            return httpx.Response(404)
        original_client = httpx.AsyncClient
        transport = httpx.MockTransport(mock_handler)
        with mock.patch("backend.main.httpx.AsyncClient", side_effect=lambda **kwargs: original_client(transport=transport, **kwargs)):
            response = self.client.get("/api/geoai/health")
        self.assertTrue(response.json()["ollama_reachable"])
        self.assertEqual(response.json()["provider"], "vLLM/OpenAI-compatible")

    def test_geoai_library_catalog_is_curated_and_available(self):
        response = self.client.get("/api/geoai/libraries")
        self.assertEqual(response.status_code, 200, response.text)
        names = {item["name"] for item in response.json()["libraries"]}
        self.assertTrue({"pandas", "scipy", "scikit-learn", "scikit-image", "opencv-python-headless", "matplotlib"}.issubset(names))

    def test_geoai_library_installer_rejects_unapproved_package_names(self):
        response = self.client.post("/api/geoai/libraries/evil-package/install")
        self.assertEqual(response.status_code, 400)

    def test_custom_tool_validator_still_rejects_os_imports(self):
        with self.assertRaises(Exception):
            _validate_custom_tool_code("import os\ndef run_tool(context, params):\n    return {}\n")

    def test_custom_tool_can_read_bounded_window_from_active_geotiff(self):
        code = """import numpy as np
def run_tool(context, params):
    data = raster.read_window(band=1, x=0, y=0, width=8, height=8)
    return {'mean': float(np.mean(data)), 'pixels': int(data.size)}
"""
        access = _RasterToolAccess(self.filename)
        result = _execute_custom_tool_code(code, {"active_raster": self.filename}, {}, raster_access=access)
        expected = float(np.mean(np.arange(4096, dtype=np.uint16).reshape(64, 64)[:8, :8]))
        self.assertEqual(result["pixels"], 64)
        self.assertAlmostEqual(result["mean"], expected)

    def test_geoai_generates_valid_custom_tool_definition(self):
        generated = {
            "name": "ROI Mean Summary",
            "description": "Summarizes the mean values in the selected ROI.",
            "parameters": {},
            "code": "def run_tool(context, params):\n    bands = context.get('selected_roi_statistics', {}).get('bands', [])\n    return {'band_count': len(bands)}\n",
        }
        def mock_handler(request):
            if request.url.path == "/api/chat":
                return httpx.Response(200, json={"message": {"content": __import__("json").dumps(generated)}})
            return httpx.Response(200, json={"models": []})
        original_client = httpx.AsyncClient
        transport = httpx.MockTransport(mock_handler)
        with mock.patch("backend.main.httpx.AsyncClient", side_effect=lambda **kwargs: original_client(transport=transport, **kwargs)), \
             mock.patch("backend.main._geoai_unload_other_models", new=mock.AsyncMock()):
            response = self.client.post("/api/geoai/tools/generate", json={"request": "Create a tool that summarizes the selected ROI", "context": {}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["name"], "ROI Mean Summary")
        self.assertEqual(response.json()["validation"], "passed")
        self.assertFalse(response.json()["saved"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
