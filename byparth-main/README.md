# GeoTIFF Studio

GeoTIFF Studio is a local-first React + FastAPI raster viewer and analysis application. This repository is packaged for deployment as **one Docker container** containing:

- Nginx serving the compiled React/Vite frontend.
- FastAPI + Rasterio/GDAL serving the raster API on an internal loopback port.
- A Supervisor process manager keeping Nginx and the API alive in the same container.

Ollama is intentionally **not** inside this container. GeoAI connects to the Ollama endpoint configured in `config/project.json` or overridden with environment variables.

## Configuration fidelity

`config/project.json` remains the authoritative project configuration and has not been replaced with guessed machine values. The current GeoAI defaults are preserved exactly:

- Ollama URL: `http://10.61.247.142:11435`
- Model: `qwen3-vl:32b-instruct`
- Keep-alive: `5m`

Raster defaults such as 512-pixel tiles, 512 MB GDAL cache, two GDAL threads, four concurrent raster reads, 1024-pixel processing windows, 100,000-sample statistics, 32 histogram bins, 2 MB upload chunks, 15 stored rasters, and the 30 GB storage quota continue to come from `config/project.json`. The backend now reads tile, thumbnail, JPEG, upload chunk, CORS, and storage-directory settings from that configuration rather than duplicating some values as constants.

The storage quota is enforced by rejecting an upload that would exceed the configured limit. Existing source rasters are **not automatically deleted** to make room. Users can explicitly delete files through the application.

## One-container layout

- Container's published port: `8000` (matches `config/project.json` backend port).
- Nginx serves the frontend on port 8000.
- Nginx proxies `/api/` to FastAPI on `127.0.0.1:8001` inside the same container.
- Persistent raster uploads are mounted at `/app/storage`.
- `/healthz` is the Nginx health endpoint; `/api/health` is the application API health endpoint.

## Build for the destination Linux machine

Check the destination architecture first:

```bash
uname -m
```

- `x86_64` means `linux/amd64`.
- `aarch64` means `linux/arm64`.

On a machine with Docker Engine, Buildx, and internet access for downloading build dependencies, from the repository root:

```bash
# For the usual x86-64 Linux PC
./scripts/export-linux-image.sh linux/amd64 geotiff-studio-linux-image.tar

# For an ARM64 Linux PC instead
./scripts/export-linux-image.sh linux/arm64 geotiff-studio-linux-image.tar
```

The script builds the **single** image, loads it into the local Docker image store, exports it with `docker save`, and writes a SHA256 checksum alongside it. The destination machine does not need Node.js, npm, Python, pip, Rasterio, or GDAL installed on its host.

Manual equivalent:

```bash
docker buildx build --platform linux/amd64 --tag geotiff-studio:1.0 --load .
docker save -o geotiff-studio-linux-image.tar geotiff-studio:1.0
sha256sum geotiff-studio-linux-image.tar
```

## Transfer and run on the Linux PC

Transfer these files/directories to one deployment folder on the Linux PC:

- `geotiff-studio-linux-image.tar`
- `docker-compose.yml`
- `.env.example` (copy to `.env` only if you want to override defaults)
- `storage/` (create it if it does not exist; preserve any existing uploaded rasters)

Then run:

```bash
# Verify checksum using the .sha256 file created by the export script.
sha256sum -c geotiff-studio-linux-image.tar.sha256

# Load the single image.
docker load -i geotiff-studio-linux-image.tar

# Start the single application container.
mkdir -p storage
docker compose up -d

# Inspect health and logs.
docker compose ps
docker compose logs -f geotiff-studio
```

Open `http://LINUX-PC-IP:8000` from a browser that can reach the Linux PC. Only one application container is created by this Compose file.

If you need to change the Ollama connection, copy `.env.example` to `.env` and edit the three Ollama values. The defaults already match `config/project.json`. The Linux host/container must be able to route to `10.61.247.142:11435` (or the override address). Ollama must already be running there and have `qwen3-vl:32b-instruct` installed. The Ollama model weights are not bundled in the GeoTIFF Studio image.

## Visual GeoAI behavior

For visual-intent prompts, the frontend captures a compressed image of the visible OpenSeadragon viewport or selected rectangular ROI and sends it to the configured Ollama service through the backend. The original GeoTIFF is not sent to Ollama. The image is a display rendering, not calibrated pixel data; quantitative analysis remains the job of Rasterio/NumPy endpoints. Text-only questions do not attach an image.

## Offline operation

The runtime image contains the compiled frontend and Python dependencies, so the destination Linux PC does not need internet access to start or use the raster viewer/API. GeoAI additionally needs network reachability to the configured Ollama endpoint; if that endpoint is on the same isolated LAN, internet access is not required. Build the image before transfer because the first build downloads base images and dependencies.

## Validation

Run API smoke tests in a Python environment with the backend requirements installed:

```bash
python -m unittest tests.smoke_test -v
```

Validate Nginx configuration:

```bash
nginx -t -c "$PWD/frontend/nginx.conf"
```

Build validation requires a working Docker daemon and Buildx. The build environment used to prepare this source package did not expose Docker, so the image export itself must be run in the user's Codex/Linux Docker environment. Do not treat source-level tests as a successful container build.

## Development (optional)

The normal development workflow remains available: FastAPI runs on configured port 8000 and Vite runs on configured port 5173. Vite proxies `/api` to the backend. The Docker runtime changes only the production serving arrangement; the source configuration values remain unchanged.


## GeoAI Custom Python Tools

GeoAI automatically detects whether the configured local model uses Ollama native chat or a vLLM/OpenAI-compatible `/v1/chat/completions` endpoint (including `/v1/models` health checks). Set `GEOAI_API_MODE=ollama` or `GEOAI_API_MODE=vllm` to force a provider; the default `auto` mode tries Ollama first and falls back to vLLM on HTTP 404/405.

GeoAI can generate reusable Python analysis tools when a user asks for a new tool/function in the assistant. The generated code is shown for review and is **not saved automatically**. Select **Save to Custom Tools** to persist it. Saved tools appear in the Custom Tools dropdown and remain available across restarts when the configured storage volume is retained.

Custom tool files are stored in `storage/custom_tools/` (`tools.json` plus one Python file per tool). The API supports listing, generation, saving, running, and deleting tools under `/api/geoai/tools`. The runner accepts the current viewer context (metadata, computed ROI statistics, selected pixel sample, band, and view mode) plus a parameters object. Generated functions can also use the read-only `raster.metadata()` and bounded `raster.read_window(band, x, y, width, height)` helpers to inspect the currently active GeoTIFF (maximum one million pixels per requested window). Arbitrary raster paths and file/network/OS APIs are not exposed to generated functions.

Generated code is restricted to a validated Python subset and selected NumPy/math operations, with bounded array sizes, loop counts, and output size. This is defense-in-depth, **not a hardened operating-system sandbox**. Do not expose this application to untrusted users or treat generated code as safe for hostile multi-tenant workloads. For public deployments, run custom tools in a separate unprivileged container with no network, read-only inputs, strict CPU/memory/time limits, and a dedicated output directory.

## GeoAI dynamic Python libraries

GeoAI exposes a curated library manager in the assistant panel. The initial catalogue includes Pandas, SciPy, Scikit-learn, scikit-image, OpenCV (headless), and Matplotlib. A generated tool that imports an uninstalled catalogue library is paused and the UI asks the user to approve installation. Installations are initiated only by an explicit user action and are stored under `storage/custom_tools/packages`; the package catalogue and install records are server-controlled.

The upload control accepts `.whl` files up to 25 MB only when their distribution name matches the curated catalogue. It rejects archive path traversal, `.pth` startup hooks, and native binary extensions. This upload restriction is intentional: arbitrary packages and arbitrary pip package names are not accepted. Only upload wheels from sources you trust. A Python wheel can execute code during import; AST validation constrains GeoAI-generated code but is not a substitute for a separate OS/container sandbox for untrusted third-party package code. For deployments exposed to untrusted users, keep library installation disabled at the network boundary and run custom tools in a separately sandboxed worker/container with no Docker socket, no network, read-only raster access, and strict CPU/memory/time limits.
