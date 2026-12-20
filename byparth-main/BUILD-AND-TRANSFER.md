# Build once in Codex, run one container on Linux

This deployment uses **one** Docker image and **one** running GeoTIFF Studio container. Nginx and FastAPI run as supervised processes inside that container. Ollama remains external and is reached using the exact settings from `config/project.json`.

## A. Build/export in Codex

1. Open this project folder in Codex.
2. Open the Codex terminal and confirm Docker is available:

   ```bash
   docker --version
   docker buildx version
   docker info
   ```

3. Build the target architecture and export the image:

   ```bash
   ./scripts/export-linux-image.sh linux/amd64 geotiff-studio-linux-image.tar
   ```

   Use `linux/arm64` instead only if the destination reports `aarch64` from `uname -m`.

4. The command produces:
   - `geotiff-studio-linux-image.tar`
   - `geotiff-studio-linux-image.tar.sha256`

If `docker info` fails in Codex, its environment does not provide a Docker daemon. The source can still be edited there, but the image must be built in a Docker-enabled Codex environment or a Linux build machine. Do not treat a source ZIP as a Docker image.

## B. Transfer to the destination Linux PC

Copy the two generated files plus these deployment files:

- `docker-compose.yml`
- `.env.example`
- `storage/` (or create an empty `storage/` folder)

No Windows setup is needed. No Node.js, Python, npm, pip, Rasterio, or GDAL installation is needed on the destination host. Docker Engine and the Compose plugin are required.

## C. Load and run

From the deployment folder on Linux:

```bash
sha256sum -c geotiff-studio-linux-image.tar.sha256
docker load -i geotiff-studio-linux-image.tar
mkdir -p storage
docker compose up -d
docker compose ps
docker compose logs -f geotiff-studio
```

Open `http://LINUX-PC-IP:8000`.

The Compose file intentionally has no `build:` section. This is important: the offline Linux PC needs only the saved image TAR and the Compose file; it does not need the project source or a build toolchain.

## D. Exact existing GeoAI settings

The defaults are preserved from `config/project.json`:

```text
OLLAMA_URL=http://10.61.247.142:11435
OLLAMA_CHAT_MODEL=qwen3-vl:32b-instruct
OLLAMA_KEEP_ALIVE=5m
```

The Ollama host must be reachable from the Linux PC/container over the LAN, and that Ollama host must already have the model. Model weights are not included in the GeoTIFF Studio image.

## E. Useful checks

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/formats
curl http://127.0.0.1:8000/api/geoai/config
curl http://127.0.0.1:8000/api/geoai/health
```
