#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="geotiff-studio:1.0"
PLATFORM="${1:-linux/amd64}"
ARCHIVE="${2:-geotiff-studio-linux-image.tar}"

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: Docker CLI is not installed in this build environment." >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is unavailable. Start/connect to Docker before building." >&2
  exit 1
fi

# --load places the single-platform image in the local Docker image store.
docker buildx build --platform "$PLATFORM" --tag "$IMAGE_NAME" --load .
docker save --output "$ARCHIVE" "$IMAGE_NAME"

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$ARCHIVE" | tee "${ARCHIVE}.sha256"
else
  shasum -a 256 "$ARCHIVE" | tee "${ARCHIVE}.sha256"
fi

echo "Export complete: $ARCHIVE"
echo "Transfer the TAR and checksum to the Linux host, then run:"
echo "  docker load -i $ARCHIVE"
echo "  docker compose up -d"
