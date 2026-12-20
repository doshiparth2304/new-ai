# Build the React application once, then package it with the API and Nginx
# into a single portable runtime image.
FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
COPY config/ /config/
RUN npm run build

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    GEOTIFF_INTERNAL_API_PORT=8001 \
    GEOTIFF_STORAGE_DIR=/app/storage

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx supervisor ca-certificates libexpat1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/storage /run/nginx

COPY backend/requirements.txt /app/backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/backend/requirements.txt

COPY backend/ /app/backend/
COPY config/ /app/config/
COPY supervisord.conf /etc/supervisor/conf.d/geotiff-studio.conf
COPY frontend/nginx.conf /etc/nginx/nginx.conf
COPY --from=frontend-build /build/dist/ /usr/share/nginx/html/

RUN chmod -R a+rX /app /usr/share/nginx/html \
    && touch /var/log/nginx/access.log /var/log/nginx/error.log

EXPOSE 8000
VOLUME ["/app/storage"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).read()" || exit 1

CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/supervisord.conf"]
