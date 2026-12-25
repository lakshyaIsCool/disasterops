FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY web ./
RUN npm run build

FROM python:3.14-slim
# rasterio's wheel expects the system expat library.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/cache
COPY pyproject.toml requirements.lock README.md LICENSE ./
# Installs what the app needs at the locked versions, without the test tools. The empty package keeps this
# layer valid when only the source changes. The cache mount stays out of the image.
RUN --mount=type=cache,target=/root/.cache/pip mkdir -p src/disasterops && touch src/disasterops/__init__.py && \
  pip install --retries 10 --timeout 30 -c requirements.lock -e ".[llm]"
COPY src ./src
COPY knowledge_base ./knowledge_base
COPY benchmark ./benchmark
COPY --from=web /web/dist ./web/dist
RUN useradd --system --uid 10001 app && mkdir /cache && chown app /cache
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]
CMD ["disasterops", "serve", "--host", "0.0.0.0"]
