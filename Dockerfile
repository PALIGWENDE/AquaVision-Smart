# Image d'inférence AquaVision Smart (CPU). Les poids sont montés en volume, pas copiés.
#   docker build -t aquavision-api .
#   docker run -p 8000:8000 -v ./outputs:/models:ro aquavision-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AQUAVISION_MODELS_DIR=/models

WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que pyproject ne change pas)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install ".[api]"

# Utilisateur non root
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "aquavision.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
