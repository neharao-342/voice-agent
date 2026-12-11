FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server ./server
COPY client ./client
COPY scripts ./scripts
COPY tests ./tests
# Piper TTS voice (~60 MB) baked into the image
RUN python scripts/setup_models.py

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "server.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
