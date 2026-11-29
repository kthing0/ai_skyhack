# Рабочее место руководителя + конвейер разбора звонков (CPU-образ; GPU — см. docker-compose.yml, профиль gpu)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# torch для ECAPA: CPU-сборка (в несколько раз меньше CUDA-сборки); на GPU-сервере ставится образ с CUDA
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY app app
COPY scripts scripts
COPY eval eval
COPY checklists checklists
COPY demo demo
COPY data/skynet_tariffs.yaml data/training_assumptions.yaml data/quality_release.json data/team.yaml data/
COPY vendor vendor
COPY tests tests
COPY .streamlit .streamlit

ENV PYTHONUNBUFFERED=1 \
    QA_DATA_DIR=/data \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HF_HOME=/models
VOLUME ["/data", "/calls", "/models"]
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/ui.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
