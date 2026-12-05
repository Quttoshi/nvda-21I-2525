FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends make curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
COPY Makefile pytest.ini ./
# packaged DVC cache + pointer files so the dataset is reproducible without network
COPY data/*.dvc data/
COPY dvc_store/ dvc_store/

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    LOKY_MAX_CPU_COUNT=1 \
    DATA_MODE=offline \
    DATASET_PATH=/data/nvda.csv \
    EVIDENCE_PATH=/evidence \
    STATE_PATH=/state \
    POLL_SECONDS=5 \
    BARS_LIMIT=750

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s \
  CMD curl -fsS http://localhost:8000/health || exit 1
ENTRYPOINT ["sh", "/app/scripts/entrypoint.sh"]
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
