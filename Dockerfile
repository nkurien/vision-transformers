FROM python:3.11-slim

WORKDIR /srv

COPY app/requirements.txt ./app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/

# Weights are downloaded once on cold start into /tmp (keeps image ~130 MB)
ENV MODEL_PATH=/tmp/dogs_checkpoint_best.npy
ENV PORT=8080

EXPOSE 8080

# Single worker keeps RAM usage well within 1 GiB Cloud Run instances
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
