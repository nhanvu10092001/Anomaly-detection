FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    kafka-python-ng>=2.2.3 \
    psycopg2-binary>=2.9.9 \
    sqlalchemy>=2.0.0 \
    minio>=7.2.0

COPY backend /app/backend
COPY yolov8n-pose.pt /app/yolov8n-pose.pt

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
