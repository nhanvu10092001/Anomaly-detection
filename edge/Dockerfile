FROM python:3.12-slim

WORKDIR /app

# Cài đặt các thư viện hệ thống cần thiết cho OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY edge/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code và model weights
COPY backend /app/backend
COPY edge /app/edge
COPY yolov8n-pose.pt /app/yolov8n-pose.pt

ENV PYTHONPATH=/app
ENV DEVICE_ID=edge-device-01
ENV KAFKA_BOOTSTRAP_SERVERS=message-queue:9092
ENV MINIO_ENDPOINT=file-storage:9000

CMD ["python", "edge/edge_agent.py"]
