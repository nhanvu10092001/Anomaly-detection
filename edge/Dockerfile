FROM python:3.12-slim

WORKDIR /app

# Cài đặt các thư viện hệ thống cần thiết cho OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY edge/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, config.yaml và model ONNX
COPY backend /app/backend
COPY edge /app/edge

ENV PYTHONPATH=/app

CMD ["python", "edge/edge_agent.py"]
