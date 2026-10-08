# Central Backend Server ⚙️

Backend trung tâm của hệ thống AIoT Fall Detection, được xây dựng bằng **FastAPI**, đóng vai trò là hệ thống quản lý (Central Server) kết nối dữ liệu từ thiết bị Edge tới Frontend Dashboard, cũng như lưu trữ sự kiện cảnh báo.

## 🌟 Chức năng chính
- **Inference Engine (Core):** Quản lý core logic `InferencePipeline` (Stage 1 YOLOv8-pose + Stage 2 1D-CNN) và cơ chế Dynamic Model Switcher. Edge device cũng đọc chung module này.
- **Data Ingestion (Kafka):** Lắng nghe các topics `aiot.telemetry` và `aiot.alerts` từ hệ thống Message Queue Apache Kafka.
- **WebSocket Relay:** Định tuyến và truyền phát dữ liệu thời gian thực (`/ws/video` stream và `/ws/telemetry` metrics) xuống Next.js Dashboard.
- **Data Persistence:** 
  - Ghi nhận lịch sử cảnh báo (Fall Event logs) vào CSDL **PostgreSQL 16**.
  - Đẩy hình ảnh snapshots / video cắt tự động lúc xảy ra sự cố ngã lên Object Storage **MinIO**.
- **REST APIs:** API Endpoints (`/api/models`, `/api/alerts`, v.v.) quản lý cấu hình và trích xuất dữ liệu.

## 🚀 Khởi chạy cục bộ (Local Development)

Yêu cầu: **Python 3.10+**.

Cài đặt môi trường ảo và thư viện:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Khởi chạy Uvicorn Server (Đứng ở thư mục gốc của project để nạp `PYTHONPATH`):
```bash
cd ..
export PYTHONPATH=.
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

## ⚙️ Cấu hình
Các thông số cấu hình chính nằm trong `backend/config.yaml` (Ngưỡng cảnh báo Threshold, đường dẫn ONNX INT8 models, video source) và có thể nạp/ghi đè qua các biến môi trường.
