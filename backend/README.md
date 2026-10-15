# Central Backend Server ⚙️

Backend trung tâm của hệ thống AIoT Fall Detection, được xây dựng bằng **FastAPI** hoàn toàn độc lập với thiết bị biên (`edge/`). Backend đóng vai trò là **Central Hub** tiếp nhận luồng video/telemetry từ các nút Edge, lưu trữ sự kiện cảnh báo vào cơ sở dữ liệu và phân phối thời gian thực xuống Frontend Dashboard.

> **Kiến trúc tách biệt 100%:** `backend/` **không** chứa AI Engine hay thư viện suy luận nặng (PyTorch, Ultralytics, OpenCV, ONNX Runtime). Toàn bộ quá trình suy luận AI 3 tầng chỉ diễn ra tại `edge/`.

## 🌟 Chức năng chính
- **WebSocket Relay Hub (`app/infrastructure/ws_hub.py`):** Tiếp nhận luồng frame JPEG đã vẽ skeleton & gói tin JSON Telemetry từ thiết bị Edge qua `/ws/edge-feed/{device_id}` và phát trực tiếp tới Dashboard qua `/ws/video`, `/ws/telemetry`, `/ws/alerts`, cũng như chuyển tiếp frame webcam trình duyệt (`/ws/webcam-feed`) hoặc lệnh điều khiển (`TRIGGER_FALL`, `SWITCH_MODEL`) về cho Edge xử lý.
- **Kafka Consumer Worker (`app/infrastructure/kafka_consumer.py`):** Lắng nghe các topics `aiot.telemetry` và `aiot.alerts` từ Apache Kafka để lưu trữ sự kiện bất đồng bộ.
- **Data Persistence (`app/db/`):** Lưu trữ lịch sử sự cố té ngã (`fall_events`) vào **PostgreSQL 16** kèm đường dẫn ảnh snapshot trên **MinIO**.
- **Observability:** Cung cấp Prometheus metrics tại `/metrics` phục vụ giám sát trên **Grafana**.

## 🚀 Khởi chạy độc lập (Standalone / Local Dev)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Khởi chạy trực tiếp từ thư mục backend/
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Hoặc build Docker image độc lập chỉ với context `./backend`:
```bash
docker build -t aiot-backend ./backend
```

## ⚙️ Cấu hình
Các thông số cấu hình hệ thống nằm trong [`backend/config.yaml`](file:///home/si/study/aiot/backend/config.yaml) (Database URL, Kafka, MinIO, danh mục metadata Model) và có thể ghi đè qua biến môi trường.
