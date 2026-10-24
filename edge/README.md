# Edge AI Node 📸

Module độc lập đại diện cho thiết bị biên (**Edge Device**) trong hệ thống AIoT Fall Detection. Sở hữu trọn vẹn **3-Stage Multi-Person AI Inference Engine (`edge/engine/`)**, trọng số mô hình **ONNX INT8 (`edge/assets/checkpoints/`)** và tập dữ liệu video kiểm thử (`edge/data/ur_fall_dataset/`), hoàn toàn không phụ thuộc vào thư mục `backend/`.

## 🌟 Chức năng chính
- **Standalone 3-Stage AI Engine (`engine/`):**
  - **Stage 0 (`person_gate.py`):** `PersonPresenceGate` sử dụng mạng Micro-CNN INT8 (`person_gate_int8.onnx`, 53.8 KB) kiểm tra nhanh khung hình có người hay phòng trống (~0.6 ms).
  - **Stage 1 (`pose_detector.py` + `tracker.py`):** Phát hiện đa người bằng `yolov8n-pose_int8.onnx` (`imgsz=320`) kết hợp thuật toán theo dõi đa đối tượng `PersonTracker` (ByteTrack + Hungarian IoU/Mid-Hip/Keypoint).
  - **Stage 2 (`preprocessor.py` + `model_manager.py` + `pipeline.py`):** Chuẩn hóa giải phẫu học bất biến vị trí `[-3, +3]` trên cửa sổ trượt 30 frames (10 Hz = 3.0s) cho từng Track ID và suy luận bằng mô hình đồ thị không gian - thời gian `sdfa_fall_net_int8.onnx` (SDFA SGCN + Sep-TCN).
- **Bidirectional WebSocket Relay (`edge_agent.py`):** Truyền trực tiếp JPEG frames + JSON telemetry lên Central Backend qua `/ws/edge-feed/{device_id}` và nhận lệnh điều khiển (`TRIGGER_FALL`, `SWITCH_MODEL`) hoặc raw webcam frames từ trình duyệt để suy luận tại biên.
- **Kafka Producer & MinIO Uploader:** Đẩy bản tin `aiot.telemetry`, `aiot.alerts` lên Apache Kafka và tải ảnh snapshot sự cố lên MinIO bucket `fall-snapshots`.
- **Local Audio & GPIO Alarm (`audio_alarm.py`):** Kích hoạt còi báo động âm thanh tại chỗ (`alarm_siren.wav`) ngay khi phát hiện té ngã.

## 🚀 Khởi chạy độc lập (Standalone / Local Dev)

Cài đặt thư viện:
```bash
cd edge
pip install -r requirements.txt
```

### 📷 Chế độ 1: Chạy bằng Camera thực tế (Webcam 0 - Mặc định)
Mặc định kết nối trực tiếp tới Webcam laptop/PC:
```bash
python edge_agent.py
# (hoặc chỉ định rõ: python edge_agent.py --source 0)
```

### 🎬 Chế độ 2: Chạy bằng Video Demo (UR Fall Dataset)
Phát lặp lại video test té ngã từ tập dữ liệu UR Fall:
```bash
python edge_agent.py --source data/ur_fall_dataset/fall-01-cam0.mp4
```

Hoặc build Docker image độc lập chỉ với context `./edge`:
```bash
docker build -t aiot-edge ./edge
```

## ⚙️ Cấu hình
Toàn bộ cấu hình thiết bị biên và đường dẫn mô hình ONNX INT8 nằm trong [`edge/config.yaml`](file:///home/si/study/aiot/edge/config.yaml) và có thể ghi đè qua biến môi trường:
- `VIDEO_SOURCE`: Nguồn video đầu vào (`0` cho webcam vật lý hoặc đường dẫn file MP4).
- `BACKEND_WS_URL`: WebSocket endpoint của Backend (`ws://backend:8000/ws/edge-feed/{device_id}`).
- `KAFKA_BOOTSTRAP_SERVERS`: Địa chỉ Kafka Broker (`message-queue:9092`).
