# Edge AIoT Multi-Person Fall Detection System — Technical Guide (`CLAUDE.md`)

Dự án đồ án môn học AIoT: Hệ thống phát hiện té ngã đa người (**Multi-Person Fall Detection**) thời gian thực chạy trên thiết bị biên (**Edge Device**), xây dựng theo kiến trúc **End-to-End 3 tầng (3-Stage Cascaded Pipeline)** hoàn toàn tách biệt giữa **Edge AI Node (`edge/`)** và **Central Backend Server (`backend/`)**.

---

## 1. Nguyên tắc kiến trúc cốt lõi (100% Decoupled Architecture)

1. **Tách biệt hoàn toàn giữa `edge/` và `backend/`:**
   - **Không chia sẻ code, không import chéo:** Code trong `edge/` tuyệt đối không import từ `backend/` và ngược lại.
   - **`edge/` sở hữu độc quyền AI Engine (`edge/engine/`):** Toàn bộ quá trình suy luận 3 tầng, trọng số mô hình ONNX INT8 (`edge/assets/checkpoints/`) và bộ video kiểm thử (`edge/data/ur_fall_dataset/`) nằm hoàn toàn trong `edge/`.
   - **`backend/` là Central Hub thuần túy (`backend/app/`):** Chỉ chạy FastAPI, WebSocket Relay Hub (`ws_hub.py`), Kafka Consumer (`kafka_consumer.py`), lưu trữ PostgreSQL/MinIO và Prometheus metrics. `backend/` không cài đặt PyTorch, Ultralytics, OpenCV hay ONNX Runtime.
2. **Đóng gói Docker độc lập:**
   - `edge/Dockerfile` chỉ build context `./edge`.
   - `backend/Dockerfile` chỉ build context `./backend`.
   - `frontend/Dockerfile` chỉ build context `./frontend`.

---

## 2. Kiến trúc 3 tầng suy luận AI trên Edge (`edge/engine/`)

Hệ thống suy luận cốt lõi (`InferencePipeline` tại [`edge/engine/pipeline.py`](file:///home/si/study/aiot/edge/engine/pipeline.py)) hoạt động theo mô hình **3 tầng nối tiếp (3-Stage Cascaded Pipeline)** và **chỉ suy luận bằng ONNX Runtime INT8 trên CPU**:

### Stage 0: Person Presence Gate (`PersonPresenceGate` — `edge/engine/person_gate.py`)
- **Mục tiêu:** Kiểm tra cực nhanh xem khung hình camera hiện tại có người hay là phòng trống trước khi kích hoạt mạng Pose.
- **Triển khai Runtime:** File `edge/assets/checkpoints/person_gate_int8.onnx` (~53.8 KB, độ trễ CPU **< 0.8 ms/frame**).
- **Cơ chế Hysteresis / Grace Period (`person_gate_grace_sec = 1.0s`):**
  - Nếu xác suất `prob >= person_gate_thresh` (`0.35`), cổng mở và gia hạn `gate_open_until = now + 1.0s`.
  - Nếu phòng trống: **Bỏ qua toàn bộ Stage 1 và Stage 2**, trả về frame kèm banner `STAGE 0 GATE: NO PERSON`.

### Stage 1: Multi-Person Pose Estimation & Tracking (`edge/engine/pose_detector.py` + `edge/engine/tracker.py`)
- **Stage 1A — Multi-Person Pose Estimation (`PoseDetector.detect_multi`):**
  - Sử dụng `edge/assets/checkpoints/yolov8n-pose_int8.onnx` (**3.48 MB**, `imgsz=320`).
  - Phát hiện **tất cả người** trong khung hình, trích xuất 17 khớp xương chuẩn COCO `(x, y, conf)` và Bounding Box `[x1, y1, x2, y2]`, đồng thời loại bỏ bounding box trùng/lồng nhau (`_suppress_duplicate_detections`).
- **Stage 1B — Multi-Person Pose Tracker (`PersonTracker`):**
  - Áp dụng **ByteTrack 2-Stage Matching** bằng thuật toán **Hungarian (`scipy.optimize.linear_sum_assignment`)** trên ma trận chi phí kết hợp (**30% BBox IoU + 40% khoảng cách Mid-Hip + 30% khoảng cách 17 Keypoints**).

### Stage 2: Per-Person Temporal Skeleton Fall Detection (`edge/engine/preprocessor.py` + `edge/engine/model_manager.py` + `edge/engine/pipeline.py`)
- **Quản lý trạng thái độc lập theo từng người (`PersonTrackState`):**
  - Mỗi `track_id` có một bộ đệm vòng **Ring Buffer 30 frames** lấy mẫu chuẩn **10 Hz** ($\Delta t = 100\text{ms} \rightarrow 3.0\text{s}$) và bộ lọc **Debounce (`3/5` frames)** riêng.
- **Tiền xử lý giải phẫu học & Kiểm tra sinh cơ học (`PosePreprocessor`):**
  - Chuẩn hóa tọa độ tương đối theo tâm hông (`mid_hip`) và chiều dài thân (`torso_size`) về đoạn `[-3.0, +3.0]` tạo vector `34` chiều $\rightarrow$ cửa sổ trượt `[1, 30, 34]`.
  - Kiểm tra sinh cơ học (`compute_upright_posture_factor`) và trạng thái nằm liên tục (`in_sustained_lying`) giúp triệt tiêu cảnh báo giả khi người đứng, đi bộ, ngồi ghế, đứng cúi nhặt đồ hoặc đang nằm rồi di chuyển/lăn qua lăn lại.
- **Kiến trúc Model Stage 2 ONNX INT8 (Hỗ trợ Hot-Swap qua `ModelManager`):**
  1. `sdfa_classifier` *(Mặc định — Zahan et al., IEEE TII 2023/2025)*: `edge/assets/checkpoints/sdfa_fall_net_int8.onnx` (113.8 KB, threshold `0.645`).
  2. `supervised_classifier`: `edge/assets/checkpoints/supervised_classifier_int8.onnx` (113.8 KB, threshold `0.645`).

---

## 3. Hướng dẫn vận hành nhanh

### 3.1. Docker Compose (9 Containers)
```bash
# Chạy mặc định với Camera thực tế (Webcam 0):
docker compose up -d --build

# Hoặc chạy demo bằng Video UR Fall Dataset (fall-01-cam0.mp4):
# - Trên Windows (PowerShell):
$env:VIDEO_SOURCE="data/ur_fall_dataset/fall-01-cam0.mp4"; docker compose up -d

# - Trên Linux / macOS:
VIDEO_SOURCE=data/ur_fall_dataset/fall-01-cam0.mp4 docker compose up -d

# Xem log suy luận từ Edge:
docker compose logs -f edge-device
```

### 3.2. Chạy độc lập từng thành phần (Local Dev)
```bash
# 1. Chạy Central Backend (từ thư mục backend/ hoặc gốc)
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

# 2. Chạy Edge AI Node:
# Chạy mặc định với Camera thực tế (Webcam 0 của máy tính):
PYTHONPATH=edge backend/.venv/bin/python edge/edge_agent.py
# (hoặc chỉ định rõ: PYTHONPATH=edge backend/.venv/bin/python edge/edge_agent.py --source 0)

# Chạy demo bằng Video UR Fall Dataset:
PYTHONPATH=edge backend/.venv/bin/python edge/edge_agent.py --source data/ur_fall_dataset/fall-01-cam0.mp4

# 3. Chạy Frontend Dashboard
cd frontend && npm run dev
```
