# Edge AIoT Multi-Person Fall Detection System — Technical Guide (`CLAUDE.md`)

Dự án đồ án môn học AIoT: Hệ thống phát hiện té ngã đa người (**Multi-Person Fall Detection**) thời gian thực chạy trên thiết bị biên (**Edge Device**), xây dựng theo kiến trúc **End-to-End 3 tầng (3-Stage Cascaded Pipeline)** từ tự động hóa dữ liệu, nén mô hình sâu (**Knowledge Distillation, Pruning, Quantization INT8**) đến truyền phát luồng suy luận thời gian thực qua **WebSockets, Apache Kafka (KRaft), MinIO, PostgreSQL 16, Prometheus/Grafana** và **Dashboard Next.js 16**.

---

## 1. Kiến trúc tổng thể (3-Stage Multi-Person Architecture)

Hệ thống suy luận cốt lõi (`InferencePipeline` tại `backend/app/engine/pipeline.py` và `edge/engine/pipeline.py`) hoạt động theo mô hình **3 tầng nối tiếp (3-Stage Cascaded Pipeline)** và **bắt buộc suy luận bằng ONNX Runtime INT8 trên CPU**:

### Stage 0: Person Presence Gate (`PersonPresenceGate` — `person_gate.py`)
- **Mục tiêu:** Kiểm tra cực nhanh xem khung hình camera hiện tại có người hay là phòng trống trước khi kích hoạt mạng Pose nặng hơn.
- **Kiến trúc (`ml_pipeline/models/architectures/person_gate_cnn.py`):** Mạng **Micro Depthwise-Separable 2D-CNN (`PersonPresenceCNN`)** nhận ảnh RGB kích thước `128x128` chuẩn hóa về `[0, 1]`.
- **Triển khai Runtime:** File `backend/assets/checkpoints/person_gate_int8.onnx` (~53.8 KB, độ trễ CPU **< 0.8 ms/frame**).
- **Cơ chế Hysteresis / Grace Period (`person_gate_grace_sec = 1.0s`):**
  - Nếu xác suất `prob >= person_gate_thresh` (`0.35`), cổng mở và gia hạn `gate_open_until = now + 1.0s`.
  - Nếu `prob < 0.35` nhưng đang có người được theo dõi (`has_active_tracks == True`) hoặc vẫn trong thời gian `gate_open_until`, cổng vẫn giữ mở để không làm đứt chuỗi 30 frames khi người ngã nhanh gây nhòe ảnh (motion blur).
  - Nếu phòng thực sự trống: **Bỏ qua toàn bộ Stage 1 và Stage 2**, trả về frame kèm banner `STAGE 0 GATE: NO PERSON` và giảm tải CPU về gần 0%.

### Stage 1: Multi-Person Pose Estimation & Tracking (`pose_detector.py` + `tracker.py`)
- **Stage 1A — Multi-Person Pose Estimation (`PoseDetector.detect_multi`):**
  - Sử dụng mô hình `yolov8n-pose_int8.onnx` (**3.48 MB**, đã chưng cất tri thức từ Teacher `ViTPose-Huge` / `YOLOv8m-pose` và lượng tử hóa INT8 ở chuẩn `imgsz=320`).
  - Phát hiện **tất cả người** trong khung hình, trích xuất 17 khớp xương chuẩn COCO `(x, y, conf)` và Bounding Box `[x1, y1, x2, y2]`.
  - **Khử nhiễu & Khử box lồng nhau (`_suppress_duplicate_detections`):** Loại bỏ các box giả trên đồ vật (ghế, giá treo đồ) thiếu các khớp cốt lõi và gộp các bounding box lồng nhau trên cùng một người khi người đó cúi gập hoặc nằm ngang dưới sàn.
- **Stage 1B — Multi-Person Pose Tracker (`PersonTracker`):**
  - Áp dụng **ByteTrack 2-Stage Matching** (ghép nhóm detections có độ tự tin cao `>= 0.35` trước, nhóm độ tự tin thấp `>= 0.15` sau) bằng thuật toán **Hungarian (`scipy.optimize.linear_sum_assignment`)**.
  - **Hàm chi phí kết hợp (Composite Pose-Aware Cost Matrix):**
    $$\text{Cost} = 0.30 \cdot (1 - \text{IoU}) + 0.40 \cdot \min(1.5, d_{\text{mid-hip}}) + 0.30 \cdot \min(1.5, d_{\text{keypoints}})$$
    Nhờ ưu tiên khoảng cách tâm hông (`Mid-Hip`) và 17 khớp xương cùng dự đoán vận tốc mượt EMA và cơ chế **coasting 2 frames**, `PersonTracker` giữ nguyên mã định danh `Track ID #1, #2, ..., #N` ngay cả khi người bị ngã làm tỷ lệ khung hình đổi đột ngột từ đứng dọc sang nằm ngang.

### Stage 2: Per-Person Temporal Skeleton Fall Detection (`preprocessor.py` + `model_manager.py` + `pipeline.py`)
- **Quản lý trạng thái độc lập theo từng người (`PersonTrackState`):**
  - Mỗi `track_id` trong `pipeline.person_states[track_id]` có một bộ đệm vòng **Ring Buffer 30 frames** riêng biệt, bộ lọc chống nhiễu **Debounce (`debounce_window=5, debounce_min=3`)** riêng và thời gian sống `track_ttl_sec = 3.0s`.
  - **Lấy mẫu định thời 10 Hz (`frame_interval_sec = 0.1s`):** Dù camera chạy ở 25–60 FPS, mỗi `PersonTrackState` chỉ nạp keypoints vào buffer mỗi $\Delta t \ge 100\text{ms}$ (dung sai 15ms cho timer jitter). Nhờ vậy, cửa sổ `30 frames` luôn đại diện chính xác cho **3.0 giây chuyển động thực tế** (bao phủ trọn vẹn 3 pha: *mất thăng bằng $\rightarrow$ va chạm sàn $\rightarrow$ nằm bất động*).
- **Tiền xử lý giải phẫu học & Kiểm tra sinh cơ học (`PosePreprocessor`):**
  - **Khôi phục khớp khuất/cắt mép (`normalize_frame`):** Tự động nội suy giải phẫu học cho các khớp vai, hông, gối, cổ chân khi người đứng quá gần webcam hoặc ngồi xuống bị mép khung hình cắt khuất, tránh hiện tượng sinh gai nhiễu `-3.0`.
  - **Chuẩn hóa bất biến vị trí & khoảng cách:** Dịch tâm về điểm giữa hông (`mid_hip`), chia tỷ lệ cho chiều dài thân (`torso_size = ||mid_shoulder - mid_hip||`), cắt ngưỡng trong `[-3.0, +3.0]` để tạo vector `34` chiều $\rightarrow$ cửa sổ trượt có kích thước `[1, 30, 34]`.
  - **Kiểm tra sinh cơ học (`compute_upright_posture_factor`):** Phân tích hình học xương trên cửa sổ 30 frames để nhận diện 3 nhóm tư thế bình thường: (1) Đứng/đi bộ (`frm_standing`), (2) Ngồi ghế/ngả lưng sofa (`frm_sitting`), (3) Đứng trụ vững trên 2 chân nhưng cúi gập thắt lưng nhặt đồ (`frm_bending_on_legs`). Nếu thuộc tư thế bình thường ổn định, điểm bất thường được nhân hệ số suy giảm `0.05..0.08` để triệt tiêu cảnh báo giả (False Positive).
- **2 Kiến trúc Model 2 ONNX INT8 (Hỗ trợ Hot-Swap qua `ModelManager`):**
  1. `supervised_classifier` *(Mặc định)*: **Supervised 1D-CNN Binary Classifier (`supervised_classifier_int8.onnx`, 94.7 KB, threshold `0.45`)** xuất trực tiếp xác suất ngã $p \in [0, 1]$.
  2. `pruned_student`: **Pruned Student 1D-CNN AutoEncoder (`pruned_student_int8.onnx`, 43.0 KB, threshold `0.066803`)** được chưng cất (Knowledge Distillation) từ Teacher Bi-GRU / ST-Transformer, cắt tỉa 25% trọng số (L1 Pruning) và lượng tử hóa INT8, xuất sai số tái tạo MSE.

---

## 2. Sơ đồ luồng dữ liệu Microservices (Real-time Dataflow)

```text
[ Physical Camera / RTSP / Browser Webcam / UR Fall RealVideoClipPlayer ]
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             EDGE AI NODE (Container: edge-device | 2 CPU, 2GB RAM)      │
│                                                                         │
│  [Stage 0: PersonPresenceGate INT8 (128x128, 53.8 KB, <0.8 ms)]         │
│       ├── Không có người ──► Skip Stage 1 & 2 (Idle Mode)               │
│       └── Có người / Grace Hold                                         │
│                ▼                                                        │
│  [Stage 1A: YOLOv8n-pose INT8 (320x320)] + [Stage 1B: PersonTracker]    │
│                │  (Danh sách TrackedPerson: ID #1, #2, ..., #N)         │
│                ▼                                                        │
│  [Stage 2: Per-Person 30-frame Buffer @ 10Hz + Model 2 ONNX INT8]       │
│                │                                                        │
│     ┌──────────┼───────────────────────────────┐                        │
│     ▼          ▼                               ▼                        │
│  [Local]   [WebSocket Relay]             [Apache Kafka & MinIO]         │
│  Siren &   /ws/edge-feed/{id}            • Topic: aiot.telemetry        │
│  GPIO      (JPEG + Telemetry)            • Topic: aiot.alerts           │
│  Alarm         │                         • Bucket: fall-snapshots       │
└────────────────┼───────────────────────────────┼────────────────────────┘
                 │                               │
                 ▼                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                CENTRAL BACKEND SERVER (FastAPI :8000)                   │
│                                                                         │
│  • WebSocket Hub: /ws/video, /ws/telemetry, /ws/alerts, /ws/webcam-feed │
│  • MJPEG Stream:  /api/video-feed                                       │
│  • REST APIs:     /api/models, /api/models/switch, /api/simulate-fall   │
│                   /api/events, /api/events/stats, /api/events/{id}/ack  │
│  • Persistence:   PostgreSQL 16 (fall_events) + MinIO Snapshot URLs     │
│  • Observability: Prometheus /metrics ──► Grafana Dashboard (:3001)     │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│               FRONTEND DASHBOARD (Next.js 16 :3000)                     │
│                                                                         │
│  • Live Video Canvas (Edge Stream / Local Sim / Live Browser Webcam)    │
│  • Multi-Person Skeleton Overlay (ID #k, Status, Per-Person Score)      │
│  • Instant Fall Alert Banner + Audio Siren + Event Log & Acknowledge    │
│  • Real-time Telemetry Chart (Score vs Threshold) & Stage 0/1/2 HUD     │
│  • Dynamic Model Switcher (Supervised Classifier INT8 ↔ Pruned AE INT8) │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Quy tắc kỹ thuật & Ràng buộc bất biến (Critical Invariants & Pitfalls)

Khi chỉnh sửa mã nguồn trong dự án này, **bắt buộc tuân thủ các quy tắc sau**:

1. **Ràng buộc chỉ dùng ONNX INT8 lúc Runtime (`ModelManager`):**
   - `ModelManager.load_model()` kiểm tra nghiêm ngặt hậu tố `.onnx` và chuỗi `int8` trong tên file. Tuyệt đối không nạp mô hình `.pt` hoặc `FP32` trong luồng suy luận thời gian thực.
2. **Đồng bộ giữa `backend/app/engine/` và `edge/engine/`:**
   - Thư mục `backend/app/engine/` và `edge/engine/` chứa các module tương ứng (`person_gate.py`, `pose_detector.py`, `tracker.py`, `preprocessor.py`, `model_manager.py`, `pipeline.py`). Khi nâng cấp thuật toán ở `backend/app/engine/`, cần cập nhật đồng bộ sang `edge/engine/` và cả 2 file cấu hình `backend/config.yaml`, `edge/config.yaml`.
3. **Chuẩn hóa độ phân giải `imgsz=320` xuyên suốt:**
   - Stage 1 (`YOLOv8n-pose`) luôn chạy ở `imgsz=320` từ khâu trích xuất dữ liệu huấn luyện (`03_prepare_dataset_model2.py`) đến suy luận thực tế (`backend/config.yaml` & `edge/config.yaml`). Không tự ý đổi sang `640` để tránh lệch phân phối keypoints và làm sai ngưỡng Threshold.
4. **Chuẩn tần số lấy mẫu 10 Hz (`frame_interval_sec = 0.1s`) & Cửa sổ 30 frames (3.0 giây):**
   - Mọi trạng thái `PersonTrackState` chỉ đẩy vector chuẩn hóa vào buffer khi `(now - st.last_sample_time) >= (self.frame_interval_sec - 0.015)`.
   - Trong `RealVideoClipPlayer`, video clip có FPS gốc (ví dụ 30 FPS) được nhảy bước `step = max(1, round(clip_fps / 10.0))` để phát đúng tốc độ thời gian thực 1x ở tần số 10 Hz.
5. **Tương thích ngược với bộ Unit Tests:**
   - `InferencePipeline` duy trì cả trạng thái đa người (`self.person_states: dict[int, PersonTrackState]`) lẫn các thuộc tính đơn người (`self.buffer`, `self.last_sample_time`, `self.last_anomaly_score`, `self.last_is_fall`) và hỗ trợ cả `pose_detector.detect_multi()` lẫn `MagicMock` chỉ định nghĩa `pose_detector.detect()`. Mọi thay đổi trong `pipeline.py` phải vượt qua toàn bộ `pytest backend/tests edge/tests`.

---

## 4. Hướng dẫn vận hành & Các câu lệnh thường dùng

### 4.1. Khởi chạy toàn bộ 9 Containers bằng Docker Compose
```bash
# Khởi chạy toàn bộ stack (Edge, Backend, Frontend, Postgres, MinIO, Kafka, Kafka-UI, Prometheus, Grafana)
docker compose up -d --build

# Xem log của thiết bị biên
docker compose logs -f edge-device

# Dừng hệ thống
docker compose down
```
- **Frontend Dashboard:** `http://localhost:3000`
- **Backend API & Docs:** `http://localhost:8000/docs`
- **Grafana Monitoring:** `http://localhost:3001` (`admin` / `admin`)
- **Prometheus:** `http://localhost:9090`
- **Kafka Web UI:** `http://localhost:8085`
- **MinIO Console:** `http://localhost:9001` (`minioadmin` / `minioadmin`)
- **PostgreSQL 16:** `localhost:5432` (`aiot_db` / `aiot_user` / `aiot_secret`)

### 4.2. Khởi chạy cục bộ & Chạy kiểm thử (Local Development & Testing)
```bash
# 1. Chạy Backend FastAPI
PYTHONPATH=. backend/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 2. Chạy Edge Agent độc lập (tùy chọn)
PYTHONPATH=. backend/.venv/bin/python -m edge

# 3. Chạy Frontend Next.js
cd frontend && npm run dev

# 4. Chạy toàn bộ Unit & Integration Tests
PYTHONPATH=. backend/.venv/bin/pytest backend/tests edge/tests -v
```

### 4.3. Quy trình Huấn luyện, Nén mô hình & Trực quan hóa (`ml_pipeline/`)
Toàn bộ các bước trong `ml_pipeline/` được đánh số theo đúng thứ tự thực thi:
```bash
# Bước 0: Huấn luyện & xuất ONNX INT8 cho Stage 0 Person Presence Gate (128x128)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/00_train_model0_person_gate.py

# Bước 1: Chuẩn bị dataset COCO-Pose cho Stage 1
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/01_prepare_dataset_model1.py

# Bước 2: Huấn luyện, Distillation và nén INT8 cho Stage 1 YOLOv8n-pose (imgsz=320)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/02_train_model1_pose.py

# Bước 3: Trích xuất keypoints 10 Hz (cửa sổ 30 frames = 3.0s) từ URFD & Le2i cho Stage 2
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/03_prepare_dataset_model2.py

# Bước 4: Huấn luyện Teacher -> Distill Student -> Prune 25% -> Quantize INT8 (AutoEncoder)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/04_train_model2_anomaly.py

# Bước 5: Huấn luyện & Quantize INT8 cho Supervised 1D-CNN Binary Classifier
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/05_train_model2_supervised_classifier.py

# Trực quan hóa dữ liệu huấn luyện (Side-by-Side HUD) & xuất video demo 3 tầng đa người
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/visualize_dataset.py

# Chạy đánh giá Benchmark & báo cáo lượng tử hóa
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/models/benchmark.py
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/models/evaluate_quantization_comparison.py
```

---

## 5. Cấu hình hệ thống (`backend/config.yaml` & `edge/config.yaml`)

- **Cơ chế nạp cấu hình (`backend/app/core/yaml_config.py` & `edge/yaml_config.py`):**
  - Mọi khóa cấu hình trong YAML đều có thể bị ghi đè bởi biến môi trường trùng tên viết hoa (ví dụ: `KAFKA_BOOTSTRAP_SERVERS`, `DATABASE_URL`, `MINIO_ENDPOINT`, `VIDEO_SOURCE`).
  - Có thể chỉ định đường dẫn file cấu hình tùy chỉnh qua biến môi trường `BACKEND_CONFIG` hoặc `EDGE_CONFIG`.
- **Các tham số suy luận quan trọng:**
  - `sliding_window_size: 30` — Độ dài cửa sổ trượt (30 mẫu = 3.0 giây ở tần số 10 Hz).
  - `frame_interval_sec: 0.1` — Chu kỳ lấy mẫu 10 Hz (100ms).
  - `debounce_window: 5`, `debounce_min: 3` — Báo động khi có ít nhất 3/5 lần suy luận gần nhất vượt ngưỡng.
  - `person_gate_model_path: backend/assets/checkpoints/person_gate_int8.onnx` — Đường dẫn Model 0.
  - `person_gate_thresh: 0.35`, `person_gate_grace_sec: 1.0` — Ngưỡng và thời gian giữ cổng Stage 0.
  - `pose_model_path: backend/assets/checkpoints/yolov8n-pose_int8.onnx`, `pose_imgsz: 320` — Cấu hình Model 1.
  - `tracker_max_age: 15`, `tracker_min_hits: 1`, `track_ttl_sec: 3.0` — Cấu hình bộ theo dõi đa người Stage 1B.
  - `default_anomaly_model: supervised_classifier` — Model 2 mặc định khi khởi động.
  - `anomaly_models` — Registry chứa danh sách các mô hình ONNX INT8 (`supervised_classifier`, `pruned_student`) kèm `path`, `size_str`, và `threshold`.
