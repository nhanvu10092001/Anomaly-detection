# Edge AIoT Multi-Person Fall Detection System 🚨

> **Đồ án môn học AIoT:** Hệ thống phát hiện té ngã đa người (Multi-Person Fall Detection) thời gian thực chạy trên thiết bị biên (Edge Device), xây dựng theo kiến trúc **End-to-End 3 tầng (3-Stage Pipeline)** từ tự động hóa dữ liệu, nén mô hình sâu (**Knowledge Distillation, Pruning, Quantization INT8**) đến truyền phát luồng suy luận thời gian thực qua **WebSockets, Apache Kafka, MinIO, PostgreSQL, Prometheus/Grafana** và **Dashboard Next.js**.

![Architecture](https://img.shields.io/badge/Architecture-3--Stage_Edge_AIoT-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![Next.js](https://img.shields.io/badge/Next.js-16.0-black)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8_CPU-orange)
![Docker](https://img.shields.io/badge/Docker-9_Containers-2496ED)
![Kafka](https://img.shields.io/badge/Apache_Kafka-KRaft-red)

---

## 📖 Mục lục

- [1. Kiến trúc tổng thể (3-Stage Multi-Person Pipeline)](#-1-kiến-trúc-tổng-thể-3-stage-multi-person-pipeline)
- [2. Tính năng nổi bật](#-2-tính-năng-nổi-bật)
- [3. Hiệu năng & Kết quả nén mô hình (Benchmark)](#-3-hiệu-năng--kết-quả-nén-mô-hình-benchmark)
- [4. Công nghệ sử dụng](#-4-công-nghệ-sử-dụng)
- [5. Khởi chạy hệ thống nhanh bằng Docker Compose (Quickstart)](#-5-khởi-chạy-hệ-thống-nhanh-bằng-docker-compose-quickstart)
- [6. Khởi chạy cục bộ & Huấn luyện mô hình (Local Dev & ML Pipeline)](#-6-khởi-chạy-cục-bộ--huấn-luyện-mô-hình-local-dev--ml-pipeline)
- [7. Danh mục API & WebSocket Endpoints](#-7-danh-mục-api--websocket-endpoints)
- [8. Cấu trúc thư mục dự án](#-8-cấu-trúc-thư-mục-dự-án)

---

## 🏗 1. Kiến trúc tổng thể (3-Stage Multi-Person Pipeline)

Hệ thống suy luận trên Edge (`InferencePipeline`) được thiết kế theo kiến trúc **3 tầng nối tiếp (Cascaded 3-Stage Architecture)** sử dụng **100% mô hình ONNX INT8** chạy trên CPU:

```mermaid
flowchart TD
    A["Camera / RTSP / Webcam / CCTV Clip (640x480)"] --> B["Stage 0: Person Presence Gate<br/>(Micro-CNN INT8 @ 128x128 | 53.8 KB | ~0.6 ms)"]
    B -- "Không có người (p < 0.35)<br/>& Ngoài Grace Period (1.0s)" --> C["Bỏ qua Stage 1 & Stage 2<br/>(Tiết kiệm >90% CPU khi phòng trống)"]
    B -- "Có người (p >= 0.35)<br/>hoặc đang có Active Tracks" --> D["Stage 1A: Multi-Person Pose Estimation<br/>(YOLOv8n-pose INT8 @ 320x320 | 3.48 MB)"]
    D --> E["Stage 1B: Multi-Person Pose Tracker<br/>(ByteTrack 2-Stage + IoU / Mid-Hip / 17-Keypoint Hungarian)"]
    E --> F["Stage 2: Per-Person Temporal Fall Detection<br/>(Độc lập cho từng Track ID #1, #2, ..., #N)"]
    F --> G["Chuẩn hóa giải phẫu học [-3, +3] & Cửa sổ trượt 30 frames (10 Hz = 3.0s)<br/>+ Kiểm tra sinh cơ học (Biomechanical Posture Verification)"]
    G --> H["Model 2 ONNX INT8:<br/>• Supervised 1D-CNN Classifier (94.7 KB)<br/>• Pruned Student 1D-CNN AutoEncoder (43.0 KB)"]
    H --> I["Debounce Filter (3/5 frames) ➔ Cảnh báo FALL_DETECTED theo từng người"]
```

### Chi tiết 3 tầng xử lý AI:
1. **Stage 0 — Person Presence Gate (`PersonPresenceGate`):**
   - Sử dụng mạng **Micro Depthwise-Separable 2D-CNN** (`person_gate_int8.onnx`, kích thước **53.8 KB**, độ trễ **< 0.8 ms** trên CPU) phân loại nhanh khung hình `128x128` có người hay phòng trống.
   - Tích hợp cơ chế **Hysteresis / Grace Period (`1.0s`)** giữ cổng mở khi người đang theo dõi bị nhòe chuyển động tạm thời. Khi phòng trống, toàn bộ Stage 1 và Stage 2 được nghỉ hoàn toàn.
2. **Stage 1 — Multi-Person Pose Estimation & Tracking (`PoseDetector` + `PersonTracker`):**
   - **Stage 1A (`PoseDetector.detect_multi`):** Chạy `yolov8n-pose_int8.onnx` ở chuẩn độ phân giải `imgsz=320` để trích xuất 17 khớp xương chuẩn COCO cho **tất cả người** trong khung hình, kèm thuật toán khử bounding box lồng nhau (`_suppress_duplicate_detections`) khi người cúi gập hoặc nằm ngang.
   - **Stage 1B (`PersonTracker`):** Thuật toán **ByteTrack 2-Stage Association** kết hợp ghép cặp Hungarian trên ma trận chi phí tổng hợp (**30% BBox IoU + 40% khoảng cách tâm hông Mid-Hip + 30% khoảng cách 17 Keypoints**) và dự đoán vận tốc EMA. Giữ vững định danh `ID #1, #2, ..., #N` ngay cả khi người ngã đột ngột làm tỷ lệ khung hình đổi từ đứng dọc sang nằm ngang.
3. **Stage 2 — Per-Person Temporal Skeleton Fall Detection (`PersonTrackState` + `ModelManager`):**
   - **Quản lý trạng thái độc lập theo từng người:** Mỗi `Track ID` sở hữu một `PersonTrackState` riêng gồm **Time-gated Ring Buffer 30 frames** lấy mẫu chuẩn **10 Hz** ($\Delta t = 100\text{ms} \rightarrow$ bao phủ đúng **3.0 giây** chuyển động qua 3 pha: *mất thăng bằng $\rightarrow$ tiếp đất $\rightarrow$ nằm sàn*) và bộ lọc **Debounce (`3/5` frames)** riêng.
   - **Tiền xử lý giải phẫu học & Kiểm tra sinh cơ học (`PosePreprocessor`):** Nội suy các khớp bị khuất hoặc bị cắt ở mép khung hình webcam gần; chuẩn hóa tọa độ tương đối theo tâm hông (`mid-hip`) và chiều dài thân (`torso_size`) về đoạn $[-3.0, +3.0]$ tạo tensor $[1, 30, 34]$. Tích hợp hàm `compute_upright_posture_factor()` nhận diện các tư thế sinh hoạt bình thường (đứng, đi bộ, ngồi ghế/sofa, đứng trụ hai chân cúi nhặt đồ) để triệt tiêu cảnh báo giả (False Positive).
   - **Hỗ trợ chuyển đổi nóng (Dynamic Hot-Swap) 2 kiến trúc Model 2 ONNX INT8:**
     - `supervised_classifier` *(Mặc định)*: **Supervised 1D-CNN Binary Classifier (`supervised_classifier_int8.onnx`, 94.7 KB)** dự đoán trực tiếp xác suất ngã $p \in [0, 1]$.
     - `pruned_student`: **Pruned Student 1D-CNN AutoEncoder (`pruned_student_int8.onnx`, 43.0 KB)** nén từ Teacher Bi-GRU / ST-Transformer qua Knowledge Distillation & L1 Pruning, phát hiện ngã dựa trên đột biến sai số tái tạo (Reconstruction MSE).

---

## ✨ 2. Tính năng nổi bật

- **Theo dõi & Phát hiện ngã đa người (Multi-Person Tracking & Per-Person Fall Detection):** Định danh độc lập từng người trong khung hình (`ID #1, ID #2, ...`), hiển thị khung xương đổi màu theo trạng thái từng cá nhân mà không bị trộn lẫn chuỗi thời gian giữa người đang đứng và người bị ngã.
- **Nén mô hình đa tầng cho Edge SBC (Model Compression Suite):**
  - **Knowledge Distillation:** Chưng cất tri thức từ `ViTPose-Huge` / `YOLOv8m-pose` sang `YOLOv8n-pose` (Stage 1) và từ `Teacher Bi-GRU / ST-Transformer AutoEncoder` sang `Compact 1D-CNN Student` (Stage 2).
  - **Structured/Unstructured Pruning & INT8 Quantization:** Ràng buộc runtime chỉ nạp mô hình **ONNX INT8** chạy trên `CPUExecutionProvider`, hoạt động mượt mà trong giới hạn container `2 Cores CPU / 2GB RAM`.
- **Dynamic Model Switcher & Live Webcam Mode:** Chuyển đổi tức thời giữa các mô hình ONNX INT8 ngay trên giao diện web; hỗ trợ cả luồng video từ **Edge Device**, luồng **MJPEG**, kịch bản **CCTV UR Fall thực tế**, và **Webcam trực tiếp từ trình duyệt** (`/ws/webcam-feed`).
- **Hệ sinh thái Microservices hoàn chỉnh (9 Docker Containers):**
  - **Edge Agent:** Báo động âm thanh tại chỗ (`alarm_siren.wav` / còi GPIO), đẩy ảnh snapshot sự cố lên **MinIO**, phát bản tin lên **Apache Kafka** (`aiot.telemetry`, `aiot.alerts`) và nhận lệnh điều khiển từ `aiot.commands`.
  - **Central Backend & Storage:** Lưu trữ lịch sử sự kiện vào **PostgreSQL 16** (hỗ trợ xác nhận xử lý sự cố `Acknowledge`), cung cấp metrics thời gian thực cho **Prometheus** & **Grafana**.

---

## 📊 3. Hiệu năng & Kết quả nén mô hình (Benchmark)

| Tầng xử lý (Stage) | Mô hình | Định dạng | Kích thước | Độ trễ CPU (ms) | Ghi chú hiệu năng |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 0: Person Gate** | `PersonPresenceCNN` (128x128) | ONNX INT8 | **53.8 KB** | **~0.60 ms** | Ngắt sớm khi phòng trống |
| **Stage 1: Pose Detector** | `YOLOv8m-pose` (Teacher) | PyTorch FP32 | 50.80 MB | 229.70 ms | Mô hình Teacher gốc |
| **Stage 1: Pose Detector** | `YOLOv8n-pose` (Student, `imgsz=320`) | **ONNX INT8** | **3.48 MB** | **~29.70 ms** | Nén **14.6x**, giữ nguyên mAP |
| **Stage 2: Fall / Anomaly** | `Teacher Bi-GRU / ST-Transformer` | PyTorch FP32 | 1395.9 KB | 2.40 ms | Teacher AutoEncoder |
| **Stage 2: Fall / Anomaly** | `Pruned Student 1D-CNN AutoEncoder` | **ONNX INT8** | **43.0 KB** | **0.063 ms** | Nén **32.4x** (>15,000 FPS) |
| **Stage 2: Fall Classifier** | `Supervised 1D-CNN Classifier` | **ONNX INT8** | **94.7 KB** | **~0.12 ms** | Accuracy **97.8%**, F1 **94.6%** |

---

## 🛠 4. Công nghệ sử dụng

| Thành phần | Công nghệ / Thư viện chính |
| :--- | :--- |
| **AI & Computer Vision** | PyTorch, Ultralytics YOLOv8-Pose, ONNX, ONNX Runtime (INT8 Quantization), OpenCV, SciPy (Hungarian Tracker), Scikit-learn |
| **Backend & Edge Runtime** | Python 3.10+, FastAPI, Uvicorn, SQLAlchemy 2.0 (Async), Pydantic v2, WebSockets |
| **Message Broker & Streaming** | Apache Kafka (KRaft Mode), Kafka-UI |
| **Database & Object Storage** | PostgreSQL 16 (Production) / SQLite+aiosqlite (Local Dev), MinIO (S3-compatible) |
| **Monitoring & Observability** | Prometheus (`prometheus-fastapi-instrumentator`), Grafana |
| **Frontend Dashboard** | Next.js 16, React 19, TypeScript, TailwindCSS 4, Recharts, Lucide Icons |
| **DevOps & Deployment** | Docker, Docker Compose (Multi-container với giới hạn tài nguyên Edge) |

---

## 🚀 5. Khởi chạy hệ thống nhanh bằng Docker Compose (Quickstart)

Toàn bộ hệ thống gồm **9 containers** (`edge-device`, `backend`, `frontend`, `database`, `file-storage`, `message-queue`, `kafka-ui`, `prometheus`, `grafana`) được đóng gói sẵn trong [`docker-compose.yml`](file:///home/si/study/aiot/docker-compose.yml).

### Bước 1: Build và khởi chạy toàn bộ dịch vụ
```bash
docker compose up -d --build
```

### Bước 2: Truy cập các giao diện quản trị
| Dịch vụ | Địa chỉ URL | Thông tin đăng nhập / Ghi chú |
| :--- | :--- | :--- |
| 🖥 **Frontend AIoT Dashboard** | [http://localhost:3000](http://localhost:3000) | Giao diện giám sát video, biểu đồ, đổi model & cảnh báo |
| ⚙️ **Backend Swagger API** | [http://localhost:8000/docs](http://localhost:8000/docs) | Tài liệu REST API & kiểm thử trực tiếp |
| 📈 **Grafana Dashboard** | [http://localhost:3001](http://localhost:3001) | User: `admin` / Pass: `admin` |
| 🔥 **Prometheus UI** | [http://localhost:9090](http://localhost:9090) | Scrape metrics từ `backend:8000/metrics` |
| 📊 **Kafka Web UI** | [http://localhost:8085](http://localhost:8085) | Theo dõi topics `aiot.telemetry`, `aiot.alerts`, `aiot.commands` |
| 🗄 **MinIO Console** | [http://localhost:9001](http://localhost:9001) | User: `minioadmin` / Pass: `minioadmin` (Bucket: `fall-snapshots`) |
| 🐘 **PostgreSQL 16** | `localhost:5432` | DB: `aiot_db` / User: `aiot_user` / Pass: `aiot_secret` |

### Bước 3: Theo dõi logs thiết bị biên & Dừng hệ thống
```bash
# Xem log suy luận thời gian thực trên Edge Device
docker compose logs -f edge-device

# Dừng toàn bộ hệ thống
docker compose down
```

---

## 💻 6. Khởi chạy cục bộ & Huấn luyện mô hình (Local Dev & ML Pipeline)

### 6.1. Chạy Backend, Edge và Frontend trực tiếp trên máy

**1. Khởi tạo môi trường Python & chạy Backend:**
```bash
python -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt

# Chạy FastAPI Server tại http://localhost:8000
PYTHONPATH=. backend/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Khởi chạy Edge Agent (Tùy chọn nếu muốn tách tiến trình Edge riêng):**
```bash
PYTHONPATH=. backend/.venv/bin/python -m edge
```

**3. Khởi chạy Frontend Dashboard:**
```bash
cd frontend
npm install
npm run dev
```

**4. Chạy bộ kiểm thử tự động (Unit & Integration Tests):**
```bash
PYTHONPATH=. backend/.venv/bin/pytest backend/tests edge/tests -v
```

### 6.2. Quy trình huấn luyện & Nén mô hình toàn trình (`ml_pipeline/`)

Toàn bộ các bước chuẩn bị dữ liệu, huấn luyện, chưng cất tri thức (Distillation), cắt tỉa (Pruning) và lượng tử hóa (Quantization INT8) được chuẩn hóa theo thứ tự từ `00` đến `05` trong thư mục [`ml_pipeline/`](file:///home/si/study/aiot/ml_pipeline):

```bash
# Bước 0: Huấn luyện & lượng tử hóa INT8 cho Stage 0 Person Presence Gate (128x128)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/00_train_model0_person_gate.py

# Bước 1: Chuẩn bị dataset COCO-Pose cho Stage 1
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/01_prepare_dataset_model1.py

# Bước 2: Huấn luyện, Distillation và xuất ONNX INT8 cho Stage 1 YOLOv8n-pose (imgsz=320)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/02_train_model1_pose.py

# Bước 3: Trích xuất keypoints 10 Hz (cửa sổ 30 frames = 3.0s) từ UR Fall & Le2i cho Stage 2
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/03_prepare_dataset_model2.py

# Bước 4: Huấn luyện Teacher -> Distill Student -> Prune -> Quantize INT8 (AutoEncoder)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/04_train_model2_anomaly.py

# Bước 5 (Mặc định khuyên dùng): Huấn luyện & Quantize INT8 cho Supervised 1D-CNN Classifier
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/05_train_model2_supervised_classifier.py

# Công cụ trực quan hóa dữ liệu & render video demo kiến trúc 3 tầng đa người (Side-by-Side HUD)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/visualize_dataset.py
```
> **Lưu ý:** Sau khi chạy bước `04` hoặc `05`, ngưỡng cảnh báo tối ưu (`threshold`) sẽ được script tự động tính toán và đồng bộ trực tiếp vào cả [`backend/config.yaml`](file:///home/si/study/aiot/backend/config.yaml) và [`edge/config.yaml`](file:///home/si/study/aiot/edge/config.yaml).

---

## 🔌 7. Danh mục API & WebSocket Endpoints

### REST APIs (`http://localhost:8000`)
- `GET /health` — Kiểm tra trạng thái hoạt động của Backend và kết nối Kafka.
- `GET /api/v1/info` — Thông tin cấu hình hệ thống (cửa sổ trượt, số khớp xương, ngưỡng mặc định).
- `GET /api/models` — Danh sách các mô hình ONNX INT8 khả dụng và mô hình đang kích hoạt.
- `POST /api/models/switch` — Hoán đổi nóng (Hot-swap) mô hình Stage 2 đang chạy (`supervised_classifier` / `pruned_student`).
- `POST /api/simulate-fall` — Kích hoạt kịch bản té ngã thực tế từ bộ dữ liệu UR Fall để kiểm thử toàn trình.
- `GET /api/video-feed` — Luồng video MJPEG trực tiếp (`multipart/x-mixed-replace`).
- `GET /api/events` — Truy vấn danh sách lịch sử sự cố té ngã (hỗ trợ phân trang & lọc theo `device_id`).
- `GET /api/events/stats` — Thống kê tổng số sự cố, số sự cố chưa xử lý và số thiết bị hoạt động.
- `POST /api/events/{event_id}/acknowledge` — Xác nhận đã xử lý sự cố té ngã (`RESOLVED`).
- `GET /metrics` — Điểm cuối thu thập chỉ số hệ thống cho Prometheus.

### WebSocket Channels (`ws://localhost:8000`)
- `/ws/video` & `/ws/video/{device_id}` — Truyền luồng frame ảnh JPEG nhị phân thời gian thực (đã vẽ khung xương, Track ID và trạng thái từng người) xuống Frontend.
- `/ws/telemetry` — Kênh song công (Full-Duplex) truyền gói tin JSON Telemetry (`fps`, `latency_stage0_ms`, `latency_stage1_ms`, `latency_stage2_ms`, `person_count`, `persons[]`, `anomaly_score`, `threshold`, `status`) và nhận lệnh điều khiển (`SWITCH_MODEL`, `SIMULATE_FALL`).
- `/ws/webcam-feed` — Nhận frame JPEG trực tiếp từ webcam trình duyệt của người dùng, chạy qua pipeline 3 tầng và trả về ảnh kèm telemetry ngay lập tức.
- `/ws/edge-feed/{device_id}` — Kênh tiếp nhận video stream và telemetry từ các container/thiết bị Edge gửi về Server trung tâm.
- `/ws/alerts` — Kênh đẩy (Push) thông báo khẩn cấp tức thì khi Kafka Consumer ghi nhận sự kiện `FALL_DETECTED`.

---

## 📂 8. Cấu trúc thư mục dự án

```text
aiot/
├── backend/                        # Central Backend Server (FastAPI + Clean Architecture)
│   ├── app/
│   │   ├── api/routers/            # REST APIs (events.py, websockets.py, metrics_collector.py)
│   │   ├── core/                   # Cấu hình hệ thống, YAML loader & Logger
│   │   ├── db/                     # SQLAlchemy Async Session & Models (FallEvent)
│   │   ├── domain/                 # Pydantic Schemas
│   │   ├── engine/                 # Core 3-Stage AI Engine:
│   │   │   ├── person_gate.py      #   - Stage 0: PersonPresenceGate (Micro-CNN INT8)
│   │   │   ├── pose_detector.py    #   - Stage 1A: Multi-person YOLOv8n-pose INT8
│   │   │   ├── tracker.py          #   - Stage 1B: ByteTrack + Keypoint/Mid-Hip PersonTracker
│   │   │   ├── preprocessor.py     #   - Chuẩn hóa giải phẫu học & Kiểm tra sinh cơ học
│   │   │   ├── model_manager.py    #   - Stage 2: ONNX INT8 Hot-Swap ModelManager
│   │   │   └── pipeline.py         #   - InferencePipeline đa người & RealVideoClipPlayer
│   │   ├── infrastructure/         # Kafka Consumer Worker & WebSocket Hub
│   │   └── services/               # Background Local Engine Runner
│   ├── assets/checkpoints/         # Trọng số mô hình ONNX INT8 & PyTorch (.onnx, .pt)
│   ├── data/ur_fall_dataset/       # Các video clip CCTV thực tế từ bộ dữ liệu UR Fall
│   ├── tests/                      # Unit tests & Integration tests cho Backend/Engine
│   └── config.yaml                 # Cấu hình trung tâm cho Backend & Inference Engine
├── edge/                           # Mã nguồn nút thiết bị biên (Edge AI Node)
│   ├── engine/                     # Đồng bộ bộ 3-Stage Inference Engine cho thiết bị biên
│   ├── edge_agent.py               # Luồng chạy chính: Inference, Kafka Producer, MinIO, WS Relay
│   ├── audio_alarm.py              # Module phát còi báo động tại chỗ & điều khiển GPIO
│   └── config.yaml                 # Cấu hình định danh thiết bị, Kafka, MinIO, Cooldown
├── frontend/                       # Giao diện giám sát thời gian thực (Next.js 16 + TailwindCSS 4)
│   ├── app/                        # Next.js App Router pages & layouts
│   ├── components/                 # DashboardShell, VideoPlayer, TelemetryChart, MetricsHUD,
│   │                               # ModelSwitcher, AlertBanner, EventLogsTable
│   └── hooks/                      # Custom hook useWebSocketStream quản lý kết nối thời gian thực
├── ml_pipeline/                    # Quy trình huấn luyện, nén mô hình & trực quan hóa dữ liệu
│   ├── 00_train_model0_person_gate.py
│   ├── 01_prepare_dataset_model1.py
│   ├── 02_train_model1_pose.py
│   ├── 03_prepare_dataset_model2.py
│   ├── 04_train_model2_anomaly.py
│   ├── 05_train_model2_supervised_classifier.py
│   ├── visualize_dataset.py        # Xuất video MP4 Side-by-Side HUD & Demo 3 tầng đa người
│   └── models/                     # Kiến trúc mạng (CNN Gate, Teacher/Student AE, ST-Transformer)
│                                   # và bộ công cụ nén (Distillation, Pruning, Quantization)
├── devops/                         # Cấu hình giám sát hệ thống (Prometheus & Grafana Dashboards)
├── docker-compose.yml              # Điều phối toàn bộ 9 containers của hệ thống
└── CLAUDE.md                       # Tài liệu kiến trúc chi tiết & quy tắc kỹ thuật cho AI Agent
```
