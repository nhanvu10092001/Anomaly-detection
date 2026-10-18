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

- [1. Kiến trúc tổng thể (Decoupled Edge AI & Central Backend)](#-1-kiến-trúc-tổng-thể-decoupled-edge-ai--central-backend)
- [2. Tính năng nổi bật](#-2-tính-năng-nổi-bật)
- [3. Hiệu năng & Kết quả nén mô hình (Benchmark)](#-3-hiệu-năng--kết-quả-nén-mô-hình-benchmark)
- [4. Công nghệ sử dụng](#-4-công-nghệ-sử-dụng)
- [5. Khởi chạy hệ thống nhanh bằng Docker Compose (Quickstart)](#-5-khởi-chạy-hệ-thống-nhanh-bằng-docker-compose-quickstart)
- [6. Khởi chạy cục bộ & Huấn luyện mô hình (Local Dev & ML Pipeline)](#-6-khởi-chạy-cục-bộ--huấn-luyện-mô-hình-local-dev--ml-pipeline)
- [7. Danh mục API & WebSocket Endpoints](#-7-danh-mục-api--websocket-endpoints)
- [8. Cấu trúc thư mục dự án](#-8-cấu-trúc-thư-mục-dự-án)

---

## 🏗 1. Kiến trúc tổng thể (Decoupled Edge AI & Central Backend)

Dự án được thiết kế theo nguyên tắc **tách biệt hoàn toàn (100% Decoupled)** giữa nút biên (`edge/`) và máy chủ trung tâm (`backend/`):
- **`edge/` (Standalone Edge AI Node):** Chứa duy nhất **3-Stage AI Inference Engine (`edge/engine/`)**, trọng số mô hình ONNX INT8 (`edge/assets/checkpoints/`) và bộ video kiểm thử (`edge/data/ur_fall_dataset/`).
- **`backend/` (Pure Central Server):** Không chứa bất kỳ thư viện AI/CV hay mô hình nào; chỉ đảm nhận vai trò FastAPI REST Server, WebSocket Relay Hub, Kafka Consumer, lưu trữ PostgreSQL/MinIO và xuất Prometheus metrics.
- Mỗi dịch vụ (`edge`, `backend`, `frontend`) có `Dockerfile` và build context độc lập (`./edge`, `./backend`, `./frontend`), không dùng chung mã nguồn hay thư mục.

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

### Chi tiết 3 tầng xử lý AI trên `edge/`:
1. **Stage 0 — Person Presence Gate (`edge/engine/person_gate.py`):**
   - Sử dụng mạng **Micro Depthwise-Separable 2D-CNN** (`person_gate_int8.onnx`, kích thước **53.8 KB**, độ trễ **< 0.8 ms** trên CPU) phân loại nhanh khung hình `128x128` có người hay phòng trống.
   - Tích hợp cơ chế **Hysteresis / Grace Period (`1.0s`)** giữ cổng mở khi người đang theo dõi bị nhòe chuyển động tạm thời. Khi phòng trống, toàn bộ Stage 1 và Stage 2 được nghỉ hoàn toàn.
2. **Stage 1 — Multi-Person Pose Estimation & Tracking (`edge/engine/pose_detector.py` + `edge/engine/tracker.py`):**
   - **Stage 1A (`PoseDetector.detect_multi`):** Chạy `yolov8n-pose_int8.onnx` ở chuẩn độ phân giải `imgsz=320` để trích xuất 17 khớp xương chuẩn COCO cho **tất cả người** trong khung hình, kèm thuật toán khử bounding box lồng nhau (`_suppress_duplicate_detections`).
   - **Stage 1B (`PersonTracker`):** Thuật toán **ByteTrack 2-Stage Association** kết hợp ghép cặp Hungarian trên ma trận chi phí tổng hợp (**30% BBox IoU + 40% khoảng cách tâm hông Mid-Hip + 30% khoảng cách 17 Keypoints**) và dự đoán vận tốc EMA.
3. **Stage 2 — Per-Person Temporal Skeleton Fall Detection (`edge/engine/preprocessor.py` + `edge/engine/model_manager.py` + `edge/engine/pipeline.py`):**
   - **Quản lý trạng thái độc lập theo từng người:** Mỗi `Track ID` sở hữu một `PersonTrackState` riêng gồm **Time-gated Ring Buffer 30 frames** lấy mẫu chuẩn **10 Hz** ($\Delta t = 100\text{ms} \rightarrow$ **3.0 giây**) và bộ lọc **Debounce (`3/5` frames)** riêng.
   - **Tiền xử lý giải phẫu học & Kiểm tra sinh cơ học (`PosePreprocessor`):** Nội suy các khớp bị khuất hoặc bị cắt ở mép khung hình; chuẩn hóa tọa độ tương đối theo tâm hông (`mid-hip`) và chiều dài thân (`torso_size`) về đoạn $[-3.0, +3.0]$ tạo tensor $[1, 30, 34]$. Tích hợp hàm `compute_upright_posture_factor()` nhận diện các tư thế sinh hoạt bình thường (đứng, đi bộ, ngồi ghế, cúi nhặt đồ) để triệt tiêu cảnh báo giả.
   - **Hỗ trợ chuyển đổi nóng (Dynamic Hot-Swap) 2 kiến trúc Model 2 ONNX INT8:**
     - `supervised_classifier` *(Mặc định)*: **Supervised 1D-CNN Binary Classifier (`supervised_classifier_int8.onnx`, 94.7 KB)** dự đoán trực tiếp xác suất ngã $p \in [0, 1]$.
     - `pruned_student`: **Pruned Student 1D-CNN AutoEncoder (`pruned_student_int8.onnx`, 43.0 KB)** nén từ Teacher Bi-GRU qua Knowledge Distillation & L1 Pruning, phát hiện ngã dựa trên đột biến sai số tái tạo (Reconstruction MSE).

---

## ✨ 2. Tính năng nổi bật

- **Theo dõi & Phát hiện ngã đa người (Multi-Person Tracking & Per-Person Fall Detection):** Định danh độc lập từng người trong khung hình (`ID #1, ID #2, ...`), hiển thị khung xương đổi màu theo trạng thái từng cá nhân.
- **Nén mô hình đa tầng cho Edge SBC (Model Compression Suite):**
  - **Knowledge Distillation:** Chưng cất tri thức từ `ViTPose-Huge` / `YOLOv8m-pose` sang `YOLOv8n-pose` (Stage 1) và từ `Teacher Bi-GRU AutoEncoder` sang `Compact 1D-CNN Student` (Stage 2).
  - **Pruning & INT8 Quantization:** Ràng buộc runtime chỉ nạp mô hình **ONNX INT8** chạy trên `CPUExecutionProvider`, hoạt động mượt mà trong giới hạn container `2 Cores CPU / 2GB RAM`.
- **Dynamic Model Switcher & Live Webcam Mode:** Chuyển đổi tức thời giữa các mô hình ONNX INT8 ngay trên giao diện web; hỗ trợ luồng video từ **Edge Device**, kịch bản **CCTV UR Fall thực tế**, và **Webcam trực tiếp từ trình duyệt** (được Backend chuyển tiếp về Edge để suy luận).
- **Hệ sinh thái Microservices hoàn chỉnh (9 Docker Containers):**
  - **Edge Agent:** Báo động âm thanh tại chỗ (`alarm_siren.wav` / còi GPIO), đẩy ảnh snapshot sự cố lên **MinIO**, phát bản tin lên **Apache Kafka** (`aiot.telemetry`, `aiot.alerts`) và truyền phát qua WebSocket song công tới Backend.
  - **Central Backend & Storage:** Lưu trữ lịch sử sự kiện vào **PostgreSQL 16** (hỗ trợ xác nhận xử lý sự cố `Acknowledge`), cung cấp metrics thời gian thực cho **Prometheus** & **Grafana**.

---

## 📊 3. Hiệu năng & Kết quả nén mô hình (Benchmark)

| Tầng xử lý (Stage) | Mô hình | Định dạng | Kích thước | Độ trễ CPU (ms) | Ghi chú hiệu năng |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 0: Person Gate** | `PersonPresenceCNN` (128x128) | ONNX INT8 | **53.8 KB** | **~0.60 ms** | Ngắt sớm khi phòng trống |
| **Stage 1: Pose Detector** | `YOLOv8m-pose` (Teacher) | PyTorch FP32 | 50.80 MB | 229.70 ms | Mô hình Teacher gốc |
| **Stage 1: Pose Detector** | `YOLOv8n-pose` (Student, `imgsz=320`) | **ONNX INT8** | **3.48 MB** | **~29.70 ms** | Nén **14.6x**, giữ nguyên mAP |
| **Stage 2: Fall / Anomaly** | `Teacher Bi-GRU AutoEncoder` | PyTorch FP32 | 1395.9 KB | 2.40 ms | Teacher AutoEncoder |
| **Stage 2: Fall / Anomaly** | `Pruned Student 1D-CNN AutoEncoder` | **ONNX INT8** | **43.0 KB** | **0.063 ms** | Nén **32.4x** (>15,000 FPS) |
| **Stage 2: Fall Classifier** | `Supervised 1D-CNN Classifier` | **ONNX INT8** | **94.7 KB** | **~0.12 ms** | Accuracy **97.8%**, F1 **94.6%** |

---

## 🛠 4. Công nghệ sử dụng

| Thành phần | Công nghệ / Thư viện chính |
| :--- | :--- |
| **Edge AI & Computer Vision (`edge/`)** | PyTorch, Ultralytics YOLOv8-Pose, ONNX Runtime (INT8 Quantization), OpenCV, SciPy (Hungarian Tracker) |
| **Central Backend (`backend/`)** | Python 3.10+, FastAPI, Uvicorn, SQLAlchemy 2.0 (Async), Pydantic v2, WebSockets, Confluent-Kafka, MinIO |
| **Message Broker & Streaming** | Apache Kafka (KRaft Mode), Kafka-UI |
| **Database & Object Storage** | PostgreSQL 16 (Production) / SQLite+aiosqlite (Local Dev), MinIO (S3-compatible) |
| **Monitoring & Observability** | Prometheus (`prometheus-fastapi-instrumentator`), Grafana |
| **Frontend Dashboard (`frontend/`)** | Next.js 16, React 19, TypeScript, TailwindCSS 4, Recharts, Lucide Icons |
| **DevOps & Deployment** | Docker, Docker Compose (Isolated build contexts `./edge`, `./backend`, `./frontend`) |

---

## 🚀 5. Khởi chạy hệ thống nhanh bằng Docker Compose (Quickstart)

Toàn bộ hệ thống gồm **9 containers** (`edge-device`, `backend`, `frontend`, `database`, `file-storage`, `message-queue`, `kafka-ui`, `prometheus`, `grafana`) được đóng gói sẵn trong [`docker-compose.yml`](file:///home/si/study/aiot/docker-compose.yml).

### Bước 1: Build và khởi chạy toàn bộ dịch vụ

Hệ thống hỗ trợ 2 chế độ nguồn hình ảnh đầu vào: **Camera thực tế (Webcam)** và **Video Demo Dataset**:

#### 📷 Tuỳ chọn A: Chạy bằng Camera thực tế (Mặc định `video_source: 0`)
Hệ thống mặc định sử dụng Webcam máy tính / camera tích hợp (`0`):
```bash
docker compose up -d --build
```
*(Lưu ý: Với thiết bị Linux/Raspberry Pi/Jetson, mở `docker-compose.yml` và bỏ comment dòng `devices: - /dev/video0:/dev/video0` để container nhận camera USB).*

#### 🎬 Tuỳ chọn B: Chạy bằng Video Demo (UR Fall Dataset `fall-01-cam0.mp4`)
Để chạy video mẫu té ngã có sẵn từ tập dữ liệu UR Fall:
- **Trên Windows (PowerShell):**
  ```powershell
  $env:VIDEO_SOURCE="data/ur_fall_dataset/fall-01-cam0.mp4"; docker compose up -d
  ```
- **Trên Linux / macOS:**
  ```bash
  VIDEO_SOURCE=data/ur_fall_dataset/fall-01-cam0.mp4 docker compose up -d
  ```
- **Hoặc cấu hình trong file [`edge/config.yaml`](file:///edge/config.yaml):**
  Đổi lại `video_source: data/ur_fall_dataset/fall-01-cam0.mp4` rồi khởi động lại:
  ```bash
  docker compose restart edge-device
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

---

## 💻 6. Khởi chạy cục bộ & Huấn luyện mô hình (Local Dev & ML Pipeline)

### 6.1. Chạy Backend, Edge và Frontend độc lập

> **💡 Khuyên dùng cho Demo Camera thực tế trên Windows:** Chạy trực tiếp `edge_agent.py` ngoài máy host giúp OpenCV kết nối trực tiếp với Webcam máy tính không bị giới hạn bởi máy ảo Docker.

**1. Chạy Central Backend (`backend/`):**
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Chạy Edge AI Agent (`edge/`):**
```bash
cd edge
pip install -r requirements.txt

# Chạy mặc định với Camera thực tế (Webcam 0 của máy tính):
python edge_agent.py
# (hoặc chỉ định rõ: python edge_agent.py --source 0)

# Chạy demo bằng Video UR Fall Dataset:
python edge_agent.py --source data/ur_fall_dataset/fall-01-cam0.mp4
```

**3. Chạy Frontend Dashboard (`frontend/`):**
```bash
cd frontend
npm install
npm run dev
```

### 6.2. Quy trình huấn luyện & Nén mô hình toàn trình (`ml_pipeline/`)

Toàn bộ các bước chuẩn bị dữ liệu, huấn luyện, chưng cất tri thức (Distillation), cắt tỉa (Pruning) và lượng tử hóa (Quantization INT8) nằm trong [`ml_pipeline/`](file:///home/si/study/aiot/ml_pipeline) và xuất trực tiếp trọng số vào `edge/assets/checkpoints/`:

```bash
# Bước 0: Huấn luyện & lượng tử hóa INT8 cho Stage 0 Person Presence Gate (128x128)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/00_train_model0_person_gate.py

# Bước 1: Chuẩn bị COCO-Pose cho Stage 1: lần 1 -> cache teacher ViTPose++-Huge (GPU, kiểm AP >= 0.75) -> lần 2 (nhãn 34 điểm)
# (chạy đầy đủ trên Kaggle: ml_pipeline/kaggle/stage1_distill.ipynb; venv ML: .venv-ml, requirements-model1.txt)
PYTHONPATH=. python ml_pipeline/01_prepare_dataset_model1.py --ann-dir <coco>/annotations --images-root <coco> --out-root <out> --n-train 20000 --seed 0
PYTHONPATH=. python ml_pipeline/01b_cache_vitpose_teacher.py --ann <coco>/annotations/person_keypoints_train2017.json --images <coco>/train2017     --subset-file <out>/train_subset_ids.txt --out teacher_cache.npz     --eval-val-ann <coco>/annotations/person_keypoints_val2017.json --eval-val-images <coco>/val2017
PYTHONPATH=. python ml_pipeline/01_prepare_dataset_model1.py --ann-dir <coco>/annotations --images-root <coco> --out-root <out> --n-train 20000 --seed 0 --teacher-cache teacher_cache.npz

# Bước 2: Huấn luyện KD (E2; E1 baseline thêm --no-kd) và xuất ONNX INT8 cho Stage 1 YOLOv8n-pose (imgsz=320),
# đánh giá bằng 06; --deploy mới copy vào edge/assets/checkpoints/
PYTHONPATH=. python ml_pipeline/02_train_model1_pose.py --data <out>/coco-pose-kd.yaml --name e2_distill --epochs 30
PYTHONPATH=. python ml_pipeline/06_eval_model1_pose.py --data <out>/coco-pose-kd.yaml --model E2=ml_pipeline/data/runs/e2_distill/weights/best_int8.onnx

# Bước 3: Trích xuất keypoints 10 Hz (cửa sổ 30 frames = 3.0s) từ UR Fall & Le2i cho Stage 2
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/03_prepare_dataset_model2.py

# Bước 4: Huấn luyện Teacher -> Distill Student -> Prune -> Quantize INT8 (AutoEncoder)
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/04_train_model2_anomaly.py

# Bước 5 (Mặc định): Huấn luyện & Quantize INT8 cho Supervised 1D-CNN Classifier
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/05_train_model2_supervised_classifier.py

# Công cụ trực quan hóa dữ liệu & render video demo kiến trúc 3 tầng đa người
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/visualize_dataset.py
```

---

## 🔌 7. Danh mục API & WebSocket Endpoints

### REST APIs (`http://localhost:8000`)
- `GET /health` — Kiểm tra trạng thái hoạt động của Backend và kết nối Kafka.
- `GET /api/v1/info` — Thông tin cấu hình hệ thống.
- `GET /api/models` — Danh sách các mô hình ONNX INT8 khả dụng và mô hình đang kích hoạt trên Edge.
- `POST /api/models/switch` — Gửi lệnh hoán đổi nóng (Hot-swap) mô hình Stage 2 xuống Edge (`supervised_classifier` / `pruned_student`).
- `POST /api/simulate-fall` — Gửi lệnh kích hoạt kịch bản té ngã thực tế xuống Edge.
- `GET /api/video-feed` — Luồng video MJPEG trực tiếp (`multipart/x-mixed-replace`).
- `GET /api/events` — Truy vấn danh sách lịch sử sự cố té ngã.
- `GET /api/events/stats` — Thống kê tổng số sự cố, số sự cố chưa xử lý và số thiết bị hoạt động.
- `POST /api/events/{event_id}/acknowledge` — Xác nhận đã xử lý sự cố té ngã (`RESOLVED`).
- `GET /metrics` — Điểm cuối thu thập chỉ số hệ thống cho Prometheus.

### WebSocket Channels (`ws://localhost:8000`)
- `/ws/video` & `/ws/video/{device_id}` — Truyền luồng frame ảnh JPEG nhị phân thời gian thực xuống Frontend.
- `/ws/telemetry` — Kênh song công truyền gói tin JSON Telemetry và nhận lệnh điều khiển (`SWITCH_MODEL`, `SIMULATE_FALL`).
- `/ws/webcam-feed` — Nhận frame JPEG trực tiếp từ webcam trình duyệt và chuyển tiếp về Edge để suy luận.
- `/ws/edge-feed/{device_id}` — Kênh song công kết nối giữa Edge Agent và Central Backend.
- `/ws/alerts` — Kênh đẩy thông báo khẩn cấp tức thì khi ghi nhận sự kiện `FALL_DETECTED`.

---

## 📂 8. Cấu trúc thư mục dự án

```text
aiot/
├── edge/                           # Standalone Edge AI Node (Build Context: ./edge)
│   ├── engine/                     # Core 3-Stage AI Inference Engine (100% owned by Edge)
│   │   ├── person_gate.py          #   - Stage 0: PersonPresenceGate (Micro-CNN INT8)
│   │   ├── pose_detector.py        #   - Stage 1A: Multi-person YOLOv8n-pose INT8
│   │   ├── tracker.py              #   - Stage 1B: ByteTrack + Keypoint/Mid-Hip PersonTracker
│   │   ├── preprocessor.py         #   - Chuẩn hóa giải phẫu học & Kiểm tra sinh cơ học
│   │   ├── model_manager.py        #   - Stage 2: ONNX INT8 Hot-Swap ModelManager
│   │   └── pipeline.py             #   - InferencePipeline đa người & RealVideoClipPlayer
│   ├── assets/checkpoints/         # Trọng số mô hình ONNX INT8 (.onnx, .pt)
│   ├── data/ur_fall_dataset/       # Các video clip CCTV thực tế từ bộ dữ liệu UR Fall
│   ├── edge_agent.py               # Luồng chạy chính: Inference, Kafka Producer, MinIO, WS Relay
│   ├── audio_alarm.py              # Module phát còi báo động tại chỗ & điều khiển GPIO
│   ├── config.yaml                 # Cấu hình thiết bị biên & đường dẫn mô hình
│   └── Dockerfile                  # Dockerfile độc lập của Edge
├── backend/                        # Central Backend Server (Build Context: ./backend)
│   ├── app/
│   │   ├── api/routers/            # REST APIs & WebSocket Relay (events, websockets, metrics)
│   │   ├── core/                   # Cấu hình hệ thống, YAML loader & Logger
│   │   ├── db/                     # SQLAlchemy Async Session & Models (FallEvent)
│   │   ├── domain/                 # Pydantic Schemas
│   │   ├── infrastructure/         # Kafka Consumer Worker & WebSocket Relay Hub
│   │   └── main.py                 # FastAPI Application Entrypoint
│   ├── config.yaml                 # Cấu hình trung tâm cho Backend
│   └── Dockerfile                  # Dockerfile độc lập của Backend (không chứa thư viện AI)
├── frontend/                       # Giao diện giám sát thời gian thực (Build Context: ./frontend)
│   ├── app/                        # Next.js 16 App Router pages & layouts
│   ├── components/                 # VideoPlayer, TelemetryChart, MetricsHUD, AlertBanner, EventLogsTable
│   ├── hooks/                      # Custom hook useWebSocketStream
│   └── Dockerfile                  # Dockerfile độc lập của Frontend
├── ml_pipeline/                    # Quy trình huấn luyện, nén mô hình & trực quan hóa dữ liệu (00 -> 05)
├── devops/                         # Cấu hình Prometheus & Grafana Dashboards
└── docker-compose.yml              # Khởi chạy toàn bộ 9 containers của hệ thống
```
