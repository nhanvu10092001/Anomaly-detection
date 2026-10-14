# Edge AIoT Anomaly Detection System (Fall Detection)

Dự án đồ án môn học AIoT: Hệ thống phát hiện bất thường (té ngã) thời gian thực chạy trên Edge Device (giả lập trên PC), xây dựng theo kiến trúc End-to-End từ tự động hóa dữ liệu, nén mô hình (Distillation, Pruning, Quantization) đến phát luồng suy luận thời gian thực qua WebSocket lên Dashboard Next.js.

---

## 1. Kiến trúc tổng thể (System Architecture)

Hệ thống hoạt động theo mô hình 2 tầng (Two-stage Pose-based Anomaly Detection):
- **Tầng 1 (Spatial Pose Estimation):** Trích xuất 17 điểm khớp xương người (keypoints: đầu, vai, khuỷu tay, cổ tay, hông, đầu gối, mắt cá) từ video frames bằng `YOLOv8-pose` (pre-trained / optimized).
- **Tầng 2 (Temporal Skeleton Anomaly Detection):** Đưa chuỗi tọa độ khớp xương chuẩn hóa qua cửa sổ trượt $T$ frames (ví dụ $T=30-60$, tương đương 1-2 giây) vào mạng **AutoEncoder** (Temporal 1D-CNN hoặc GRU AutoEncoder) được huấn luyện trên dữ liệu hoạt động bình thường (Normal Activities: đi lại, ngồi, cúi người, đứng dậy). Khi té ngã xảy ra, sai số tái tạo (Reconstruction Error / MSE) tăng vọt vượt ngưỡng $\rightarrow$ Kích hoạt cảnh báo `FALL_DETECTED`.

### Luồng dữ liệu thời gian thực (Real-time Pipeline)
```
[ Camera / RTSP / Video File ]
             │
             ▼
┌────────────────────────────────────────────────────────┐
│            BACKEND EDGE ENGINE (FastAPI / Python)       │
│                                                        │
│  [Frame Grabber & Queue]                               │
│             │                                          │
│             ▼                                          │
│  [Stage 1: Optimized Pose Estimator (YOLOv8-pose)]     │
│             │ (17 keypoints: x, y, confidence)         │
│             ▼                                          │
│  [Feature Normalization & 30-frame Sliding Buffer]     │
│             │ (Tensor shape: 1 x 30 x 34)              │
│             ▼                                          │
│  [Stage 2: Skeleton Anomaly AutoEncoder]               │
│             │ (Calculate Reconstruction Error)         │
│             ▼                                          │
│  [Decision Engine: Normal vs Fall Detected]            │
│             │                                          │
│             ▼                                          │
│  [Metrics Collector: Latency (ms), FPS, Anomaly Score] │
│             │                                          │
│      ┌──────┴─────────────────────────────────┐        │
│      │ WebSocket Binary: JPEG Frame           │        │
│      │ WebSocket JSON: Telemetry & Status     │        │
└──────┴──────────────────┬─────────────────────┴────────┘
                          │ Dual-channel WebSockets
                          ▼
┌────────────────────────────────────────────────────────┐
│               FRONTEND DASHBOARD (Next.js)             │
│                                                        │
│  - Live Canvas Video Stream (Bounding Box + Skeleton)  │
│  - Instant Fall Alert Indicator (Flash Red + Audio)    │
│  - Live Telemetry Charts (Anomaly Score vs Threshold)  │
│  - Performance HUD (FPS, Latency Tầng 1 / Tầng 2)       │
│  - Model Switcher Panel (Base vs Distilled vs INT8)    │
└────────────────────────────────────────────────────────┘
```

---

## 2. Danh sách tính năng chính (Feature List)

### Feature 1: Automated Data Collection & Ingestion (Tự động thu thập dữ liệu)
- **Dataset Downloader & Parser:** Script tự động tải và tổ chức các dataset té ngã công khai (UR Fall Detection, Le2i, hoặc UP-Fall).
- **Webcam Ingestion & Auto-recorder:** Module thu thập dữ liệu hoạt động bình thường (Normal) từ webcam cục bộ, hỗ trợ gắn tag tự động và tạo kho dữ liệu tùy chỉnh.

### Feature 2: Automated Data Preprocessing (Tự động tiền xử lý dữ liệu)
- **Keypoint Extractor:** Chạy Pose Model trên toàn bộ các video clips, trích xuất 17 tọa độ keypoints $(x, y, conf)$ cho từng frame.
- **Normalization Engine:** Chuẩn hóa tọa độ tương đối theo tâm hông (root joint) và kích thước bounding box người để mô hình bất biến với vị trí người đứng xa/gần camera.
- **Sliding Window Slicer:** Cắt dữ liệu liên tục thành các khối tensor trượt kích thước $[T, 17, 2]$ (mặc định $T=30$ frames) và lưu ra định dạng nén tối ưu (`.npz` / `.parquet`).

### Feature 3: Anomaly Detection Model Training (Huấn luyện mô hình)
- **Teacher Model (Heavy & Accurate):** Mô hình Temporal AutoEncoder lớn (ví dụ: Bi-GRU hoặc 1D-ResNet AutoEncoder nhiều kênh) đóng vai trò làm Teacher cho quá trình Knowledge Distillation.
- **Student Model (Lightweight for Edge):** Mô hình Compact 1D-CNN AutoEncoder nhỏ gọn, tối ưu số lượng tham số để tính toán cực nhanh trên CPU/Edge.
- **Unsupervised Anomaly Metric:** Huấn luyện hoàn toàn trên dữ liệu hoạt động bình thường (Normal activities). Ngưỡng cảnh báo (Threshold) được tính toán tự động dựa trên phân phối percentile (95th - 99th percentile) của validation loss.

### Feature 4: Model Compression & Optimization Suite (Nén & Tối ưu hóa mô hình)
- **Knowledge Distillation (KD):** Huấn luyện mô hình Student học đặc trưng tiềm ẩn (latent representations) và đầu ra tái tạo từ Teacher Model.
- **Model Pruning:** 
  - Structured & Unstructured Pruning trên mạng AutoEncoder và Pose model nhằm giảm bớt trọng số (weights) dư thừa.
  - Fine-tuning sau pruning để giữ vững độ chính xác.
- **Quantization:**
  - Export mô hình sang ONNX Runtime / PyTorch.
  - Hỗ trợ Post-Training Quantization (PTQ): Chuyển đổi FP32 $\rightarrow$ FP16 và INT8.
  - Benchmark Matrix: So sánh định lượng giữa các phiên bản (Base FP32, Distilled, Pruned, INT8 Quantized) về: kích thước file (MB), lượng RAM tiêu thụ, độ trễ suy luận (ms), và FPS.

### Feature 5: Real-time Edge Inference Engine (Backend FastAPI)
- **Dual WebSocket Streaming:**
  - `/ws/video`: Truyền stream frame ảnh JPEG nén theo thời gian thực (với overlay skeleton & bbox tùy chọn).
  - `/ws/telemetry`: Truyền gói tin JSON chứa số liệu hiệu năng (`fps`, `latency_ms`, `stage1_ms`, `stage2_ms`, `anomaly_score`, `threshold`, `status`).
- **Dynamic Model Switcher API:** Cho phép client gửi lệnh đổi mô hình đang chạy (Base FP32 $\leftrightarrow$ Distilled $\leftrightarrow$ INT8) ngay lúc đang stream mà không cần restart server, giúp demo trực quan sự thay đổi FPS và Latency.
- **Fall Event Logger:** Tự động chụp và lưu lại ảnh/clip ngắn lúc xảy ra cú ngã kèm timestamp.

### Feature 6: Next.js Edge AIoT Dashboard (Frontend)
- **Live Stream Viewport:** Hiển thị video trực tiếp từ WebSocket trên HTML5 Canvas.
- **Alarm System:** Khi nhận tín hiệu `FALL_DETECTED`, viền màn hình chuyển sang màu đỏ nhấp nháy, hiển thị popup cảnh báo khẩn cấp và chuông báo động.
- **Real-time Telemetry Charts:** Đồ thị động hiển thị diễn biến Anomaly Score so với đường ngưỡng (Threshold Line).
- **Edge Benchmark Panel:** Bảng điều khiển chọn mô hình (Base / Distilled / Pruned / INT8) và theo dõi trực quan các thông số FPS, Latency (ms) phản hồi từ Edge.

---

## 3. Phân rã công việc chi tiết (Granular Task Breakdown)

### Phase 1: Thiết lập môi trường & Cấu trúc dự án
- [x] **Task 1.1:** Khởi tạo cấu trúc thư mục chuẩn cho Backend (Python) và Frontend (Next.js).
- [x] **Task 1.2:** Thiết lập môi trường Python (`requirements.txt` / virtualenv) với PyTorch, OpenCV, Ultralytics, FastAPI, Uvicorn, ONNX Runtime, SciPy, Scikit-learn.
- [x] **Task 1.3:** Khởi tạo dự án Next.js (App Router, TailwindCSS, Lucide icons, Canvas API).

### Phase 2: Pipeline tự động thu thập & tiền xử lý dữ liệu
- [x] **Task 2.1:** Viết script tự động tải dữ liệu mẫu (hoặc sinh tập video tổng hợp fall/normal từ dataset public như UR Fall / Le2i).
- [x] **Task 2.2:** Viết công cụ quay/thu thập video trực tiếp từ Webcam (`record_normal_data.py`) để bổ sung dữ liệu môi trường thực tế.
- [x] **Task 2.3:** Xây dựng module trích xuất Pose Keypoints tự động: Chạy YOLOv8-pose trên video, lưu mảng tọa độ 17 khớp xương.
- [x] **Task 2.4:** Xây dựng module chuẩn hóa (Normalization) tọa độ và trượt cửa sổ (Sliding Window $T=30$), lưu thành file `.npz` chia tập `train_normal`, `val_normal`, `test_fall`.

### Phase 3: Huấn luyện mô hình Anomaly Detection
- [x] **Task 3.1:** Thiết kế kiến trúc Teacher Model (Temporal AutoEncoder phức tạp hơn).
- [x] **Task 3.2:** Thiết kế kiến trúc Student Model (Compact 1D-CNN AutoEncoder siêu nhẹ).
- [x] **Task 3.3:** Viết training loop cho Teacher Model trên tập `train_normal`, tính hàm mất mát Reconstruction MSE Loss và xác định ngưỡng Anomaly Threshold trên tập validation.
- [x] **Task 3.4:** Đánh giá độ chính xác (Precision, Recall, F1-Score, ROC-AUC) trên tập kiểm thử chứa cả hành vi bình thường và té ngã.

### Phase 4: Bộ công cụ nén mô hình (Distillation, Pruning, Quantization)
- [x] **Task 4.1:** Triển khai **Knowledge Distillation**: Huấn luyện Student Model bắt chước Teacher Model thông qua loss kết hợp (Reconstruction Loss + Latent/Output Distillation Loss).
- [x] **Task 4.2:** Triển khai **Pruning**: Cắt tỉa weights/channels của Student Model, đánh giá và fine-tune phục hồi accuracy.
- [x] **Task 4.3:** Triển khai **Quantization**: Export sang ONNX format và thực hiện Post-Training Quantization (FP32 $\rightarrow$ FP16 và INT8).
- [x] **Task 4.4:** Xây dựng script benchmark tự động: Xuất bảng so sánh chi tiết giữa 4 phiên bản mô hình (Base FP32, Distilled, Pruned, INT8) về kích thước file, RAM, Latency và F1-score.

### Phase 5: Xây dựng Edge Inference Engine (FastAPI Backend)
- [x] **Task 5.1:** Xây dựng `InferencePipeline` class: Tải mô hình, quản lý sliding buffer 30 frames, thực hiện tiền xử lý và suy luận thời gian thực.
- [x] **Task 5.2:** Xây dựng cơ chế Dynamic Model Switcher cho phép hoán đổi checkpoint/runtime (PyTorch vs ONNX INT8) ngay trong lúc chạy.
- [x] **Task 5.3:** Cấu hình FastAPI WebSockets:
  - Endpoint `/ws/video`: stream binary frames (JPEG).
  - Endpoint `/ws/telemetry`: stream JSON metrics (FPS, Latency, Score, Status).
  - REST API `/api/models`: danh sách mô hình và API chuyển đổi mô hình đang active.

### Phase 6: Xây dựng Dashboard Frontend (Next.js)
- [x] **Task 6.1:** Xây dựng layout Edge AIoT Dashboard (Giao diện Dark Mode phong cách công nghiệp/IoT).
- [x] **Task 6.2:** Kết nối WebSocket Video Stream hiển thị lên HTML5 Canvas với độ trễ tối thiểu.
- [x] **Task 6.3:** Kết nối WebSocket Telemetry hiển thị biểu đồ realtime Anomaly Score (dùng Recharts hoặc Canvas) với đường ngưỡng cảnh báo.
- [x] **Task 6.4:** Xây dựng hệ thống cảnh báo té ngã (Banner đỏ nhấp nháy, âm thanh bip cảnh báo, lịch sử log sự kiện ngã).
- [x] **Task 6.5:** Xây dựng bảng điều khiển chuyển đổi Model (Base FP32 / Distilled / Pruned / INT8) và thẻ so sánh hiệu năng trực tiếp (FPS counter, Latency breakdown).

### Phase 7: Tích hợp hệ thống, Kiểm thử End-to-End & Đóng gói
- [x] **Task 7.1:** Kiểm thử End-to-End từ Webcam máy tính đến Dashboard Next.js.
- [x] **Task 7.2:** Mô phỏng kịch bản té ngã và sinh hoạt bình thường để kiểm tra ngưỡng phát hiện và tỉ lệ cảnh báo sai (False Positive).
- [x] **Task 7.3:** Viết tài liệu hướng dẫn chạy (Run guide) và xuất báo cáo biểu đồ hiệu năng để phục vụ báo cáo đồ án.

### Phase 8: Multi-Container Production Docker Stack & Apache Kafka
- [x] **Task 8.1:** Đóng gói Container `edge-device` với cấu hình giới hạn phần cứng nghiêm ngặt (`cpus: 2.0`, `memory: 2048M`) mô phỏng Edge SBC.
- [x] **Task 8.2:** Đóng gói Container `backend` (FastAPI Central Server).
- [x] **Task 8.3:** Đóng gói Container `frontend` (Next.js multi-stage build).
- [x] **Task 8.4:** Tích hợp `database` (PostgreSQL 16) lưu cấu hình thiết bị và lịch sử báo động.
- [x] **Task 8.5:** Tích hợp `file-storage` (MinIO S3-compatible) lưu trữ video clips và snapshots lúc té ngã.
- [x] **Task 8.6:** Tích hợp **Apache Kafka (KRaft mode)** (`message-queue:9092`) cho message streaming thời gian thực (topics: `aiot.telemetry`, `aiot.alerts`).
- [x] **Task 8.7:** Tích hợp **Kafka UI Dashboard** (`http://localhost:8085`) để theo dõi trực quan các topics, partitions và messages.
- [x] **Task 8.8:** Điều phối toàn bộ qua file `docker-compose.yml`.

---

## 4. Hướng dẫn khởi chạy hệ thống (Quickstart Guide)

### Cách 1: Khởi chạy bằng Docker Compose (Khuyên dùng cho đồ án thực tế)
Khởi chạy toàn bộ hệ thống gồm 7 containers (Edge Device với giới hạn tài nguyên, Backend, Frontend, Postgres, MinIO, Apache Kafka, Kafka-UI):
```bash
docker compose up -d --build
```
Truy cập các dịch vụ:
- **Frontend Dashboard:** [http://localhost:3000](http://localhost:3000)
- **Backend API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Kafka Web UI:** [http://localhost:8085](http://localhost:8085) (Xem trực tiếp các topics `aiot.telemetry`, `aiot.alerts`)
- **MinIO Storage Console:** [http://localhost:9001](http://localhost:9001) (User: `minioadmin` / Pass: `minioadmin`)
- **PostgreSQL Database:** `localhost:5432` (`aiot_db` / `aiot_user` / `aiot_secret`)
- **Apache Kafka Broker:** `localhost:9092`

Xem logs phát luồng của Edge Device:
```bash
docker compose logs -f edge-device
```

Dừng toàn bộ hệ thống:
```bash
docker compose down
```

### Cấu hình (Config) theo service
- `backend/config.yaml`: Backend + toàn bộ inference (đường dẫn Pose ONNX INT8, registry `anomaly_models` kèm `threshold`, `default_anomaly_model`, debounce, clip UR Fall, `video_source`). Edge cũng đọc file này vì dùng chung engine `backend/app/engine`.
- `edge/config.yaml`: Edge Agent (device_id, Kafka, MinIO, relay WebSocket, cooldown, audio alarm). Giá trị mặc định là hostname Docker.
- Biến môi trường trùng tên key (viết hoa, vd `KAFKA_BOOTSTRAP_SERVERS=localhost:9092`) ghi đè YAML; đổi file bằng `BACKEND_CONFIG` / `EDGE_CONFIG`. Loader: `backend/app/core/yaml_config.py`.
- Chỉ suy luận bằng ONNX INT8 (Pose `yolov8n-pose_int8.onnx` + Anomaly `*_int8.onnx`), không dùng `.pt` lúc runtime. `train_model2_pipeline.py` tự ghi threshold mới vào `backend/config.yaml`; `backend/models/convert_all_to_onnx.py` export + quantize Teacher/Distilled/Pruned.

### Cách 2: Khởi chạy thủ công trực tiếp trên máy (Local Development)
1. **Khởi chạy Backend:**
   ```bash
   PYTHONPATH=. backend/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. **Khởi chạy Frontend Dashboard:**
   ```bash
   cd frontend && npm run dev
   ```
   Mở trình duyệt tại [http://localhost:3000](http://localhost:3000).

3. **Chạy lại Benchmark hiệu năng:**
   ```bash
   PYTHONPATH=. backend/.venv/bin/python backend/models/benchmark.py
   ```

4. **Quy trình Huấn luyện Toàn diện 2 Models (Đồng bộ Resolution 320x320 & 10 Hz Sampling):**
   Thay vì chạy nhiều script rải rác, toàn bộ quy trình training đã được gộp gọn thành các file Pipeline theo đúng trình tự tại thư mục `ml_pipeline/`. Hãy chạy bằng python của môi trường ảo:
   ```bash
   # Bước 1: Tải/chuẩn bị dataset COCO-Pose cho Model 1
   PYTHONPATH=. backend/.venv/bin/python ml_pipeline/01_prepare_dataset_model1.py
   
   # Bước 2: Huấn luyện, đánh giá và nén Model 1 (ONNX INT8 ở imgsz=320)
   PYTHONPATH=. backend/.venv/bin/python ml_pipeline/02_train_model1_pose.py
   
   # Bước 3: Tải/trích xuất dữ liệu URFD & Le2i thành dataset 3D cho Model 2 (Lấy mẫu chuẩn 10 Hz, cửa sổ 30 frames = 3.0s)
   PYTHONPATH=. backend/.venv/bin/python ml_pipeline/03_prepare_dataset_model2.py
   
   # (Tùy chọn) Kiểm tra trực quan hóa nhãn dataset thành video MP4 stick-figure 10 FPS
   PYTHONPATH=. backend/.venv/bin/python ml_pipeline/visualize_dataset.py
   
   # Bước 4: Huấn luyện Teacher Bi-GRU, Distill, Prune, Quantize Model 2 Anomaly AutoEncoder
   PYTHONPATH=. backend/.venv/bin/python ml_pipeline/04_train_model2_anomaly.py
   
   # Bước 5 (Khuyên dùng): Huấn luyện Supervised 1D-CNN Binary Classifier (Accuracy 97.8%, F1 94.6%, INT8 94.7 KB)
   PYTHONPATH=. backend/.venv/bin/python ml_pipeline/05_train_model2_supervised_classifier.py
   ```
   Lưu ý (pitfalls):
   - **Tần số lấy mẫu 10 Hz & Cửa sổ 3.0s:** Model 2 nhận tensor $[1, 30, 34]$ tương đương chính xác 3.0 giây chuyển động thực tế (10 frames/giây = 1 frame mỗi 100ms), bao quát đầy đủ 3 pha: mất thăng bằng $\rightarrow$ tiếp đất $\rightarrow$ nằm yên.
   - **Time-gated Ring Buffer:** Camera hiển thị trên WebSocket mượt mà ở 30-60 FPS, nhưng pipeline chỉ nạp keypoints vào buffer sau mỗi $\Delta t \ge 100\text{ms}$ để không bị co cụm cửa sổ thời gian. Trình phát clip giả lập `RealVideoClipPlayer` tự động nhảy `step = max(1, round(fps / 10.0))` frames để phát đúng tốc độ thực 1x.
   - Toàn bộ pipeline bắt buộc dùng chuẩn `imgsz=320` xuyên suốt từ khâu huấn luyện, trích xuất dữ liệu đến suy luận (để tránh suy luận bị upscale ngầm gây sai lệch Threshold).
   - Cả `04_train_model2_anomaly.py` và `05_train_model2_supervised_classifier.py` đều tự động tính toán Threshold tối ưu và tự động ghi đè đồng bộ vào cả 2 file `backend/config.yaml` và `edge/config.yaml`.
   - Nhãn window (`classify_window`): normal = 100% frame `-1`; fall = ≥4 frame ngã/nằm đối với Le2i hoặc ≥10 frame đối với URFD và có chuyển tiếp. Train/val/test chia **theo video**.
