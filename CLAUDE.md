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
- [ ] **Task 1.1:** Khởi tạo cấu trúc thư mục chuẩn cho Backend (Python) và Frontend (Next.js).
- [ ] **Task 1.2:** Thiết lập môi trường Python (`requirements.txt` / virtualenv) với PyTorch, OpenCV, Ultralytics, FastAPI, Uvicorn, ONNX Runtime, SciPy, Scikit-learn.
- [ ] **Task 1.3:** Khởi tạo dự án Next.js (App Router, TailwindCSS, Lucide icons, Canvas API).

### Phase 2: Pipeline tự động thu thập & tiền xử lý dữ liệu
- [ ] **Task 2.1:** Viết script tự động tải dữ liệu mẫu (hoặc sinh tập video tổng hợp fall/normal từ dataset public như UR Fall / Le2i).
- [ ] **Task 2.2:** Viết công cụ quay/thu thập video trực tiếp từ Webcam (`record_normal_data.py`) để bổ sung dữ liệu môi trường thực tế.
- [ ] **Task 2.3:** Xây dựng module trích xuất Pose Keypoints tự động: Chạy YOLOv8-pose trên video, lưu mảng tọa độ 17 khớp xương.
- [ ] **Task 2.4:** Xây dựng module chuẩn hóa (Normalization) tọa độ và trượt cửa sổ (Sliding Window $T=30$), lưu thành file `.npz` chia tập `train_normal`, `val_normal`, `test_fall`.

### Phase 3: Huấn luyện mô hình Anomaly Detection
- [ ] **Task 3.1:** Thiết kế kiến trúc Teacher Model (Temporal AutoEncoder phức tạp hơn).
- [ ] **Task 3.2:** Thiết kế kiến trúc Student Model (Compact 1D-CNN AutoEncoder siêu nhẹ).
- [ ] **Task 3.3:** Viết training loop cho Teacher Model trên tập `train_normal`, tính hàm mất mát Reconstruction MSE Loss và xác định ngưỡng Anomaly Threshold trên tập validation.
- [ ] **Task 3.4:** Đánh giá độ chính xác (Precision, Recall, F1-Score, ROC-AUC) trên tập kiểm thử chứa cả hành vi bình thường và té ngã.

### Phase 4: Bộ công cụ nén mô hình (Distillation, Pruning, Quantization)
- [ ] **Task 4.1:** Triển khai **Knowledge Distillation**: Huấn luyện Student Model bắt chước Teacher Model thông qua loss kết hợp (Reconstruction Loss + Latent/Output Distillation Loss).
- [ ] **Task 4.2:** Triển khai **Pruning**: Cắt tỉa weights/channels của Student Model, đánh giá và fine-tune phục hồi accuracy.
- [ ] **Task 4.3:** Triển khai **Quantization**: Export sang ONNX format và thực hiện Post-Training Quantization (FP32 $\rightarrow$ FP16 và INT8).
- [ ] **Task 4.4:** Xây dựng script benchmark tự động: Xuất bảng so sánh chi tiết giữa 4 phiên bản mô hình (Base FP32, Distilled, Pruned, INT8) về kích thước file, RAM, Latency và F1-score.

### Phase 5: Xây dựng Edge Inference Engine (FastAPI Backend)
- [ ] **Task 5.1:** Xây dựng `InferencePipeline` class: Tải mô hình, quản lý sliding buffer 30 frames, thực hiện tiền xử lý và suy luận thời gian thực.
- [ ] **Task 5.2:** Xây dựng cơ chế Dynamic Model Switcher cho phép hoán đổi checkpoint/runtime (PyTorch vs ONNX INT8) ngay trong lúc chạy.
- [ ] **Task 5.3:** Cấu hình FastAPI WebSockets:
  - Endpoint `/ws/video`: stream binary frames (JPEG).
  - Endpoint `/ws/telemetry`: stream JSON metrics (FPS, Latency, Score, Status).
  - REST API `/api/models`: danh sách mô hình và API chuyển đổi mô hình đang active.

### Phase 6: Xây dựng Dashboard Frontend (Next.js)
- [ ] **Task 6.1:** Xây dựng layout Edge AIoT Dashboard (Giao diện Dark Mode phong cách công nghiệp/IoT).
- [ ] **Task 6.2:** Kết nối WebSocket Video Stream hiển thị lên HTML5 Canvas với độ trễ tối thiểu.
- [ ] **Task 6.3:** Kết nối WebSocket Telemetry hiển thị biểu đồ realtime Anomaly Score (dùng Recharts hoặc Canvas) với đường ngưỡng cảnh báo.
- [ ] **Task 6.4:** Xây dựng hệ thống cảnh báo té ngã (Banner đỏ nhấp nháy, âm thanh bip cảnh báo, lịch sử log sự kiện ngã).
- [ ] **Task 6.5:** Xây dựng bảng điều khiển chuyển đổi Model (Base FP32 / Distilled / Pruned / INT8) và thẻ so sánh hiệu năng trực tiếp (FPS counter, Latency breakdown).

### Phase 7: Tích hợp hệ thống, Kiểm thử End-to-End & Đóng gói
- [ ] **Task 7.1:** Kiểm thử End-to-End từ Webcam máy tính đến Dashboard Next.js.
- [ ] **Task 7.2:** Mô phỏng kịch bản té ngã và sinh hoạt bình thường để kiểm tra ngưỡng phát hiện và tỉ lệ cảnh báo sai (False Positive).
- [ ] **Task 7.3:** Viết tài liệu hướng dẫn chạy (Run guide) và xuất báo cáo biểu đồ hiệu năng để phục vụ báo cáo đồ án.
