# Edge AIoT Anomaly Detection System (Fall Detection) - Design Specification

- **Date:** 2026-09-30
- **Author:** Antigravity & User
- **Status:** Approved / In Review
- **Target Platform:** Edge AIoT Device (Simulated on x86 PC with CPU/GPU benchmarking, exportable to ARM/Jetson/Raspberry Pi)

---

## 1. Executive Summary & Problem Statement

Hệ thống Edge AIoT phát hiện bất thường (té ngã) được thiết kế để giải quyết bài toán giám sát an toàn cho người già hoặc người bệnh trong môi trường trong nhà (indoor monitoring). Mục tiêu cốt lõi:
- **Thời gian thực (Real-time):** Tốc độ phản hồi tức thì (< 100ms) trên tài nguyên phần cứng biên hạn chế.
- **Bảo vệ quyền riêng tư (Privacy-preserving):** Không lưu trữ hay truyền tải video khuôn mặt người dùng lên cloud, toàn bộ suy luận được thực hiện cục bộ trên biên (on-device).
- **Tối ưu hóa mô hình sâu (Model Compression):** Ứng dụng đầy đủ các kỹ thuật tối ưu hóa hiện đại gồm Knowledge Distillation, Structured/Unstructured Pruning, và INT8/FP16 Quantization.
- **Trải nghiệm trực quan (Intuitive UI):** Streaming thời gian thực qua giao thức WebSocket tới Dashboard Next.js hiện đại, hiển thị cảnh báo tức thì, biểu đồ Anomaly Score và bảng gạt chuyển đổi mô hình để đo kiểm hiệu năng (FPS, Latency).

---

## 2. System Architecture

Hệ thống được thiết kế theo mô hình 2 tầng (Two-stage Pose-based Anomaly Detection):

### 2.1. Stage 1: Spatial Pose Estimation (Tầng 1)
- **Model:** `YOLOv8-pose` (bản nano/small) hoặc `RTMPose-tiny`.
- **Đầu vào:** Frame ảnh RGB kích thước $640 \times 480$ hoặc $320 \times 240$.
- **Đầu ra:** 17 tọa độ điểm khớp (keypoints: mũi, mắt, tai, vai, khuỷu tay, cổ tay, hông, đầu gối, mắt cá chân) kèm chỉ số tin cậy (confidence score) cho mỗi điểm.
- **Lý do lựa chọn:** Giảm chiều dữ liệu từ ma trận điểm ảnh hàng triệu pixels xuống còn 34 số thực $(x, y) \times 17$, loại bỏ hoàn toàn nhiễu môi trường (ánh sáng, màu sắc tường/quần áo) và bảo mật quyền riêng tư.

### 2.2. Preprocessing & Normalization Engine
- **Centering (Căn giữa):** Dịch chuyển gốc tọa độ về tâm điểm hông (mid-hip: trung bình giữa khớp hông trái và hông phải).
- **Scale Normalization (Chuẩn hóa tỷ lệ):** Chia tọa độ cho chiều cao của bounding box người, đảm bảo đặc trưng bất biến theo khoảng cách người đứng xa hoặc gần camera.
- **Temporal Buffer (Sliding Window):** Duy trì hàng đợi trượt $T = 30$ frames gần nhất (tương đương 1 giây ở tốc độ 30 FPS). Tensor đầu ra có kích thước $[B, T, 34]$ (với batch size $B=1$ lúc inference).

### 2.3. Stage 2: Temporal Skeleton Anomaly AutoEncoder (Tầng 2)
- **Triết lý Anomaly Detection:** Mô hình được huấn luyện hoàn toàn trên dữ liệu hoạt động bình thường (Normal Activities: đi lại, ngồi xuống ghế, đứng dậy, cúi nhặt đồ). Mô hình học cách nén và tái tạo (reconstruct) các chuỗi cử động bình thường với sai số cực nhỏ.
- **Cơ chế phát hiện té ngã:** Khi một cú ngã diễn ra (tọa độ khớp đầu tụt nhanh đột ngột, vận tốc khớp tăng vọt, thân người chuyển từ trục đứng sang trục ngang bất thường), AutoEncoder không thể tái tạo chính xác chuỗi khớp này.
- **Hàm mất mát & Điểm bất thường (Anomaly Score):**
  $$\text{Anomaly Score} = \text{MSE}(X, \hat{X}) = \frac{1}{T \times 34} \sum_{t=1}^{T} \sum_{k=1}^{34} (x_{t,k} - \hat{x}_{t,k})^2$$
- **Ngưỡng quyết định (Decision Threshold):** Được xác định tự động qua phân vị 95th - 99th percentile của tập validation bình thường, kết hợp bộ lọc làm mịn (exponential moving average / temporal hysteresis) để tránh báo động giả do giật khung hình đơn lẻ.

---

## 3. Model Compression & Optimization Suite

Đây là thành phần cốt lõi của đồ án AIoT nhằm chứng minh khả năng nén mô hình để chạy hiệu quả trên phần cứng biên:

### 3.1. Knowledge Distillation (KD)
- **Teacher Model:** Mô hình Temporal AutoEncoder kích thước lớn (Bi-GRU nhiều lớp hoặc 1D-ResNet sâu) với độ chính xác cao nhưng tốn tài nguyên.
- **Student Model:** Mô hình 1D-CNN AutoEncoder siêu gọn nhẹ với số lượng kênh nhỏ, được thiết kế chuyên biệt cho xử lý vector thời gian thực.
- **Distillation Loss:**
  $$\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{reconstruct}}(X, \hat{X}_{\text{student}}) + \beta \cdot \mathcal{L}_{\text{latent}}(Z_{\text{student}}, Z_{\text{teacher}}) + \gamma \cdot \mathcal{L}_{\text{mimic}}(\hat{X}_{\text{student}}, \hat{X}_{\text{teacher}})$$
  Giúp Student đạt được độ chuẩn xác và khả năng tổng quát hóa gần bằng Teacher nhưng có kích thước và số phép tính (FLOPs) giảm đi đáng kể.

### 3.2. Model Pruning
- **Unstructured / Structured Pruning:** Áp dụng thuật toán L1-norm magnitude pruning lên các lớp tích chập 1D (Conv1d) hoặc Dense layers của AutoEncoder.
- **Fine-tuning Loop:** Sau khi cắt tỉa một tỷ lệ trọng số (ví dụ: 20% - 40%), thực hiện huấn luyện tinh chỉnh (fine-tune) lại một số epochs để hồi phục độ chính xác ban đầu.

### 3.3. Quantization (Lượng tử hóa)
- **Export Pipeline:** Chuyển đổi mô hình PyTorch sang định dạng chuẩn trung gian ONNX.
- **Post-Training Quantization (PTQ):**
  - Chuyển đổi trọng số và activations từ FP32 $\rightarrow$ FP16 (nửa độ chính xác).
  - Chuyển đổi từ FP32 $\rightarrow$ INT8 sử dụng tập dữ liệu hiệu chuẩn (calibration dataset).
- **Runtime Acceleration:** Thực thi suy luận trên ONNX Runtime với Execution Providers tối ưu (CPU execution provider với AVX2/AVX-512 hoặc TensorRT execution provider trên GPU).

### 3.4. Benchmark & Evaluation Matrix
Hệ thống cung cấp module tự động đo kiểm và xuất bảng số liệu so sánh:
1. **Base Model (FP32 PyTorch)**
2. **Distilled Student Model (FP32)**
3. **Pruned Model (FP32)**
4. **Quantized Model (INT8 ONNX)**

Các tiêu chí so sánh:
- Kích thước file mô hình (Model Size - MB)
- Lượng RAM/VRAM chiếm dụng (Memory Footprint - MB)
- Độ trễ suy luận mỗi frame (Inference Latency - ms)
- Tốc độ khung hình tối đa (Frames Per Second - FPS)
- Chỉ số chất lượng phát hiện (Precision, Recall, F1-Score, ROC-AUC)

---

## 4. Edge Inference Engine & Communication Layer

### 4.1. Real-time Inference Pipeline (FastAPI)
- **Threaded Video Ingestion:** Luồng thu nhận frame video (từ webcam hoặc video file) chạy trên background worker để không chặn event loop.
- **Sliding Window Buffer:** Quản lý hàng đợi bộ nhớ $T=30$ frames không cấp phát lại bộ nhớ liên tục (zero-copy ring buffer).
- **Dynamic Model Switcher:** Cơ chế thread-safe cho phép tải và tráo đổi model engine trong lúc hệ thống vẫn đang chạy, phục vụ việc so sánh trực quan hiệu năng khi demo.

### 4.2. Dual-channel WebSocket Protocol
- **Channel 1 (`/ws/video`):**
  - Chiều: Server $\rightarrow$ Client.
  - Định dạng: Binary Payload (JPEG compressed byte buffer).
  - Tần số: 25 - 30 FPS.
  - Nội dung: Frame video đã được overlay khung xương (skeleton keypoints & connecting bones), bounding box người, và nhãn trạng thái.
- **Channel 2 (`/ws/telemetry`):**
  - Chiều: Song công (Full-duplex Server $\leftrightarrow$ Client).
  - Định dạng: JSON Payload.
  - Tần số: 10 - 20 Hz.
  - Schema gửi xuống Client:
    ```json
    {
      "timestamp": 1727712345.678,
      "status": "NORMAL", // hoặc "FALL_DETECTED"
      "anomaly_score": 0.0142,
      "threshold": 0.0350,
      "fps": 38.4,
      "latency_total_ms": 26.0,
      "latency_stage1_ms": 23.5,
      "latency_stage2_ms": 2.5,
      "active_model": "int8_quantized"
    }
    ```
  - Schema nhận từ Client:
    ```json
    {
      "command": "SWITCH_MODEL",
      "model_name": "distilled_student"
    }
    ```

---

## 5. Next.js Frontend Dashboard Architecture

Giao diện giám sát hiện đại, tối ưu cho trình diễn đồ án:
- **Live Viewport:** Canvas HTML5 nhận Binary Blob từ `/ws/video` và render mượt mà không gây giật lag DOM.
- **Fall Alert Visualizer:**
  - Viền phát sáng xung quanh màn hình video chuyển sang màu đỏ nhấp nháy khi `status == "FALL_DETECTED"`.
  - Cảnh báo âm thanh (Web Audio API sound beep ngắn) và thẻ cảnh báo khẩn cấp.
- **Real-time Telemetry Graph:**
  - Biểu đồ đường (Line Chart) cập nhật liên tục 50 giá trị Anomaly Score gần nhất so với đường đỏ tĩnh biểu diễn ngưỡng cảnh báo (Threshold).
- **Live Performance HUD:**
  - Đo FPS trực tiếp.
  - Breakdown thời gian xử lý: Latency Tầng 1 (YOLO-Pose) vs Latency Tầng 2 (Anomaly Detector).
- **Edge Model Switcher Controls:**
  - Nhóm nút bấm/segmented control chuyển đổi nhanh giữa: `Base FP32`, `Distilled`, `Pruned`, `INT8 Quantized`.
  - Bảng so sánh chỉ số để người xem thấy ngay sự thay đổi của FPS và Latency ngay khi bấm nút.

---

## 6. Implementation Phasing & Directory Structure

### Cấu trúc thư mục dự kiến
```
aiot/
├── CLAUDE.md
├── docs/
│   └── superpowers/specs/
│       └── 2026-09-30-fall-detection-edge-aiot-design.md
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── websocket_routes.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── model_manager.py
│   │   ├── engine/
│   │   │   ├── pose_detector.py
│   │   │   ├── anomaly_detector.py
│   │   │   ├── pipeline.py
│   │   │   └── preprocessor.py
│   │   └── main.py
│   ├── data/
│   │   ├── download_datasets.py
│   │   ├── record_webcam.py
│   │   └── preprocess_pipeline.py
│   ├── models/
│   │   ├── architectures/
│   │   │   ├── teacher_autoencoder.py
│   │   │   └── student_autoencoder.py
│   │   ├── compression/
│   │   │   ├── distillation.py
│   │   │   ├── pruning.py
│   │   │   └── quantization.py
│   │   ├── train_teacher.py
│   │   ├── train_distill.py
│   │   └── benchmark.py
│   └── requirements.txt
└── frontend/
    ├── app/
    │   ├── page.tsx
    │   └── layout.tsx
    ├── components/
    │   ├── VideoPlayer.tsx
    │   ├── TelemetryChart.tsx
    │   ├── MetricsHUD.tsx
    │   ├── AlertBanner.tsx
    │   └── ModelSwitcher.tsx
    ├── hooks/
    │   └── useWebSocketStream.ts
    ├── package.json
    └── tailwind.config.ts
```
