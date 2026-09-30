# Phase 2 & Compression Suite: End-to-End Two-Stage Distillation, Pruning & Quantization

> **Goal:** Xây dựng toàn bộ pipeline dữ liệu và bộ công cụ nén mô hình (Knowledge Distillation, Pruning, INT8 Quantization) cho cả 2 tầng: Tầng 1 (YOLO Pose Estimator) và Tầng 2 (Temporal Skeleton Anomaly Detector), kèm script benchmark tự động xuất bảng so sánh hiệu năng.

**Architecture:**
- **Tầng 1 (Pose Estimation):** Teacher `YOLOv8m-pose` $\rightarrow$ Student `YOLOv8n-pose` $\rightarrow$ Structured Pruning $\rightarrow$ ONNX INT8 Quantization.
- **Tầng 2 (Anomaly Detection):** Teacher `DeepTemporalAutoEncoder` (Bi-GRU 3 lớp, latent 128) $\rightarrow$ Student `Compact1DCNNAutoEncoder` (1D-CNN 2 lớp, latent 32) $\rightarrow$ L1 Pruning $\rightarrow$ ONNX INT8 Quantization.
- **Benchmark Suite:** Tự động đo lường và lập bảng so sánh kích thước file (MB), RAM (MB), Latency (ms), FPS và độ chính xác (MSE / F1-Score) cho từng phiên bản của cả 2 tầng.

---

### Danh sách các Task thực hiện

- [ ] **Task 2.1: Data Pipeline & Keypoint Extraction Engine**
  - Tạo dataset chuyển động mẫu (Normal: đi bộ, ngồi, đứng dậy, cúi người; Fall: ngã về phía trước, ngã ngửa, trượt chân).
  - Trích xuất 17 keypoints bằng Pose Estimator.
  - Chuẩn hóa theo gốc hông (root-centering) và tỷ lệ bbox, cắt sliding window $T=30$, lưu ra `backend/data/processed_dataset.npz`.

- [ ] **Task 2.2: Stage 2 - Xây dựng Teacher & Student Anomaly AutoEncoder**
  - Cài đặt `TeacherAutoEncoder` (`backend/models/architectures/teacher_autoencoder.py`): Deep Bi-GRU nhiều lớp.
  - Cài đặt `StudentAutoEncoder` (`backend/models/architectures/student_autoencoder.py`): Compact 1D-CNN.
  - Huấn luyện Teacher Model trên dữ liệu hoạt động bình thường (`backend/models/train_teacher.py`).

- [ ] **Task 2.3: Stage 2 - Knowledge Distillation, Pruning & Quantization**
  - Triển khai Knowledge Distillation (`backend/models/compression/distillation.py`): Truyền tri thức từ Teacher sang Student qua hàm loss kết hợp (Reconstruction + Latent Feature + Teacher Output Mimic).
  - Triển khai Pruning (`backend/models/compression/pruning.py`): Cắt tỉa L1-norm 25% weights của Student Model kèm Fine-tuning.
  - Triển khai Quantization (`backend/models/compression/quantization.py`): Export sang ONNX FP16 và INT8 (Post-Training Quantization với ONNX Runtime).

- [ ] **Task 2.4: Stage 1 - Pose Estimator Compression Suite**
  - Thiết lập Teacher (`yolov8m-pose.pt`) và Student (`yolov8n-pose.pt`).
  - Triển khai export và tối ưu hóa Pose Model: Cắt tỉa và lượng tử hóa sang ONNX FP16 / INT8 dùng calibration frames.

- [ ] **Task 2.5: Benchmark Script & Automated Performance Report**
  - Xây dựng `backend/models/benchmark.py`: Đo đạc tự động Latency (ms), FPS, RAM usage, Model Size (MB) cho:
    1. Base Model (FP32)
    2. Distilled Model
    3. Pruned Model
    4. INT8 Quantized Model
  - Xuất bảng Markdown tổng hợp làm minh chứng kết quả đồ án.
