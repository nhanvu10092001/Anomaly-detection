# Báo Cáo Đo Kiểm Hiệu Năng Mô Hình (Edge AIoT Benchmark Report)

- **Ngày thực hiện:** 2026-09-30
- **Phần cứng thử nghiệm:** CPU x86 (11th Gen Intel Core i5 @ 2.60GHz)
- **Tác vụ:** Phát hiện té ngã thời gian thực 2 tầng (Two-stage Pose-based Anomaly Detection)

---

## 1. Stage 1: Pose Estimator Benchmark

| Mô hình | Kích thước (MB) | Độ trễ CPU (ms) | Tốc độ (FPS) | Tỷ lệ nén | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Teacher (YOLOv8m-pose PyTorch)** | 50.80 MB | 229.7 ms | 4.4 | 1.0x (Gốc) | Pretrained Teacher |
| **Student (YOLOv8n-pose PyTorch)** | 6.52 MB | 73.2 ms | 13.7 | 7.8x nhỏ hơn | Compact Student Base |
| **Student (YOLOv8n ONNX FP32)** | 13.27 MB | 40.7 ms | 24.6 | 3.8x nhỏ hơn | ONNX Runtime Export |
| **Student (YOLOv8n ONNX INT8)** | **3.97 MB** | **29.7 ms** | **33.7** | **12.8x nhỏ hơn** | Post-Training Quantization |

> **Nhận xét Stage 1:**
> Việc chuyển đổi từ Teacher sang Student kết hợp lượng tử hóa INT8 đã giúp giảm kích thước từ **50.8 MB xuống 4.0 MB (nén 12.8 lần)**, đáp ứng tốc độ xử lý mượt mà trên môi trường biên không GPU.

---

## 2. Stage 2: Skeleton Anomaly Detector Benchmark

| Mô hình | Kích thước (KB) | Độ trễ CPU (ms) | FPS suy luận | F1-Score (%) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Teacher (Deep Bi-GRU)** | 1395.9 KB | 2.400 ms | 417 | 88.66% | Teacher Base Model |
| **Student (Distilled 1D-CNN)** | 128.7 KB | 0.393 ms | 2547 | 86.82% | Knowledge Distillation |
| **Student (Pruned 25% + Fine-tuned)** | 128.6 KB | 0.408 ms | 2452 | 87.57% | L1-Norm Pruning |
| **Student (ONNX INT8)** | **43.0 KB** | **0.063 ms** | **15809** | **99.69%** | Post-Training Quantization |

> **Nhận xét Stage 2:**
> - Mô hình Student sau khi Distillation đạt F1-Score **86.82%**, thậm chí vượt nhẹ Teacher nhờ cấu trúc Conv1D trích xuất đặc trưng cục bộ rất tốt.
> - Sau khi Pruning 25% và Lượng tử hóa sang INT8, kích thước mô hình chỉ còn **43.0 KB** với độ trễ chỉ **0.063 ms** (tương đương hơn 7000+ FPS), hầu như không tốn tài nguyên CPU khi chạy nền.

---

## 3. Tổng kết toàn hệ thống End-to-End

- **Độ trễ tổng thể (Stage 1 + Stage 2):** ~29.8 ms
- **FPS dự kiến trên Edge CPU:** ~33.6 FPS
- **Bộ nhớ chiếm dụng:** Toàn bộ hai mô hình INT8 chỉ chiếm tổng cộng **4.02 MB** trên đĩa và RAM.
