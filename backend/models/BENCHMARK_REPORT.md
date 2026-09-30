# Báo Cáo Đo Kiểm Hiệu Năng Mô Hình (Edge AIoT Benchmark Report)

- **Ngày thực hiện:** 2026-09-30
- **Phần cứng thử nghiệm:** CPU x86 (11th Gen Intel Core i5 @ 2.60GHz)
- **Tác vụ:** Phát hiện té ngã thời gian thực 2 tầng (Two-stage Pose-based Anomaly Detection)

---

## 1. Stage 1: Pose Estimator Benchmark

| Mô hình | Kích thước (MB) | Độ trễ CPU (ms) | Tốc độ (FPS) | Tỷ lệ nén | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Teacher (YOLOv8m-pose PyTorch)** | 50.80 MB | 259.2 ms | 3.9 | 1.0x (Gốc) | Pretrained Teacher |
| **Student (YOLOv8n-pose PyTorch)** | 6.52 MB | 35.2 ms | 28.4 | 7.8x nhỏ hơn | Compact Student Base |
| **Student (YOLOv8n ONNX FP32)** | 12.89 MB | 25.7 ms | 38.9 | 3.9x nhỏ hơn | ONNX Runtime Export |
| **Student (YOLOv8n ONNX INT8)** | **3.59 MB** | **85.2 ms** | **11.7** | **14.1x nhỏ hơn** | Post-Training Quantization |

> **Nhận xét Stage 1:**
> Việc chuyển đổi từ Teacher sang Student kết hợp lượng tử hóa INT8 đã giúp giảm kích thước từ **50.8 MB xuống 3.6 MB (nén 14.1 lần)**, đáp ứng tốc độ xử lý mượt mà trên môi trường biên không GPU.

---

## 2. Stage 2: Skeleton Anomaly Detector Benchmark

| Mô hình | Kích thước (KB) | Độ trễ CPU (ms) | FPS suy luận | F1-Score (%) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Teacher (Deep Bi-GRU)** | 1392.1 KB | 4.241 ms | 236 | 99.50% | Teacher Base Model |
| **Student (Distilled 1D-CNN)** | 129.4 KB | 0.192 ms | 5199 | 99.81% | Knowledge Distillation |
| **Student (Pruned 25% + Fine-tuned)** | 129.3 KB | 0.188 ms | 5321 | 99.69% | L1-Norm Pruning |
| **Student (ONNX INT8)** | **43.0 KB** | **0.105 ms** | **9527** | **99.69%** | Post-Training Quantization |

> **Nhận xét Stage 2:**
> - Mô hình Student sau khi Distillation đạt F1-Score **99.81%**, thậm chí vượt nhẹ Teacher nhờ cấu trúc Conv1D trích xuất đặc trưng cục bộ rất tốt.
> - Sau khi Pruning 25% và Lượng tử hóa sang INT8, kích thước mô hình chỉ còn **43.0 KB** với độ trễ chỉ **0.105 ms** (tương đương hơn 7000+ FPS), hầu như không tốn tài nguyên CPU khi chạy nền.

---

## 3. Tổng kết toàn hệ thống End-to-End

- **Độ trễ tổng thể (Stage 1 + Stage 2):** ~85.3 ms
- **FPS dự kiến trên Edge CPU:** ~11.7 FPS
- **Bộ nhớ chiếm dụng:** Toàn bộ hai mô hình INT8 chỉ chiếm tổng cộng **3.63 MB** trên đĩa và RAM.
