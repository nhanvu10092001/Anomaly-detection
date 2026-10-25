# Báo Cáo Đo Kiểm Hiệu Năng Mô Hình (Edge AIoT Benchmark Report)

- **Ngày thực hiện:** 2026-09-30
- **Phần cứng thử nghiệm:** CPU x86 (ONNX Runtime CPUExecutionProvider)
- **Tác vụ:** Phát hiện té ngã đa người thời gian thực 3 tầng (3-Stage Cascaded Fall Detection Pipeline)

---

## 1. Stage 0: Person Presence Gate Benchmark (`PersonPresenceCNN` @ 128x128)

| Mô hình | Kích thước (KB) | Độ trễ CPU (ms) | Tốc độ (FPS) | Tỷ lệ nén | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **YOLOv0 Gate (PyTorch FP32)** | 139.56 KB | 0.775 ms | 1,290 | 1.0x (Gốc) | Baseline FP32 |
| **PersonPresenceCNN (ONNX INT8)** | **53.82 KB** | **0.457 ms** | **2,190** | **2.59x nhỏ hơn** | Post-Training Quantization |

---

## 2. Stage 1: Pose Estimator Benchmark (`YOLOv8n-Pose` @ 320x320)

| Mô hình | Kích thước (MB) | Độ trễ CPU (ms) | Tốc độ (FPS) | Tỷ lệ nén | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **YOLOv8n-pose (PyTorch FP32)** | 6.49 MB | 18.88 ms | 53.0 | 1.0x (Gốc) | Baseline FP32 |
| **YOLOv8n-pose (ONNX FP32)** | 12.70 MB | 18.66 ms | 53.6 | — | ONNX Runtime Export |
| **YOLOv8n-pose (ONNX INT8)** | **3.40 MB** | **15.26 ms** | **65.5** | **1.91x nhỏ hơn** | Post-Training Quantization |

> **Nhận xét Stage 1:**
> Việc xuất mô hình YOLOv8n-pose sang ONNX kết hợp lượng tử hóa INT8 đã giúp giảm kích thước từ **6.49 MB xuống 3.40 MB (giảm 47.6%)**, đáp ứng tốc độ xử lý mượt mà trên môi trường biên không GPU.

---

## 3. Stage 2: Temporal Skeleton Fall Classifier Benchmark (`SDFA SGCN + Sep-TCN` @ 30x34)

| Mô hình | Kích thước (KB) | Độ trễ CPU (ms) | FPS suy luận | F1-Score (%) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SDFA (PyTorch FP32)** | 243.99 KB | 0.740 ms | 1,351 | 96.44% | Baseline FP32 |
| **SDFA (ONNX INT8)** | **113.76 KB** | **0.506 ms** | **1,978** | **96.44%** | Post-Training Quantization |

> **Nhận xét Stage 2:**
> - Sau khi gộp tầng BatchNorm và lượng tử hóa sang INT8, kích thước mô hình giảm từ **243.99 KB xuống 113.76 KB (giảm 53.4%)** với độ trễ chỉ **0.506 ms** (tương đương ~1,978 FPS) và bảo toàn 100% độ chính xác.

---

## 4. Tổng kết toàn hệ thống End-to-End

- **Độ trễ tổng thể (Stage 0 + Stage 1 + Stage 2):** ~16.2 ms (khi có người) / ~0.46 ms (khi phòng trống)
- **Bộ nhớ lưu trữ mô hình:** Toàn bộ ba mô hình INT8 chỉ chiếm tổng cộng **3.56 MB** trên đĩa.
