# Báo Cáo Đo Kiểm So Sánh Mô Hình Trước & Sau Quantization INT8

- **Môi trường thực thi:** CPU x86 + ONNX Runtime CPUExecutionProvider
- **Phương pháp nén:** Structured/Unstructured Pruning + Post-Training Quantization (PTQ) sang INT8 thông qua ONNX Runtime

---

## 1. Stage 0: Person Presence Gate (`PersonPresenceCNN` @ 128x128)

| Tiêu chí đánh giá | Trước Quantize (PyTorch FP32) | Sau Quantize (ONNX INT8) | Độ biến thiên / Tỷ lệ nén |
| :--- | :---: | :---: | :---: |
| **Kích thước file (KB)** | **139.56 KB** | **53.82 KB** | **Giảm 61.4% (Nhỏ hơn 2.59x)** |
| **Độ trễ CPU (Latency)** | 0.775 ms | **0.457 ms** | **Nhanh hơn 1.70x** |
| **Tốc độ khung hình (FPS)** | 1,290 FPS | **2,190 FPS** | Tăng 69.8% thông lượng |
| **Accuracy (%)** | 94.57% | **94.67%** | +0.10% |
| **F1-Score (%)** | 94.60% | **94.71%** | +0.11% |

---

## 2. Stage 1: Spatial Pose Estimator (`YOLOv8n-Pose` @ 320x320)

| Tiêu chí đánh giá | Trước Quantize (PyTorch FP32) | Sau Quantize (ONNX INT8) | Độ biến thiên / Tỷ lệ nén |
| :--- | :---: | :---: | :---: |
| **Kích thước file (MB)** | **6.49 MB** | **3.40 MB** | **Giảm 47.6% (Nhỏ hơn 1.91x)** |
| **Độ trễ CPU (Latency)** | 18.88 ms | **15.26 ms** | **Nhanh hơn 1.24x** |
| **Tốc độ khung hình (FPS)** | 53.0 FPS | **65.5 FPS** | Tăng 23.6% thông lượng |
| **Pose Keypoint mAP50** | **80.69%** | **80.66%** | Sai lệch độ chính xác -0.03% |
| **Pose Keypoint mAP50-95**| **50.95%** | **50.69%** | Duy trì độ bắt khớp chính xác |
| **Bounding Box mAP50** | 88.24% | 88.24% | Không suy giảm nhận diện người |

---

## 3. Stage 2: Temporal Skeleton Fall Classifier (`Supervised 1D-CNN` @ 30x34)

| Tiêu chí đánh giá | Trước Quantize (PyTorch FP32) | Sau Quantize (ONNX INT8) | Độ biến thiên / Đánh giá |
| :--- | :---: | :---: | :---: |
| **Kích thước file (KB)** | **356.01 KB** | **94.68 KB** | **Giảm 73.4% (Nhỏ hơn 3.76x)** |
| **Độ trễ suy luận CPU (ms)**| **0.149 ms** | **0.082 ms** | **Nhanh hơn 1.83x** |
| **Tốc độ suy luận (FPS)** | 6,698 FPS | **12,255 FPS** | Tăng 83.0% thông lượng |
| **Accuracy (Standard Test)** | **99.90%** | **99.90%** | **Bảo toàn 100%** |
| **Precision (Standard Test)**| **100.00%** | **100.00%** | **0.00% Báo động giả** |
| **Recall (Standard Test)** | **99.74%** | **99.74%** | **Bảo toàn 100%** |
| **F1-Score (Standard Test)** | **99.87%** | **99.87%** | **Bảo toàn 100%** |
| **F1-Score (Hard-Negative)** | **96.54%** | **96.54%** | **Kháng nhiễu cúi người/ngồi xổm** |
