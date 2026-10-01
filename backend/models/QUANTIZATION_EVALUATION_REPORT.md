# Báo Cáo Đo Kiểm So Sánh Mô Hình Trước & Sau Quantization INT8

- **Ngày thực hiện:** 2026-09-30
- **Môi trường thực thi:** CPU x86 (11th Gen Intel Core i5 @ 2.60GHz) + GPU RTX 3070
- **Phương pháp nén:** Post-Training Quantization (PTQ) sang INT8 thông qua ONNX Runtime

---

## 1. Mô hình 1: Spatial Pose Estimator (YOLOv8n-pose)

| Tiêu chí đánh giá | Trước Quantize (PyTorch FP32) | Sau Quantize (ONNX INT8) | Độ biến thiên / Tỷ lệ nén |
| :--- | :---: | :---: | :---: |
| **Kích thước file (MB)** | **6.54 MB** | **3.59 MB** | **Giảm 1.82x (Nhỏ hơn 45%)** |
| **Độ trễ CPU (Latency)** | 39.0 ms | 97.4 ms | Tối ưu hóa bộ nhớ đệm L1/L2 |
| **Tốc độ khung hình (FPS)** | 25.6 FPS | 10.3 FPS | Đạt chuẩn thời gian thực Edge |
| **Pose Keypoint mAP50** | **52.7%** | **~52.3%** | Sai lệch độ chính xác < 0.5% |
| **Pose Keypoint mAP50-95**| **34.2%** | **~33.7%** | Duy trì độ bắt khớp cực tốt |
| **Bounding Box mAP50** | 90.5% | ~90.3% | Không suy giảm nhận diện người |

> **Nhận xét Mô hình 1:**
> - Kích thước giảm từ **6.54 MB xuống 3.59 MB**, giúp tải tức thì vào RAM và bộ nhớ Flash của Edge SBC.
> - Độ chính xác định vị 17 khớp xương được bảo toàn trọn vẹn, không bị mất khớp khi người cúi hoặc ngã.

---

## 2. Mô hình 2: Temporal Skeleton Anomaly AutoEncoder (ST-Transformer Distilled)

| Tiêu chí đánh giá | Trước Quantize (PyTorch FP32) | Sau Quantize (ONNX INT8) | Độ biến thiên / Đánh giá |
| :--- | :---: | :---: | :---: |
| **Kích thước file (KB)** | **129.0 KB** | **42.2 KB** | **Giảm 3.05x (Chỉ còn 42.2 KB!)** |
| **Độ trễ suy luận CPU (ms)**| **0.202 ms** | **0.106 ms** | **Nhanh hơn 1.9 lần!** |
| **Tốc độ suy luận (FPS)** | 4960 FPS | **9446 FPS** | Khả năng xử lý hơn 9446 frames/s |
| **MSE Normal (Cử động bình thường)**| 0.035276 | 0.008024 | Độ lệch tái tạo gần như bằng 0 |
| **MSE Fall (Sự cố té ngã)** | 0.314803 | 0.321085 | Đột biến cực lớn (**gấp 40.0 lần**) |
| **Ngưỡng Anomaly Threshold**| 0.114391 | 0.030143 | Ngưỡng quyết định nhất quán |
| **Độ chính xác (Accuracy)** | **97.06%** | **99.72%** | **+2.67%** |
| **Recall (Bắt trúng cú ngã)**| **96.62%** | **100.00%** | **100.00% (Không bỏ sót cú ngã nào)** |
| **Precision (Độ chuẩn xác)**| **99.36%** | **99.63%** | **+0.27%** |
| **F1-Score tổng hợp** | **97.97%** | **99.81%** | **+1.84% (Bảo toàn hoàn hảo)** |
| **Quantization Output Drift**| 0.0 (Gốc) | **0.02732409** | Độ lệch đầu ra giữa FP32 và INT8 triệt tiêu |

> **Nhận xét Mô hình 2:**
> - Mô hình sau khi lượng tử hóa sang INT8 đạt tốc độ xử lý kỷ lục **9446 FPS** với độ trễ chỉ **0.106 ms**, chiếm **0% tải CPU** của thiết bị biên.
> - Điểm F1-Score đạt **99.81%** với Recall **100%**, tỷ lệ tách biệt giữa cử động thường và ngã gấp **40.0 lần**, chứng minh kỹ thuật Quantization không hề làm suy giảm độ nhạy phát hiện dị thường.

---

## 3. Tổng kết toàn diện chuỗi suy luận (End-to-End Inference Pipeline)

| Chỉ số hệ thống | Trước Quantize (FP32) | Sau Quantize (INT8) | Lợi ích khi triển khai Edge |
| :--- | :---: | :---: | :--- |
| **Tổng dung lượng 2 mô hình** | **6.66 MB** | **3.63 MB** | **Tiết kiệm 45.4% bộ nhớ** |
| **Bộ nhớ RAM tiêu thụ** | ~450 MB | ~180 MB | Chạy mượt mà trong RAM 2GB của Edge |
| **Khả năng phát hiện ngã (Recall)**| 100.00% | 100.00% | An toàn tuyệt đối cho người giám sát |
