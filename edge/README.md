# Edge AI Node 📸

Module đại diện cho thiết bị biên (Edge Device) trong hệ thống AIoT Fall Detection. Đảm nhận việc thu thập dữ liệu trực tiếp, xử lý suy luận mô hình AI và gửi bản tin khẩn cấp/trạng thái.

## 🌟 Chức năng chính
- **Video Ingestion:** Thu thập khung hình (frames) liên tục từ Webcam cục bộ, RTSP stream, hoặc File video offline.
- **On-device AI Inference:** Chạy hệ thống `InferencePipeline` trực tiếp tại thiết bị. 
  - Mô hình nhẹ hóa bằng Knowledge Distillation, Pruning, Quantization (ONNX INT8).
  - Hoạt động ổn định kể cả khi giới hạn tài nguyên CPU/RAM nghiêm ngặt (mô phỏng Single Board Computer như Raspberry Pi 4, Orange Pi).
- **Kafka Producer:** Đóng gói và đẩy dữ liệu viễn trắc thời gian thực (FPS, Latency, Anomaly Score) lên topics của Apache Kafka.
- **Local Alarm System:** Có cơ chế báo động âm thanh trực tiếp (Audio alarm) ngay tại hiện trường khi nhận diện té ngã trước cả khi dashboard nhận được lệnh.

## 🚀 Khởi chạy

Cách tối ưu nhất là để Docker Compose quản lý việc cấp phát và mô phỏng Edge Node (xem tài liệu gốc).

Để khởi chạy cục bộ phục vụ debug thuật toán:
```bash
# Đứng từ thư mục gốc của project
export PYTHONPATH=.
python edge/main.py
```

## ⚙️ Cấu hình
Thiết bị đọc file `edge/config.yaml` để thiết lập:
- `device_id`: Định danh Edge Node (Mặc định lấy hostname).
- Thông số kết nối Kafka (`bootstrap_servers`).
- Thông số MinIO để đẩy ảnh sự cố cục bộ.
- Ngưỡng thời gian chờ báo động (Cooldown period) để tránh spam cảnh báo.
*(Tất cả có thể được ghi đè bằng Biến môi trường tương ứng).*
