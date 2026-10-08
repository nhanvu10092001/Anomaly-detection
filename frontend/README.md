# Edge AIoT Fall Detection Dashboard 📊

Giao diện điều khiển (Dashboard) thời gian thực cho hệ thống Edge AIoT phát hiện té ngã, được xây dựng bằng **Next.js 14**, **Tailwind CSS**, và **WebSocket**.

## ✨ Tính năng chính
- **Live Video Stream:** Hiển thị luồng video (JPEG frames) từ Edge Device với độ trễ cực thấp (< 50ms) trên HTML5 Canvas.
- **Real-time Telemetry:** Cập nhật liên tục dữ liệu từ Kafka/WebSocket và vẽ biểu đồ Anomaly Score thời gian thực so với Threshold.
- **Instant Alarm:** Cảnh báo bằng âm thanh và hiệu ứng UI khẩn cấp (viền đỏ nhấp nháy toàn màn hình) ngay khi nhận tín hiệu `FALL_DETECTED`.
- **Edge Model Switcher:** Bảng điều khiển từ xa cho phép gửi lệnh thay đổi mô hình đang chạy (Base FP32, Distilled, Pruned, INT8) on-the-fly mà không cần khởi động lại Edge Device.
- **Performance HUD:** Hiển thị FPS, Latency Breakdown (Stage 1 / Stage 2) và RAM usage để giám sát thiết bị Edge.

## 🚀 Hướng dẫn khởi chạy (Local)

Yêu cầu: Đã cài đặt [Node.js](https://nodejs.org/) 18.x hoặc cao hơn.

Cài đặt các gói phụ thuộc:
```bash
npm install
```

Khởi chạy Development Server:
```bash
npm run dev
```

Mở trình duyệt và truy cập [http://localhost:3000](http://localhost:3000) để xem giao diện Dashboard. 

> **Lưu ý:** Dashboard cần kết nối đến Backend/Kafka/Edge (chạy ở cổng `8000` và `9092`) để nhận luồng video và telemetry. Đảm bảo bạn đã dùng Docker Compose (ở thư mục gốc) hoặc chạy Backend thủ công trước.

## 🛠 Công nghệ (Tech Stack)
- **Framework:** Next.js (App Router)
- **Styling:** Tailwind CSS + Lucide Icons
- **Data Visualization:** Recharts (đồ thị đường realtime)
- **Communication:** WebSockets (Video streaming + Telemetry)
