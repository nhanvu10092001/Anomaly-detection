# Edge AIoT Anomaly Detection System (Fall Detection) 🚨

> Dự án đồ án môn học AIoT: Hệ thống phát hiện bất thường (té ngã) thời gian thực chạy trên Edge Device, xây dựng theo kiến trúc End-to-End từ tự động hóa dữ liệu, nén mô hình (Distillation, Pruning, Quantization) đến phát luồng suy luận thời gian thực qua WebSockets và Kafka lên Dashboard Next.js.

![System Architecture](https://img.shields.io/badge/Architecture-Edge%20AIoT-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green)
![Next.js](https://img.shields.io/badge/Next.js-14.0%2B-black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Kafka](https://img.shields.io/badge/Apache_Kafka-Message_Queue-red)

## 📖 Mục lục

- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống-system-architecture)
- [Tính năng nổi bật](#-tính-năng-nổi-bật)
- [Công nghệ sử dụng](#-công-nghệ-sử-dụng)
- [Khởi chạy hệ thống nhanh (Quickstart)](#-khởi-chạy-hệ-thống-nhanh-quickstart)
- [Khởi chạy thủ công (Local Development)](#-khởi-chạy-thủ-công-local-development)
- [Cấu trúc thư mục chính](#-cấu-trúc-thư-mục-chính)

---

## 🏗 Kiến trúc hệ thống (System Architecture)

Hệ thống hoạt động theo mô hình 2 tầng (**Two-stage Pose-based Anomaly Detection**):
1. **Tầng 1 (Spatial Pose Estimation):** Sử dụng `YOLOv8-pose` (đã được lượng tử hóa INT8) để trích xuất 17 điểm khớp xương người từ luồng video/webcam.
2. **Tầng 2 (Temporal Skeleton Anomaly Detection):** Dữ liệu chuỗi thời gian của các khớp xương (sliding window $T=30$ frames) đi qua mạng **1D-CNN AutoEncoder**. Khi té ngã xảy ra, sai số tái tạo (Reconstruction Error) tăng vọt vượt ngưỡng Threshold $\rightarrow$ Kích hoạt cảnh báo `FALL_DETECTED`.

### Real-time Pipeline & Microservices
Hệ thống được đóng gói 100% bằng Docker Compose với các core services:
- **Edge Device**: Xử lý camera nội bộ, inference mô hình trên Edge (giới hạn resource CPU/RAM).
- **Backend (Central Server)**: Nhận kết quả từ Edge thông qua Kafka, quản lý DB (Postgres) và Video Storage (MinIO).
- **Frontend Dashboard**: Giao diện Next.js hiển thị luồng video (WebSocket), biểu đồ anomaly realtime, và cảnh báo khẩn cấp.
- **Message Broker**: Apache Kafka + KRaft xử lý hàng triệu bản tin telemetry thời gian thực.

---

## ✨ Tính năng nổi bật

- **Tối ưu hóa mô hình sâu (Model Compression):** 
  - **Knowledge Distillation**: Truyền đạt tri thức từ mô hình lớn (Teacher) sang mô hình nhỏ gọn chạy Edge (Student).
  - **Pruning & Quantization**: Chuyển đổi FP32 sang FP16 và INT8 (ONNX Runtime) giúp giảm 4x dung lượng và x2 tốc độ (FPS).
- **Dynamic Model Switcher:** Chuyển đổi on-the-fly giữa các mô hình (Base FP32, Distilled, Pruned, INT8) ngay trên giao diện web mà không cần khởi động lại inference engine.
- **Luồng dữ liệu thời gian thực (Dual-WebSockets):** Tách biệt luồng Video Frames (JPEG binary) và Luồng Telemetry (JSON metrics) để tối ưu băng thông mạng.
- **Hệ sinh thái Microservices:** Tích hợp Apache Kafka cho data ingestion, MinIO lưu trữ video snapshot, PostgreSQL lưu dữ liệu sự kiện cảnh báo.

---

## 🛠 Công nghệ sử dụng

| Lĩnh vực | Công nghệ / Framework |
| :--- | :--- |
| **AI / Computer Vision** | PyTorch, Ultralytics YOLOv8, ONNX Runtime, Scikit-learn, OpenCV |
| **Edge / Backend API** | FastAPI, Uvicorn, Python 3.10 |
| **Data Ingestion** | Apache Kafka (KRaft), Kafka-UI |
| **Storage & Database** | PostgreSQL 16, MinIO (S3-compatible) |
| **Frontend Dashboard** | Next.js 14, TailwindCSS, Recharts, HTML5 Canvas |
| **Deployment** | Docker, Docker Compose |

---

## 🚀 Khởi chạy hệ thống nhanh (Quickstart)

Cách an toàn và hoàn chỉnh nhất để chạy dự án là thông qua **Docker Compose** (đã bao gồm toàn bộ database, message queue, backend, frontend, và edge device simulation).

### 1. Build và Run toàn bộ stack
```bash
docker compose up -d --build
```

### 2. Truy cập các dịch vụ
- 🖥 **Frontend Dashboard:** [http://localhost:3000](http://localhost:3000)
- ⚙️ **Backend API (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)
- 📊 **Kafka Web UI:** [http://localhost:8085](http://localhost:8085) 
- 🗄 **MinIO Storage Console:** [http://localhost:9001](http://localhost:9001) (User: `minioadmin` / Pass: `minioadmin`)
- 🐘 **PostgreSQL Database:** `localhost:5432` (`aiot_db` / `aiot_user` / `aiot_secret`)

### 3. Kiểm tra logs luồng Edge
Để xem mô hình đang chạy trên thiết bị Edge và các metrics realtime:
```bash
docker compose logs -f edge-device
```

### 4. Dừng hệ thống
```bash
docker compose down
```

---

## 💻 Khởi chạy thủ công (Local Development)

Nếu bạn muốn debug trực tiếp mã nguồn Python hoặc Next.js:

**1. Cài đặt Backend:**
```bash
# Tạo môi trường ảo và cài dependencies
python -m venv backend/.venv
source backend/.venv/bin/activate  # Hoặc backend\.venv\Scripts\activate trên Windows
pip install -r backend/requirements.txt

# Chạy Backend (chú ý PYTHONPATH)
PYTHONPATH=. backend/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Khởi chạy Frontend Dashboard:**
```bash
cd frontend
npm install
npm run dev
```

**3. Đào tạo mô hình (Training Pipeline):**
Hệ thống cung cấp sẵn luồng tự động tải dữ liệu, trích xuất pose, train Teacher/Student, Prune và Quantize:
```bash
# Bật môi trường
source backend/.venv/bin/activate
export PYTHONPATH=.

# Tải dữ liệu UR Fall & Trích xuất keypoints
python backend/data/download_ur_fall.py
python backend/data/extract_urfall_keypoints.py

# Huấn luyện mô hình toàn trình (Teacher -> KD -> Prune -> Quantize)
python backend/models/train_model2_pipeline.py

# Đánh giá hiệu suất các bản thể mô hình
python backend/models/benchmark.py
```

---

## 📂 Cấu trúc thư mục chính

```text
aiot/
├── backend/                  # Mã nguồn AI/Backend (FastAPI)
│   ├── app/                  # REST APIs, WebSockets, Engine
│   ├── config.yaml           # Cấu hình ngưỡng cảnh báo & mô hình
│   ├── data/                 # Data scripts (download, extract pose)
│   └── models/               # Script huấn luyện (Distillation, Pruning, Quantization)
├── edge/                     # Mã nguồn thiết bị Edge giả lập
│   ├── main.py               # Entrypoint cho Edge Node
│   └── config.yaml           # Cấu hình thiết bị (Camera, Kafka, v.v.)
├── frontend/                 # Giao diện điều khiển Next.js
│   ├── src/                  # React Components, Hooks, API logic
│   └── public/               # Tĩnh, âm thanh cảnh báo (alarm.mp3)
├── anomaly_models/           # (Tạo tự động) Thư mục chứa các trọng số AI (.pt, .onnx)
├── docker-compose.yml        # Orchestration toàn bộ microservices
└── CLAUDE.md                 # Tài liệu mô tả luồng logic (AI Assistant rules)
```

> **Lưu ý:** Thư mục `anomaly_models` và `yolo_models` sẽ tự động tải / sinh ra các file `.onnx` lượng tử hóa trong lần chạy đầu tiên.
