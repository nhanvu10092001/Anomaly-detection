# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Đồ án AIoT: hệ thống phát hiện té ngã đa người thời gian thực trên thiết bị biên. Pipeline suy luận 3 tầng (Stage 0 → 1 → 2) chạy ONNX INT8 trên CPU trong `edge/`, gửi kết quả về `backend/` (FastAPI + Kafka + PostgreSQL + MinIO + Prometheus) và `frontend/` (Next.js 16). Mô hình được huấn luyện/nén trong `ml_pipeline/`. Xem `README.md` cho bảng API, cổng dịch vụ, benchmark.

Bắt buộc theo `.claude/rules/StartTask.md`: đọc file này trước mỗi task, và cuối task đánh giá xem có cần cập nhật file này không (chỉ khi kiến trúc/quy ước/workflow thay đổi).

## Nguyên tắc kiến trúc

- **`edge/` và `backend/` tách biệt 100%:** không import chéo, không dùng chung code. `backend/` không cài PyTorch/Ultralytics/OpenCV/ONNX Runtime. Mỗi service (`edge`, `backend`, `frontend`) có Dockerfile với build context riêng (`./edge`, `./backend`, `./frontend`).
- `ml_pipeline/` được phép import `edge.engine.*` (vd `03_prepare_dataset_model2.py` dùng `edge.engine.pose_detector.PoseDetector` để trích keypoints), và ghi checkpoint trực tiếp vào `edge/assets/checkpoints/`.
- Edge giao tiếp với backend qua WebSocket `/ws/edge-feed/{device_id}` và Kafka topics `aiot.telemetry`, `aiot.alerts`, `aiot.commands`. Lệnh điều khiển (`SWITCH_MODEL`, `SIMULATE_FALL`) đi từ frontend → backend → edge.
- Cấu hình: `edge/config.yaml`, `backend/config.yaml`. Biến môi trường viết hoa trùng tên key sẽ ghi đè (vd `VIDEO_SOURCE`, `KAFKA_BOOTSTRAP_SERVERS`).

## Pipeline suy luận trên Edge (`edge/engine/`, điều phối bởi `InferencePipeline` trong `pipeline.py`)

- **Stage 0 — `PersonPresenceGate` (`person_gate.py`):** micro-CNN 128x128 kiểm tra có người không; `person_gate_thresh=0.35`, grace period 1.0s. Phòng trống thì bỏ qua Stage 1 & 2. **Nếu không có file `.onnx` thì gate chạy Pass-through** (hiện `person_gate_int8.onnx` chưa có trong repo).
- **Stage 1A — `PoseDetector.detect_multi` (`pose_detector.py`):** `yolov8n-pose_int8.onnx` @ `imgsz=320`, 17 keypoints COCO `(x, y, conf)` + bbox, khử box trùng bằng `_suppress_duplicate_detections`. Lưu ý: file ONNX được nạp qua `ultralytics.YOLO(..., task="pose")`, không phải `onnxruntime` thuần, nên `edge/requirements.txt` vẫn cần `ultralytics` + `torch`. Inference chạy với `conf=min(pose_conf_thresh, 0.22)` rồi mới lọc tiếp.
- **Stage 1B — `PersonTracker` (`tracker.py`):** ByteTrack 2 bước + Hungarian (`scipy.optimize.linear_sum_assignment`), chi phí = 30% IoU bbox + 40% khoảng cách mid-hip + 30% khoảng cách 17 keypoints.
- **Stage 2 — phát hiện té ngã theo từng track (`preprocessor.py`, `model_manager.py`):** mỗi `track_id` có `PersonTrackState` riêng: ring buffer 30 frame lấy mẫu 10 Hz (3.0s), debounce 3/5. `PosePreprocessor` chuẩn hóa theo mid-hip và torso size, clip về [-3, 3] → tensor `[1, 30, 34]`; `compute_upright_posture_factor()` chặn báo động giả khi đứng/đi/ngồi/cúi. `ModelManager` hot-swap giữa:
  - `supervised_classifier` (mặc định): `supervised_classifier_int8.onnx`, threshold `0.58` (theo `edge/config.yaml`).
  - `pruned_student`: AutoEncoder (lỗi tái tạo MSE), threshold `0.066803`. **Hiện `pruned_student_int8.onnx` chưa có trong repo.**
- Trong repo `edge/assets/checkpoints/` hiện chỉ có `yolov8n-pose_int8.onnx` và `supervised_classifier_int8.onnx`. `.gitignore` bỏ qua `*.pt`, `*.mp4`, `*.npz`, `*.csv`, `runs`, `datasets/*` (riêng `edge/assets/**` được un-ignore), nên các video `edge/data/ur_fall_dataset/` và file `.pt` phải tự tải về.

## ML pipeline (`ml_pipeline/`, chạy theo thứ tự đánh số, từ thư mục gốc repo với `PYTHONPATH=.`)

| Script | Việc làm |
| --- | --- |
| `00_train_model0_person_gate.py` | Train + quantize Stage 0 gate |
| `01_prepare_dataset_model1.py` | Chọn tập con COCO-Pose (seed), ghi nhãn val 17 điểm, và (với `--teacher-cache`) nhãn train 34 điểm + `coco-pose-kd.yaml` (flag `--ann-dir`, `--images-root`, `--out-root`, `--n-train`, `--seed`, `--teacher-cache`, `--link-mode`) |
| `02_train_model1_pose.py` | Train YOLOv8n-pose (+ "distillation"), val mAP, export ONNX → INT8, copy vào `edge/assets/checkpoints/` (flag `--data`, `--epochs`, `--batch`, `--imgsz`) |
| `03_prepare_dataset_model2.py` | Dùng Stage 1 để trích keypoints 10 Hz / cửa sổ 30 frame từ UR Fall & Le2i |
| `04_train_model2_anomaly.py` → `models/train_model2_pipeline.py` | Teacher Bi-GRU AE → distill Student 1D-CNN AE → prune L1 → INT8 |
| `05_train_model2_supervised_classifier.py` | Train + INT8 classifier mặc định |
| `visualize_dataset.py` | Trực quan dữ liệu, render video demo |

Kiến trúc mạng: `ml_pipeline/models/architectures/`. Báo cáo số liệu: `ml_pipeline/models/BENCHMARK_REPORT.md`, `QUANTIZATION_EVALUATION_REPORT.md`.

### Pose & Distill (Stage 1) — trạng thái thực tế của code

- **`models/compression/yolo_distillation_loss.py` không thực sự distill từ teacher.** `enable_yolo_distillation()` monkey-patch `PoseModel.init_criterion` để dùng `v8PoseDistillationLoss`, nhưng `distill_loss` chỉ là `(0.6*pose_loss + 0.4*kobj_loss) * distill_weight` tính từ loss của chính student so với ground truth COCO. Không có model teacher (ViTPose-Huge / YOLOv8m-pose) nào được nạp, và không có soft target nào được cache. README/BENCHMARK nói có distillation từ teacher, nhưng code hiện tại chưa làm việc đó.
- Monkey-patch có hiệu lực toàn cục trong process: mọi `PoseModel` tạo sau lời gọi này (kể cả lúc `val`) đều dùng loss mới. Nó cũng phụ thuộc vào API nội bộ của Ultralytics (`v8PoseLoss.loss` trả về vector loss 5 phần tử, `preds["kpts"]`), nên dễ hỏng khi đổi phiên bản `ultralytics`.
- `02_train_model1_pose.py` mặc định đọc `edge/assets/checkpoints/yolov8n-pose.pt` (file này bị gitignore nên chưa có sẵn), ghi run vào `ml_pipeline/data/runs/vitpose_cached_distill/`, export ONNX `opset=14` rồi `quantize_dynamic` (QInt8, dynamic, không cần dữ liệu calibration). Ngưỡng đạt chất lượng: pose mAP50 ≥ 0.50 (chỉ in cảnh báo, không dừng chạy).
- Script 01 không còn đường dẫn hard-code; phải truyền `--ann-dir`, `--images-root`, `--out-root`.
- Edge giả định model pose có **`imgsz=320` và 17 keypoints COCO** (`pose_imgsz` trong `edge/config.yaml`, `num_keypoints`, thứ tự `SKELETON_PAIRS`/`flip_idx`). Đổi imgsz hoặc layout keypoint thì phải sửa config và Stage 2. Train lại model pose sẽ làm phân bố keypoint thay đổi, nên cần chạy lại 03 → 05 để Stage 2 khớp với model pose mới.

## Lệnh thường dùng

Không có test suite. Lint duy nhất là ESLint của frontend.

```bash
# Toàn bộ hệ thống (9 containers): webcam 0 mặc định
docker compose up -d --build
docker compose logs -f edge-device
# Demo bằng video (PowerShell): $env:VIDEO_SOURCE="data/ur_fall_dataset/fall-01-cam0.mp4"; docker compose up -d
# macOS: docker-compose_mac.yml

# Backend local
cd backend && pip install -r requirements.txt && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Edge local (khuyên dùng trên Windows để OpenCV truy cập webcam trực tiếp)
cd edge && pip install -r requirements.txt && python edge_agent.py --source 0
python edge_agent.py --source data/ur_fall_dataset/fall-01-cam0.mp4

# Frontend
cd frontend && npm install && npm run dev     # npm run lint | npm run build

# ML pipeline (từ gốc repo). Các lệnh trong README dùng backend/.venv/bin/python (Linux);
# trên Windows dùng python của venv tương ứng, vd .venv\Scripts\python
PYTHONPATH=. python ml_pipeline/01_prepare_dataset_model1.py --ann-dir <annotations> --images-root <images> --out-root <out> [--teacher-cache t.npz]
PYTHONPATH=. python ml_pipeline/02_train_model1_pose.py --epochs 15 --batch 16 --imgsz 320
```

Cổng: frontend 3000, backend 8000 (`/docs`), Grafana 3001, Prometheus 9090, Kafka UI 8085, MinIO 9001, Postgres 5432.
