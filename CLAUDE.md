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
| `01b_cache_vitpose_teacher.py` | (GPU) Kiểm AP teacher ViTPose++-Huge trên val (dừng nếu < 0.75), cache keypoint teacher cho tập con train → `teacher_cache.npz` + `.meta.json` |
| `02_train_model1_pose.py` | Train KD bằng `PoseKDTrainer` (`--data` bắt buộc, `--no-kd` = E1, `--resume last.pt`, `--close-mosaic`, `--max-hours H` dừng sạch exit 75, last.pt resume được), export ONNX opset 14 → INT8 cạnh `best.pt`; chỉ copy vào `edge/assets/checkpoints/` khi có `--deploy`. `--export-only x.pt` chỉ export |
| `06_eval_model1_pose.py` | Đánh giá .pt/.onnx (pose/box mAP, latency CPU, size) → bảng markdown (`--data`, `--model NAME=path` lặp lại) |
| `03_prepare_dataset_model2.py` | Dùng Stage 1 để trích keypoints 10 Hz / cửa sổ 30 frame từ UR Fall & Le2i |
| `04_train_model2_anomaly.py` → `models/train_model2_pipeline.py` | Teacher Bi-GRU AE → distill Student 1D-CNN AE → prune L1 → INT8 |
| `05_train_model2_supervised_classifier.py` | Train + INT8 classifier mặc định |
| `visualize_dataset.py` | Trực quan dữ liệu, render video demo |

Kiến trúc mạng: `ml_pipeline/models/architectures/`. Báo cáo số liệu: `ml_pipeline/models/BENCHMARK_REPORT.md`, `QUANTIZATION_EVALUATION_REPORT.md`.

### Pose & Distill (Stage 1)

Spec: `docs/superpowers/specs/2026-10-17-stage1-pose-distillation-design.md`. Chạy trên Kaggle bằng `ml_pipeline/kaggle/stage1_distill.ipynb`.

- **Teacher:** ViTPose++-Huge (`usyd-community/vitpose-plus-huge`, COCO expert) chạy trên GT box, cache offline (`vitpose_teacher.py`, 01b).
- **Nhãn train 34 điểm:** 17 GT + 17 teacher (cột 3 = score teacher), nên flip/mosaic/affine của Ultralytics biến đổi teacher y như GT (`coco_pose_labels.py`). Nhãn val vẫn 17 điểm.
- **`PoseKDTrainer` (`kd_trainer.py`):** chỉ dataset train dùng `kd_kpt_shape` 34 + `flip_idx` nhân đôi; model/val/checkpoint giữ 17 điểm (`PoseModel` thường). Gắn criterion vào cả model và EMA sau `_setup_train` (cả khi resume).
- **`PoseKDLoss` (`yolo_distillation_loss.py`):** giữ nguyên `v8PoseLoss` trên nửa GT, cộng `kd_kpt` (OKS, trọng số = score teacher, bỏ điểm < τ=0.3) + `kd_vis` (BCE mềm theo score) trên các anchor dương của TAL. E1 = `--no-kd` (weight 0, cùng nhãn 34 điểm).
- Phụ thuộc API nội bộ Ultralytics: pin `ultralytics==8.4.180`. Cache nhãn là file anh em `labels/<split>.cache` (01 tự xóa khi ghi lại nhãn).
- Edge giả định model pose có **`imgsz=320` và 17 keypoints COCO** (`pose_imgsz` trong `edge/config.yaml`, `num_keypoints`, thứ tự `SKELETON_PAIRS`/`flip_idx`). Đổi imgsz hoặc layout keypoint thì phải sửa config và Stage 2. Train lại model pose sẽ làm phân bố keypoint thay đổi, nên cần chạy lại 03 → 05 để Stage 2 khớp với model pose mới.

## Lệnh thường dùng

Test ML: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests -q` (venv `.venv-ml`, Python 3.12, tạo bằng `uv`; requirements `ml_pipeline/requirements-model1.txt`; chạy offline, CPU). Lint duy nhất là ESLint của frontend.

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
# Stage 1: 01 (lần 1) → 01b (GPU) → 01 (lần 2, --teacher-cache) → 02 (E1 --no-kd, E2) → 06
PYTHONPATH=. python ml_pipeline/01_prepare_dataset_model1.py --ann-dir <annotations> --images-root <images> --out-root <out> --n-train 20000 --seed 0
PYTHONPATH=. python ml_pipeline/01b_cache_vitpose_teacher.py --ann <ann>/person_keypoints_train2017.json --images <images>/train2017 --subset-file <out>/train_subset_ids.txt --out teacher_cache.npz --eval-val-ann <ann>/person_keypoints_val2017.json --eval-val-images <images>/val2017
PYTHONPATH=. python ml_pipeline/01_prepare_dataset_model1.py --ann-dir <annotations> --images-root <images> --out-root <out> --n-train 20000 --seed 0 --teacher-cache teacher_cache.npz
PYTHONPATH=. python ml_pipeline/02_train_model1_pose.py --data <out>/coco-pose-kd.yaml --name e2_distill --epochs 30   # E1: --name e1_baseline --no-kd
PYTHONPATH=. python ml_pipeline/06_eval_model1_pose.py --data <out>/coco-pose-kd.yaml --model E2=ml_pipeline/data/runs/e2_distill/weights/best_int8.onnx --out stage1_eval.md
```

Cổng: frontend 3000, backend 8000 (`/docs`), Grafana 3001, Prometheus 9090, Kafka UI 8085, MinIO 9001, Postgres 5432.
