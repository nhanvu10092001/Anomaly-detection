# Stage 1 ViTPose-Huge Distillation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thay "distillation" giả của Stage 1 bằng KD thật từ ViTPose-Huge (cache offline) sang YOLOv8n-pose, kèm bộ thí nghiệm E0/E1/E2 công bằng và báo cáo số liệu thật.

**Architecture:** ViTPose-Huge chạy một lần trên Kaggle với bbox GT, lưu 17 keypoint `(x, y, score)` cho từng annotation. Nhãn train YOLO được ghi thành 34 keypoint (17 GT + 17 teacher), nên mosaic/flip/perspective biến đổi nhãn teacher y như GT. `PoseKDTrainer` cho train dataset dùng `kpt_shape [34,3]`, còn model và val vẫn là 17. `PoseKDLoss` tách hai nửa ra: nửa GT đi vào loss gốc, nửa teacher đi vào KD loss trên các anchor dương của TAL. E1 và E2 dùng chung file nhãn và trainer, chỉ khác `kd.weight`.

**Tech Stack:** Python 3.12, `ultralytics==8.4.180`, PyTorch, HuggingFace `transformers` (`VitPoseForPoseEstimation`), `pycocotools`, `onnxruntime` (quantize_dynamic), pytest, Kaggle Notebook (GPU T4/P100).

**Spec:** `docs/superpowers/specs/2026-10-17-stage1-pose-distillation-design.md`

## Global Constraints

- Branch: `feat/stage1-vitpose-distill`. Mọi commit kết thúc bằng `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `ultralytics==8.4.180` chốt cứng trong `ml_pipeline/requirements-model1.txt`. Phiên bản `transformers` được chốt ở Task 2 sau khi xác nhận có `VitPoseForPoseEstimation`.
- Student: `yolov8n-pose`, head **17 keypoint**, `imgsz=320`. Teacher: **ViTPose-Huge** train trên COCO (nếu chỉ có ViTPose++-Huge thì dùng và ghi rõ).
- Không tắt mosaic/augmentation. E1 và E2: cùng file nhãn, tập con, epoch, seed, optimizer, lr, augmentation, `deterministic=True`. Chỉ khác `kd.weight` (E1 = 0).
- Quantize: `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QInt8)`, export ONNX `opset=14, simplify=True, imgsz=320`.
- Không ghi đè `edge/assets/checkpoints/` trừ khi có cờ `--deploy`.
- Không import chéo `edge/` ↔ `backend/`. Code mới nằm trong `ml_pipeline/`.
- Mặc định KD: `weight=1.0`, `score_thresh=0.3`, `w_kpt=1.0`, `w_vis=1.0`. KD loss nhân thêm `hyp.pose` (kpt) và `hyp.kobj` (vis) giống loss gốc.
- Tập con mặc định `--n-train 20000`, `--seed 0`. Đánh giá trên toàn bộ val2017 ở `imgsz=320`, `rect=False` cho mọi model (.pt và .onnx), để FP32 và INT8 so được với nhau.
- Test chạy local trên CPU: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests -q` (Windows) / `.venv-ml/bin/python` (Linux).
- **Lệch so với spec (cần người dùng biết):** người có `num_keypoints=0` **bị bỏ** khỏi nhãn train, giống `ultralytics.data.converter.convert_coco`. Lý do: nếu giữ lại, loss `kobj` gốc sẽ dạy E1 rằng mọi keypoint của họ "không thấy". Khi đó E2 có lợi một phần chỉ nhờ sửa cái hại do chính ta thêm vào, và so sánh không còn công bằng. Phần "bonus" của spec §4.1 chuyển thành thí nghiệm phụ E3, chỉ làm nếu còn quota.

## Review Focus

1. **Tọa độ teacher nằm ngoài ảnh** (crop ViTPose bị pad ra ngoài khung): `verify_image_label` của Ultralytics loại **cả ảnh** nếu keypoint đã chuẩn hóa nằm ngoài [0, 1]. Phải clip xy về [0, 1] và đặt score = 0 cho điểm bị clip. Test ở Task 1.
2. **Validation trong lúc train** đưa vào batch 17 keypoint: criterion phải trả về đủ 7 key, với `kd_*` = 0, và không lỗi. Test ở Task 3 và smoke ở Task 4.
3. **`calculate_keypoints_loss` sửa `target_bboxes` tại chỗ** (`/= stride_tensor`): KD loss không được dùng lại tensor đã bị chia stride hai lần. Test cân bằng `weight=0` ở Task 3 bắt lỗi này.
4. **Cache nhãn `.cache` cũ của Ultralytics**: viết lại nhãn (17 → 34 điểm) mà còn file `labels/*.cache` cũ thì dataset đọc nhầm nhãn cũ. Script 01 phải xóa `*.cache` trong thư mục nhãn mỗi lần ghi. Test ở Task 5.
5. **Checkpoint/ONNX phải chạy được trên edge**: `best.pt` không chứa class tùy biến nào, `kpt_shape == [17, 3]`, ONNX output dạng `(1, 56, A)`. Test ở Task 4.

---

### Task 1: Chuyển COCO JSON → nhãn YOLO-pose 17/34 điểm + môi trường

**Files:**
- Create: `ml_pipeline/requirements-model1.txt`
- Create: `ml_pipeline/models/compression/coco_pose_labels.py`
- Create: `ml_pipeline/tests/__init__.py`, `ml_pipeline/tests/conftest.py`, `ml_pipeline/tests/test_coco_pose_labels.py`

**Interfaces:**
- Produces:
  - `@dataclass Instance(ann_id: int, bbox_xywh: np.ndarray /*(4,) pixel*/, keypoints: np.ndarray /*(17,3) pixel, v∈{0,1,2}*/)`
  - `@dataclass ImageRecord(image_id: int, file_name: str, width: int, height: int, instances: list[Instance])`
  - `load_person_instances(ann_json: str | Path) -> dict[int, ImageRecord]`: bỏ `iscrowd=1`, bỏ bbox w hoặc h ≤ 0, bỏ annotation không có keypoint nào có v>0; chỉ giữ ảnh có ≥ 1 instance; instance sắp theo `ann_id`.
  - `select_subset(records: dict[int, ImageRecord], n_images: int, seed: int) -> list[int]`: trả về image_id đã sort; `n_images ≥ len` thì trả tất cả.
  - `format_label_line(inst: Instance, width: int, height: int, teacher_kpts: np.ndarray | None = None) -> str`: `0 cx cy w h` (chuẩn hóa) + 17×`x y v` (GT, v giữ nguyên) + nếu có teacher: 17×`x y s`, trong đó xy được clip về [0, 1] và `s = 0` nếu điểm bị clip.
  - `write_labels(records, image_ids, labels_dir: Path, teacher: dict[int, np.ndarray] | None = None) -> int`: ghi `labels_dir/<stem>.txt`, xóa `labels_dir/*.cache`, trả về số instance; `teacher` khác None mà thiếu `ann_id` thì raise `KeyError`.
  - `conftest.py` fixture `tiny_coco(tmp_path) -> Path`: JSON với 3 ảnh: ảnh A có 2 người có keypoint + 1 người `num_keypoints=0`; ảnh B có 1 người `iscrowd=1`; ảnh C có 1 người có keypoint.

- [ ] **Step 1: Tạo venv và requirements**

`ml_pipeline/requirements-model1.txt`: `ultralytics==8.4.180`, `torch`, `torchvision`, `onnx`, `onnxruntime`, `onnxslim`, `pycocotools`, `transformers` (để trống version, chốt ở Task 2), `pytest`.
Run: `uv venv .venv-ml --python 3.12 && uv pip install --python .venv-ml -r ml_pipeline/requirements-model1.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu`
Expected: `.venv-ml/Scripts/python -c "import ultralytics; print(ultralytics.__version__)"` in ra `8.4.180`. Thêm `.venv-ml` vào `.gitignore` (đã có rule `.venv`, nhưng nó không khớp `.venv-ml`).

- [ ] **Step 2: Viết test fail**

```python
def test_load_filters_crowd_and_no_keypoint(tiny_coco):
    recs = load_person_instances(tiny_coco)
    assert sorted(recs) == [A_ID, C_ID]            # ảnh B chỉ có crowd → bỏ
    assert [i.ann_id for i in recs[A_ID].instances] == [11, 12]  # bỏ ann 13 (num_keypoints=0)

def test_select_subset_deterministic(tiny_coco):
    recs = load_person_instances(tiny_coco)
    assert select_subset(recs, 1, seed=0) == select_subset(recs, 1, seed=0)
    assert select_subset(recs, 99, seed=0) == sorted(recs)

def test_label_line_17_and_34(tiny_coco):
    rec = load_person_instances(tiny_coco)[A_ID]; inst = rec.instances[0]
    assert len(format_label_line(inst, rec.width, rec.height).split()) == 5 + 17 * 3
    t = np.concatenate([inst.keypoints[:, :2], np.full((17, 1), 0.9)], 1)
    assert len(format_label_line(inst, rec.width, rec.height, t).split()) == 5 + 34 * 3

def test_teacher_out_of_image_clipped_and_zeroed(tiny_coco):
    rec = load_person_instances(tiny_coco)[A_ID]; inst = rec.instances[0]
    t = np.tile([[-5.0, rec.height + 5.0, 0.9]], (17, 1))
    vals = np.array(format_label_line(inst, rec.width, rec.height, t).split()[5 + 51:], float).reshape(17, 3)
    assert (vals[:, :2] >= 0).all() and (vals[:, :2] <= 1).all() and (vals[:, 2] == 0).all()

def test_write_labels_removes_cache_and_requires_teacher(tiny_coco, tmp_path):
    recs = load_person_instances(tiny_coco); d = tmp_path / "labels"; d.mkdir()
    (d / "x.cache").write_text("stale")
    assert write_labels(recs, sorted(recs), d) == 3 and not (d / "x.cache").exists()
    with pytest.raises(KeyError):
        write_labels(recs, sorted(recs), d, teacher={11: np.zeros((17, 3))})
```

- [ ] **Step 3: Chạy test, xác nhận fail**

Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests/test_coco_pose_labels.py -q`
Expected: FAIL (`ModuleNotFoundError: ml_pipeline.models.compression.coco_pose_labels`)

- [ ] **Step 4: Implement `coco_pose_labels.py`** theo Interfaces. Đọc JSON bằng `json` (không cần pycocotools); chọn tập con bằng `random.Random(seed).sample(sorted(ids), n)`.

- [ ] **Step 5: Chạy test, xác nhận pass** (lệnh như Step 3). Expected: `5 passed`.

- [ ] **Step 6: Commit**

```bash
git add ml_pipeline/requirements-model1.txt ml_pipeline/models/compression/coco_pose_labels.py ml_pipeline/tests .gitignore
git commit -m "feat(ml): COCO person keypoints to 17/34-kpt YOLO labels"
```

---

### Task 2: ViTPose-Huge teacher: dự đoán, cache, đánh giá trên val

**Files:**
- Create: `ml_pipeline/models/compression/vitpose_teacher.py`
- Create: `ml_pipeline/01b_cache_vitpose_teacher.py`
- Test: `ml_pipeline/tests/test_vitpose_teacher.py`
- Modify: `ml_pipeline/requirements-model1.txt` (chốt version `transformers`)

**Interfaces:**
- Consumes: `ImageRecord`, `Instance`, `load_person_instances` (Task 1).
- Produces:
  - `class KeypointTeacher(Protocol): def predict(self, image: np.ndarray /*RGB HxWx3*/, boxes_xywh: np.ndarray /*(n,4)*/) -> np.ndarray /*(n,17,3) pixel x,y,score*/`
  - `class VitPoseTeacher(KeypointTeacher): __init__(self, model_id: str, device: str = "cuda", fp16: bool = True, batch_size: int = 64)`, dùng `AutoProcessor` + `VitPoseForPoseEstimation`, hậu xử lý bằng `processor.post_process_pose_estimation(outputs, boxes=...)`.
  - `build_teacher_cache(records: dict[int, ImageRecord], image_ids: list[int], images_dir: Path, teacher: KeypointTeacher, out_path: Path) -> int`: ghi `.npz` gồm `ann_ids (N,) int64`, `kpts (N,17,3) float32`; trả về N.
  - `load_teacher_cache(path: Path) -> dict[int, np.ndarray]`
  - `evaluate_teacher_on_val(ann_json: Path, images_dir: Path, teacher: KeypointTeacher, out_json: Path) -> float`: dự đoán trên bbox GT của mọi instance (cùng bộ lọc với Task 1), `score = mean(kpt score)`, chạy `COCOeval(iouType="keypoints")`, trả về AP.
  - CLI `01b_cache_vitpose_teacher.py --ann <person_keypoints_train2017.json> --images <dir> --subset-file <train_subset_ids.txt> --out <teacher_cache.npz> --model-id <id> [--eval-val-ann <json> --eval-val-images <dir>] [--batch-size 64]`

- [ ] **Step 1: Xác nhận checkpoint ViTPose-Huge** (chạy trên Kaggle hoặc local có mạng)

Run: `.venv-ml/Scripts/python -c "from huggingface_hub import list_models; print([m.id for m in list_models(author='usyd-community', search='vitpose')])"`
Expected: có một id Huge train trên COCO (vd `usyd-community/vitpose-huge-simple`; nếu không có thì dùng `vitpose-plus-huge`). Ghi id đó làm mặc định của `--model-id`, chốt `transformers==<version đang cài>` trong requirements, và xác nhận `model.config` dùng đúng thứ tự 17 keypoint COCO (`id2label` hoặc tài liệu model card).

- [ ] **Step 2: Viết test fail** (dùng teacher giả, không tải model)

```python
class EchoTeacher:  # trả về tâm bbox cho mọi keypoint, score 0.8
    def predict(self, image, boxes_xywh):
        c = boxes_xywh[:, :2] + boxes_xywh[:, 2:] / 2
        return np.concatenate([np.repeat(c[:, None], 17, 1), np.full((len(c), 17, 1), 0.8)], 2)

def test_cache_roundtrip(tiny_coco_with_images, tmp_path):
    ann, img_dir = tiny_coco_with_images
    recs = load_person_instances(ann)
    n = build_teacher_cache(recs, sorted(recs), img_dir, EchoTeacher(), tmp_path / "t.npz")
    cache = load_teacher_cache(tmp_path / "t.npz")
    assert n == 3 and sorted(cache) == [11, 12, 21] and cache[11].shape == (17, 3)

def test_eval_perfect_teacher_scores_one(tiny_coco_with_images, tmp_path):
    class GTTeacher: ...  # trả về keypoint GT của bbox tương ứng, score 1.0
    assert evaluate_teacher_on_val(ann, img_dir, GTTeacher(recs), tmp_path / "p.json") > 0.99
```
Thêm fixture `tiny_coco_with_images` vào `conftest.py` (ghi ảnh đen 64×48 bằng `cv2.imwrite` theo `file_name`).

- [ ] **Step 3: Chạy test, xác nhận fail.** Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests/test_vitpose_teacher.py -q`. Expected: FAIL (module chưa có).

- [ ] **Step 4: Implement** `vitpose_teacher.py` + CLI `01b`. Đọc ảnh bằng `cv2` rồi chuyển BGR→RGB. Gom các crop theo ảnh, mỗi lần chạy model tối đa `batch_size` crop. Hiện tiến độ bằng `tqdm`. Log số giây trên 1000 instance.

- [ ] **Step 5: Chạy test, xác nhận pass.** Expected: `2 passed`.

- [ ] **Step 6: Kiểm tra teacher thật (trên Kaggle, chạy trong Task 7)**: `--eval-val-*` phải in AP ≥ 0.75. Thấp hơn thì dừng lại, sửa tiền xử lý (định dạng bbox xywh, scale), không đi tiếp.

- [ ] **Step 7: Commit**

```bash
git add ml_pipeline/models/compression/vitpose_teacher.py ml_pipeline/01b_cache_vitpose_teacher.py ml_pipeline/tests ml_pipeline/requirements-model1.txt
git commit -m "feat(ml): ViTPose-Huge teacher cache and val evaluation"
```

---

### Task 3: `PoseKDLoss`: KD loss thật

**Files:**
- Rewrite: `ml_pipeline/models/compression/yolo_distillation_loss.py` (xóa `v8PoseDistillationLoss` và `enable_yolo_distillation`)
- Test: `ml_pipeline/tests/test_kd_loss.py`

**Interfaces:**
- Produces:
  - `@dataclass KDConfig(weight: float = 1.0, score_thresh: float = 0.3, w_kpt: float = 1.0, w_vis: float = 1.0)`
  - `class PoseKDLoss(v8PoseLoss): __init__(self, model, kd: KDConfig)`
  - `PoseKDLoss.loss(preds: dict, batch: dict) -> tuple[Tensor /*(7,) × batch_size*/, dict[str, Tensor]]`, key theo đúng thứ tự: `box_loss, pose_loss, kobj_loss, cls_loss, dfl_loss, kd_kpt, kd_vis`.
  - `PoseKDLoss.calculate_kd_loss(masks, target_gt_idx, teacher_kpts /*(B,M,17,3) pixel*/, stride_tensor, target_bboxes_px /*(B,A,4) pixel, chưa chia stride*/, pred_kpts /*(B,A,17,3) grid*/) -> tuple[Tensor, Tensor]`
- Hành vi:
  - `batch["keypoints"].shape[1] == 34` → nửa đầu là GT, nửa sau là teacher. `== 17` (val) hoặc `kd.weight == 0` → `kd_kpt = kd_vis = 0`.
  - Gán anchor (TAL) **một lần**, qua `get_assigned_targets_and_loss`. Loss GT gọi `calculate_keypoints_loss` trên `target_bboxes.clone()`.
  - `kd_kpt = hyp.pose · w_kpt · KeypointLoss(pred, teacher, mask = s·[s ≥ τ], area)`. `kd_vis = hyp.kobj · w_vis · BCEWithLogits(pred_vis, s)` trên các anchor dương. Cả hai nhân `kd.weight`. Tổng loss = sum của 7 phần × batch_size.

- [ ] **Step 1: Viết test fail.** Model dựng từ `PoseModel("yolov8n-pose.yaml", nc=1, data_kpt_shape=(17, 3))`, gán `model.args = get_cfg()`. Batch giả: 2 ảnh 320×320, 3 instance, keypoint chuẩn hóa ngẫu nhiên có seed.

```python
def test_keys_and_shape(model, batch34):
    loss, items = PoseKDLoss(model, KDConfig())(model(batch34["img"]), batch34)
    assert list(items) == ["box_loss","pose_loss","kobj_loss","cls_loss","dfl_loss","kd_kpt","kd_vis"]
    assert loss.shape == (7,) and items["kd_kpt"] > 0

def test_weight_zero_equals_v8poseloss(model, batch34):
    preds = model(batch34["img"])
    kd_loss, kd_items = PoseKDLoss(model, KDConfig(weight=0.0))(preds, batch34)
    gt_batch = {**batch34, "keypoints": batch34["keypoints"][:, :17]}
    ref_loss, _ = v8PoseLoss(model)(preds, gt_batch)
    torch.testing.assert_close(kd_loss[:5], ref_loss)
    assert kd_items["kd_kpt"] == 0 and kd_items["kd_vis"] == 0

def test_val_batch17_gives_zero_kd(model, batch34):
    b17 = {**batch34, "keypoints": batch34["keypoints"][:, :17]}
    _, items = PoseKDLoss(model, KDConfig())(model(b17["img"]), b17)
    assert items["kd_kpt"] == 0 and items["kd_vis"] == 0

def test_kd_kpt_zero_when_pred_matches_teacher():
    # gọi calculate_kd_loss với pred_kpts (grid) == teacher/stride tại anchor dương → kd_kpt == 0
    ...

def test_low_score_teacher_points_ignored(model, batch34):
    b = clone(batch34); b["keypoints"][:, 17:, 2] = 0.1   # < τ=0.3
    _, items = PoseKDLoss(model, KDConfig())(model(b["img"]), b)
    assert items["kd_kpt"] == 0

def test_gradient_flows_only_to_student(model, batch34):
    loss, _ = PoseKDLoss(model, KDConfig())(model(batch34["img"]), batch34)
    loss.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
```

- [ ] **Step 2: Chạy test, xác nhận fail.** Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests/test_kd_loss.py -q`. Expected: FAIL (`ImportError: PoseKDLoss`).

- [ ] **Step 3: Implement** theo Interfaces. Thân `loss` đi theo `v8PoseLoss.loss` (ultralytics 8.4.180, `utils/loss.py:702-737`), thêm nhánh KD. Nhãn teacher đưa về dạng pixel theo từng ảnh bằng `self._batch_keypoints` trên batch có `keypoints` là nửa teacher.

- [ ] **Step 4: Chạy test, xác nhận pass.** Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add ml_pipeline/models/compression/yolo_distillation_loss.py ml_pipeline/tests/test_kd_loss.py
git commit -m "feat(ml): real ViTPose KD loss on TAL-assigned anchors"
```

---

### Task 4: `PoseKDTrainer`: dataset 34 điểm, gắn criterion, checkpoint sạch

**Files:**
- Create: `ml_pipeline/models/compression/kd_trainer.py`
- Test: `ml_pipeline/tests/test_kd_trainer.py`
- Modify: `ml_pipeline/tests/conftest.py` (fixture `tiny_yolo_dataset`)

**Interfaces:**
- Consumes: `KDConfig`, `PoseKDLoss` (Task 3); `format_label_line`, `write_labels` (Task 1).
- Produces:
  - `kd_flip_idx(flip_idx: list[int]) -> list[int]`: trả về `flip_idx + [17 + i for i in flip_idx]`.
  - `class PoseKDTrainer(PoseTrainer): __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, kd: KDConfig | None = None)`
    - `build_dataset(img_path, mode="train", batch=None)`: nếu `mode == "train"` và `"kd_kpt_shape" in self.data` thì build trên bản sao `data` với `kpt_shape = data["kd_kpt_shape"]` và `flip_idx = kd_flip_idx(data["flip_idx"])`; còn lại giữ nguyên.
    - Gắn `PoseKDLoss(model, kd)` vào `model.criterion` **và** `self.ema.ema.criterion`, sau khi model đã lên device và có `args` (override `_setup_train`: gọi `super()._setup_train()` rồi gắn).
    - `plot_training_samples(batch, ni)`: vẽ với `keypoints[:, :17]`.
  - Data YAML có thêm key `kd_kpt_shape: [34, 3]`; `kpt_shape` vẫn là `[17, 3]`.
  - Fixture `tiny_yolo_dataset(tmp_path) -> Path` (đường dẫn data YAML): 4 ảnh train + 2 ảnh val 320×320 (nền nhiễu, vẽ hình người que), nhãn train 34 điểm với teacher = GT (score 1.0), nhãn val 17 điểm.

- [ ] **Step 1: Viết test fail**

```python
def test_kd_flip_idx():
    f = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    assert kd_flip_idx(f) == f + [17 + i for i in f]

@pytest.mark.parametrize("aug", [dict(fliplr=1.0, mosaic=0.0), dict(fliplr=0.5, mosaic=1.0, degrees=10)])
def test_teacher_kpts_follow_augmentation(tiny_yolo_dataset, aug):
    tr = PoseKDTrainer(overrides=dict(model="yolov8n-pose.yaml", data=str(tiny_yolo_dataset), imgsz=320, **aug))
    ds = tr.build_dataset(tr.data["train"], mode="train", batch=2)
    for i in range(len(ds)):
        k = ds[i]["keypoints"]                    # (n, 34, 3), teacher == GT trong fixture
        assert k.shape[1] == 34
        torch.testing.assert_close(k[:, :17, :2], k[:, 17:, :2])

def test_one_epoch_smoke_and_clean_checkpoint(tiny_yolo_dataset, tmp_path):
    tr = PoseKDTrainer(overrides=dict(model="yolov8n-pose.yaml", data=str(tiny_yolo_dataset), imgsz=320,
                                      epochs=1, batch=2, workers=0, device="cpu", project=str(tmp_path), name="s"),
                       kd=KDConfig())
    tr.train()
    csv = (tmp_path / "s" / "results.csv").read_text()
    assert "train/kd_kpt" in csv and "val/kd_kpt" in csv
    m = YOLO(tmp_path / "s" / "weights" / "last.pt")
    assert type(m.model).__name__ == "PoseModel" and list(m.model.kpt_shape) == [17, 3]
    assert getattr(m.model, "criterion", None) is None
    onnx = m.export(format="onnx", imgsz=320, opset=14, simplify=True)
    out = onnxruntime.InferenceSession(onnx).get_outputs()[0].shape
    assert out[1] == 56
```

- [ ] **Step 2: Chạy test, xác nhận fail.** Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests/test_kd_trainer.py -q`. Expected: FAIL (module chưa có).

- [ ] **Step 3: Implement `kd_trainer.py`** theo Interfaces. Khi cần đổi điểm gắn criterion, đối chiếu thứ tự khởi tạo trong `ultralytics/engine/trainer.py` (8.4.180): `_setup_train`, tạo EMA, `save_model` (dòng ~788 xóa `ema.criterion` trên bản snapshot).

- [ ] **Step 4: Chạy test, xác nhận pass.** Expected: `4 passed` (smoke train mất khoảng 1–3 phút trên CPU).

- [ ] **Step 5: Commit**

```bash
git add ml_pipeline/models/compression/kd_trainer.py ml_pipeline/tests
git commit -m "feat(ml): PoseKDTrainer with 34-kpt train labels and clean checkpoints"
```

---

### Task 5: Viết lại `01_prepare_dataset_model1.py` cho Kaggle

**Files:**
- Rewrite: `ml_pipeline/01_prepare_dataset_model1.py`
- Delete: `ml_pipeline/data/coco-pose-full.yaml` (đường dẫn `/home/si/...` hard-code; YAML giờ được sinh ra)
- Test: `ml_pipeline/tests/test_prepare_dataset.py`

**Interfaces:**
- Consumes: Task 1 (`load_person_instances`, `select_subset`, `write_labels`), Task 2 (`load_teacher_cache`).
- Produces: `prepare_coco_pose(ann_dir: Path, images_root: Path, out_root: Path, n_train: int = 20000, seed: int = 0, teacher_cache: Path | None = None, link_mode: Literal["symlink","copy"] = "symlink") -> Path` (trả về đường dẫn YAML). CLI có cờ tương ứng: `--ann-dir --images-root --out-root --n-train --seed --teacher-cache --link-mode`.
- Layout đầu ra:
  - `out_root/images/{train2017,val2017}`: symlink tới ảnh Kaggle (read-only), hoặc copy khi `link_mode="copy"`.
  - `out_root/labels/val2017/*.txt`: 17 điểm.
  - `out_root/train_subset_ids.txt` (image_id), `out_root/train_subset.txt` (đường dẫn ảnh dưới `out_root/images/train2017`), `out_root/val2017.txt`.
  - Khi có `teacher_cache`: `out_root/labels/train2017/*.txt` gồm 34 điểm, và YAML có `kd_kpt_shape: [34, 3]`.
  - `out_root/coco-pose-kd.yaml` gồm `path, train: train_subset.txt, val: val2017.txt, kpt_shape: [17, 3], flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], names: {0: person}` (+ `kd_kpt_shape`).
  - Lần chạy không có `teacher_cache` **không** ghi nhãn train (E1 và E2 đều dùng nhãn 34 điểm).
  - Tập con giữ nguyên nếu `train_subset_ids.txt` đã tồn tại và cùng seed/n (đọc lại file), để lần chạy thứ hai ra đúng các ảnh như lần đầu.

- [ ] **Step 1: Viết test fail** (fixture `tiny_coco_with_images`, `link_mode="copy"`). Thêm vào `conftest.py` hai helper: `make_kaggle_like_layout(tiny, tmp_path) -> (ann_dir, images_root)` (đổi tên JSON thành `person_keypoints_{train,val}2017.json`, dùng chung ảnh cho cả hai split) và `write_echo_cache(path, ids_text) -> Path` (chạy `build_teacher_cache` với `EchoTeacher`).

```python
def test_two_pass_prepare(tiny_coco_with_images, tmp_path):
    ann_dir, img_root = make_kaggle_like_layout(tiny_coco_with_images, tmp_path)
    y1 = prepare_coco_pose(ann_dir, img_root, tmp_path / "out", n_train=2, seed=0, link_mode="copy")
    d1 = yaml.safe_load(Path(y1).read_text())
    assert d1["kpt_shape"] == [17, 3] and "kd_kpt_shape" not in d1
    ids1 = (tmp_path / "out/train_subset_ids.txt").read_text()
    cache = write_echo_cache(tmp_path / "t.npz", ids1)          # helper dùng EchoTeacher (Task 2)
    (tmp_path / "out/labels/train2017").mkdir(parents=True, exist_ok=True)
    (tmp_path / "out/labels/train2017/train2017.cache").write_text("stale")
    y2 = prepare_coco_pose(ann_dir, img_root, tmp_path / "out", n_train=2, seed=0, teacher_cache=cache, link_mode="copy")
    assert yaml.safe_load(Path(y2).read_text())["kd_kpt_shape"] == [34, 3]
    assert (tmp_path / "out/train_subset_ids.txt").read_text() == ids1
    assert not (tmp_path / "out/labels/train2017/train2017.cache").exists()
    line = next((tmp_path / "out/labels/train2017").glob("*.txt")).read_text().splitlines()[0]
    assert len(line.split()) == 5 + 34 * 3
```

- [ ] **Step 2: Chạy test, xác nhận fail.** Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests/test_prepare_dataset.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement.** Thư mục annotation chứa `person_keypoints_train2017.json` và `person_keypoints_val2017.json`. Symlink theo từng file ảnh trong tập con (không symlink cả thư mục), để Ultralytics không quét toàn bộ 118k ảnh.

- [ ] **Step 4: Chạy test, xác nhận pass.** Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add -A ml_pipeline/01_prepare_dataset_model1.py ml_pipeline/data/coco-pose-full.yaml ml_pipeline/tests
git commit -m "feat(ml): Kaggle-ready COCO-Pose subset prep with teacher label merge"
```

---

### Task 6: Script train `02` và script đánh giá `06`

**Files:**
- Rewrite: `ml_pipeline/02_train_model1_pose.py`
- Create: `ml_pipeline/06_eval_model1_pose.py`
- Test: `ml_pipeline/tests/test_train_eval_scripts.py`

**Interfaces:**
- Consumes: `PoseKDTrainer`, `KDConfig` (Task 3–4); YAML (Task 5).
- Produces:
  - `train_and_compress_model1(data_yaml: str, model: str = "yolov8n-pose.pt", epochs: int = 30, batch: int = 64, imgsz: int = 320, seed: int = 0, name: str = "e2_distill", kd: KDConfig = KDConfig(), project: str = "ml_pipeline/data/runs", workers: int = 4, deploy: bool = False, checkpoints_dir: str = "edge/assets/checkpoints", **train_overrides) -> dict[str, str]`: trả về `{"best_pt", "onnx", "int8"}`. Gọi `YOLO(model).train(trainer=functools.partial(PoseKDTrainer, kd=kd), data=..., deterministic=True, optimizer="AdamW", lr0=0.002, ...)`, export ONNX rồi quantize trong thư mục run. Chỉ copy vào `checkpoints_dir` khi `deploy=True`.
  - CLI `02`: `--data --model --epochs --batch --imgsz --seed --name --kd-weight 1.0 --kd-score-thresh 0.3 --no-kd (= kd-weight 0) --workers --fraction --deploy`.
  - `evaluate_pose_model(model_path: str, data_yaml: str, imgsz: int = 320, latency_iters: int = 100) -> dict[str, float]`: key `pose_map50, pose_map, box_map50, latency_ms_cpu, size_mb`. Gọi `YOLO(model_path, task="pose").val(data=..., imgsz=imgsz, rect=False, batch=1 if onnx else 16, device="cpu" if onnx else None)`. Latency = trung vị của `latency_iters` lần predict trên một ảnh val, CPU, `imgsz`.
  - `write_markdown_table(rows: dict[str, dict[str, float]], out_path: Path) -> None`
  - CLI `06`: `--data --model NAME=PATH (lặp lại được) --out ml_pipeline/models/stage1_eval.md --imgsz 320`.

- [ ] **Step 1: Viết test fail.** Thêm fixture `trained_tiny_run` với `scope="module"` vào `conftest.py`: gọi `train_and_compress_model1` một lần trên `tiny_yolo_dataset` (epochs=1, cpu) và trả về dict kết quả.

```python
def test_train_no_deploy_keeps_edge_untouched(tiny_yolo_dataset, tmp_path):
    edge = tmp_path / "edge_ckpt"; edge.mkdir()
    out = train_and_compress_model1(str(tiny_yolo_dataset), model="yolov8n-pose.yaml", epochs=1, batch=2,
                                    workers=0, device="cpu", project=str(tmp_path), name="t",
                                    checkpoints_dir=str(edge))
    assert Path(out["int8"]).exists() and list(edge.iterdir()) == []

def test_eval_returns_metrics_for_pt_and_onnx(trained_tiny_run, tiny_yolo_dataset):
    for p in (trained_tiny_run["best_pt"], trained_tiny_run["int8"]):
        r = evaluate_pose_model(p, str(tiny_yolo_dataset), latency_iters=3)
        assert set(r) == {"pose_map50", "pose_map", "box_map50", "latency_ms_cpu", "size_mb"}

def test_no_kd_flag_sets_weight_zero():
    assert parse_args(["--data", "x.yaml", "--no-kd"]).kd_weight == 0.0
```

- [ ] **Step 2: Chạy test, xác nhận fail.** Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests/test_train_eval_scripts.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement** cả hai script. Bỏ tên run cũ `vitpose_cached_distill` và import `enable_yolo_distillation`.

- [ ] **Step 4: Chạy toàn bộ test.** Run: `PYTHONPATH=. .venv-ml/Scripts/python -m pytest ml_pipeline/tests -q`. Expected: tất cả pass.

- [ ] **Step 5: Commit**

```bash
git add ml_pipeline/02_train_model1_pose.py ml_pipeline/06_eval_model1_pose.py ml_pipeline/tests
git commit -m "feat(ml): KD-aware Stage 1 training and FP32/INT8 evaluation scripts"
```

---

### Task 7: Notebook Kaggle và chạy thí nghiệm

**Files:**
- Create: `ml_pipeline/kaggle/stage1_distill.ipynb`

**Interfaces:**
- Consumes: CLI của 01, 01b, 02, 06.
- Notebook cần Kaggle **GPU T4×1 hoặc P100, bật Internet**, gắn dataset COCO 2017 có `annotations/person_keypoints_*.json` và ảnh `train2017/`, `val2017/`. Đường dẫn khai báo ở cell đầu dưới dạng biến `COCO_ROOT`.

Các cell, mỗi cell in thời gian chạy:
1. `git clone -b feat/stage1-vitpose-distill <repo>` + `pip install -r ml_pipeline/requirements-model1.txt`, in version của ultralytics/transformers/torch/GPU.
2. `01 --n-train 20000 --seed 0` (lần 1).
3. `01b --eval-val-*` → in AP của teacher (cổng chặn: phải ≥ 0.75), rồi cache cho tập con.
4. `01 --teacher-cache ...` (lần 2).
5. Chạy thử đo tốc độ: `02 --name pilot --epochs 1` → ước lượng thời gian cho mỗi epoch. Chọn `EPOCHS` sao cho mỗi lần chạy < 10 giờ.
6. `06` cho Edge hiện tại + E0 (`yolov8n-pose.pt`).
7. E1: `02 --no-kd --name e1_baseline --epochs $EPOCHS` (một phiên riêng nếu cần; lưu `runs/` vào Kaggle Output).
8. E2: `02 --name e2_distill --epochs $EPOCHS` (phiên riêng).
9. `06` cho E1/E2 ở FP32 + INT8 → `stage1_eval.md`, tải `results.csv` của cả hai run.

- [ ] **Step 1: Viết notebook** theo đúng thứ tự các cell trên. Mỗi cell resume được: bỏ qua bước nếu đầu ra đã có trong `/kaggle/working`.
- [ ] **Step 2: Kiểm tra local:** `.venv-ml/Scripts/python -c "import nbformat; nbformat.validate(nbformat.read('ml_pipeline/kaggle/stage1_distill.ipynb', 4))"` → không lỗi.
- [ ] **Step 3: Commit** (`git commit -m "feat(ml): Kaggle notebook for Stage 1 distillation experiments"`).
- [ ] **Step 4: Người dùng chạy trên Kaggle** cell 1–6, gửi lại log: AP của teacher, thời gian mỗi epoch, số liệu Edge và E0. Nếu AP teacher < 0.75 thì quay lại Task 2 Step 6.
- [ ] **Step 5: Người dùng chạy E1 và E2** (cell 7–9), gửi về `stage1_eval.md` và hai file `results.csv`.

---

### Task 8: Báo cáo, sửa tài liệu, deploy nếu thắng

**Files:**
- Create: `ml_pipeline/models/STAGE1_DISTILL_REPORT.md`
- Modify: `README.md` (mục 2 và 3: các câu về distill Stage 1), `ml_pipeline/models/BENCHMARK_REPORT.md` (Stage 1), `CLAUDE.md` (mục "Pose & Distill" và bảng ML pipeline)
- Modify (có điều kiện): `edge/assets/checkpoints/yolov8n-pose_int8.onnx`

- [ ] **Step 1: Viết báo cáo** từ `stage1_eval.md` + `results.csv`: bảng T/Edge/E0/E1/E2 (FP32 + INT8), cấu hình (n_train, seed, epochs, KD config, checkpoint ViTPose, các version), đường cong `kd_kpt`, và kết luận theo tiêu chí "thắng" của spec §5 cùng ngưỡng nhiễu 0.3 điểm mAP. Ghi rõ người `num_keypoints=0` bị bỏ.
- [ ] **Step 2: Sửa README/BENCHMARK** cho khớp thực tế: teacher là ViTPose-Huge cache offline với bbox GT; số liệu lấy từ báo cáo mới; bỏ các con số chưa đo lại. Cập nhật CLAUDE.md: KD giờ là thật, cách chạy 01 → 01b → 01 → 02 → 06, venv `.venv-ml`, chạy test bằng `pytest ml_pipeline/tests`.
- [ ] **Step 3: Nếu E2-INT8 thắng:** chạy `02 ... --deploy` (hoặc copy file int8 của E2) vào `edge/assets/checkpoints/yolov8n-pose_int8.onnx`, rồi kiểm tra edge:
  Run: `cd edge && python -c "from engine.pose_detector import PoseDetector; import cv2, numpy as np; d=PoseDetector('assets/checkpoints/yolov8n-pose_int8.onnx',0.35,'cpu',320); print(d.detect_multi(np.zeros((480,640,3),np.uint8)))"`
  Expected: in ra `([], <latency>)` không lỗi; với một ảnh có người thì có detection gồm 17 keypoint. Nếu không thắng: không thay file, ghi lý do vào báo cáo.
- [ ] **Step 4: Ghi chú cho người phụ trách Stage 2** trong báo cáo: model pose đổi thì cần chạy lại 03 → 05.
- [ ] **Step 5: Commit, rồi hỏi người dùng trước khi push và mở PR vào `nhanvu10092001/aiot`.**

```bash
git add ml_pipeline/models/STAGE1_DISTILL_REPORT.md README.md ml_pipeline/models/BENCHMARK_REPORT.md CLAUDE.md edge/assets/checkpoints/yolov8n-pose_int8.onnx
git commit -m "docs(ml): Stage 1 ViTPose distillation report and doc corrections"
```

---

## Thí nghiệm phụ (chỉ khi còn quota): E3

E3: giống E2, nhưng giữ cả người `num_keypoints=0`, chỉ có nhãn teacher. Cần một cờ `--keep-unlabeled` cho `01`/`load_person_instances` và mask loss pose/kobj gốc cho các instance không có keypoint GT. Lên plan riêng nếu làm.
