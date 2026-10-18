"""ViTPose-Huge teacher: predict keypoints on GT boxes, cache them, and sanity-check val AP."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ml_pipeline.models.compression.coco_pose_labels import ImageRecord, load_person_instances

# No COCO-only "vitpose-huge" exists under usyd-community; ViTPose++-Huge (MoE, COCO = dataset 0) is the Huge option.
DEFAULT_MODEL_ID = "usyd-community/vitpose-plus-huge"


class KeypointTeacher(Protocol):
    def predict(self, image: np.ndarray, boxes_xywh: np.ndarray) -> np.ndarray:
        """image: RGB HxWx3 uint8; boxes_xywh: (n,4) pixels -> (n,17,3) pixel x, y, score."""
        ...


class VitPoseTeacher:
    """HF ViTPose wrapper. Boxes are COCO xywh in original-image pixels; output is in the same space."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda",
                 fp16: bool = True, batch_size: int = 64):
        import torch
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.dtype = torch.float16 if (fp16 and device != "cpu") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = (
            VitPoseForPoseEstimation.from_pretrained(model_id, dtype=self.dtype)
            .to(device)
            .eval()
        )
        # ViTPose++ is a mixture-of-experts model; dataset 0 is COCO.
        self.use_dataset_index = getattr(self.model.config.backbone_config, "num_experts", 1) > 1

    def predict(self, image: np.ndarray, boxes_xywh: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes_xywh, dtype=np.float32).reshape(-1, 4)
        out = np.zeros((len(boxes), 17, 3), np.float32)
        for s in range(0, len(boxes), self.batch_size):
            chunk = boxes[s : s + self.batch_size]
            inputs = self.processor(image, boxes=[chunk], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device, self.dtype)
            kwargs = {}
            if self.use_dataset_index:
                kwargs["dataset_index"] = self.torch.zeros(
                    len(chunk), dtype=self.torch.long, device=self.device
                )
            with self.torch.no_grad():
                outputs = self.model(pixel_values=pixel_values, **kwargs)
            outputs.heatmaps = outputs.heatmaps.float()
            res = self.processor.post_process_pose_estimation(outputs, boxes=[chunk])[0]
            for k, r in enumerate(res):
                out[s + k, :, :2] = r["keypoints"].cpu().numpy()
                out[s + k, :, 2] = r["scores"].cpu().numpy()
        return out


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _progress(it, **kw):
    try:
        from tqdm import tqdm

        return tqdm(it, **kw)
    except ImportError:  # pragma: no cover
        return it


def _predict_image(teacher: KeypointTeacher, rec: ImageRecord, images_dir: Path) -> np.ndarray:
    image = _read_rgb(images_dir / rec.file_name)
    boxes = np.stack([i.bbox_xywh for i in rec.instances]).astype(np.float32)
    pred = np.asarray(teacher.predict(image, boxes), dtype=np.float32)
    if pred.shape != (len(boxes), 17, 3):
        raise ValueError(f"teacher returned {pred.shape}, expected {(len(boxes), 17, 3)}")
    return pred


def build_teacher_cache(records: dict[int, ImageRecord], image_ids: list[int],
                        images_dir: Path, teacher: KeypointTeacher, out_path: Path) -> int:
    """Predict on every GT instance of the given images; save ann_ids (N,) and kpts (N,17,3)."""
    images_dir, out_path = Path(images_dir), Path(out_path)
    ann_ids: list[int] = []
    kpts: list[np.ndarray] = []
    t0 = time.time()
    for iid in _progress(image_ids, desc="teacher"):
        rec = records[iid]
        if not rec.instances:
            continue
        kpts.append(_predict_image(teacher, rec, images_dir))
        ann_ids += [i.ann_id for i in rec.instances]
    n = len(ann_ids)
    if n:
        print(f"teacher: {n} instances, {(time.time() - t0) / n * 1000:.1f} s per 1000 instances")
        bad = int((~np.isfinite(np.concatenate(kpts))).any(-1).sum())
        if bad:
            print(f"teacher: WARNING {bad} non-finite keypoint predictions (written as score 0 in labels)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        ann_ids=np.asarray(ann_ids, dtype=np.int64),
        kpts=np.concatenate(kpts).astype(np.float32) if kpts else np.zeros((0, 17, 3), np.float32),
    )
    return n


def load_teacher_cache(path: Path) -> dict[int, np.ndarray]:
    with np.load(Path(path)) as z:
        return {int(a): k for a, k in zip(z["ann_ids"], z["kpts"])}


def evaluate_teacher_on_val(ann_json: Path, images_dir: Path,
                            teacher: KeypointTeacher, out_json: Path) -> float:
    """Teacher on GT boxes -> COCO keypoint AP (score = mean keypoint score)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images_dir, out_json = Path(images_dir), Path(out_json)
    records = load_person_instances(ann_json)
    results = []
    for iid in _progress(sorted(records), desc="eval"):
        rec = records[iid]
        pred = _predict_image(teacher, rec, images_dir)
        for inst, kp in zip(rec.instances, pred):
            flat = np.concatenate([kp[:, :2], np.ones((17, 1), np.float32)], 1).reshape(-1)
            results.append({
                "image_id": int(iid),
                "category_id": 1,
                "keypoints": [float(v) for v in flat],
                "score": float(kp[:, 2].mean()),
            })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results))
    if not results:
        return 0.0
    gt = COCO(str(ann_json))
    dt = gt.loadRes(str(out_json))
    ev = COCOeval(gt, dt, iouType="keypoints")
    ev.params.imgIds = sorted(records)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return float(ev.stats[0])
