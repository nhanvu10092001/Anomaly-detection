"""COCO person-keypoints JSON -> YOLO-pose labels (17 GT kpts, optionally + 17 teacher kpts)."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NUM_KPTS = 17


@dataclass
class Instance:
    ann_id: int
    bbox_xywh: np.ndarray  # (4,) pixels
    keypoints: np.ndarray  # (17, 3) pixels, v in {0, 1, 2}


@dataclass
class ImageRecord:
    image_id: int
    file_name: str
    width: int
    height: int
    instances: list[Instance] = field(default_factory=list)


def load_person_instances(ann_json: str | Path) -> dict[int, ImageRecord]:
    """Load person instances, dropping crowd, degenerate-bbox and keypoint-less annotations."""
    data = json.loads(Path(ann_json).read_text(encoding="utf-8"))
    records = {
        im["id"]: ImageRecord(im["id"], im["file_name"], int(im["width"]), int(im["height"]))
        for im in data["images"]
    }
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        bbox = np.asarray(ann["bbox"], dtype=np.float64)
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        kpts = np.asarray(ann["keypoints"], dtype=np.float64).reshape(NUM_KPTS, 3)
        if not (kpts[:, 2] > 0).any():
            continue
        rec = records.get(ann["image_id"])
        if rec is None:
            continue
        rec.instances.append(Instance(int(ann["id"]), bbox, kpts))
    out = {}
    for iid, rec in records.items():
        if rec.instances:
            rec.instances.sort(key=lambda i: i.ann_id)
            out[iid] = rec
    return out


def select_subset(records: dict[int, ImageRecord], n_images: int, seed: int) -> list[int]:
    ids = sorted(records)
    if n_images >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n_images))


def format_label_line(
    inst: Instance, width: int, height: int, teacher_kpts: np.ndarray | None = None
) -> str:
    x, y, w, h = inst.bbox_xywh
    x1, x2 = np.clip([x / width, (x + w) / width], 0.0, 1.0)
    y1, y2 = np.clip([y / height, (y + h) / height], 0.0, 1.0)
    vals = [0, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    parts = [f"{vals[0]:d}"] + [f"{v:.6f}" for v in vals[1:]]

    for kx, ky, kv in inst.keypoints:
        parts += [
            f"{float(np.clip(kx / width, 0.0, 1.0)):.6f}",
            f"{float(np.clip(ky / height, 0.0, 1.0)):.6f}",
            f"{int(kv)}",
        ]

    if teacher_kpts is not None:
        t = np.asarray(teacher_kpts, dtype=np.float64).reshape(NUM_KPTS, 3)
        # Ultralytics drops the WHOLE image if any label value is NaN or a keypoint score is < -0.01, so
        # non-finite coords are mapped into [0, 1] and scores clipped to [0, 1] (NaN / outside image -> 0).
        for tx, ty, ts in t:
            nx, ny = tx / width, ty / height
            inside = bool(0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0)  # False for NaN coords
            score = float(np.clip(ts, 0.0, 1.0)) if inside and np.isfinite(ts) else 0.0
            nx, ny = np.clip(np.nan_to_num([nx, ny], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            parts += [f"{nx:.6f}", f"{ny:.6f}", f"{score:.6f}"]
    return " ".join(parts)


def write_labels(
    records: dict[int, ImageRecord],
    image_ids: list[int],
    labels_dir: Path,
    teacher: dict[int, np.ndarray] | None = None,
) -> int:
    """Write <stem>.txt per image; remove stale Ultralytics caches. Returns instance count."""
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for c in labels_dir.glob("*.cache"):
        c.unlink()
    sibling = labels_dir.with_suffix(".cache")  # Ultralytics 8.4.180: labels/train2017.cache
    if sibling.exists():
        sibling.unlink()

    n = 0
    for iid in image_ids:
        rec = records[iid]
        lines = []
        for inst in rec.instances:
            if teacher is not None and inst.ann_id not in teacher:
                raise KeyError(f"teacher keypoints missing for ann_id {inst.ann_id}")
            t = teacher[inst.ann_id] if teacher is not None else None
            lines.append(format_label_line(inst, rec.width, rec.height, t))
        (labels_dir / f"{Path(rec.file_name).stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        n += len(lines)
    return n
