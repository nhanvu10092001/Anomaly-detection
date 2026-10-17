import json
from pathlib import Path

import cv2
import numpy as np
import pytest

A_ID, B_ID, C_ID = 1, 2, 3
W, H = 64, 48


def _kpts(x0, y0):
    """17 keypoints inside the 64x48 image, all labelled visible (v=2)."""
    out = []
    for i in range(17):
        out += [x0 + (i % 4) * 3 + 0.5, y0 + (i // 4) * 4 + 0.5, 2]
    return out


def _ann(ann_id, image_id, bbox, kpts, num_kpts, iscrowd=0):
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": 1,
        "iscrowd": iscrowd,
        "bbox": bbox,
        "area": bbox[2] * bbox[3],
        "keypoints": kpts,
        "num_keypoints": num_kpts,
    }


@pytest.fixture
def tiny_coco(tmp_path):
    data = {
        "images": [
            {"id": i, "file_name": f"{i:012d}.jpg", "width": W, "height": H}
            for i in (A_ID, B_ID, C_ID)
        ],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            _ann(12, A_ID, [30, 5, 25, 30], _kpts(30, 6), 17),
            _ann(11, A_ID, [2, 4, 20, 36], _kpts(3, 5), 17),
            _ann(13, A_ID, [50, 40, 10, 6], [0] * 51, 0),
            _ann(14, B_ID, [5, 5, 40, 40], _kpts(6, 6), 17, iscrowd=1),
            _ann(21, C_ID, [10, 8, 30, 30], _kpts(11, 9), 17),
        ],
    }
    p = tmp_path / "person_keypoints_tiny.json"
    p.write_text(json.dumps(data))
    return p


@pytest.fixture
def tiny_coco_with_images(tiny_coco, tmp_path):
    """(ann_json, images_dir) with black 64x48 images written for every listed image."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for im in json.loads(tiny_coco.read_text())["images"]:
        cv2.imwrite(str(img_dir / im["file_name"]), np.zeros((H, W, 3), np.uint8))
    return tiny_coco, img_dir


class EchoTeacher:
    """Returns the bbox centre for every keypoint, score 0.8."""

    def predict(self, image, boxes_xywh):
        c = boxes_xywh[:, :2] + boxes_xywh[:, 2:] / 2
        return np.concatenate(
            [np.repeat(c[:, None], 17, 1), np.full((len(c), 17, 1), 0.8)], 2
        ).astype(np.float32)


def make_kaggle_like_layout(tiny, tmp_path):
    """(ann_dir, images_root) mimicking Kaggle COCO: annotations/ + images/{train2017,val2017}.

    The same tiny JSON/images serve as both splits.
    """
    import shutil

    ann_json, img_dir = tiny
    ann_dir = tmp_path / "kaggle_ann"
    ann_dir.mkdir()
    for split in ("train2017", "val2017"):
        shutil.copy(ann_json, ann_dir / f"person_keypoints_{split}.json")
    images_root = tmp_path / "kaggle_images"
    for split in ("train2017", "val2017"):
        shutil.copytree(img_dir, images_root / split)
    return ann_dir, images_root


def write_echo_cache(path, ids_text):
    """Teacher cache for the image ids listed (one per line) in ids_text, using EchoTeacher."""
    from ml_pipeline.models.compression.coco_pose_labels import load_person_instances
    from ml_pipeline.models.compression.vitpose_teacher import build_teacher_cache

    path = Path(path)
    ann_json = path.parent / "kaggle_ann" / "person_keypoints_train2017.json"
    img_dir = path.parent / "kaggle_images" / "train2017"
    recs = load_person_instances(ann_json)
    ids = [int(t) for t in ids_text.split()]
    build_teacher_cache(recs, ids, img_dir, EchoTeacher(), path)
    return path


# ---------------------------------------------------------------------------------------------------------------
# Tiny YOLO-pose dataset (Ultralytics layout) for PoseKDTrainer tests.
# ---------------------------------------------------------------------------------------------------------------
COCO_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
YOLO_IMG = 320
# Stick-figure template (x, y) in units of person height, COCO keypoint order (left = person's left).
_STICK = np.array(
    [
        [0.00, -0.45], [0.03, -0.47], [-0.03, -0.47], [0.06, -0.45], [-0.06, -0.45],  # nose, eyes, ears
        [0.12, -0.30], [-0.12, -0.30], [0.18, -0.10], [-0.18, -0.10], [0.20, 0.05], [-0.20, 0.05],  # arms
        [0.08, 0.05], [-0.08, 0.05], [0.09, 0.25], [-0.09, 0.25], [0.10, 0.45], [-0.10, 0.45],  # legs
    ]
)
_BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def _stick_person(rng, ann_id):
    from ml_pipeline.models.compression.coco_pose_labels import Instance

    h = rng.uniform(120, 200)
    cx = rng.uniform(0.25 * h + 5, YOLO_IMG - 0.25 * h - 5)
    cy = rng.uniform(0.5 * h + 5, YOLO_IMG - 0.5 * h - 5)
    xy = _STICK * h + [cx, cy]
    kpts = np.concatenate([xy, np.full((17, 1), 2.0)], axis=1)
    x0, y0 = xy.min(0) - 6
    x1, y1 = xy.max(0) + 6
    return Instance(ann_id, np.array([x0, y0, x1 - x0, y1 - y0]), kpts)


def _draw_person(img, inst):
    pts = inst.keypoints[:, :2].round().astype(int)
    for a, b in _BONES:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 3)
    cv2.circle(img, tuple(pts[0]), 10, (255, 255, 255), 2)


def build_tiny_yolo_dataset(base):
    """data YAML path: 4 train + 2 val noisy 320x320 images with stick figures.

    Train labels carry 34 keypoints (17 GT + 17 teacher == GT, score 1.0); val labels carry 17.
    """
    import yaml

    from ml_pipeline.models.compression.coco_pose_labels import format_label_line

    rng = np.random.default_rng(0)
    root = Path(base) / "yolo_ds"
    ann_id = 0
    for split, n_img in (("train", 4), ("val", 2)):
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for i in range(n_img):
            img = rng.integers(0, 120, (YOLO_IMG, YOLO_IMG, 3), dtype=np.uint8)
            lines = []
            for _ in range(int(rng.integers(1, 3))):
                ann_id += 1
                inst = _stick_person(rng, ann_id)
                _draw_person(img, inst)
                teacher = None
                if split == "train":
                    teacher = np.concatenate([inst.keypoints[:, :2], np.ones((17, 1))], axis=1)
                lines.append(format_label_line(inst, YOLO_IMG, YOLO_IMG, teacher))
            stem = f"{split}_{i:03d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [17, 3],
        "kd_kpt_shape": [34, 3],
        "flip_idx": COCO_FLIP_IDX,
        "names": {0: "person"},
    }
    p = root / "data.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


@pytest.fixture
def tiny_yolo_dataset(tmp_path):
    return build_tiny_yolo_dataset(tmp_path)


@pytest.fixture(scope="module")
def tiny_yolo_dataset_module(tmp_path_factory):
    return build_tiny_yolo_dataset(tmp_path_factory.mktemp("tiny_module"))


@pytest.fixture(scope="module")
def trained_tiny_run(tiny_yolo_dataset_module, tmp_path_factory):
    """One 1-epoch CPU run of train_and_compress_model1 on the tiny dataset; returns its result dict."""
    from ml_pipeline.tests.script_loader import load_script

    train = load_script("02_train_model1_pose.py")
    return train.train_and_compress_model1(
        str(tiny_yolo_dataset_module), model="yolov8n-pose.yaml", epochs=1, batch=2, workers=0, device="cpu",
        plots=False, project=str(tmp_path_factory.mktemp("runs")), name="tiny",
        checkpoints_dir=str(tmp_path_factory.mktemp("edge_unused")),
    )
