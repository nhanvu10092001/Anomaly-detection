import numpy as np

from ml_pipeline.models.compression.coco_pose_labels import load_person_instances
from ml_pipeline.models.compression.vitpose_teacher import (
    build_teacher_cache,
    evaluate_teacher_on_val,
    load_teacher_cache,
)


class EchoTeacher:
    """Returns the bbox centre for every keypoint, score 0.8."""

    def predict(self, image, boxes_xywh):
        c = boxes_xywh[:, :2] + boxes_xywh[:, 2:] / 2
        return np.concatenate(
            [np.repeat(c[:, None], 17, 1), np.full((len(c), 17, 1), 0.8)], 2
        ).astype(np.float32)


class GTTeacher:
    """Looks up GT keypoints by bbox; score 1.0. Fails loudly on unknown boxes."""

    def __init__(self, records):
        self.by_bbox = {
            tuple(np.round(i.bbox_xywh, 3)): i.keypoints
            for r in records.values()
            for i in r.instances
        }
        self.calls = 0

    def predict(self, image, boxes_xywh):
        self.calls += len(boxes_xywh)
        out = np.zeros((len(boxes_xywh), 17, 3), np.float32)
        for k, b in enumerate(boxes_xywh):
            out[k, :, :2] = self.by_bbox[tuple(np.round(b, 3))][:, :2]
            out[k, :, 2] = 1.0
        return out


def test_cache_roundtrip(tiny_coco_with_images, tmp_path):
    ann, img_dir = tiny_coco_with_images
    recs = load_person_instances(ann)
    n = build_teacher_cache(recs, sorted(recs), img_dir, EchoTeacher(), tmp_path / "t.npz")
    cache = load_teacher_cache(tmp_path / "t.npz")
    assert n == 3 and sorted(cache) == [11, 12, 21] and cache[11].shape == (17, 3)
    assert cache[11].dtype == np.float32


def test_eval_perfect_teacher_scores_one(tiny_coco_with_images, tmp_path):
    ann, img_dir = tiny_coco_with_images
    recs = load_person_instances(ann)
    teacher = GTTeacher(recs)
    ap = evaluate_teacher_on_val(ann, img_dir, teacher, tmp_path / "p.json")
    assert ap > 0.99
    assert teacher.calls == 3  # crowd / keypoint-less annotations are not predicted
