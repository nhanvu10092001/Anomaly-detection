import numpy as np

from ml_pipeline.models.compression.coco_pose_labels import load_person_instances
from ml_pipeline.tests.conftest import EchoTeacher
from ml_pipeline.models.compression.vitpose_teacher import (
    build_teacher_cache,
    evaluate_teacher_on_val,
    load_teacher_cache,
)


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


class NaNTeacher(EchoTeacher):
    def predict(self, image, boxes_xywh):
        out = super().predict(image, boxes_xywh)
        out[:, 0, 0] = np.nan  # one non-finite keypoint per instance
        return out


def test_build_cache_reports_nonfinite_predictions(tiny_coco_with_images, tmp_path, capsys):
    ann, img_dir = tiny_coco_with_images
    recs = load_person_instances(ann)
    build_teacher_cache(recs, sorted(recs), img_dir, NaNTeacher(), tmp_path / "t.npz")
    assert "3 non-finite keypoint predictions" in capsys.readouterr().out


def _run_01b(monkeypatch, tiny_coco_with_images, tmp_path, val_ap=None):
    import json

    import transformers

    from ml_pipeline.tests.script_loader import load_script

    ann, img_dir = tiny_coco_with_images
    mod = load_script("01b_cache_vitpose_teacher.py")
    monkeypatch.setattr(mod, "VitPoseTeacher", lambda *a, **k: EchoTeacher())
    argv = ["--ann", str(ann), "--images", str(img_dir), "--out", str(tmp_path / "teacher_cache.npz"),
            "--subset-file", str(tmp_path / "ids.txt"), "--model-id", "some/model", "--device", "cpu"]
    (tmp_path / "ids.txt").write_text("1\n3\n")
    if val_ap is not None:
        monkeypatch.setattr(mod, "evaluate_teacher_on_val", lambda *a, **k: val_ap)
        argv += ["--eval-val-ann", str(ann), "--eval-val-images", str(img_dir)]
    mod.main(argv)
    meta = json.loads((tmp_path / "teacher_cache.npz.meta.json").read_text())
    assert meta["model_id"] == "some/model" and meta["transformers_version"] == transformers.__version__
    return meta


def test_01b_meta_always_has_model_id_and_version(monkeypatch, tiny_coco_with_images, tmp_path):
    meta = _run_01b(monkeypatch, tiny_coco_with_images, tmp_path)
    assert meta["n_instances"] == 3 and "val_ap" not in meta


def test_01b_meta_records_val_ap(monkeypatch, tiny_coco_with_images, tmp_path):
    meta = _run_01b(monkeypatch, tiny_coco_with_images, tmp_path, val_ap=0.8123)
    assert meta["val_ap"] == 0.8123 and meta["n_instances"] == 3
