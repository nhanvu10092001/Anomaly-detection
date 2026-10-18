"""Tests for PoseKDTrainer: 34-kpt train labels, KD criterion attachment, edge-compatible checkpoints."""

import random

import numpy as np
import onnxruntime
import pytest
import torch
from ultralytics import YOLO

from ml_pipeline.models.compression.kd_trainer import PoseKDTrainer, kd_flip_idx
from ml_pipeline.models.compression.yolo_distillation_loss import KDConfig
from ml_pipeline.tests.conftest import COCO_FLIP_IDX, YOLO_IMG


def test_kd_flip_idx():
    f = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    assert kd_flip_idx(f) == f + [17 + i for i in f]


@pytest.mark.parametrize("aug", [dict(fliplr=1.0, mosaic=0.0), dict(fliplr=0.5, mosaic=1.0, degrees=10)])
def test_teacher_kpts_follow_augmentation(tiny_yolo_dataset, aug):
    tr = PoseKDTrainer(overrides=dict(model="yolov8n-pose.yaml", data=str(tiny_yolo_dataset), imgsz=320, **aug))
    ds = tr.build_dataset(tr.data["train"], mode="train", batch=2)
    assert tr.data["kpt_shape"] == [17, 3]  # head / val keep 17 keypoints
    for i in range(len(ds)):
        k = ds[i]["keypoints"]  # (n, 34, 3), teacher == GT in the fixture
        assert k.shape[1] == 34
        torch.testing.assert_close(k[:, :17, :2], k[:, 17:, :2])


def test_one_epoch_smoke_and_clean_checkpoint(tiny_yolo_dataset, tmp_path):
    tr = PoseKDTrainer(
        overrides=dict(
            model="yolov8n-pose.yaml",
            data=str(tiny_yolo_dataset),
            imgsz=320,
            epochs=1,
            batch=2,
            workers=0,
            device="cpu",
            project=str(tmp_path),
            name="s",
            plots=False,  # plotting fetches Arial.ttf from the network on a clean machine
        ),
        kd=KDConfig(),
    )
    tr.train()
    csv = (tmp_path / "s" / "results.csv").read_text()
    assert "train/kd_kpt" in csv and "val/kd_kpt" in csv
    m = YOLO(tmp_path / "s" / "weights" / "last.pt")
    assert type(m.model).__name__ == "PoseModel" and list(m.model.kpt_shape) == [17, 3]
    assert getattr(m.model, "criterion", None) is None
    onnx = m.export(format="onnx", imgsz=320, opset=14, simplify=True)
    out = onnxruntime.InferenceSession(onnx).get_outputs()[0].shape
    assert out[1] == 56


def test_plot_training_samples_draws_gt_only(tiny_yolo_dataset, monkeypatch):
    import ultralytics.models.yolo.detect.train as det_train

    seen = {}
    monkeypatch.setattr(det_train, "plot_images", lambda labels, **kw: seen.update(kpts=labels["keypoints"]))
    tr = PoseKDTrainer(overrides=dict(model="yolov8n-pose.yaml", data=str(tiny_yolo_dataset), imgsz=320))
    kpts = torch.rand(3, 34, 3)
    batch = {"img": torch.zeros(1, 3, 320, 320), "keypoints": kpts, "im_file": ["a.jpg"]}
    tr.plot_training_samples(batch, 0)
    assert seen["kpts"].shape == (3, 17, 3)
    torch.testing.assert_close(seen["kpts"], kpts[:, :17])
    assert batch["keypoints"].shape[1] == 34  # caller's batch is not mutated


TEACHER_DX_PX = 3.0
TEACHER_SCORES = 0.5 + 0.02 * np.arange(17)  # distinct per keypoint, so a wrong permutation is visible


def _offset_teacher_labels(data_yaml):
    """Rewrite train labels: teacher = GT shifted +3 px in x, score_k = 0.5 + 0.02 k (teacher != GT)."""
    root = data_yaml.parent
    for f in (root / "labels" / "train").glob("*.txt"):
        out = []
        for ln in f.read_text().split("\n"):
            if not ln.strip():
                continue
            v = np.array(ln.split(), dtype=np.float64)
            t = v[5 : 5 + 51].reshape(17, 3).copy()
            t[:, 0] += TEACHER_DX_PX / YOLO_IMG
            t[:, 2] = TEACHER_SCORES
            v[5 + 51 :] = t.reshape(-1)
            out.append(" ".join([str(int(v[0]))] + [f"{x:.6f}" for x in v[1:]]))
        f.write_text("\n".join(out) + "\n")
    for c in (root / "labels").glob("*.cache"):
        c.unlink()


@pytest.mark.parametrize(
    "aug, always_flipped",
    [
        (dict(fliplr=1.0, mosaic=0.0, scale=0.0, translate=0.0), True),  # pure flip: offset must be exactly -3 px
        (dict(fliplr=0.5, mosaic=1.0, degrees=10, scale=0.5), None),
    ],
)
def test_offset_teacher_follows_augmentation_and_flip_idx(tiny_yolo_dataset, aug, always_flipped):
    """Teacher-GT offset stays one rigid vector per person (sign of x flips under horizontal flip) and teacher
    scores follow flip_idx. Catches GT/teacher half swaps and a teacher half permuted with the GT flip_idx."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    _offset_teacher_labels(tiny_yolo_dataset)
    tr = PoseKDTrainer(overrides=dict(model="yolov8n-pose.yaml", data=str(tiny_yolo_dataset), imgsz=320, **aug))
    ds = tr.build_dataset(tr.data["train"], mode="train", batch=2)
    flips = {True: 0, False: 0}
    for _ in range(10):
        for i in range(len(ds)):
            for inst in ds[i]["keypoints"].numpy():
                g, t = inst[:17], inst[17:]
                ok = (g[:, 2] > 0) & (t[:, 2] > 0)
                if ok.sum() < 3:
                    continue
                d = (t[ok, :2] - g[ok, :2]) * YOLO_IMG  # px
                assert np.abs(d - d[0]).max() < 0.6, f"teacher-GT offset not rigid: {d}"
                flipped = bool(d[0, 0] < 0)
                if always_flipped:
                    np.testing.assert_allclose(d[0], [-TEACHER_DX_PX, 0.0], atol=0.05)
                else:
                    assert 1.0 < np.linalg.norm(d[0]) < 5.0  # +-3 px scaled by mosaic scale in [0.5, 1.5]
                flips[flipped] += 1
                expected = TEACHER_SCORES[COCO_FLIP_IDX] if flipped else TEACHER_SCORES
                np.testing.assert_allclose(t[ok, 2], expected[ok], atol=1e-4)
    if always_flipped:
        assert flips[True] > 0 and flips[False] == 0
    else:
        assert flips[True] > 0 and flips[False] > 0  # both branches exercised
