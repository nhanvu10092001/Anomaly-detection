"""Tests for PoseKDTrainer: 34-kpt train labels, KD criterion attachment, edge-compatible checkpoints."""

import onnxruntime
import pytest
import torch
from ultralytics import YOLO

from ml_pipeline.models.compression.kd_trainer import PoseKDTrainer, kd_flip_idx
from ml_pipeline.models.compression.yolo_distillation_loss import KDConfig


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
