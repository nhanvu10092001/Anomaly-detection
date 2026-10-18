from pathlib import Path

import pytest
import yaml

from ml_pipeline.models.compression.yolo_distillation_loss import KDConfig
from ml_pipeline.tests.script_loader import load_script

train = load_script("02_train_model1_pose.py")
evaluate = load_script("06_eval_model1_pose.py")


def test_train_no_deploy_keeps_edge_untouched(tiny_yolo_dataset, tmp_path):
    edge = tmp_path / "edge_ckpt"
    edge.mkdir()
    out = train.train_and_compress_model1(
        str(tiny_yolo_dataset), model="yolov8n-pose.yaml", epochs=1, batch=2, workers=0, device="cpu",
        plots=False, project=str(tmp_path), name="t", checkpoints_dir=str(edge),
    )
    assert Path(out["int8"]).exists() and list(edge.iterdir()) == []


def test_adamw_warmup_bias_lr_is_zero(tiny_yolo_dataset, tmp_path, monkeypatch):
    # Ultralytics only zeroes warmup_bias_lr for AdamW when optimizer="auto"; with an explicit AdamW the default
    # 0.1 bias lr during warmup wrecks the pretrained model (pilot: pose mAP50-95 0.04 after epoch 1).
    seen = {}

    class FakeYOLO:
        def __init__(self, model):
            self.callbacks = {}

        def add_callback(self, event, fn):
            pass

        def train(self, **kw):
            seen.update(kw)
            raise RuntimeError("stop after capturing kwargs")

    monkeypatch.setattr(train, "YOLO", FakeYOLO)
    with pytest.raises(RuntimeError, match="capturing"):
        train.train_and_compress_model1(str(tiny_yolo_dataset), project=str(tmp_path), name="w")
    assert seen["optimizer"] == "AdamW" and seen["warmup_bias_lr"] == 0.0 and seen["momentum"] == 0.9


def test_eval_returns_metrics_for_pt_and_onnx(trained_tiny_run, tiny_yolo_dataset_module):
    for p in (trained_tiny_run["best_pt"], trained_tiny_run["int8"]):
        r = evaluate.evaluate_pose_model(p, str(tiny_yolo_dataset_module), latency_iters=3)
        assert set(r) == {"pose_map50", "pose_map", "box_map50", "latency_ms_cpu", "size_mb"}


def test_deploy_copies_with_edge_names(trained_tiny_run):
    # artefacts live in the run dir; deploy copying is covered by the helper directly
    run_dir = Path(trained_tiny_run["int8"]).parent
    edge = run_dir / "edge_copy"
    train.deploy_checkpoints(trained_tiny_run, str(edge))
    assert sorted(p.name for p in edge.iterdir()) == [
        "yolov8n-pose.onnx", "yolov8n-pose.pt", "yolov8n-pose_int8.onnx"]


def test_no_kd_flag_sets_weight_zero():
    assert train.parse_args(["--data", "x.yaml", "--no-kd"]).kd_weight == 0.0
    assert train.parse_args(["--data", "x.yaml"]).kd_weight == 1.0


def test_data_is_required():
    with pytest.raises(SystemExit):
        train.parse_args([])
    assert train.parse_args(["--export-only", "yolov8n-pose.pt"]).data is None


def test_close_mosaic_and_resume_flags():
    a = train.parse_args(["--data", "x.yaml"])
    assert a.close_mosaic == 10 and a.resume is None and a.export_only is None
    a = train.parse_args(["--data", "x.yaml", "--close-mosaic", "0", "--resume", "r/weights/last.pt"])
    assert a.close_mosaic == 0 and a.resume == "r/weights/last.pt"


def test_main_passes_close_mosaic_resume_and_kd(monkeypatch):
    seen = {}
    monkeypatch.setattr(train, "train_and_compress_model1", lambda data, **kw: seen.update(data=data, **kw) or {})
    train.main(["--data", "d.yaml", "--close-mosaic", "0", "--resume", "w/last.pt", "--no-kd", "--epochs", "2"])
    assert seen["data"] == "d.yaml" and seen["close_mosaic"] == 0 and seen["resume"] == "w/last.pt"
    assert seen["kd"].weight == 0.0 and seen["epochs"] == 2
    train.main(["--data", "d.yaml"])
    assert seen["close_mosaic"] == 10 and seen["resume"] is None and seen["kd"].weight == 1.0


def test_main_export_only_skips_training(monkeypatch):
    monkeypatch.setattr(train, "train_and_compress_model1", lambda *a, **k: pytest.fail("must not train"))
    monkeypatch.setattr(train, "export_and_quantize", lambda pt, imgsz: (pt + ".onnx", pt + "_int8.onnx"))
    assert train.main(["--export-only", "e0.pt"]) == {"onnx": "e0.pt.onnx", "int8": "e0.pt_int8.onnx"}


def test_export_and_quantize_writes_onnx_and_int8_next_to_pt(trained_tiny_run, tiny_yolo_dataset_module, tmp_path):
    import shutil

    pt = tmp_path / "e0.pt"
    shutil.copy(trained_tiny_run["best_pt"], pt)
    onnx_path, int8_path = train.export_and_quantize(str(pt), 320)
    assert Path(onnx_path) == tmp_path / "e0.onnx" and Path(int8_path) == tmp_path / "e0_int8.onnx"
    assert Path(onnx_path).stat().st_size > 0 and Path(int8_path).stat().st_size > 0
    # the eval script reads the exported pair like any other model
    r = evaluate.evaluate_pose_model(int8_path, str(tiny_yolo_dataset_module), latency_iters=1)
    assert 0.0 <= r["pose_map50"] <= 1.0


class _Interrupt(RuntimeError):
    pass


def test_resume_killed_run_completes_with_kd_and_exports(tiny_yolo_dataset, tmp_path):
    """A 2-epoch KD run killed after epoch 1 resumes from last.pt, finishes epoch 2 with the KD criterion
    re-attached (kd_kpt logged), and still exports ONNX + INT8."""
    import functools

    from ultralytics import YOLO

    from ml_pipeline.models.compression.kd_trainer import PoseKDTrainer

    common = dict(batch=2, workers=0, device="cpu", plots=False)
    yolo = YOLO("yolov8n-pose.yaml")

    def kill(trainer):
        raise _Interrupt("simulated Kaggle kill after epoch 1")

    yolo.add_callback("on_fit_epoch_end", kill)
    with pytest.raises(_Interrupt):
        yolo.train(trainer=functools.partial(PoseKDTrainer, kd=KDConfig()), data=str(tiny_yolo_dataset), epochs=2,
                   imgsz=320, seed=0, project=str(tmp_path), name="killed", exist_ok=True, **common)
    last = tmp_path / "killed" / "weights" / "last.pt"
    assert last.exists() and train.is_resumable(YOLO(str(last)).ckpt)

    out = train.train_and_compress_model1(str(tiny_yolo_dataset), resume=str(last), **common)
    rows = _read_results(tmp_path / "killed" / "results.csv")
    assert [int(float(r["epoch"])) for r in rows] == [1, 2]
    assert "train/kd_kpt" in rows[0] and float(rows[-1]["train/kd_kpt"]) > 0
    # the resumed epoch logged all 7 KD loss items (a plain 5-item v8PoseLoss would leave the row short)
    assert None not in rows[-1] and all(v not in (None, "") for v in rows[-1].values())
    assert Path(out["best_pt"]).parent == last.parent and Path(out["int8"]).exists()

    # Re-running the resume on the now-finished (optimizer-stripped) last.pt only re-exports, no retraining.
    assert not train.is_resumable(YOLO(str(last)).ckpt)
    again = train.train_and_compress_model1(str(tiny_yolo_dataset), resume=str(last), **common)
    assert again["best_pt"] == out["best_pt"]
    assert len(_read_results(tmp_path / "killed" / "results.csv")) == 2


def test_max_hours_stops_after_epoch_with_resumable_last_pt(tiny_yolo_dataset, tmp_path):
    from ultralytics import YOLO

    out = train.train_and_compress_model1(
        str(tiny_yolo_dataset), model="yolov8n-pose.yaml", epochs=3, batch=2, workers=0, device="cpu",
        plots=False, project=str(tmp_path), name="budget", max_hours=1e-6,
    )
    assert out["status"] == "time_budget" and out["epoch"] == 1 and out["epochs"] == 3
    weights = tmp_path / "budget" / "weights"
    assert out["last_pt"] == str(weights / "last.pt")
    ckpt = YOLO(str(weights / "last.pt")).ckpt
    assert ckpt["epoch"] == 0 and ckpt["optimizer"] is not None and train.is_resumable(ckpt)
    assert not list((tmp_path / "budget").rglob("*_int8.onnx")) and "int8" not in out


def test_resume_after_budget_stop_completes(tiny_yolo_dataset, tmp_path):
    common = dict(batch=2, workers=0, device="cpu", plots=False)
    stopped = train.train_and_compress_model1(
        str(tiny_yolo_dataset), model="yolov8n-pose.yaml", epochs=3, project=str(tmp_path), name="budget",
        max_hours=1e-6, **common)
    out = train.train_and_compress_model1(str(tiny_yolo_dataset), resume=stopped["last_pt"], **common)
    rows = _read_results(tmp_path / "budget" / "results.csv")
    assert [int(float(r["epoch"])) for r in rows] == [1, 2, 3]
    assert "train/kd_kpt" in rows[0] and Path(out["int8"]).exists() and "status" not in out


def test_budget_not_hit_on_final_epoch_or_when_unset(tiny_yolo_dataset, tmp_path):
    out = train.train_and_compress_model1(
        str(tiny_yolo_dataset), model="yolov8n-pose.yaml", epochs=1, batch=2, workers=0, device="cpu",
        plots=False, project=str(tmp_path), name="one", max_hours=1e-6)
    assert "status" not in out and Path(out["int8"]).exists()


def test_cli_max_hours_flag_and_exit_code_75(monkeypatch):
    assert train.parse_args(["--data", "x.yaml"]).max_hours is None
    assert train.parse_args(["--data", "x.yaml", "--max-hours", "11"]).max_hours == 11.0
    seen = {}
    monkeypatch.setattr(train, "train_and_compress_model1",
                        lambda data, **kw: seen.update(kw) or {"status": "time_budget", "last_pt": "l.pt"})
    assert train.cli(["--data", "d.yaml", "--max-hours", "11"]) == train.EXIT_TIME_BUDGET == 75
    assert seen["max_hours"] == 11.0
    monkeypatch.setattr(train, "train_and_compress_model1", lambda data, **kw: {"int8": "x"})
    assert train.cli(["--data", "d.yaml"]) == 0


def _read_results(path):
    import csv

    with open(path, encoding="utf-8") as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


@pytest.mark.parametrize("weight", [1.0, 0.0])
def test_missing_kd_kpt_shape_fails_fast(tiny_yolo_dataset, tmp_path, weight):
    cfg = yaml.safe_load(tiny_yolo_dataset.read_text())
    cfg.pop("kd_kpt_shape")
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="kd_kpt_shape"):
        train.train_and_compress_model1(str(bad), kd=KDConfig(weight=weight), project=str(tmp_path))


def test_write_markdown_table(tmp_path):
    out = tmp_path / "t.md"
    evaluate.write_markdown_table(
        {"E1": {"pose_map50": 0.5, "pose_map": 0.3, "box_map50": 0.9, "latency_ms_cpu": 12.0, "size_mb": 6.1}}, out)
    text = out.read_text()
    assert "E1" in text and "pose_map50" in text


def test_eval_cli_parse_models():
    a = evaluate.parse_args(["--data", "d.yaml", "--model", "A=a.pt", "--model", "B=b.onnx"])
    assert a.model == ["A=a.pt", "B=b.onnx"] and a.imgsz == 320
