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
