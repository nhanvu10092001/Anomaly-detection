"""
Pipeline Step 2: KD-aware training + ONNX/INT8 export of Model 1 (YOLOv8n-pose, 17 keypoints, imgsz=320).

- Student is trained with real knowledge distillation from cached ViTPose-Huge keypoints (PoseKDTrainer).
- E1 baseline = `--no-kd` (kd weight 0): same trainer, same 34-keypoint labels, only the KD weight differs.
- ONNX (opset 14, simplified) + ONNX Runtime dynamic INT8 are written next to best.pt in the run directory.
- edge/assets/checkpoints/ is only touched with `--deploy`.
"""

import argparse
import functools
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO  # noqa: E402

from ml_pipeline.models.compression.kd_trainer import PoseKDTrainer  # noqa: E402
from ml_pipeline.models.compression.yolo_distillation_loss import KDConfig  # noqa: E402

EDGE_NAMES = {"best_pt": "yolov8n-pose.pt", "onnx": "yolov8n-pose.onnx", "int8": "yolov8n-pose_int8.onnx"}


def deploy_checkpoints(paths: dict, checkpoints_dir: str) -> None:
    """Copy best.pt / .onnx / _int8.onnx into ``checkpoints_dir`` under the filenames edge expects."""
    dst = Path(checkpoints_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for key, name in EDGE_NAMES.items():
        shutil.copy(paths[key], dst / name)


def train_and_compress_model1(
    data_yaml: str,
    model: str = "yolov8n-pose.pt",
    epochs: int = 30,
    batch: int = 64,
    imgsz: int = 320,
    seed: int = 0,
    name: str = "e2_distill",
    kd: KDConfig = KDConfig(),
    project: str = "ml_pipeline/data/runs",
    workers: int = 4,
    deploy: bool = False,
    checkpoints_dir: str = "edge/assets/checkpoints",
    **train_overrides,
) -> dict:
    with open(data_yaml, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    if "kd_kpt_shape" not in data_cfg:
        raise ValueError(
            f"{data_yaml} has no 'kd_kpt_shape' (34-keypoint train labels with teacher keypoints). Run "
            "01_prepare_dataset_model1.py pass 2 (teacher merge) first; E1 (kd weight 0) must train on the "
            "same 34-keypoint labels as E2."
        )

    print(f"[STEP 2] train '{name}' kd.weight={kd.weight} epochs={epochs} batch={batch} imgsz={imgsz} seed={seed}")
    project = str(Path(project).resolve())
    yolo = YOLO(model)
    start = time.time()
    yolo.train(
        trainer=functools.partial(PoseKDTrainer, kd=kd),
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        seed=seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.002,
        workers=workers,
        project=project,
        name=name,
        exist_ok=True,
        **train_overrides,
    )
    print(f"training done in {(time.time() - start) / 60:.1f} min")

    best_pt = Path(yolo.trainer.best)
    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt not found at {best_pt}")

    onnx_path = Path(YOLO(str(best_pt), task="pose").export(format="onnx", imgsz=imgsz, opset=14, simplify=True))
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)

    out = {"best_pt": str(best_pt), "onnx": str(onnx_path), "int8": str(int8_path)}
    if deploy:
        deploy_checkpoints(out, checkpoints_dir)
        print(f"deployed checkpoints to {checkpoints_dir}")
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="yolov8n-pose.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, default="e2_distill")
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--kd-score-thresh", type=float, default=0.3)
    p.add_argument("--no-kd", action="store_true", help="E1 baseline: kd weight 0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--deploy", action="store_true", help="copy results into edge/assets/checkpoints")
    args = p.parse_args(argv)
    if args.no_kd:
        args.kd_weight = 0.0
    return args


if __name__ == "__main__":
    a = parse_args()
    result = train_and_compress_model1(
        a.data, model=a.model, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, seed=a.seed, name=a.name,
        kd=KDConfig(weight=a.kd_weight, score_thresh=a.kd_score_thresh), workers=a.workers, deploy=a.deploy,
        fraction=a.fraction,
    )
    print(result)
