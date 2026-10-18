"""
Pipeline Step 2: KD-aware training + ONNX/INT8 export of Model 1 (YOLOv8n-pose, 17 keypoints, imgsz=320).

- Student is trained with real knowledge distillation from cached ViTPose-Huge keypoints (PoseKDTrainer).
- E1 baseline = `--no-kd` (kd weight 0): same trainer, same 34-keypoint labels, only the KD weight differs.
- ONNX (opset 14, simplified) + ONNX Runtime dynamic INT8 are written next to best.pt in the run directory.
- edge/assets/checkpoints/ is only touched with `--deploy`.
- `--resume runs/<name>/weights/last.pt` continues a killed run (same KD flags), then exports as usual.
- `--export-only some.pt` only writes <stem>.onnx + <stem>_int8.onnx next to the .pt (e.g. E0 = yolov8n-pose.pt).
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


def export_and_quantize(pt_path: str, imgsz: int = 320) -> tuple[str, str]:
    """``x.pt`` -> (``x.onnx`` opset 14 simplified, ``x_int8.onnx`` ONNX Runtime dynamic QInt8), next to the .pt."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_path = Path(YOLO(str(pt_path), task="pose").export(format="onnx", imgsz=imgsz, opset=14, simplify=True))
    int8_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
    return str(onnx_path), str(int8_path)


def is_resumable(ckpt: dict | None) -> bool:
    """Mirror of ultralytics 8.4.180 ``Model.train``: a mid-run last.pt keeps epoch >= 0 and optimizer state."""
    return bool(ckpt) and ckpt.get("epoch", -1) >= 0 and ckpt.get("optimizer") is not None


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
    resume: str | None = None,
    **train_overrides,
) -> dict:
    """Train (or resume) with PoseKDTrainer, then export ONNX + INT8 next to best.pt.

    With ``resume`` (a run's ``weights/last.pt``) the run continues with the checkpoint's own args (epochs, seed,
    lr, ...); only ``data`` (re-pointed to ``data_yaml``) and the resume-safe overrides Ultralytics allows
    (``batch``, ``workers``, ``device``, ``close_mosaic``, ``plots``, ...) are applied. ``kd`` must match the original
    run: the KD criterion is re-attached by ``PoseKDTrainer._setup_train`` after Ultralytics restores the
    optimizer/EMA state. A last.pt whose optimizer was already stripped (training finished, export interrupted) is
    not retrained: the best.pt beside it goes straight to export.
    """
    with open(data_yaml, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    if "kd_kpt_shape" not in data_cfg:
        raise ValueError(
            f"{data_yaml} has no 'kd_kpt_shape' (34-keypoint train labels with teacher keypoints). Run "
            "01_prepare_dataset_model1.py pass 2 (teacher merge) first; E1 (kd weight 0) must train on the "
            "same 34-keypoint labels as E2."
        )

    trainer = functools.partial(PoseKDTrainer, kd=kd)
    start = time.time()
    if resume:
        yolo = YOLO(resume)
        if is_resumable(yolo.ckpt):
            print(f"[STEP 2] resume '{resume}' (epoch {yolo.ckpt['epoch'] + 1} done) kd.weight={kd.weight}")
            yolo.train(trainer=trainer, resume=True, data=data_yaml, batch=batch, workers=workers, **train_overrides)
            best_pt = Path(yolo.trainer.best)
        else:
            best_pt = Path(resume).with_name("best.pt")
            print(f"[STEP 2] {resume} is a finished checkpoint (no optimizer state); exporting {best_pt}")
    else:
        print(f"[STEP 2] train '{name}' kd.weight={kd.weight} epochs={epochs} batch={batch} imgsz={imgsz} seed={seed}")
        yolo = YOLO(model)
        yolo.train(
            trainer=trainer,
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            seed=seed,
            deterministic=True,
            optimizer="AdamW",
            lr0=0.002,
            workers=workers,
            project=str(Path(project).resolve()),
            name=name,
            exist_ok=True,
            **train_overrides,
        )
        best_pt = Path(yolo.trainer.best)
    print(f"training done in {(time.time() - start) / 60:.1f} min")

    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt not found at {best_pt}")

    onnx_path, int8_path = export_and_quantize(str(best_pt), imgsz)
    out = {"best_pt": str(best_pt), "onnx": onnx_path, "int8": int8_path}
    if deploy:
        deploy_checkpoints(out, checkpoints_dir)
        print(f"deployed checkpoints to {checkpoints_dir}")
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=str, help="YOLO data YAML with kd_kpt_shape (required unless --export-only)")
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
    p.add_argument("--close-mosaic", type=int, default=10,
                   help="no mosaic in the last N epochs (default 10 = Ultralytics; pilot: 0)")
    p.add_argument("--resume", type=str, default=None, help="runs/<name>/weights/last.pt of a killed run")
    p.add_argument("--export-only", type=str, default=None, metavar="PT",
                   help="only export PT to ONNX + INT8 next to it (no training)")
    p.add_argument("--deploy", action="store_true", help="copy results into edge/assets/checkpoints")
    args = p.parse_args(argv)
    if not args.data and not args.export_only:
        p.error("--data is required (unless --export-only)")
    if args.no_kd:
        args.kd_weight = 0.0
    return args


def main(argv=None) -> dict:
    a = parse_args(argv)
    if a.export_only:
        return dict(zip(("onnx", "int8"), export_and_quantize(a.export_only, a.imgsz)))
    return train_and_compress_model1(
        a.data, model=a.model, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, seed=a.seed, name=a.name,
        kd=KDConfig(weight=a.kd_weight, score_thresh=a.kd_score_thresh), workers=a.workers, deploy=a.deploy,
        resume=a.resume, fraction=a.fraction, close_mosaic=a.close_mosaic,
    )


if __name__ == "__main__":
    print(main())
