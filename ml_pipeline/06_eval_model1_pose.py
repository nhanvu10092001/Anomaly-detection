"""
Pipeline Step 6: evaluate Model 1 checkpoints (.pt FP32 / .onnx FP32 / .onnx INT8) on the same val set.

All models use imgsz=320 and rect=False so FP32 and INT8 results are directly comparable.
"""

import argparse
import statistics
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

METRIC_KEYS = ["pose_map50", "pose_map", "box_map50", "latency_ms_cpu", "size_mb"]


def _first_val_image(data_yaml: str) -> str:
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(cfg.get("path", Path(data_yaml).parent))
    val = Path(cfg["val"])
    val = val if val.is_absolute() else root / val
    if val.is_file():  # txt list of images
        first = next(ln.strip() for ln in val.read_text().splitlines() if ln.strip())
        return first if Path(first).is_absolute() else str(root / first)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return str(next(p for p in sorted(val.rglob("*")) if p.suffix.lower() in exts))


def evaluate_pose_model(model_path: str, data_yaml: str, imgsz: int = 320, latency_iters: int = 100) -> dict:
    is_onnx = str(model_path).lower().endswith(".onnx")
    yolo = YOLO(model_path, task="pose")
    kw = dict(data=data_yaml, imgsz=imgsz, rect=False, plots=False, verbose=False)
    kw.update(batch=1, device="cpu") if is_onnx else kw.update(batch=16)
    m = yolo.val(**kw)

    img = _first_val_image(data_yaml)
    pk = dict(imgsz=imgsz, device="cpu", verbose=False)
    yolo.predict(img, **pk)  # warm-up, excluded from timing
    times = []
    for _ in range(latency_iters):
        t0 = time.perf_counter()
        yolo.predict(img, **pk)
        times.append((time.perf_counter() - t0) * 1000)

    return {
        "pose_map50": float(m.pose.map50),
        "pose_map": float(m.pose.map),
        "box_map50": float(m.box.map50),
        "latency_ms_cpu": float(statistics.median(times)),
        "size_mb": Path(model_path).stat().st_size / (1024 * 1024),
    }


def write_markdown_table(rows: dict, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["| model | " + " | ".join(METRIC_KEYS) + " |", "|" + "---|" * (len(METRIC_KEYS) + 1)]
    for name, r in rows.items():
        cells = [f"{r[k]:.2f}" if k == "latency_ms_cpu" else f"{r[k]:.4f}" for k in METRIC_KEYS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--model", action="append", required=True, help="NAME=PATH, repeatable")
    p.add_argument("--out", default="ml_pipeline/models/stage1_eval.md")
    p.add_argument("--imgsz", type=int, default=320)
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    rows = {}
    for spec in a.model:
        name, _, path = spec.partition("=")
        rows[name] = evaluate_pose_model(path, a.data, imgsz=a.imgsz)
        print(name, rows[name])
    write_markdown_table(rows, Path(a.out))
    print(f"wrote {a.out}")
