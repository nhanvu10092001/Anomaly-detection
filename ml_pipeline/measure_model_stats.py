"""
Đo số tham số và FLOPs của các model ONNX, ghi ra edge/assets/model_stats.json
(Edge tự đọc file này và gửi lên dashboard, tab "Hiệu năng").

Chạy:   pip install onnx numpy
        python ml_pipeline/measure_model_stats.py
Quy ước: FLOPs = 2 x MACs của các toán tử Conv / ConvTranspose / Gemm / MatMul (kể cả bản lượng tử hoá);
         bỏ qua các phép cộng, kích hoạt, chuẩn hoá (đóng góp nhỏ). Kích thước batch = 1.
"""
import json
import math
from pathlib import Path

import onnx
from onnx import shape_inference

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "edge" / "assets" / "checkpoints"
OUT = ROOT / "edge" / "assets" / "model_stats.json"
MODELS = {
    "person_gate": "person_gate_int8.onnx",
    "yolov8n-pose": "yolov8n-pose_int8.onnx",
    "supervised_classifier": "supervised_classifier_int8.onnx",
    "sdfa_classifier": "sdfa_fall_net_int8.onnx",
}
CONV_OPS = {"Conv", "ConvInteger", "QLinearConv", "ConvTranspose"}
MATMUL_OPS = {"MatMul", "MatMulInteger", "QLinearMatMul"}


def prod(xs):
    return int(math.prod(xs)) if xs else 1


def dims(vi):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        return None
    return [d.dim_value if d.dim_value > 0 else 1 for d in t.shape.dim]  # dim động (batch) -> 1


def measure(path: Path) -> dict:
    model = shape_inference.infer_shapes(onnx.load(str(path)))
    g = model.graph
    shapes = {i.name: list(i.dims) for i in g.initializer}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        d = dims(vi)
        if d is not None and vi.name not in shapes:
            shapes[vi.name] = d
    params = sum(prod(list(i.dims)) for i in g.initializer)
    macs, skipped = 0, 0
    for n in g.node:
        try:
            if n.op_type in CONV_OPS:
                w_idx = 3 if n.op_type == "QLinearConv" else 1
                w = shapes[n.input[w_idx]]
                out_idx = 0
                out = shapes[n.output[out_idx]]
                if n.op_type == "ConvTranspose":
                    macs += prod(shapes[n.input[0]][2:]) * w[0] * (w[1]) * prod(w[2:])
                else:
                    macs += prod(out) * w[1] * prod(w[2:])  # w = [C_out, C_in/group, *kernel]
            elif n.op_type in MATMUL_OPS:
                a_idx, b_idx = (0, 3) if n.op_type == "QLinearMatMul" else (0, 1)
                a, b = shapes[n.input[a_idx]], shapes[n.input[b_idx]]
                macs += prod(a[:-1]) * a[-1] * b[-1]
            elif n.op_type == "Gemm":
                a, b = shapes[n.input[0]], shapes[n.input[1]]
                tb = next((x.i for x in n.attribute if x.name == "transB"), 0)
                macs += a[0] * a[1] * (b[0] if tb else b[1])
        except (KeyError, IndexError):
            skipped += 1  # toán tử thiếu thông tin shape
    return {"params": params, "macs": macs, "flops": 2 * macs, "size_bytes": path.stat().st_size, "skipped_ops": skipped}


if __name__ == "__main__":
    stats = {}
    for key, fname in MODELS.items():
        f = CKPT / fname
        if not f.exists():
            print(f"bỏ qua {key}: không thấy {f}")
            continue
        stats[key] = measure(f)
        s = stats[key]
        print(f"{key:24s} params={s['params']:>10,}  FLOPs={s['flops']:>14,}  (bỏ qua {s['skipped_ops']} toán tử)")
    OUT.write_text(json.dumps(stats, indent=2))
    print("Đã ghi", OUT)
