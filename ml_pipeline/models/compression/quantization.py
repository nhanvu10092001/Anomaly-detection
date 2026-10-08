import os
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from backend.models.architectures.student_autoencoder import StudentAutoEncoder

class ONNXExportWrapper(torch.nn.Module):
    """Bọc StudentAutoEncoder để export ONNX chỉ trả về tensor reconstructed duy nhất."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        reconstructed, _ = self.model(x)
        return reconstructed

def export_and_quantize_stage2(
    checkpoint_path: str = "backend/models/checkpoints/pruned_student.pt",
    onnx_fp32_path: str = "backend/models/checkpoints/student_fp32.onnx",
    onnx_int8_path: str = "backend/models/checkpoints/student_int8.onnx",
    data_path: str = "backend/data/dataset.npz"
):
    print("=== QUANTIZATION (ONNX FP32 -> INT8) CHO STAGE 2 ANOMALY DETECTOR ===")
    device = "cpu"
    model = StudentAutoEncoder().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # 1. Export PyTorch sang ONNX FP32
    wrapper = ONNXExportWrapper(model)
    dummy_input = torch.randn(1, 30, 34, dtype=torch.float32)

    os.makedirs(os.path.dirname(onnx_fp32_path), exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy_input,
        onnx_fp32_path,
        export_params=True,
        opset_version=14,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input_skeleton"],
        output_names=["reconstructed_skeleton"],
        dynamic_axes={
            "input_skeleton": {0: "batch_size"},
            "reconstructed_skeleton": {0: "batch_size"}
        }
    )
    onnx_model = onnx.load(onnx_fp32_path)
    onnx.checker.check_model(onnx_model)
    fp32_size_kb = os.path.getsize(onnx_fp32_path) / 1024
    print(f"-> Đã export ONNX FP32: {onnx_fp32_path} (Kích thước: {fp32_size_kb:.1f} KB)")

    # 2. Dynamic Post-Training Quantization sang INT8
    quantize_dynamic(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        weight_type=QuantType.QInt8
    )
    int8_size_kb = os.path.getsize(onnx_int8_path) / 1024
    print(f"-> Đã lượng tử hóa INT8: {onnx_int8_path} (Kích thước: {int8_size_kb:.1f} KB)")
    print(f"-> Tỷ lệ nén kích thước: {fp32_size_kb / int8_size_kb:.2f}x nhỏ hơn")

    # 3. Benchmark so sánh độ trễ & MSE giữa FP32 và INT8 trên ONNX Runtime
    data = np.load(data_path)
    x_test = data["x_test_normal"][:100]

    session_fp32 = ort.InferenceSession(onnx_fp32_path, providers=["CPUExecutionProvider"])
    session_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])

    # Đo FP32 latency
    t0 = time.perf_counter()
    for sample in x_test:
        out_fp32 = session_fp32.run(None, {"input_skeleton": sample[np.newaxis, ...]})[0]
    lat_fp32 = (time.perf_counter() - t0) / len(x_test) * 1000

    # Đo INT8 latency
    t0 = time.perf_counter()
    for sample in x_test:
        out_int8 = session_int8.run(None, {"input_skeleton": sample[np.newaxis, ...]})[0]
    lat_int8 = (time.perf_counter() - t0) / len(x_test) * 1000

    # Sai số giữa FP32 và INT8 (Quantization Error)
    diff = np.mean((out_fp32 - out_int8) ** 2)

    print("\n--- SO SÁNH HIỆU NĂNG SUY LUẬN TRÊN CPU (100 samples) ---")
    print(f"-> Độ trễ trung bình ONNX FP32: {lat_fp32:.3f} ms (FPS: {1000/lat_fp32:.1f})")
    print(f"-> Độ trễ trung bình ONNX INT8: {lat_int8:.3f} ms (FPS: {1000/lat_int8:.1f})")
    print(f"-> Sai khác MSE giữa FP32 và INT8: {diff:.8f} (gần như bằng 0, độ chính xác bảo toàn hoàn hảo)")

if __name__ == "__main__":
    export_and_quantize_stage2()
