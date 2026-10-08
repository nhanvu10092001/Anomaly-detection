import os
import torch
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from backend.models.architectures.teacher_autoencoder import TeacherAutoEncoder
from backend.models.architectures.student_autoencoder import StudentAutoEncoder

class ONNXExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        recon, _ = self.model(x)
        return recon

def export_and_quantize(model, name, checkpoint_path, output_dir="backend/models/checkpoints"):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    wrapper = ONNXExportWrapper(model)
    dummy_input = torch.randn(1, 30, 34, dtype=torch.float32)

    fp32_onnx_path = os.path.join(output_dir, f"{name}_fp32.onnx")
    int8_onnx_path = os.path.join(output_dir, f"{name}_int8.onnx")

    print(f"Exporting {name} to {fp32_onnx_path}...")
    torch.onnx.export(
        wrapper,
        dummy_input,
        fp32_onnx_path,
        export_params=True,
        opset_version=14,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input_skeleton"],
        output_names=["reconstructed_skeleton"],
        dynamic_axes={"input_skeleton": {0: "batch_size"}, "reconstructed_skeleton": {0: "batch_size"}}
    )

    print(f"Quantizing {name} to INT8 -> {int8_onnx_path}...")
    quantize_dynamic(
        model_input=fp32_onnx_path,
        model_output=int8_onnx_path,
        weight_type=QuantType.QInt8
    )

    # Test inference
    sess = ort.InferenceSession(int8_onnx_path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input_skeleton": dummy_input.numpy()})
    assert out[0].shape == (1, 30, 34), f"Output shape mismatch: {out[0].shape}"

    orig_size = os.path.getsize(checkpoint_path) / 1024
    int8_size = os.path.getsize(int8_onnx_path) / 1024
    print(f"✓ {name}: PyTorch={orig_size:.1f} KB -> INT8 ONNX={int8_size:.1f} KB (Threshold: {ckpt.get('threshold', 0.0):.6f})")

    # Clean up intermediate fp32 onnx if needed or keep it
    return ckpt.get("threshold", 0.0), int8_size

def main():
    checkpoints_dir = "backend/models/checkpoints"

    # 1. Teacher AutoEncoder
    t_model = TeacherAutoEncoder()
    t_thresh, t_size = export_and_quantize(t_model, "teacher", os.path.join(checkpoints_dir, "teacher_autoencoder.pt"))

    # 2. Distilled Student AutoEncoder
    d_model = StudentAutoEncoder()
    d_thresh, d_size = export_and_quantize(d_model, "distilled_student", os.path.join(checkpoints_dir, "distilled_student.pt"))

    # 3. Pruned Student AutoEncoder
    p_model = StudentAutoEncoder()
    p_thresh, p_size = export_and_quantize(p_model, "pruned_student", os.path.join(checkpoints_dir, "pruned_student.pt"))

    # 4. Also ensure student_int8.onnx exists (which is already student INT8)
    print("\nAll models converted and quantized to INT8 ONNX successfully!")

if __name__ == "__main__":
    main()
