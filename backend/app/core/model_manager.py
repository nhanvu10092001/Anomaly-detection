import os
import time
import numpy as np
import torch
import onnxruntime as ort
from backend.models.architectures.teacher_autoencoder import TeacherAutoEncoder
from backend.models.architectures.student_autoencoder import StudentAutoEncoder

class ModelManager:
    """
    Quản lý các checkpoint mô hình và hỗ trợ chuyển đổi động thời gian thực (Dynamic Hot-Swap):
    - Teacher (Deep Bi-GRU)
    - Distilled Student (1D-CNN)
    - Pruned Student (25% Sparse)
    - INT8 Quantized (ONNX Runtime)
    """

    AVAILABLE_MODELS = {
        "teacher_big": {
            "name": "Teacher Model (Deep Bi-GRU)",
            "type": "pytorch",
            "path": "backend/models/checkpoints/teacher_autoencoder.pt",
            "size_str": "1.39 MB",
            "threshold": 0.019001
        },
        "distilled_student": {
            "name": "Distilled Student (1D-CNN)",
            "type": "pytorch",
            "path": "backend/models/checkpoints/distilled_student.pt",
            "size_str": "129 KB",
            "threshold": 0.028275
        },
        "pruned_student": {
            "name": "Pruned Student (25% Sparse)",
            "type": "pytorch",
            "path": "backend/models/checkpoints/pruned_student.pt",
            "size_str": "129 KB",
            "threshold": 0.023192
        },
        "int8_quantized": {
            "name": "Quantized INT8 (ONNX Runtime)",
            "type": "onnx",
            "path": "backend/models/checkpoints/student_int8.onnx",
            "size_str": "43 KB",
            "threshold": 0.023158
        }
    }

    def __init__(self, default_model: str = "int8_quantized", device: str = "cpu"):
        self.device = device
        self.active_model_key = default_model
        self.active_model = None
        self.onnx_session = None
        self.threshold = 0.023158

        self.load_model(default_model)

    def load_model(self, model_key: str):
        if model_key not in self.AVAILABLE_MODELS:
            raise ValueError(f"Mô hình {model_key} không tồn tại trong danh sách: {list(self.AVAILABLE_MODELS.keys())}")

        info = self.AVAILABLE_MODELS[model_key]
        path = info["path"]
        self.threshold = info["threshold"]

        if info["type"] == "pytorch":
            if "teacher" in model_key:
                model = TeacherAutoEncoder().to(self.device)
            else:
                model = StudentAutoEncoder().to(self.device)

            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.active_model = model
            self.onnx_session = None
        elif info["type"] == "onnx":
            self.active_model = None
            self.onnx_session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

        self.active_model_key = model_key
        print(f"-> Đã chuyển đổi thành công sang mô hình: {info['name']} (Ngưỡng: {self.threshold})")

    def infer_reconstruction(self, window_30x34: np.ndarray) -> tuple[float, float]:
        """
        Thực hiện tái tạo chuỗi khung xương và tính Reconstruction MSE Loss:
        - window_30x34: numpy array shape (30, 34)
        - Trả về: (reconstruction_mse, latency_ms)
        """
        t0 = time.perf_counter()
        info = self.AVAILABLE_MODELS[self.active_model_key]

        if info["type"] == "pytorch":
            tensor_in = torch.tensor(window_30x34, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                recon, _ = self.active_model(tensor_in)
                recon_np = recon.squeeze(0).cpu().numpy()
        else: # onnx
            input_name = self.onnx_session.get_inputs()[0].name
            tensor_in = window_30x34[np.newaxis, ...].astype(np.float32)
            recon_np = self.onnx_session.run(None, {input_name: tensor_in})[0].squeeze(0)

        latency_ms = (time.perf_counter() - t0) * 1000
        # Tính MSE giữa chuỗi gốc và chuỗi tái tạo
        mse = float(np.mean((window_30x34 - recon_np) ** 2))
        return mse, latency_ms

    def get_model_info(self) -> dict:
        info = self.AVAILABLE_MODELS[self.active_model_key].copy()
        info["key"] = self.active_model_key
        return info

model_manager = ModelManager()
