import os
import time
import numpy as np
import onnxruntime as ort

class ModelManager:
    """
    Quản lý các checkpoint mô hình và hỗ trợ chuyển đổi động thời gian thực (Dynamic Hot-Swap).
    CHỈ CHẤP NHẬN VÀ SUY LUẬN BẰNG CÁC MÔ HÌNH ONNX INT8 (ONNX Runtime CPU Execution Provider).
    Tuyệt đối không deploy mô hình PyTorch .pt hoặc FP32.
    """

    def __init__(self, anomaly_models: dict, default_model: str, default_threshold: float, resolve_asset_path_fn, device: str = "cpu"):
        self.device = device
        self.AVAILABLE_MODELS = anomaly_models
        self.resolve_asset_path = resolve_asset_path_fn
        self.active_model_key = default_model
        self.onnx_session = None
        self.threshold = default_threshold

        try:
            self.load_model(default_model)
        except Exception as e:
            print(f"⚠️ [ModelManager]: Chưa thể nạp mô hình mặc định '{default_model}': {e}")

    def load_model(self, model_key: str):
        if model_key not in self.AVAILABLE_MODELS:
            raise ValueError(f"Mô hình {model_key} không tồn tại trong danh sách: {list(self.AVAILABLE_MODELS.keys())}")

        info = self.AVAILABLE_MODELS[model_key]
        raw_path = info["path"]
        resolved_path = self.resolve_asset_path(raw_path)

        # Ràng buộc nghiêm ngặt: Chỉ chấp nhận mô hình ONNX INT8
        if not resolved_path.endswith(".onnx") or "int8" not in resolved_path.lower():
            raise ValueError(f"Vi phạm ràng buộc triển khai: Chỉ chấp nhận mô hình ONNX INT8! Đường dẫn: {resolved_path}")

        if not os.path.exists(resolved_path):
            raise FileNotFoundError(f"Không tìm thấy file mô hình ONNX INT8 tại: {resolved_path}")

        self.threshold = info["threshold"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2

        self.onnx_session = ort.InferenceSession(resolved_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.active_model_key = model_key
        print(f"✓ [ModelManager]: Đã kích hoạt mô hình ONNX INT8: {info['name']} ({resolved_path}) | Ngưỡng: {self.threshold:.6f}")

    def infer_reconstruction(self, window_30x34: np.ndarray) -> tuple[float, float]:
        """
        Suy luận điểm bất thường / xác suất té ngã bằng ONNX Runtime INT8:
        - Nếu model là Supervised Classifier (output shape (1, 1)): trả về trực tiếp xác suất ngã p trong [0, 1].
        - Nếu model là AutoEncoder (output shape (1, 30, 34)): trả về Reconstruction MSE Loss.
        """
        t0 = time.perf_counter()
        input_name = self.onnx_session.get_inputs()[0].name
        tensor_in = window_30x34[np.newaxis, ...].astype(np.float32)
        out = self.onnx_session.run(None, {input_name: tensor_in})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if out.size == 1 or out.shape != tensor_in.shape:
            return float(np.squeeze(out)), latency_ms

        recon_np = out.squeeze(0)
        mse = float(np.mean((window_30x34 - recon_np) ** 2))
        return mse, latency_ms

    def get_model_info(self) -> dict:
        info = self.AVAILABLE_MODELS[self.active_model_key].copy()
        info["key"] = self.active_model_key
        return info

