"""
Stage 0: Person Presence Gate (Bộ phân loại nhị phân siêu nhẹ kiểm tra khung hình có người hay không)
- Chạy mô hình Micro-CNN ONNX INT8 (kích thước 128x128, độ trễ < 0.8 ms trên CPU).
- Nếu khung hình không có người (và không có Track đang trong thời gian chờ grace_period),
  Pipeline sẽ bỏ qua toàn bộ Stage 1 (Pose + Tracking) và Stage 2 (Anomaly/Fall Detection)
  để tiết kiệm tối đa tài nguyên tính toán trên thiết bị Edge.
"""

import os
import time
import cv2
import numpy as np
import onnxruntime as ort


class PersonPresenceGate:
    """
    Bộ lọc cổng Stage 0 kiểm tra sự hiện diện của người trong frame.
    Hỗ trợ cơ chế Hysteresis / Grace Hold để tránh ngắt quãng chuỗi 30 frames
    khi người đang được theo dõi bị nhòe chuyển động trong vài trăm mili-giây.
    """

    def __init__(
        self,
        model_path: str = "backend/assets/checkpoints/person_gate_int8.onnx",
        threshold: float = 0.35,
        img_size: int = 128,
        grace_period_sec: float = 1.0,
        resolve_asset_path_fn=None,
    ):
        self.threshold = float(threshold)
        self.img_size = int(img_size)
        self.grace_period_sec = float(grace_period_sec)
        self.gate_open_until = 0.0

        resolved_path = resolve_asset_path_fn(model_path) if resolve_asset_path_fn else model_path
        if not os.path.exists(resolved_path):
            alt_fp32 = resolved_path.replace("_int8.onnx", "_fp32.onnx")
            if os.path.exists(alt_fp32):
                resolved_path = alt_fp32

        self.model_path = resolved_path
        self.session: ort.InferenceSession | None = None
        self.input_name: str = "image"

        if os.path.exists(self.model_path):
            try:
                self.session = ort.InferenceSession(
                    self.model_path, providers=["CPUExecutionProvider"]
                )
                self.input_name = self.session.get_inputs()[0].name
                print(
                    f"✓ [Stage 0 - PersonPresenceGate]: Đã kích hoạt Model 0: "
                    f"{os.path.basename(self.model_path)} | threshold={self.threshold} | imgsz={self.img_size}"
                )
            except Exception as e:
                print(f"⚠️ [Stage 0 - PersonPresenceGate]: Lỗi nạp {self.model_path} ({e}), dùng chế độ Pass-through.")
                self.session = None
        else:
            print(
                f"ℹ️ [Stage 0 - PersonPresenceGate]: Chưa tìm thấy {self.model_path}, "
                "tạm thời mở cổng Pass-through."
            )

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize về (128, 128), chuyển sang RGB float32 [0, 1], shape (1, 3, 128, 128)."""
        resized = cv2.resize(frame_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        return np.expand_dims(chw, axis=0)

    def predict(self, frame_bgr: np.ndarray) -> tuple[bool, float, float]:
        """
        Dự đoán xác suất có người trong khung hình.
        Trả về: (is_person_present, probability, latency_ms)
        """
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            return False, 0.0, 0.0

        # Kiểm tra nhanh nếu ảnh đen hoàn toàn (ví dụ màn hình khởi tạo camera)
        if float(np.mean(frame_bgr)) < 3.0 and float(np.std(frame_bgr)) < 5.0:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return False, 0.0, latency_ms

        if self.session is None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return True, 1.0, latency_ms

        tensor = self.preprocess(frame_bgr)
        out = self.session.run(None, {self.input_name: tensor})[0]
        prob = float(np.squeeze(out))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return (prob >= self.threshold), prob, latency_ms

    def reset(self):
        """Đặt lại trạng thái grace timer khi chuyển sang luồng video mới."""
        self.gate_open_until = 0.0

    def should_process_frame(
        self,
        frame_bgr: np.ndarray,
        has_active_tracks: bool = False,
        now: float | None = None,
    ) -> tuple[bool, float, float]:
        """
        Quyết định có cho phép frame đi tiếp vào Stage 1 (Pose + Tracking) và Stage 2 hay không.
        Trả về: (allow_stage1_stage2, person_probability, latency_ms)
        """
        if now is None:
            now = time.time()

        is_present, prob, latency_ms = self.predict(frame_bgr)
        if is_present:
            self.gate_open_until = now + self.grace_period_sec
            return True, prob, latency_ms

        # Nếu Stage 1 đang bám sát người thật (has_active_tracks) hoặc còn trong thời gian chờ grace_period_sec -> giữ cổng mở
        if has_active_tracks or now < self.gate_open_until:
            return True, prob, latency_ms

        return False, prob, latency_ms
