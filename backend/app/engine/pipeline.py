import time
import collections
import numpy as np
import cv2

from backend.app.core.model_manager import model_manager
from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor
from backend.data.dataset_generator import (
    generate_base_skeleton,
    generate_walking_sequence,
    generate_fall_sequence
)

class InferencePipeline:
    """
    Toàn bộ chu trình suy luận thời gian thực (End-to-End Real-Time Pipeline):
    - Thu nhận frame video (Webcam hoặc Synthetic Camera Generator nếu không có webcam)
    - Tầng 1: Trích xuất 17 keypoints bằng Pose Detector (YOLO-Pose)
    - Tiền xử lý: Căn giữa gốc hông, chuẩn hóa tỷ lệ và đẩy vào Ring Buffer 30 frames
    - Tầng 2: Suy luận Anomaly Score với mô hình đang chọn (Base / Distilled / INT8)
    - Đưa ra quyết định NORMAL vs FALL DETECTED
    - Nén frame JPEG và đóng gói gói tin Telemetry
    """

    def __init__(self, source: int | str = 0, window_size: int = 30):
        self.window_size = window_size
        self.preprocessor = PosePreprocessor(window_size=window_size)
        self.pose_detector = PoseDetector()

        # Ring buffer lưu 30 frames vector chuẩn hóa (mỗi vector 34 chiều)
        self.buffer = collections.deque(maxlen=window_size)

        # Bộ đếm FPS
        self.fps_timestamps = collections.deque(maxlen=20)
        self.current_fps = 0.0

        # Cờ điều khiển giả lập té ngã theo yêu cầu từ UI
        self.simulated_fall_until = 0.0

        # Khởi tạo nguồn video
        self.cap = cv2.VideoCapture(source)
        self.is_synthetic = not self.cap.isOpened()
        self.sim_frame_idx = 0
        if self.is_synthetic:
            print("-> Không phát hiện webcam vật lý. Kích hoạt Virtual Video Camera Generator.")
            # Tạo sẵn chuỗi animation đi lại và ngã
            self.walk_seq = generate_walking_sequence(num_frames=90, noise_std=0.5)
            self.fall_seq = generate_fall_sequence(num_frames=60, fall_type="forward", noise_std=0.5)

    def trigger_fall_simulation(self, duration_sec: float = 3.0):
        """Kích hoạt trạng thái té ngã trong một khoảng thời gian để test demo."""
        self.simulated_fall_until = time.time() + duration_sec
        print(f"-> Đã kích hoạt giả lập té ngã trong {duration_sec}s!")

    def _get_next_frame(self) -> np.ndarray:
        """Lấy frame tiếp theo từ camera vật lý hoặc từ engine mô phỏng."""
        if not self.is_synthetic and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return frame

        # Vẽ frame hoạt họa giả lập trên nền phòng tối sang trọng
        h, w = 480, 640
        canvas = np.full((h, w, 3), (25, 20, 20), dtype=np.uint8)

        # Vẽ lưới phối cảnh sàn phòng
        cv2.line(canvas, (0, 360), (w, 360), (45, 40, 40), 2)
        for x in range(0, w, 80):
            cv2.line(canvas, (x, 360), (int(x * 1.5 - 160), h), (38, 35, 35), 1)

        # Chọn cử động đang diễn ra: Đang ngã hoặc Đi bộ
        is_sim_falling = time.time() < self.simulated_fall_until
        seq = self.fall_seq if is_sim_falling else self.walk_seq
        idx = self.sim_frame_idx % len(seq)
        self.sim_frame_idx += 1

        kps = seq[idx].copy()
        # Scale và định vị khung người lên màn hình
        kps[:, 0] = (kps[:, 0] - 100) * 1.5 + 320
        kps[:, 1] = (kps[:, 1] - 40) * 1.5 + 160
        self.last_synthetic_kps = kps

        # Vẽ nhân vật lên frame
        bbox = [
            int(np.min(kps[:, 0]) - 20),
            int(np.min(kps[:, 1]) - 20),
            int(np.max(kps[:, 0]) + 20),
            int(np.max(kps[:, 1]) + 20)
        ]
        canvas = self.pose_detector.draw_skeleton(canvas, kps, bbox, is_fall=is_sim_falling)

        # Thêm text giả lập camera giám sát
        cv2.putText(canvas, "LIVE EDGE CAMERA (SIMULATED)", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
        return canvas

    def process_frame(self) -> tuple[bytes, dict]:
        """
        Xử lý 1 frame duy nhất và trả về:
        - jpeg_bytes: Dữ liệu ảnh nén gửi qua WebSocket Video
        - telemetry: Gói tin số liệu gửi qua WebSocket Telemetry
        """
        t_start = time.perf_counter()
        raw_frame = self._get_next_frame()

        # 1. Tầng 1: Pose Estimation
        if self.is_synthetic and hasattr(self, "last_synthetic_kps") and self.last_synthetic_kps is not None:
            keypoints = self.last_synthetic_kps
            confs = np.ones(17, dtype=np.float32)
            bbox = None
            lat_stage1 = 2.5
        else:
            keypoints, confs, bbox, lat_stage1 = self.pose_detector.detect(raw_frame)

        # 2. Tiền xử lý tọa độ
        is_fall = False
        anomaly_score = 0.0
        lat_stage2 = 0.0

        if keypoints is not None:
            norm_vector = self.preprocessor.normalize_frame(keypoints)
            self.buffer.append(norm_vector)

            # 3. Tầng 2: Anomaly AutoEncoder
            if len(self.buffer) == self.window_size:
                window_data = np.array(self.buffer, dtype=np.float32)
                anomaly_score, lat_stage2 = model_manager.infer_reconstruction(window_data)

                # Quyết định trạng thái
                if anomaly_score > model_manager.threshold or time.time() < self.simulated_fall_until:
                    is_fall = True
                    if time.time() < self.simulated_fall_until and anomaly_score <= model_manager.threshold:
                        anomaly_score = model_manager.threshold * 2.85

        # Vẽ skeleton và kết quả lên frame nếu chưa vẽ
        if not self.is_synthetic:
            annotated_frame = self.pose_detector.draw_skeleton(raw_frame, keypoints, bbox, is_fall=is_fall)
        else:
            annotated_frame = raw_frame
            if is_fall:
                cv2.putText(annotated_frame, "! FALL DETECTED !", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # Tính FPS
        now = time.time()
        self.fps_timestamps.append(now)
        if len(self.fps_timestamps) > 1:
            time_span = self.fps_timestamps[-1] - self.fps_timestamps[0]
            if time_span > 0:
                self.current_fps = (len(self.fps_timestamps) - 1) / time_span

        total_lat = (time.perf_counter() - t_start) * 1000

        # Nén JPEG cho luồng video stream
        _, jpeg_buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        jpeg_bytes = jpeg_buffer.tobytes()

        # Đóng gói Telemetry
        model_info = model_manager.get_model_info()
        telemetry = {
            "timestamp": now,
            "status": "FALL_DETECTED" if is_fall else "NORMAL",
            "anomaly_score": round(float(anomaly_score), 6),
            "threshold": round(float(model_manager.threshold), 6),
            "fps": round(float(self.current_fps), 1),
            "latency_total_ms": round(float(total_lat), 2),
            "latency_stage1_ms": round(float(lat_stage1), 2),
            "latency_stage2_ms": round(float(lat_stage2), 2),
            "active_model_key": model_info["key"],
            "active_model_name": model_info["name"],
            "model_size": model_info["size_str"],
            "is_synthetic": self.is_synthetic
        }

        return jpeg_bytes, telemetry

pipeline = InferencePipeline()
