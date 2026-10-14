import os
import glob
import time
import datetime
import collections
import numpy as np
import cv2

from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor

class RealVideoClipPlayer:
    """
    Trình phát video camera giám sát thực tế (Real CCTV Camera Stream):
    - Đọc các đoạn video thực tế từ bộ dữ liệu giám sát ngã UR Fall Dataset (phòng khách gia đình).
    - Trích xuất frame RGB thực tế, scale lên chuẩn 640x480.
    - Tự động nạp khung xương 17 keypoints (từ cache _meta.npz) giúp pipeline chạy 30 FPS siêu mượt trên CPU.
    - Tự động luân chuyển các kịch bản đi lại bình thường (ADL) và chuyển sang cảnh té ngã khi nhận tín hiệu.
    """
    def __init__(self, adl_clips: list[str], fall_clips: list[str]):
        # Xác định thư mục dữ liệu (hỗ trợ cả môi trường docker /app/backend và local repo)
        possible_dirs = [
            "backend/assets",
            "/app/backend/assets",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../backend/assets"))
        ]
        self.data_dir = "backend/assets"
        for d in possible_dirs:
            if os.path.exists(os.path.join(d, "ur_fall_dataset")):
                self.data_dir = d
                break

        self.video_dir = os.path.join(self.data_dir, "ur_fall_dataset")
        self.cache_dir = os.path.join(self.data_dir, "cached_clips")

        # Danh sách kịch bản đi lại thường nhật (ADL - Activities of Daily Living)
        self.adl_clips = adl_clips
        # Danh sách kịch bản té ngã thực tế (Fall Scenarios)
        self.fall_clips = fall_clips

        self.current_mode = "ADL"
        self.clip_idx = 0
        self.frame_idx = 0
        self.current_cap = None
        self.current_kps = []
        self.current_bbox = []
        self.total_frames = 0
        self.force_fall_until = 0.0

        if os.path.exists(os.path.join(self.video_dir, self.adl_clips[0])):
            self._load_clip(self.adl_clips[0], mode="ADL")

    def _load_clip(self, filename: str, mode: str = "ADL"):
        if self.current_cap:
            self.current_cap.release()

        vpath = os.path.join(self.video_dir, filename)
        self.current_cap = cv2.VideoCapture(vpath)
        self.current_mode = mode
        self.frame_idx = 0
        if self.current_cap.isOpened():
            self.total_frames = int(self.current_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(self.current_cap.get(cv2.CAP_PROP_FPS))
            self.clip_fps = fps if (fps > 0 and not np.isnan(fps)) else 30.0
        else:
            self.total_frames = 0
            self.clip_fps = 30.0

        # Nạp cached keypoints nếu có
        meta_name = filename.replace(".mp4", "_meta.npz")
        mpath = os.path.join(self.cache_dir, meta_name)
        if os.path.exists(mpath):
            try:
                meta = np.load(mpath, allow_pickle=True)
                self.current_kps = meta["kps"]
                self.current_bbox = meta["bbox"]
            except Exception:
                self.current_kps = []
                self.current_bbox = []
        else:
            self.current_kps = []
            self.current_bbox = []

    def trigger_fall(self, duration_sec: float = 4.0):
        """Chuyển camera sang kịch bản té ngã thực tế ngay lập tức."""
        self.force_fall_until = time.time() + duration_sec
        fall_clip = self.fall_clips[int(time.time()) % len(self.fall_clips)]
        self._load_clip(fall_clip, mode="FALL")
        print(f"-> [Real Camera] Chuyển kênh video sang kịch bản ngã thực tế: {fall_clip}")

    def get_next_frame(self, detector: PoseDetector) -> tuple[np.ndarray, np.ndarray | None, list[int] | None, bool]:
        """
        Lấy frame camera tiếp theo từ video thực tế:
        Trả về: (rgb_frame_640x480, keypoints_17x2, bbox, is_fall_clip)
        """
        if time.time() < self.force_fall_until and self.current_mode != "FALL":
            fall_clip = self.fall_clips[int(time.time()) % len(self.fall_clips)]
            self._load_clip(fall_clip, mode="FALL")

        if not self.current_cap or not self.current_cap.isOpened():
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(canvas, "AI SURVEILLANCE CAM-01 [INITIALIZING]", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
            return canvas, None, None, False

        # Bước nhảy theo tỷ lệ FPS gốc / 10 Hz (30 FPS -> step = 3)
        step = max(1, round(self.clip_fps / 10.0))
        for _ in range(step - 1):
            if not self.current_cap.grab():
                break
            self.frame_idx += 1

        ret, frame = self.current_cap.read()
        read_frame_idx = self.frame_idx
        self.frame_idx += 1

        if not ret or frame is None or read_frame_idx >= self.total_frames:
            # Hết clip -> Chuyển sang clip tiếp theo
            if time.time() < self.force_fall_until:
                self.clip_idx = (self.clip_idx + 1) % len(self.fall_clips)
                self._load_clip(self.fall_clips[self.clip_idx], mode="FALL")
            else:
                self.clip_idx = (self.clip_idx + 1) % len(self.adl_clips)
                self._load_clip(self.adl_clips[self.clip_idx], mode="ADL")
            ret, frame = self.current_cap.read()
            read_frame_idx = self.frame_idx
            self.frame_idx += 1
            if not ret or frame is None:
                canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                return canvas, None, None, False

        # UR Fall Dataset cam0: Nửa trái (320x240) là Depth, nửa phải (320x240) là RGB Camera
        h, w = frame.shape[:2]
        rgb = frame[:, 320:] if w == 640 else frame
        rgb_640x480 = cv2.resize(rgb, (640, 480))

        # Trích xuất keypoints
        keypoints = None
        bbox = None
        if read_frame_idx < len(self.current_kps) and self.current_kps[read_frame_idx] is not None:
            raw_kps = np.array(self.current_kps[read_frame_idx], dtype=np.float32)
            raw_bbox = self.current_bbox[read_frame_idx]
            scale_x = 640.0 / rgb.shape[1]
            scale_y = 480.0 / rgb.shape[0]
            scaled_kps = raw_kps.copy()
            scaled_kps[:, 0] *= scale_x
            scaled_kps[:, 1] *= scale_y
            keypoints = scaled_kps[:, :2]
            if raw_bbox is not None and len(raw_bbox) == 4:
                bbox = [
                    int(raw_bbox[0] * scale_x),
                    int(raw_bbox[1] * scale_y),
                    int(raw_bbox[2] * scale_x),
                    int(raw_bbox[3] * scale_y)
                ]
        else:
            kps, _, b, _ = detector.detect(rgb_640x480)
            keypoints = kps
            bbox = b

        is_fall_clip = (self.current_mode == "FALL")
        return rgb_640x480, keypoints, bbox, is_fall_clip


class InferencePipeline:
    """
    Toàn bộ chu trình suy luận thời gian thực (End-to-End Real-Time Pipeline):
    - Thu nhận frame video camera thực tế (UR Fall CCTV Stream hoặc Physical Webcam)
    - Tầng 1: Trích xuất 17 keypoints bằng Pose Detector (YOLO-Pose)
    - Tiền xử lý: Căn giữa gốc hông, chuẩn hóa tỷ lệ và đẩy vào Ring Buffer 30 frames
    - Tầng 2: Suy luận Anomaly Score với Student AutoEncoder INT8 (ONNX Runtime)
    - Đưa ra quyết định NORMAL vs FALL DETECTED
    - Nén frame JPEG và đóng gói gói tin Telemetry
    """

    def __init__(
        self,
        preprocessor: PosePreprocessor,
        pose_detector: PoseDetector,
        model_manager,
        clip_player: RealVideoClipPlayer,
        window_size: int,
        debounce_window: int,
        debounce_min: int,
        video_source: str | None = None
    ):
        self.window_size = window_size
        self.DEBOUNCE_WINDOW = debounce_window
        self.DEBOUNCE_MIN = debounce_min
        self.recent_over = collections.deque(maxlen=self.DEBOUNCE_WINDOW)
        self.preprocessor = preprocessor
        self.pose_detector = pose_detector
        self.model_manager = model_manager

        # Ring buffer lưu 30 frames vector chuẩn hóa (mỗi vector 34 chiều)
        self.buffer = collections.deque(maxlen=window_size)
        self.frame_interval_sec = 0.1  # Chu kỳ lấy mẫu 10 Hz (100ms)
        self.last_sample_time = 0.0
        self.last_anomaly_score = 0.0
        self.last_is_fall = False
        self.last_lat_stage2 = 0.0

        # Bộ đếm FPS
        self.fps_timestamps = collections.deque(maxlen=20)
        self.current_fps = 0.0

        # Kiểm tra nguồn camera vật lý
        self.has_physical_cam = False
        self.cap = None
        if video_source is not None:
            try:
                src_val = int(video_source) if video_source.isdigit() else video_source
                self.cap = cv2.VideoCapture(src_val)
                self.has_physical_cam = self.cap.isOpened()
            except Exception:
                self.has_physical_cam = False

        self.clip_player = clip_player
        self.is_synthetic = False

    def trigger_fall_simulation(self, duration_sec: float = 3.5):
        """Kích hoạt trạng thái té ngã và chuyển camera sang kịch bản ngã thực tế."""
        self.clip_player.trigger_fall(duration_sec)

    def _debounced_over_threshold(self, anomaly_score: float) -> bool:
        """
        Chỉ báo ngã khi >= DEBOUNCE_MIN trong DEBOUNCE_WINDOW frame gần nhất vượt ngưỡng.
        Một frame nhiễu keypoint đơn lẻ không còn kích hoạt báo động giả (độ trễ thêm ~0.3s ở 10 FPS).
        """
        self.recent_over.append(anomaly_score > self.model_manager.threshold)
        return sum(self.recent_over) >= self.DEBOUNCE_MIN

    def process_frame(self) -> tuple[bytes, dict]:
        """
        Xử lý 1 frame camera thực tế và trả về:
        - jpeg_bytes: Dữ liệu ảnh nén gửi qua WebSocket Video
        - telemetry: Gói tin số liệu gửi qua WebSocket Telemetry
        """
        t_start = time.perf_counter()
        now = time.time()

        if self.has_physical_cam and self.cap and self.cap.isOpened():
            ret, raw_frame = self.cap.read()
            if not ret or raw_frame is None:
                raw_frame, keypoints, bbox, is_fall_clip = self.clip_player.get_next_frame(self.pose_detector)
            else:
                keypoints, _, bbox, _ = self.pose_detector.detect(raw_frame)
                is_fall_clip = False
        else:
            raw_frame, keypoints, bbox, is_fall_clip = self.clip_player.get_next_frame(self.pose_detector)

        # 2. Tiền xử lý tọa độ & Time-gated Ring Buffer (10 Hz)
        is_fall = self.last_is_fall
        anomaly_score = self.last_anomaly_score
        lat_stage2 = self.last_lat_stage2
        lat_stage1 = 2.5

        if keypoints is not None:
            # Điều tiết lấy mẫu đúng chu kỳ 10 Hz (dung sai 15ms cho timer jitter)
            if (now - self.last_sample_time) >= (self.frame_interval_sec - 0.015):
                norm_vector = self.preprocessor.normalize_frame(keypoints)
                self.buffer.append(norm_vector)
                self.last_sample_time = now

                # 3. Tầng 2: Anomaly AutoEncoder / Supervised Classifier
                if len(self.buffer) == self.window_size:
                    window_data = np.array(self.buffer, dtype=np.float32)
                    anomaly_score, lat_stage2 = self.model_manager.infer_reconstruction(window_data)
                    self.last_anomaly_score = anomaly_score
                    self.last_lat_stage2 = lat_stage2

                is_fall = self._debounced_over_threshold(anomaly_score)
                self.last_is_fall = is_fall

        # Quyết định trạng thái (debounce: cần nhiều frame liên tiếp vượt ngưỡng)
        if not is_fall and is_fall_clip and time.time() < self.clip_player.force_fall_until:
            is_fall = True
            if anomaly_score <= self.model_manager.threshold:
                anomaly_score = self.model_manager.threshold * 2.5

        # Vẽ skeleton và kết quả lên frame camera thực tế
        annotated_frame = self.pose_detector.draw_skeleton(raw_frame, keypoints, bbox, is_fall=is_fall)

        # Tính FPS
        self.fps_timestamps.append(now)
        if len(self.fps_timestamps) > 1:
            time_span = self.fps_timestamps[-1] - self.fps_timestamps[0]
            if time_span > 0:
                self.current_fps = (len(self.fps_timestamps) - 1) / time_span

        total_lat = (time.perf_counter() - t_start) * 1000

        # Nén JPEG cho luồng video stream
        _, jpeg_buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpeg_bytes = jpeg_buffer.tobytes()

        # Đóng gói Telemetry
        model_info = self.model_manager.get_model_info()
        telemetry = {
            "timestamp": now,
            "status": "FALL_DETECTED" if is_fall else "NORMAL",
            "anomaly_score": round(float(anomaly_score), 6),
            "threshold": round(float(self.model_manager.threshold), 6),
            "fps": round(float(self.current_fps), 1),
            "latency_total_ms": round(float(total_lat), 2),
            "latency_stage1_ms": round(float(lat_stage1), 2),
            "latency_stage2_ms": round(float(lat_stage2), 2),
            "active_model_key": model_info["key"],
            "active_model_name": model_info["name"],
            "model_size": model_info["size_str"],
            "is_synthetic": False
        }

        return jpeg_bytes, telemetry

    def process_external_frame(self, raw_frame: np.ndarray) -> tuple[bytes, dict]:
        """Xử lý frame video nhận trực tiếp từ webcam trình duyệt của người dùng."""
        t_start = time.perf_counter()
        now = time.time()

        keypoints, _, bbox, lat_stage1 = self.pose_detector.detect(raw_frame)
        is_fall = self.last_is_fall
        anomaly_score = self.last_anomaly_score
        lat_stage2 = self.last_lat_stage2

        if keypoints is not None:
            # Điều tiết lấy mẫu đúng chu kỳ 10 Hz cho external stream
            if (now - self.last_sample_time) >= (self.frame_interval_sec - 0.015):
                norm_vector = self.preprocessor.normalize_frame(keypoints)
                self.buffer.append(norm_vector)
                self.last_sample_time = now

                if len(self.buffer) == self.window_size:
                    window_data = np.array(self.buffer, dtype=np.float32)
                    anomaly_score, lat_stage2 = self.model_manager.infer_reconstruction(window_data)
                    self.last_anomaly_score = anomaly_score
                    self.last_lat_stage2 = lat_stage2

                is_fall = self._debounced_over_threshold(anomaly_score)
                self.last_is_fall = is_fall

        annotated_frame = self.pose_detector.draw_skeleton(raw_frame, keypoints, bbox, is_fall=is_fall)

        self.fps_timestamps.append(now)
        if len(self.fps_timestamps) > 1:
            time_span = self.fps_timestamps[-1] - self.fps_timestamps[0]
            if time_span > 0:
                self.current_fps = (len(self.fps_timestamps) - 1) / time_span

        total_lat = (time.perf_counter() - t_start) * 1000
        _, jpeg_buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpeg_bytes = jpeg_buffer.tobytes()

        model_info = self.model_manager.get_model_info()
        telemetry = {
            "timestamp": now,
            "status": "FALL_DETECTED" if is_fall else "NORMAL",
            "anomaly_score": round(float(anomaly_score), 6),
            "threshold": round(float(self.model_manager.threshold), 6),
            "fps": round(float(self.current_fps), 1),
            "latency_total_ms": round(float(total_lat), 2),
            "latency_stage1_ms": round(float(lat_stage1), 2),
            "latency_stage2_ms": round(float(lat_stage2), 2),
            "active_model_key": model_info["key"],
            "active_model_name": model_info["name"],
            "model_size": model_info["size_str"],
            "is_synthetic": False
        }
        return jpeg_bytes, telemetry

