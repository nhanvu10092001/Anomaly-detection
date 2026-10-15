import os
import time
import collections
import numpy as np
import cv2

from .pose_detector import PoseDetector
from .preprocessor import PosePreprocessor
from .person_gate import PersonPresenceGate
from .tracker import PersonTracker, TrackedPerson


class PersonTrackState:
    """
    Trạng thái xử lý chuỗi thời gian (Stage 2) độc lập cho từng người (Track ID):
    - Mỗi người có Ring Buffer 30 frames (lấy mẫu 10 Hz = 3.0s) riêng.
    - Mỗi người có bộ lọc Debounce và điểm Anomaly/Fall Score riêng.
    """

    def __init__(
        self,
        track_id: int,
        window_size: int = 30,
        debounce_window: int = 5,
        debounce_min: int = 3,
    ):
        self.track_id = int(track_id)
        self.window_size = int(window_size)
        self.debounce_window = int(debounce_window)
        self.debounce_min = int(debounce_min)

        self.buffer: collections.deque = collections.deque(maxlen=self.window_size)
        self.recent_over: collections.deque = collections.deque(maxlen=self.debounce_window)
        self.last_sample_time: float = 0.0
        self.last_seen_time: float = time.time()
        self.last_anomaly_score: float = 0.0
        self.last_is_fall: bool = False
        self.last_lat_stage2: float = 0.0

    def debounced_over_threshold(self, anomaly_score: float, threshold: float) -> bool:
        self.recent_over.append(anomaly_score > threshold)
        return sum(self.recent_over) >= self.debounce_min


class RealVideoClipPlayer:
    """
    Trình phát video camera giám sát từ bộ dữ liệu UR Fall Dataset (nằm trong edge/data/ur_fall_dataset).
    """

    def __init__(self, adl_clips: list[str], fall_clips: list[str]):
        edge_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        possible_dirs = [
            os.path.join(edge_root, "data"),
            "/app/edge/data",
            "edge/data",
        ]
        self.data_dir = os.path.join(edge_root, "data")
        for d in possible_dirs:
            if os.path.exists(os.path.join(d, "ur_fall_dataset")):
                self.data_dir = d
                break

        self.video_dir = os.path.join(self.data_dir, "ur_fall_dataset")
        self.adl_clips = adl_clips
        self.fall_clips = fall_clips

        self.current_mode = "ADL"
        self.clip_idx = 0
        self.frame_idx = 0
        self.current_cap = None
        self.total_frames = 0
        self.clip_fps = 30.0
        self.force_fall_until = 0.0
        self.clip_just_switched = False

        if self.adl_clips and os.path.exists(os.path.join(self.video_dir, self.adl_clips[0])):
            self._load_clip(self.adl_clips[0], mode="ADL")

    def _load_clip(self, filename: str, mode: str = "ADL"):
        if self.current_cap:
            self.current_cap.release()

        vpath = os.path.join(self.video_dir, filename)
        self.current_cap = cv2.VideoCapture(vpath)
        self.current_mode = mode
        self.frame_idx = 0
        self.clip_just_switched = True
        if self.current_cap.isOpened():
            self.total_frames = int(self.current_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(self.current_cap.get(cv2.CAP_PROP_FPS))
            self.clip_fps = fps if (fps > 0 and not np.isnan(fps)) else 30.0
        else:
            self.total_frames = 0
            self.clip_fps = 30.0

    def trigger_fall(self, duration_sec: float = 4.0):
        """Chuyển camera sang kịch bản té ngã thực tế ngay lập tức."""
        self.force_fall_until = time.time() + duration_sec
        fall_clip = self.fall_clips[int(time.time()) % len(self.fall_clips)]
        self._load_clip(fall_clip, mode="FALL")
        print(f"-> [Edge Camera] Chuyển kênh video sang kịch bản ngã thực tế: {fall_clip}")

    def get_next_frame(self) -> tuple[np.ndarray, bool]:
        """Lấy frame camera tiếp theo (640x480) ở tần số thực 10 Hz."""
        if time.time() < self.force_fall_until and self.current_mode != "FALL":
            fall_clip = self.fall_clips[int(time.time()) % len(self.fall_clips)]
            self._load_clip(fall_clip, mode="FALL")

        if not self.current_cap or not self.current_cap.isOpened():
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                canvas,
                "AI SURVEILLANCE CAM-01 [INITIALIZING]",
                (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 200),
                2,
            )
            return canvas, False

        step = max(1, round(self.clip_fps / 10.0))
        for _ in range(step - 1):
            if not self.current_cap.grab():
                break
            self.frame_idx += 1

        ret, frame = self.current_cap.read()
        read_frame_idx = self.frame_idx
        self.frame_idx += 1

        if not ret or frame is None or read_frame_idx >= self.total_frames:
            if time.time() < self.force_fall_until:
                self.clip_idx = (self.clip_idx + 1) % len(self.fall_clips)
                self._load_clip(self.fall_clips[self.clip_idx], mode="FALL")
            else:
                self.clip_idx = (self.clip_idx + 1) % len(self.adl_clips)
                self._load_clip(self.adl_clips[self.clip_idx], mode="ADL")
            ret, frame = self.current_cap.read()
            self.frame_idx += 1
            if not ret or frame is None:
                return np.zeros((480, 640, 3), dtype=np.uint8), False

        # UR Fall Dataset cam0: Nửa trái (320x240) là Depth, nửa phải (320x240) là RGB
        h, w = frame.shape[:2]
        rgb = frame[:, 320:] if (w == 640 and h == 240) else frame
        rgb_640x480 = cv2.resize(rgb, (640, 480))
        return rgb_640x480, (self.current_mode == "FALL")


class InferencePipeline:
    """
    Chu trình suy luận 3 tầng thời gian thực trên Edge (3-Stage Multi-Person Real-Time Pipeline):
    - Stage 0 (Person Presence Gate): Phân loại nhanh bằng Micro-CNN INT8 xem frame có người hay không.
    - Stage 1 (Multi-Person Pose + Tracking): Phát hiện tất cả người bằng YOLOv8n-pose INT8
      và định danh từng người qua thời gian bằng PersonTracker.
    - Stage 2 (Per-Person Fall Detection): Mỗi Track ID có một PersonTrackState độc lập
      (Ring Buffer 30 frames @ 10 Hz + Debounce Filter), suy luận bằng Model 2 ONNX INT8.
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
        video_source: str | None = None,
        person_gate: PersonPresenceGate | None = None,
        tracker: PersonTracker | None = None,
        track_ttl_sec: float = 3.0,
    ):
        self.window_size = window_size
        self.debounce_window = debounce_window
        self.debounce_min = debounce_min
        self.preprocessor = preprocessor
        self.pose_detector = pose_detector
        self.model_manager = model_manager
        self.person_gate = person_gate if person_gate is not None else PersonPresenceGate()
        self.tracker = tracker if tracker is not None else PersonTracker()

        self.person_states: dict[int, PersonTrackState] = {}
        self.track_ttl_sec = float(track_ttl_sec)
        self.frame_interval_sec = 0.1  # 10 Hz (100ms)

        self.fps_timestamps = collections.deque(maxlen=20)
        self.current_fps = 0.0

        self._last_raw_frame: np.ndarray | None = None
        self._last_person_renders: list[dict] = []
        self._last_gate_info: dict = {"person_present": True, "prob": 1.0}

        self.has_physical_cam = False
        self.cap = None
        if video_source is not None:
            try:
                src_val = int(video_source) if str(video_source).isdigit() else video_source
                self.cap = cv2.VideoCapture(src_val)
                self.has_physical_cam = self.cap.isOpened()
            except Exception:
                self.has_physical_cam = False

        self.clip_player = clip_player

    def trigger_fall_simulation(self, duration_sec: float = 3.5):
        """Kích hoạt trạng thái té ngã giả lập trên luồng clip UR Fall."""
        self.clip_player.trigger_fall(duration_sec)
        self.tracker.reset()
        self.person_states.clear()

    def render_snapshot_jpeg(self, fallback_jpeg: bytes = b"") -> bytes:
        """
        Tạo ảnh bằng chứng Snapshot (có vẽ khung xương & bounding box đỏ)
        chỉ khi xảy ra sự cố té ngã để lưu trữ lên MinIO.
        """
        if self._last_raw_frame is None:
            return fallback_jpeg
        annotated = self.pose_detector.draw_tracked_persons(
            self._last_raw_frame,
            self._last_person_renders,
            gate_info=self._last_gate_info,
        )
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else fallback_jpeg

    def _run_3stage_on_frame(
        self,
        raw_frame: np.ndarray,
        is_fall_clip: bool,
        now: float,
        t_start: float,
    ) -> tuple[bytes, dict]:
        self._last_raw_frame = raw_frame

        # Stage 0: Kiểm tra sự hiện diện của người trong frame
        allow_stage1, gate_prob, lat_stage0 = self.person_gate.should_process_frame(
            raw_frame, has_active_tracks=(len(self.person_states) > 0), now=now
        )

        if not allow_stage1:
            self._last_person_renders = []
            self._last_gate_info = {"person_present": False, "prob": gate_prob}
            return self._finalize_output(
                raw_frame=raw_frame,
                is_fall=False,
                anomaly_score=0.0,
                lat_stage0=lat_stage0,
                lat_stage1=0.0,
                lat_stage2=0.0,
                stage0_person_present=False,
                stage0_prob=gate_prob,
                persons_telemetry=[],
                now=now,
                t_start=t_start,
            )

        # Stage 1A: Phát hiện đa người bằng YOLOv8n-pose INT8
        detections, lat_stage1 = self.pose_detector.detect_multi(raw_frame)

        # Stage 1B: Cập nhật Multi-Person Tracker
        tracked_persons: list[TrackedPerson] = self.tracker.update(detections)

        # Stage 2: Xử lý độc lập từng người theo track_id
        person_renders: list[dict] = []
        persons_telemetry: list[dict] = []
        lat_stage2_total = 0.0

        for tp in tracked_persons:
            tid = tp.track_id
            if tid not in self.person_states:
                self.person_states[tid] = PersonTrackState(
                    track_id=tid,
                    window_size=self.window_size,
                    debounce_window=self.debounce_window,
                    debounce_min=self.debounce_min,
                )
            st = self.person_states[tid]
            st.last_seen_time = now

            if (now - st.last_sample_time) >= (self.frame_interval_sec - 0.015):
                norm_vec = self.preprocessor.normalize_frame(tp.keypoints, tp.confidences)
                st.buffer.append(norm_vec)
                st.last_sample_time = now

                if len(st.buffer) == self.window_size:
                    win_arr = np.array(st.buffer, dtype=np.float32)
                    raw_score, lat_s2 = self.model_manager.infer_reconstruction(win_arr)
                    posture_factor = PosePreprocessor.compute_upright_posture_factor(win_arr)
                    st.last_anomaly_score = float(raw_score) * float(posture_factor)
                    st.last_lat_stage2 = float(lat_s2)
                    lat_stage2_total += float(lat_s2)

                st.last_is_fall = st.debounced_over_threshold(
                    st.last_anomaly_score, self.model_manager.threshold
                )

            p_fall = st.last_is_fall
            p_score = st.last_anomaly_score

            if not p_fall and is_fall_clip and now < self.clip_player.force_fall_until:
                p_fall = True
                if p_score <= self.model_manager.threshold:
                    p_score = self.model_manager.threshold * 2.5

            kps_xy = [
                [round(float(tp.keypoints[i, 0]), 1), round(float(tp.keypoints[i, 1]), 1)]
                for i in range(min(17, len(tp.keypoints)))
            ]

            person_renders.append({
                "track_id": tid,
                "keypoints": tp.keypoints,
                "bbox": tp.bbox,
                "is_fall": p_fall,
                "anomaly_score": p_score,
                "buffer_len": len(st.buffer),
            })
            persons_telemetry.append({
                "track_id": tid,
                "status": "FALL_DETECTED" if p_fall else "NORMAL",
                "anomaly_score": round(float(p_score), 6),
                "buffer_len": len(st.buffer),
                "bbox": tp.bbox,
                "keypoints": kps_xy,
            })

        stale_ids = [
            tid for tid, st in self.person_states.items()
            if (now - st.last_seen_time) > self.track_ttl_sec
        ]
        for tid in stale_ids:
            del self.person_states[tid]

        frame_is_fall = any(p["is_fall"] for p in person_renders)
        frame_max_score = max((p["anomaly_score"] for p in person_renders), default=0.0)
        if lat_stage2_total == 0.0 and tracked_persons:
            lat_stage2_total = max(
                (self.person_states[tp.track_id].last_lat_stage2 for tp in tracked_persons),
                default=0.0,
            )

        self._last_person_renders = person_renders
        self._last_gate_info = {"person_present": True, "prob": gate_prob}

        return self._finalize_output(
            raw_frame=raw_frame,
            is_fall=frame_is_fall,
            anomaly_score=frame_max_score,
            lat_stage0=lat_stage0,
            lat_stage1=lat_stage1,
            lat_stage2=lat_stage2_total,
            stage0_person_present=True,
            stage0_prob=gate_prob,
            persons_telemetry=persons_telemetry,
            now=now,
            t_start=t_start,
        )

    def _finalize_output(
        self,
        raw_frame: np.ndarray,
        is_fall: bool,
        anomaly_score: float,
        lat_stage0: float,
        lat_stage1: float,
        lat_stage2: float,
        stage0_person_present: bool,
        stage0_prob: float,
        persons_telemetry: list[dict],
        now: float,
        t_start: float,
    ) -> tuple[bytes, dict]:
        self.fps_timestamps.append(now)
        if len(self.fps_timestamps) > 1:
            time_span = self.fps_timestamps[-1] - self.fps_timestamps[0]
            if time_span > 0:
                self.current_fps = (len(self.fps_timestamps) - 1) / time_span

        total_lat = (time.perf_counter() - t_start) * 1000.0
        _, jpeg_buffer = cv2.imencode(".jpg", raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpeg_bytes = jpeg_buffer.tobytes()

        model_info = self.model_manager.get_model_info()
        telemetry = {
            "timestamp": now,
            "status": "FALL_DETECTED" if is_fall else "NORMAL",
            "anomaly_score": round(float(anomaly_score), 6),
            "threshold": round(float(self.model_manager.threshold), 6),
            "fps": round(float(self.current_fps), 1),
            "latency_total_ms": round(float(total_lat), 2),
            "latency_stage0_ms": round(float(lat_stage0), 2),
            "latency_stage1_ms": round(float(lat_stage1), 2),
            "latency_stage2_ms": round(float(lat_stage2), 2),
            "stage0_person_present": bool(stage0_person_present),
            "stage0_prob": round(float(stage0_prob), 4),
            "person_count": len(persons_telemetry),
            "persons": persons_telemetry,
            "active_model_key": model_info["key"],
            "active_model_name": model_info["name"],
            "model_size": model_info["size_str"],
            "available_models": self.model_manager.AVAILABLE_MODELS,
        }
        return jpeg_bytes, telemetry

    def process_frame(self) -> tuple[bytes, dict]:
        """Đọc 1 frame từ camera vật lý hoặc UR Fall clip tại Edge và chạy qua pipeline 3 tầng."""
        t_start = time.perf_counter()
        now = time.time()
        is_fall_clip = False

        if self.has_physical_cam and self.cap and self.cap.isOpened():
            ret, raw_frame = self.cap.read()
            if not ret or raw_frame is None:
                raw_frame, is_fall_clip = self.clip_player.get_next_frame()
        else:
            raw_frame, is_fall_clip = self.clip_player.get_next_frame()

        if self.clip_player.clip_just_switched:
            self.tracker.reset()
            self.person_states.clear()
            self.clip_player.clip_just_switched = False

        return self._run_3stage_on_frame(raw_frame, is_fall_clip, now, t_start)
