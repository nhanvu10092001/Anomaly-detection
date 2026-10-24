from __future__ import annotations
import os
import time
import threading
import collections
import json
from pathlib import Path

import numpy as np
import cv2

from .pose_detector import PoseDetector
from .preprocessor import PosePreprocessor
from .person_gate import PersonPresenceGate
from .tracker import PersonTracker, TrackedPerson


_RAM_CACHE = {"t": 0.0, "rss": 0.0, "pct": 0.0}


def _ram_usage() -> tuple[float, float]:
    """RAM của tiến trình Edge (MB) và % RAM hệ thống; cache 1 giây để không tốn CPU ở 10 Hz."""
    now = time.time()
    if now - _RAM_CACHE["t"] < 1.0:
        return _RAM_CACHE["rss"], _RAM_CACHE["pct"]
    rss, pct = 0.0, 0.0
    try:
        import psutil
        rss = psutil.Process(os.getpid()).memory_info().rss / 1048576.0
        pct = float(psutil.virtual_memory().percent)
    except Exception:
        try:  # dự phòng khi không có psutil (Linux: ru_maxrss tính bằng KB, là mức đỉnh)
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            pass
    _RAM_CACHE.update(t=now, rss=rss, pct=pct)
    return rss, pct


def _load_model_stats() -> dict:
    """Đọc edge/assets/model_stats.json (sinh bởi ml_pipeline/measure_model_stats.py); thiếu thì trả {}."""
    try:
        return json.loads((Path(__file__).resolve().parent.parent / "assets" / "model_stats.json").read_text())
    except Exception:
        return {}


_MODEL_STATS = _load_model_stats()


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
        window_size: int,
        debounce_window: int,
        debounce_min: int,
        video_source: int | str = 0,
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

        self.video_source = 0 if video_source is None else video_source
        self.cap: cv2.VideoCapture | None = None
        self._last_cam_retry: float = 0.0
        # --- Trạng thái dùng chung giữa luồng camera 60 Hz và luồng AI 10 Hz ---
        self._cap_lock = threading.Lock()      # bảo vệ cap.read()/mở lại camera
        self._frame_lock = threading.Lock()    # bảo vệ frame mới nhất
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_cam_ok: bool = False
        self.stream_fps_timestamps = collections.deque(maxlen=60)
        self._open_camera()

    def _open_camera(self) -> bool:
        """Mở kết nối tới thiết bị camera vật lý (/dev/video*) hoặc luồng RTSP/HTTP thực tế."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        src = self.video_source
        src_val = int(src) if str(src).isdigit() else src
        try:
            if isinstance(src_val, int) and os.name != "nt":
                cap = cv2.VideoCapture(src_val, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(src_val)
            else:
                cap = cv2.VideoCapture(src_val)

            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.cap = cap
                print(f"✓ [Edge Camera] Đã mở luồng camera thực tế từ nguồn: {src_val}")
                return True
        except Exception as e:
            print(f"⚠️ [Edge Camera] Không thể mở nguồn camera '{src_val}': {e}")

        self.cap = None
        return False

    def capture_raw_frame(self) -> tuple[np.ndarray | None, bool]:
        """Đọc 1 frame thô từ camera (gọi bởi luồng camera 60 Hz). Trả về (frame, camera_ok)."""
        with self._cap_lock:
            now = time.time()
            if self.cap is None or not self.cap.isOpened():
                if (now - self._last_cam_retry) >= 2.0:
                    self._last_cam_retry = now
                    self._open_camera()

            cap = self.cap
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    if w != 640 or h != 480:
                        frame = cv2.resize(frame, (640, 480))
                    with self._frame_lock:
                        self._latest_raw_frame = frame
                        self._latest_cam_ok = True
                    self.stream_fps_timestamps.append(now)
                    return frame, True
                # Mất camera (hoặc hết file video) -> đóng để chu kỳ sau tự mở lại
                try:
                    cap.release()
                except Exception:
                    pass
                self.cap = None

        with self._frame_lock:
            self._latest_raw_frame = None
            self._latest_cam_ok = False
        return None, False

    def get_latest_raw_frame(self) -> tuple[np.ndarray | None, bool]:
        """Lấy frame mới nhất đã đọc bởi luồng camera (không chặn, không đọc camera)."""
        with self._frame_lock:
            return self._latest_raw_frame, self._latest_cam_ok

    def encode_jpeg(self, frame: np.ndarray | None, quality: int = 75) -> bytes:
        """Mã hóa 1 frame thành JPEG để stream lên Frontend."""
        if frame is None:
            return b""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        return buf.tobytes() if ok else b""

    def reset_stream_fps(self) -> None:
        """Xóa bộ đếm FPS của luồng camera (gọi khi Frontend ngừng xem)."""
        self.stream_fps_timestamps.clear()

    def _stream_fps(self) -> float:
        ts = list(self.stream_fps_timestamps)
        if len(ts) < 2 or (time.time() - ts[-1]) > 1.0:
            return 0.0
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0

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
                camera_connected=True,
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

                if len(st.buffer) >= 12:
                    if len(st.buffer) < self.window_size:
                        pad_n = self.window_size - len(st.buffer)
                        buf_arr = np.asarray(st.buffer, dtype=np.float32)
                        win_arr = np.concatenate(
                            [np.repeat(buf_arr[:1], pad_n, axis=0), buf_arr],
                            axis=0,
                        )
                    else:
                        win_arr = np.array(st.buffer, dtype=np.float32)
                    raw_score, lat_s2 = self.model_manager.infer_reconstruction(win_arr)
                    posture_factor = PosePreprocessor.compute_upright_posture_factor(win_arr)
                    st.last_anomaly_score = float(raw_score) * float(posture_factor)
                    st.last_raw_score = float(raw_score)
                    st.last_posture_factor = float(posture_factor)
                    st.last_lat_stage2 = float(lat_s2)
                    lat_stage2_total += float(lat_s2)

                st.last_is_fall = st.debounced_over_threshold(
                    st.last_anomaly_score, self.model_manager.threshold
                )

            p_fall = st.last_is_fall
            p_score = st.last_anomaly_score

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
                "raw_score": round(float(getattr(st, "last_raw_score", 0.0)), 6),
                "posture_factor": round(float(getattr(st, "last_posture_factor", 1.0)), 4),
                "over_count": int(sum(st.recent_over)),
                "debounce_min": int(st.debounce_min),
                "debounce_window": int(st.debounce_window),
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
            camera_connected=True,
        )

    def _finalize_output(
        self,
        raw_frame: np.ndarray | None,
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
        camera_connected: bool = True,
    ) -> tuple[bytes, dict]:
        if camera_connected:
            self.fps_timestamps.append(now)
            if len(self.fps_timestamps) > 1:
                time_span = self.fps_timestamps[-1] - self.fps_timestamps[0]
                if time_span > 0:
                    self.current_fps = (len(self.fps_timestamps) - 1) / time_span
        else:
            self.current_fps = 0.0

        total_lat = (time.perf_counter() - t_start) * 1000.0 if camera_connected else 0.0
        if raw_frame is not None and camera_connected:
            _, jpeg_buffer = cv2.imencode(".jpg", raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            jpeg_bytes = jpeg_buffer.tobytes()
        else:
            jpeg_bytes = b""

        model_info = self.model_manager.get_model_info()
        ram_mb, ram_pct = _ram_usage()
        telemetry = {
            "timestamp": now,
            "camera_connected": camera_connected,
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
            "ram_mb": round(ram_mb, 1),
            "ram_percent": round(ram_pct, 1),
            "model_stats": _MODEL_STATS,
        }
        return jpeg_bytes, telemetry

    def process_frame(
        self,
        raw_frame: np.ndarray | None = None,
        camera_connected: bool | None = None,
        encode_output_jpeg: bool = True,
    ) -> tuple[bytes, dict]:
        """
        Chạy pipeline 3 tầng trên 1 frame.
        - Có truyền raw_frame (kiểu mới): dùng frame do luồng camera cung cấp.
        - Không truyền gì (kiểu cũ): tự đọc 1 frame từ camera.
        """
        t_start = time.perf_counter()
        now = time.time()

        if raw_frame is None and camera_connected is None:
            raw_frame, camera_connected = self.capture_raw_frame()

        if raw_frame is not None and camera_connected:
            # copy để luồng camera ghi đè frame mới không ảnh hưởng frame đang suy luận
            jpeg_bytes, telemetry = self._run_3stage_on_frame(raw_frame.copy(), now, t_start)
            stream_fps = self._stream_fps()
            if stream_fps > 0:
                telemetry["fps"] = round(float(stream_fps), 1)
        else:
            jpeg_bytes, telemetry = self._finalize_output(
                raw_frame=None,
                is_fall=False,
                anomaly_score=0.0,
                lat_stage0=0.0,
                lat_stage1=0.0,
                lat_stage2=0.0,
                stage0_person_present=False,
                stage0_prob=0.0,
                persons_telemetry=[],
                now=now,
                t_start=t_start,
                camera_connected=False,
            )

        return (jpeg_bytes if encode_output_jpeg else b""), telemetry
