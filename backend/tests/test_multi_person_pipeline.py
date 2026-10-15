import numpy as np
from unittest.mock import MagicMock

from backend.app.engine.preprocessor import PosePreprocessor
from backend.app.engine.person_gate import PersonPresenceGate
from backend.app.engine.tracker import PersonTracker
from backend.app.engine.pipeline import InferencePipeline


def _make_standing_kps(cx: float, cy: float) -> np.ndarray:
    """Tạo bộ 17 keypoints người đứng thẳng quanh tâm (cx, cy)."""
    kps = np.zeros((17, 2), dtype=np.float32)
    # Đầu (0..4)
    for i in range(5):
        kps[i] = [cx + (i - 2) * 3.0, cy - 60.0]
    # Vai (5, 6)
    kps[5] = [cx - 18.0, cy - 35.0]
    kps[6] = [cx + 18.0, cy - 35.0]
    # Tay (7..10)
    kps[7] = [cx - 24.0, cy - 10.0]
    kps[8] = [cx + 24.0, cy - 10.0]
    kps[9] = [cx - 26.0, cy + 15.0]
    kps[10] = [cx + 26.0, cy + 15.0]
    # Hông (11, 12)
    kps[11] = [cx - 12.0, cy]
    kps[12] = [cx + 12.0, cy]
    # Gối (13, 14) & Mắt cá (15, 16)
    kps[13] = [cx - 12.0, cy + 35.0]
    kps[14] = [cx + 12.0, cy + 35.0]
    kps[15] = [cx - 12.0, cy + 70.0]
    kps[16] = [cx + 12.0, cy + 70.0]
    return kps


def _make_fallen_kps(cx: float, cy: float) -> np.ndarray:
    """Tạo bộ 17 keypoints người nằm ngang trên sàn quanh tâm (cx, cy)."""
    kps = np.zeros((17, 2), dtype=np.float32)
    for i in range(5):
        kps[i] = [cx - 55.0, cy + (i - 2) * 2.0]
    kps[5] = [cx - 35.0, cy - 12.0]
    kps[6] = [cx - 35.0, cy + 12.0]
    kps[7] = [cx - 15.0, cy - 18.0]
    kps[8] = [cx - 15.0, cy + 18.0]
    kps[9] = [cx - 5.0, cy - 20.0]
    kps[10] = [cx - 5.0, cy + 20.0]
    kps[11] = [cx, cy - 10.0]
    kps[12] = [cx, cy + 10.0]
    kps[13] = [cx + 35.0, cy - 10.0]
    kps[14] = [cx + 35.0, cy + 10.0]
    kps[15] = [cx + 65.0, cy - 10.0]
    kps[16] = [cx + 65.0, cy + 10.0]
    return kps


def test_stage0_person_gate_skips_pipeline_when_empty():
    """
    Kiểm tra Stage 0 (PersonPresenceGate):
    Khi frame không có người (trả về False), pipeline phải dừng ngay tại Stage 0,
    KHÔNG gọi PoseDetector (Stage 1) và KHÔNG gọi Model 2 (Stage 2).
    """
    preprocessor = PosePreprocessor(window_size=30)
    fake_detector = MagicMock()
    fake_manager = MagicMock()
    fake_manager.threshold = 0.4
    fake_manager.get_model_info.return_value = {"key": "mock", "name": "Mock", "size_str": "1 KB"}

    fake_gate = MagicMock(spec=PersonPresenceGate)
    fake_gate.should_process_frame.return_value = (False, 0.04, 0.35)

    pipeline = InferencePipeline(
        preprocessor=preprocessor,
        pose_detector=fake_detector,
        model_manager=fake_manager,
        clip_player=MagicMock(),
        window_size=30,
        debounce_window=5,
        debounce_min=3,
        video_source=None,
        person_gate=fake_gate,
        tracker=PersonTracker(),
    )

    empty_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    _, tel = pipeline.process_external_frame(empty_frame, now=1000.0)

    assert tel["stage0_person_present"] is False
    assert tel["person_count"] == 0
    assert tel["latency_stage1_ms"] == 0.0
    assert tel["latency_stage2_ms"] == 0.0
    assert tel["status"] == "NORMAL"
    fake_detector.detect.assert_not_called()
    fake_manager.infer_reconstruction.assert_not_called()


def test_stage1_and_stage2_multi_person_tracking_and_independent_fall():
    """
    Kiểm tra Stage 1B (PersonTracker) + Stage 2 (Per-Person Buffer & Fall Detection):
    Giả lập 2 người trong cùng khung hình suốt 35 bước lấy mẫu 10 Hz (3.5 giây):
    - Person #1 (bên trái, x=150): Đi bộ bình thường (luôn đứng thẳng) -> NORMAL
    - Person #2 (bên phải, x=460): Bị ngã nằm ngang -> FALL_DETECTED
    Đảm bảo:
    1. Tracker giữ nguyên Track ID #1 và #2 xuyên suốt 35 frames.
    2. Buffer 30 frames của ID #1 và ID #2 tách biệt hoàn toàn.
    3. Chỉ có ID #2 báo FALL_DETECTED, còn ID #1 vẫn là NORMAL.
    """
    preprocessor = PosePreprocessor(window_size=30)
    fake_detector = MagicMock()
    fake_detector.draw_skeleton.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

    fake_gate = MagicMock(spec=PersonPresenceGate)
    fake_gate.should_process_frame.return_value = (True, 0.96, 0.40)

    # Model 2 mock: nếu độ biến thiên trục X lớn hơn trục Y (nằm ngang) -> điểm ngã cao (0.92), ngược lại (0.05)
    def side_effect_infer(window_30x34: np.ndarray):
        pts = window_30x34.reshape(30, 17, 2)
        span_x = float(np.max(pts[-1, :, 0]) - np.min(pts[-1, :, 0]))
        span_y = float(np.max(pts[-1, :, 1]) - np.min(pts[-1, :, 1]))
        if span_x > span_y:
            return 0.92, 0.4
        return 0.05, 0.4

    fake_manager = MagicMock()
    fake_manager.threshold = 0.5
    fake_manager.infer_reconstruction.side_effect = side_effect_infer
    fake_manager.get_model_info.return_value = {"key": "mock", "name": "Mock", "size_str": "1 KB"}

    pipeline = InferencePipeline(
        preprocessor=preprocessor,
        pose_detector=fake_detector,
        model_manager=fake_manager,
        clip_player=MagicMock(),
        window_size=30,
        debounce_window=5,
        debounce_min=3,
        video_source=None,
        person_gate=fake_gate,
        tracker=PersonTracker(max_age=15, min_hits=1),
    )

    dummy_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    last_tel = None

    for step in range(35):
        sim_now = 2000.0 + step * 0.1  # Mỗi bước cách nhau 100ms (10 Hz)
        # Person 1 đứng bên trái, di chuyển nhẹ
        kps_p1 = _make_standing_kps(150.0 + step * 0.5, 240.0)
        bbox_p1 = [110, 160, 190, 330]

        # Person 2 bên phải: 10 frames đầu đứng, từ frame 10 trở đi ngã nằm ngang
        if step < 10:
            kps_p2 = _make_standing_kps(460.0, 240.0)
            bbox_p2 = [420, 160, 500, 330]
        else:
            kps_p2 = _make_fallen_kps(460.0, 290.0)
            bbox_p2 = [390, 255, 535, 325]

        fake_detector.detect_multi = MagicMock(
            return_value=(
                [
                    {
                        "keypoints": kps_p1,
                        "confidences": np.ones(17, dtype=np.float32) * 0.9,
                        "bbox": bbox_p1,
                        "score": 0.92,
                    },
                    {
                        "keypoints": kps_p2,
                        "confidences": np.ones(17, dtype=np.float32) * 0.88,
                        "bbox": bbox_p2,
                        "score": 0.88,
                    },
                ],
                1.8,
            )
        )

        _, last_tel = pipeline.process_external_frame(dummy_frame, now=sim_now)

    assert last_tel is not None
    assert last_tel["person_count"] == 2
    assert len(pipeline.person_states) == 2
    assert len(pipeline.person_states[1].buffer) == 30
    assert len(pipeline.person_states[2].buffer) == 30

    persons_by_id = {p["track_id"]: p for p in last_tel["persons"]}
    assert 1 in persons_by_id and 2 in persons_by_id
    assert persons_by_id[1]["status"] == "NORMAL"
    assert persons_by_id[1]["anomaly_score"] < 0.5
    assert persons_by_id[2]["status"] == "FALL_DETECTED"
    assert persons_by_id[2]["anomaly_score"] > 0.5
    assert last_tel["status"] == "FALL_DETECTED"


def test_standing_person_never_triggers_false_fall_even_with_webcam_crop():
    """
    Đảm bảo khi người dùng đứng trước webcam (bị khuất gối/cổ chân ở cạnh dưới khung hình),
    ngay cả khi một model thô trả về điểm nghi ngờ cao (0.95), tầng bảo vệ tư thế đứng thẳng
    cùng bộ tiền xử lý nội suy khớp khuất vẫn giữ trạng thái NORMAL tuyệt đối.
    """
    preprocessor = PosePreprocessor(window_size=30)
    fake_detector = MagicMock()
    fake_detector.draw_skeleton.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

    fake_gate = MagicMock(spec=PersonPresenceGate)
    fake_gate.should_process_frame.return_value = (True, 0.98, 0.35)

    fake_manager = MagicMock()
    fake_manager.threshold = 0.50
    fake_manager.infer_reconstruction.return_value = (0.95, 0.35)
    fake_manager.get_model_info.return_value = {"key": "mock", "name": "Mock", "size_str": "1 KB"}

    pipeline = InferencePipeline(
        preprocessor=preprocessor,
        pose_detector=fake_detector,
        model_manager=fake_manager,
        clip_player=MagicMock(),
        window_size=30,
        debounce_window=5,
        debounce_min=3,
        video_source=None,
        person_gate=fake_gate,
        tracker=PersonTracker(max_age=15, min_hits=1),
    )

    dummy_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    for step in range(35):
        sim_now = 5000.0 + step * 0.1
        kps = _make_standing_kps(320.0, 420.0)
        # Giả lập webcam cắt ngang dưới hông: gối và cổ chân bị kẹp ở mép dưới y=476 với conf thấp
        kps[13:17, 1] = 476.0
        confs = np.ones(17, dtype=np.float32) * 0.92
        confs[13:17] = 0.10

        fake_detector.detect_multi = MagicMock(
            return_value=(
                [
                    {
                        "keypoints": kps,
                        "confidences": confs,
                        "bbox": [250, 120, 390, 478],
                        "score": 0.90,
                    }
                ],
                1.5,
            )
        )
        _, tel = pipeline.process_external_frame(dummy_frame, now=sim_now)
        assert tel["status"] == "NORMAL"
        assert tel["anomaly_score"] < 0.20

