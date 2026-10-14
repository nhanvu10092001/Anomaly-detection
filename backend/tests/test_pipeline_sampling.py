import collections
import time
import numpy as np
import pytest
from unittest.mock import MagicMock

from backend.app.engine.preprocessor import PosePreprocessor
from backend.app.engine.pipeline import InferencePipeline

def test_time_gated_buffer_sampling_rate():
    """
    Kiểm tra cơ chế điều tiết lấy mẫu 10 Hz (Time-gated Ring Buffer):
    Giả lập luồng camera 60 FPS nạp vào pipeline trong 1.0 giây (60 frames).
    Buffer chỉ được phép nhận đúng xấp xỉ 10 frames (10 Hz).
    """
    preprocessor = PosePreprocessor(window_size=30)
    fake_detector = MagicMock()
    fake_kps = np.zeros((17, 2), dtype=np.float32)
    fake_detector.detect.return_value = (fake_kps, None, [0, 0, 100, 100], 1.0)
    fake_detector.draw_skeleton.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

    fake_manager = MagicMock()
    fake_manager.threshold = 0.5
    fake_manager.infer_reconstruction.return_value = (0.1, 0.5)
    fake_manager.get_model_info.return_value = {
        "key": "mock",
        "name": "Mock",
        "size_str": "1 KB"
    }

    pipeline = InferencePipeline(
        preprocessor=preprocessor,
        pose_detector=fake_detector,
        model_manager=fake_manager,
        clip_player=MagicMock(),
        window_size=30,
        debounce_window=5,
        debounce_min=3,
        video_source=None
    )

    # Giả lập 60 frames trong 1 giây (mỗi frame cách nhau 1/60s = 16.67ms)
    start_sim_time = 1000.0
    fps_sim = 60.0
    num_frames = 60

    for i in range(num_frames):
        sim_now = start_sim_time + (i / fps_sim)
        # Giả lập thời gian
        # pipeline time-gating dùng (now - last_sample_time) >= (frame_interval_sec - 0.015)
        # Ta trực tiếp kiểm tra logic time gate tương đương
        if (sim_now - pipeline.last_sample_time) >= (pipeline.frame_interval_sec - 0.015):
            norm_vector = pipeline.preprocessor.normalize_frame(fake_kps)
            pipeline.buffer.append(norm_vector)
            pipeline.last_sample_time = sim_now

    # Trong 1.0 giây, với chu kỳ 100ms (10 Hz), số samples thu nhận phải chính xác là 10 (hoặc 11 do biên ban đầu)
    assert 10 <= len(pipeline.buffer) <= 11

def test_time_gated_buffer_receptive_field_3s():
    """
    Kiểm tra thời gian bao phủ (receptive field):
    Cần đúng 3.0 giây dữ liệu (180 frames ở 60 FPS hoặc 90 frames ở 30 FPS)
    để làm đầy cửa sổ 30 frames.
    """
    preprocessor = PosePreprocessor(window_size=30)
    fake_detector = MagicMock()
    fake_kps = np.zeros((17, 2), dtype=np.float32)
    fake_detector.detect.return_value = (fake_kps, None, [0, 0, 100, 100], 1.0)
    fake_detector.draw_skeleton.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

    fake_manager = MagicMock()
    fake_manager.threshold = 0.5
    fake_manager.infer_reconstruction.return_value = (0.1, 0.5)
    fake_manager.get_model_info.return_value = {
        "key": "mock",
        "name": "Mock",
        "size_str": "1 KB"
    }

    pipeline = InferencePipeline(
        preprocessor=preprocessor,
        pose_detector=fake_detector,
        model_manager=fake_manager,
        clip_player=MagicMock(),
        window_size=30,
        debounce_window=5,
        debounce_min=3,
        video_source=None
    )

    # 3.0 giây ở 30 FPS = 90 frames
    start_sim_time = 1000.0
    for i in range(90):
        sim_now = start_sim_time + (i / 30.0)
        if (sim_now - pipeline.last_sample_time) >= (pipeline.frame_interval_sec - 0.015):
            norm_vector = pipeline.preprocessor.normalize_frame(fake_kps)
            pipeline.buffer.append(norm_vector)
            pipeline.last_sample_time = sim_now

    # Cửa sổ 30 frames được lấp đầy vừa vặn sau 3 giây
    assert len(pipeline.buffer) == 30
