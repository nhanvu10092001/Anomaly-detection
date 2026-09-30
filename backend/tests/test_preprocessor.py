import numpy as np
from backend.app.engine.preprocessor import PosePreprocessor

def test_normalize_frame():
    preprocessor = PosePreprocessor(window_size=30)
    fake_keypoints = np.zeros((17, 2), dtype=np.float32)
    # Head and hips
    fake_keypoints[0] = [100.0, 50.0]
    fake_keypoints[5] = [80.0, 100.0]  # left shoulder
    fake_keypoints[6] = [120.0, 100.0] # right shoulder
    fake_keypoints[11] = [85.0, 200.0] # left hip
    fake_keypoints[12] = [115.0, 200.0] # right hip

    norm = preprocessor.normalize_frame(fake_keypoints)
    assert norm.shape == (34,)
    # Mid-hip should be around (0, 0)
    mid_hip_x = (norm[11*2] + norm[12*2]) / 2.0
    mid_hip_y = (norm[11*2+1] + norm[12*2+1]) / 2.0
    assert abs(mid_hip_x) < 1e-4
    assert abs(mid_hip_y) < 1e-4

def test_sliding_windows():
    preprocessor = PosePreprocessor(window_size=10)
    fake_sequence = np.random.randn(25, 34).astype(np.float32)
    windows = preprocessor.create_sliding_windows(fake_sequence, step=1)
    assert windows.shape == (16, 10, 34)
