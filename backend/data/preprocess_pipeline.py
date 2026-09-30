import os
import numpy as np
from backend.app.engine.preprocessor import PosePreprocessor
from backend.data.dataset_generator import (
    generate_walking_sequence,
    generate_sitting_sequence,
    generate_bending_sequence,
    generate_fall_sequence
)

def build_dataset(output_path: str = "backend/data/dataset.npz"):
    preprocessor = PosePreprocessor(window_size=30)

    print("-> Đang sinh dữ liệu hoạt động bình thường (Normal Activities)...")
    normal_windows = []

    # 40 chuỗi đi bộ, 40 chuỗi ngồi xuống ghế, 40 chuỗi cúi người
    for _ in range(40):
        seq = generate_walking_sequence(num_frames=60, noise_std=0.8)
        norm_seq = np.array([preprocessor.normalize_frame(frame) for frame in seq])
        windows = preprocessor.create_sliding_windows(norm_seq, step=2)
        normal_windows.extend(windows)

    for _ in range(40):
        seq = generate_sitting_sequence(num_frames=60, noise_std=0.8)
        norm_seq = np.array([preprocessor.normalize_frame(frame) for frame in seq])
        windows = preprocessor.create_sliding_windows(norm_seq, step=2)
        normal_windows.extend(windows)

    for _ in range(40):
        seq = generate_bending_sequence(num_frames=60, noise_std=0.8)
        norm_seq = np.array([preprocessor.normalize_frame(frame) for frame in seq])
        windows = preprocessor.create_sliding_windows(norm_seq, step=2)
        normal_windows.extend(windows)

    normal_windows = np.array(normal_windows, dtype=np.float32)
    print(f"-> Tổng số sliding windows bình thường: {len(normal_windows)}")

    print("-> Đang sinh dữ liệu té ngã (Fall Anomaly Events)...")
    fall_windows = []
    for _ in range(25):
        seq = generate_fall_sequence(num_frames=60, fall_type="forward", noise_std=0.8)
        norm_seq = np.array([preprocessor.normalize_frame(frame) for frame in seq])
        windows = preprocessor.create_sliding_windows(norm_seq, step=2)
        fall_windows.extend(windows)

    for _ in range(25):
        seq = generate_fall_sequence(num_frames=60, fall_type="backward", noise_std=0.8)
        norm_seq = np.array([preprocessor.normalize_frame(frame) for frame in seq])
        windows = preprocessor.create_sliding_windows(norm_seq, step=2)
        fall_windows.extend(windows)

    fall_windows = np.array(fall_windows, dtype=np.float32)
    print(f"-> Tổng số sliding windows té ngã: {len(fall_windows)}")

    # Xáo trộn tập normal và chia Train (70%) / Val (15%) / Test (15%)
    np.random.seed(42)
    indices = np.random.permutation(len(normal_windows))
    normal_windows = normal_windows[indices]

    n_train = int(len(normal_windows) * 0.70)
    n_val = int(len(normal_windows) * 0.15)

    x_train_normal = normal_windows[:n_train]
    x_val_normal = normal_windows[n_train : n_train + n_val]
    x_test_normal = normal_windows[n_train + n_val :]
    x_test_fall = fall_windows

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        x_train_normal=x_train_normal,
        x_val_normal=x_val_normal,
        x_test_normal=x_test_normal,
        x_test_fall=x_test_fall
    )
    print(f"-> Đã lưu tập dữ liệu thành công tại: {output_path}")
    print(f"   Train Normal: {x_train_normal.shape}")
    print(f"   Val Normal:   {x_val_normal.shape}")
    print(f"   Test Normal:  {x_test_normal.shape}")
    print(f"   Test Fall:    {x_test_fall.shape}")

if __name__ == "__main__":
    build_dataset()
