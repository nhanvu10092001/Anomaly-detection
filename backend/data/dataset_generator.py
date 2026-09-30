import numpy as np

def generate_base_skeleton():
    """
    Tạo khung xương người cơ bản ở tư thế đứng thẳng (chuẩn 17 keypoints COCO):
    y hướng xuống dưới (0 ở trên đỉnh, giá trị lớn ở dưới chân).
    """
    kps = np.zeros((17, 2), dtype=np.float32)
    # Head
    kps[0] = [100.0, 40.0]   # nose
    kps[1] = [96.0, 36.0]    # left eye
    kps[2] = [104.0, 36.0]   # right eye
    kps[3] = [90.0, 38.0]    # left ear
    kps[4] = [110.0, 38.0]   # right ear
    # Shoulders
    kps[5] = [80.0, 70.0]    # left shoulder
    kps[6] = [120.0, 70.0]   # right shoulder
    # Elbows
    kps[7] = [75.0, 110.0]   # left elbow
    kps[8] = [125.0, 110.0]  # right elbow
    # Wrists
    kps[9] = [70.0, 150.0]   # left wrist
    kps[10] = [130.0, 150.0] # right wrist
    # Hips
    kps[11] = [85.0, 160.0]  # left hip
    kps[12] = [115.0, 160.0] # right hip
    # Knees
    kps[13] = [85.0, 220.0]  # left knee
    kps[14] = [115.0, 220.0] # right knee
    # Ankles
    kps[15] = [85.0, 280.0]  # left ankle
    kps[16] = [115.0, 280.0] # right ankle
    return kps

def generate_walking_sequence(num_frames: int = 60, noise_std: float = 1.0) -> np.ndarray:
    """Mô phỏng chuỗi đi bộ bình thường (chu kỳ bước chân và lắc hông)."""
    base = generate_base_skeleton()
    frames = []
    for t in range(num_frames):
        kps = base.copy()
        # Chuyển động tịnh tiến trục X
        kps[:, 0] += t * 1.5
        # Dao động bước chân (nghịch pha giữa chân trái và chân phải)
        phase = t * 0.2
        kps[13, 1] += np.sin(phase) * 12.0  # left knee
        kps[15, 1] += np.sin(phase) * 10.0  # left ankle
        kps[14, 1] += np.sin(phase + np.pi) * 12.0 # right knee
        kps[16, 1] += np.sin(phase + np.pi) * 10.0 # right ankle
        # Cánh tay đung đưa đối xứng với chân
        kps[9, 0] += np.sin(phase + np.pi) * 15.0  # left wrist
        kps[10, 0] += np.sin(phase) * 15.0         # right wrist
        # Thêm nhiễu cảm biến nhỏ
        kps += np.random.normal(0, noise_std, kps.shape)
        frames.append(kps)
    return np.array(frames, dtype=np.float32)

def generate_sitting_sequence(num_frames: int = 60, noise_std: float = 1.0) -> np.ndarray:
    """Mô phỏng hành động ngồi xuống ghế từ từ (hạ trọng tâm có kiểm soát)."""
    base = generate_base_skeleton()
    frames = []
    for t in range(num_frames):
        kps = base.copy()
        # Từ từ hạ hông và thân trên từ frame 15 đến 45
        progress = max(0.0, min(1.0, (t - 15) / 30.0))
        # Hạ thân trên và hông
        kps[0:13, 1] += progress * 45.0
        # Gập gối ra phía trước
        kps[13:15, 0] += progress * 15.0
        kps += np.random.normal(0, noise_std, kps.shape)
        frames.append(kps)
    return np.array(frames, dtype=np.float32)

def generate_bending_sequence(num_frames: int = 60, noise_std: float = 1.0) -> np.ndarray:
    """Mô phỏng hành động cúi người nhặt đồ rồi đứng lên."""
    base = generate_base_skeleton()
    frames = []
    for t in range(num_frames):
        kps = base.copy()
        # Chu kỳ cúi xuống và đứng lên hình parabol
        progress = np.sin(t / num_frames * np.pi)
        # Đầu và vai hạ sâu
        kps[0:7, 1] += progress * 70.0
        kps[7:11, 1] += progress * 80.0
        kps += np.random.normal(0, noise_std, kps.shape)
        frames.append(kps)
    return np.array(frames, dtype=np.float32)

def generate_fall_sequence(num_frames: int = 60, fall_type: str = "forward", noise_std: float = 1.0) -> np.ndarray:
    """
    Mô phỏng cú té ngã đột ngột:
    Tọa độ đầu và vai tụt rất nhanh trong 5-8 frames, vận tốc gia tăng đột biến,
    thân người xoay ngang và nằm bẹp trên mặt đất.
    """
    base = generate_base_skeleton()
    frames = []
    fall_start = 20
    fall_duration = 8  # Rơi rất nhanh trong ~0.25 giây

    for t in range(num_frames):
        kps = base.copy()
        if t < fall_start:
            # Đang đứng hoặc đi nhẹ
            kps[:, 0] += t * 0.5
        elif t < fall_start + fall_duration:
            # Giai đoạn ngã gia tốc nhanh
            progress = (t - fall_start) / fall_duration
            if fall_type == "forward":
                # Thân đổ gập về phía trước xuống đất
                kps[0:7, 0] += progress * 110.0
                kps[0:7, 1] += progress * 190.0
                kps[7:13, 1] += progress * 120.0
            else:
                # Ngã ngửa ra sau
                kps[0:7, 0] -= progress * 90.0
                kps[0:7, 1] += progress * 190.0
                kps[7:13, 1] += progress * 120.0
        else:
            # Giai đoạn nằm bất động trên sàn (nằm bẹp)
            if fall_type == "forward":
                kps[0:7, 0] += 110.0
                kps[0:7, 1] += 190.0
                kps[7:13, 1] += 120.0
            else:
                kps[0:7, 0] -= 90.0
                kps[0:7, 1] += 190.0
                kps[7:13, 1] += 120.0

        kps += np.random.normal(0, noise_std, kps.shape)
        frames.append(kps)
    return np.array(frames, dtype=np.float32)
