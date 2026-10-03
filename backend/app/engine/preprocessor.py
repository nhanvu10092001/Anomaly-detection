import numpy as np

class PosePreprocessor:
    """
    Tiền xử lý tọa độ 17 khớp xương người theo chuẩn COCO:
    0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear
    5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow
    9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip
    13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
    """

    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.num_keypoints = 17

    def normalize_frame(self, keypoints: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa 1 frame 17 keypoints (shape: (17, 2) hoặc (17, 3)):
        1. Căn giữa theo tâm hông (mid-hip: giữa keypoint 11 và 12).
        2. Chuẩn hóa tỷ lệ theo khoảng cách giữa vai và hông (hoặc torso scale).
        """
        pts = keypoints[:, :2].copy()  # (17, 2)

        # Mid-hip làm gốc tọa độ (0, 0)
        left_hip, right_hip = pts[11], pts[12]
        mid_hip = (left_hip + right_hip) / 2.0
        centered = pts - mid_hip

        # Tính torso size để chuẩn hóa tỷ lệ
        left_shoulder, right_shoulder = pts[5], pts[6]
        mid_shoulder = (left_shoulder + right_shoulder) / 2.0
        torso_size = float(np.linalg.norm(mid_shoulder - mid_hip))
        if torso_size < 15.0:
            # Fallback nếu vai và hông bị trùng/quá gần (cúi gập người, nằm ngang)
            max_dist = float(np.max(np.linalg.norm(centered, axis=1)))
            torso_size = max(max_dist, 15.0)

        normalized = centered / torso_size
        normalized = np.clip(normalized, -3.0, 3.0)
        return normalized.flatten().astype(np.float32)  # Vector 34 chiều (17 * 2)

    def create_sliding_windows(self, sequence: np.ndarray, step: int = 1) -> np.ndarray:
        """
        Cắt chuỗi video các frames chuẩn hóa thành các cửa sổ trượt (sliding windows).
        sequence shape: (N_frames, 34)
        output shape: (num_windows, window_size, 34)
        """
        n_frames = len(sequence)
        if n_frames < self.window_size:
            return np.empty((0, self.window_size, 34), dtype=np.float32)

        windows = []
        for i in range(0, n_frames - self.window_size + 1, step):
            windows.append(sequence[i : i + self.window_size])

        return np.array(windows, dtype=np.float32)
