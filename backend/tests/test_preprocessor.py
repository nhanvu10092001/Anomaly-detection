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


def test_webcam_partial_body_imputation():
    """
    Khi người đứng trước webcam bị khuất phần thân dưới (gối 13..14 và cổ chân 15..16
    bị YOLO kẹp sát mép dưới ảnh gần hông hoặc có độ tự tin thấp), normalize_frame()
    phải nội suy giải phẫu học hợp lý thay vì tạo giá trị -3.0 hoặc ép chân nằm ngang.
    """
    preprocessor = PosePreprocessor(window_size=30)
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.ones(17, dtype=np.float32) * 0.90

    # Đầu và vai rõ nét ở nửa trên webcam
    for i in range(5):
        kps[i] = [320.0, 120.0]
    kps[5] = [270.0, 210.0]
    kps[6] = [370.0, 210.0]
    kps[7] = [250.0, 310.0]
    kps[8] = [390.0, 310.0]
    kps[9] = [245.0, 390.0]
    kps[10] = [395.0, 390.0]
    # Hông ở gần mép dưới webcam (y=430)
    kps[11] = [285.0, 430.0]
    kps[12] = [355.0, 430.0]
    # Gối và cổ chân bị cắt bởi mép dưới y=476 với confidence thấp
    kps[13] = [285.0, 475.0]
    kps[14] = [355.0, 475.0]
    kps[15] = [285.0, 478.0]
    kps[16] = [355.0, 478.0]
    confs[13:17] = 0.12

    norm = preprocessor.normalize_frame(kps, confs).reshape(17, 2)
    assert not np.any(norm <= -2.95), "Không được phép xuất hiện điểm mù -3.0"
    assert norm[13, 1] > 0.50 and norm[14, 1] > 0.50
    assert norm[15, 1] > 1.10 and norm[16, 1] > 1.10


def test_upright_posture_factor_standing_vs_fallen():
    """
    Kiểm tra bộ lọc bảo vệ tư thế đứng thẳng (compute_upright_posture_factor):
    - Cửa sổ đứng thẳng (kể cả khi đang vẫy tay cao) phải được nhận diện là đứng thẳng (factor <= 0.12).
    - Cửa sổ ngã nằm ngang phải có factor == 1.0 (giữ nguyên 100% điểm báo ngã).
    """
    preprocessor = PosePreprocessor(window_size=30)
    standing_frames = []
    for t in range(30):
        kps = np.zeros((17, 2), dtype=np.float32)
        for i in range(5):
            kps[i] = [320.0, 110.0]
        kps[5] = [280.0, 180.0]
        kps[6] = [360.0, 180.0]
        # Tay vẫy lên cao trên đầu
        wave = 40.0 * np.sin(t * 0.4)
        kps[7] = [250.0, 150.0 + wave]
        kps[8] = [390.0, 150.0 - wave]
        kps[9] = [240.0, 95.0 + wave]
        kps[10] = [400.0, 95.0 - wave]
        kps[11] = [292.0, 300.0]
        kps[12] = [348.0, 300.0]
        kps[13] = [290.0, 385.0]
        kps[14] = [350.0, 385.0]
        kps[15] = [288.0, 465.0]
        kps[16] = [352.0, 465.0]
        standing_frames.append(preprocessor.normalize_frame(kps))

    w_stand = np.array(standing_frames, dtype=np.float32)
    assert PosePreprocessor.is_upright_standing_window(w_stand) is True
    assert PosePreprocessor.compute_upright_posture_factor(w_stand) <= 0.12

    fallen_frames = []
    for _ in range(30):
        kps = np.zeros((17, 2), dtype=np.float32)
        for i in range(5):
            kps[i] = [180.0, 340.0]
        kps[5] = [230.0, 330.0]
        kps[6] = [230.0, 355.0]
        kps[7] = [260.0, 325.0]
        kps[8] = [260.0, 360.0]
        kps[9] = [285.0, 320.0]
        kps[10] = [285.0, 365.0]
        kps[11] = [330.0, 335.0]
        kps[12] = [330.0, 355.0]
        kps[13] = [410.0, 335.0]
        kps[14] = [410.0, 355.0]
        kps[15] = [485.0, 335.0]
        kps[16] = [485.0, 355.0]
        fallen_frames.append(preprocessor.normalize_frame(kps))

    w_fall = np.array(fallen_frames, dtype=np.float32)
    assert PosePreprocessor.is_upright_standing_window(w_fall) is False
    assert PosePreprocessor.compute_upright_posture_factor(w_fall) == 1.0


def test_sitting_and_bending_postures_not_flagged_as_fall():
    """
    Kiểm tra các trường hợp người dùng:
    1. Ngồi xuống ghế trước webcam (hông và chân chạm mép dưới y > 440, hoặc hông bị dự đoán lỗi).
    2. Đang ngồi trên ghế / ngả lưng trên sofa (đầu & vai trên hông, cổ chân dưới gối).
    3. Đứng trên hai chân nhưng cúi gập người xuống nhặt đồ.
    Tất cả đều phải có compute_upright_posture_factor <= 0.12 (không bao giờ báo ngã giả).
    """
    preprocessor = PosePreprocessor(window_size=30)

    # 1. Ngồi xuống trước webcam (hông trôi xuống mép dưới y=455, gối/mắt cá khuất)
    webcam_sit_frames = []
    for t in range(30):
        dy = min(t * 6.0, 150.0)
        kps = np.zeros((17, 2), dtype=np.float32)
        confs = np.ones(17, dtype=np.float32) * 0.88
        for i in range(5):
            kps[i] = [320.0, 190.0 + dy]
        kps[5] = [275.0, 260.0 + dy]
        kps[6] = [365.0, 260.0 + dy]
        kps[7] = [255.0, 340.0 + dy]
        kps[8] = [385.0, 340.0 + dy]
        kps[9] = [250.0, 395.0 + dy]
        kps[10] = [390.0, 395.0 + dy]
        # Giả lập YOLO dự đoán hông bị kẹp ở mép dưới hoặc nhảy lên gần vai khi dy lớn
        kps[11] = [285.0, min(420.0 + dy, 468.0)]
        kps[12] = [355.0, min(420.0 + dy, 468.0)]
        confs[11:13] = 0.28
        kps[13:17, 0] = 320.0
        kps[13:17, 1] = 475.0
        confs[13:17] = 0.10
        webcam_sit_frames.append(preprocessor.normalize_frame(kps, confs))

    w_webcam_sit = np.array(webcam_sit_frames, dtype=np.float32)
    assert PosePreprocessor.compute_upright_posture_factor(w_webcam_sit) <= 0.08

    # 2. Ngồi trên ghế / sofa (đầu & vai cao hơn hông, đùi ngang, cẳng chân chạm sàn)
    chair_sit_frames = []
    for _ in range(30):
        kps = np.zeros((17, 2), dtype=np.float32)
        for i in range(5):
            kps[i] = [310.0, 165.0]
        kps[5] = [285.0, 215.0]
        kps[6] = [335.0, 215.0]
        kps[7] = [275.0, 260.0]
        kps[8] = [345.0, 260.0]
        kps[9] = [290.0, 290.0]
        kps[10] = [330.0, 290.0]
        kps[11] = [295.0, 300.0]
        kps[12] = [335.0, 300.0]
        # Đùi đưa ra trước (gối ngang hoặc cao hơn hông một chút khi ngồi ghế thấp)
        kps[13] = [260.0, 295.0]
        kps[14] = [300.0, 295.0]
        # Cổ chân chạm sàn phía dưới gối
        kps[15] = [260.0, 395.0]
        kps[16] = [300.0, 395.0]
        chair_sit_frames.append(preprocessor.normalize_frame(kps))

    w_chair_sit = np.array(chair_sit_frames, dtype=np.float32)
    assert PosePreprocessor.compute_upright_posture_factor(w_chair_sit) <= 0.08

    # 3. Đứng trên hai chân nhưng cúi gập người xuống nhặt đồ (waist bend)
    bend_frames = []
    for _ in range(30):
        kps = np.zeros((17, 2), dtype=np.float32)
        for i in range(5):
            kps[i] = [250.0, 265.0]
        kps[5] = [270.0, 260.0]
        kps[6] = [290.0, 260.0]
        kps[7] = [260.0, 310.0]
        kps[8] = [280.0, 310.0]
        kps[9] = [255.0, 355.0]
        kps[10] = [275.0, 355.0]
        kps[11] = [320.0, 255.0]
        kps[12] = [345.0, 255.0]
        kps[13] = [322.0, 345.0]
        kps[14] = [347.0, 345.0]
        kps[15] = [322.0, 435.0]
        kps[16] = [347.0, 435.0]
        bend_frames.append(preprocessor.normalize_frame(kps))

    w_bend = np.array(bend_frames, dtype=np.float32)
    assert PosePreprocessor.compute_upright_posture_factor(w_bend) <= 0.08


