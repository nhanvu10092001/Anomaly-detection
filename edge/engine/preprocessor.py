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

    def normalize_frame(
        self,
        keypoints: np.ndarray,
        confidences: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Chuẩn hóa 1 frame 17 keypoints (shape: (17, 2) hoặc (17, 3)):
        1. Nội suy giải phẫu học cho các khớp bị khuất / cắt mép khung hình.
        2. Căn giữa theo tâm hông (mid-hip: giữa keypoint 11 và 12).
        3. Chuẩn hóa tỷ lệ theo khoảng cách giữa vai và hông (torso scale).
        """
        pts = np.asarray(keypoints[:, :2], dtype=np.float32).copy()

        if not np.any((pts[:, 0] > 1.0) & (pts[:, 1] > 1.0)):
            return np.zeros(self.num_keypoints * 2, dtype=np.float32)

        if confidences is not None:
            confs = np.asarray(confidences, dtype=np.float32).copy()
        elif keypoints.shape[1] >= 3:
            confs = np.asarray(keypoints[:, 2], dtype=np.float32).copy()
        else:
            confs = np.where((pts[:, 0] > 1.0) & (pts[:, 1] > 1.0), 1.0, 0.0).astype(np.float32)

        def is_valid(idx: int, min_c: float = 0.25) -> bool:
            return bool(pts[idx, 0] > 1.0 and pts[idx, 1] > 1.0 and confs[idx] >= min_c)

        valid_heads = [i for i in range(5) if is_valid(i, 0.18)]
        has_head = len(valid_heads) > 0
        head_pt = np.mean(pts[valid_heads], axis=0).astype(np.float32) if has_head else pts[0].copy()

        # 1. Khôi phục khớp vai nếu bị khuất hoặc bị cắt ở mép trên khung hình
        if is_valid(5, 0.20) and not is_valid(6, 0.20):
            pts[6] = pts[5] + np.array([-30.0, 0.0], dtype=np.float32)
            confs[6] = confs[5]
        elif is_valid(6, 0.20) and not is_valid(5, 0.20):
            pts[5] = pts[6] + np.array([30.0, 0.0], dtype=np.float32)
            confs[5] = confs[6]
        elif not is_valid(5, 0.20) and not is_valid(6, 0.20):
            valid_hips = [i for i in (11, 12) if is_valid(i, 0.25)]
            valid_knees = [i for i in (13, 14) if is_valid(i, 0.25)]
            if valid_hips and valid_knees:
                hip_y_ref = float(np.mean([pts[i, 1] for i in valid_hips]))
                knee_y_ref = float(np.mean([pts[i, 1] for i in valid_knees]))
                if knee_y_ref > hip_y_ref + 25.0:
                    est_t = max((knee_y_ref - hip_y_ref) / 0.73, 50.0)
                    hip_l_x = float(pts[11, 0]) if is_valid(11, 0.25) else float(pts[valid_hips[0], 0]) - 15.0
                    hip_r_x = float(pts[12, 0]) if is_valid(12, 0.25) else float(pts[valid_hips[0], 0]) + 15.0
                    pts[5] = np.array([hip_l_x, hip_y_ref - est_t], dtype=np.float32)
                    pts[6] = np.array([hip_r_x, hip_y_ref - est_t], dtype=np.float32)
                    confs[5] = confs[6] = 0.50
                    head_pt = np.array([0.5 * (hip_l_x + hip_r_x), hip_y_ref - 1.31 * est_t], dtype=np.float32)
                    for i in range(5):
                        pts[i] = head_pt.copy()
                        confs[i] = 0.50
                    has_head = True

        mid_shoulder = (pts[5] + pts[6]) / 2.0
        sh_width = float(np.linalg.norm(pts[5] - pts[6]))

        if (is_valid(11, 0.30) or is_valid(12, 0.30)) and (is_valid(13, 0.30) or is_valid(14, 0.30)):
            hip_y_ref = float(np.mean([pts[i, 1] for i in (11, 12) if is_valid(i, 0.30)]))
            knee_y_ref = float(np.mean([pts[i, 1] for i in (13, 14) if is_valid(i, 0.30)]))
            if mid_shoulder[1] < 30.0 and knee_y_ref > hip_y_ref + 30.0 and (hip_y_ref - mid_shoulder[1]) < 0.8 * (knee_y_ref - hip_y_ref):
                est_t = max((knee_y_ref - hip_y_ref) / 0.73, 50.0)
                pts[5, 1] = hip_y_ref - est_t
                pts[6, 1] = hip_y_ref - est_t
                mid_shoulder = (pts[5] + pts[6]) / 2.0
                head_pt = np.array([mid_shoulder[0], mid_shoulder[1] - 0.31 * est_t], dtype=np.float32)
                for i in range(5):
                    pts[i] = head_pt.copy()
                has_head = True

        # 2. Khôi phục khớp hông (11, 12)
        head_above_shoulder = has_head and (head_pt[1] < mid_shoulder[1] - 6.0)
        head_dy = float(mid_shoulder[1] - head_pt[1]) if head_above_shoulder else 0.0
        est_torso = max(sh_width * 1.55, head_dy * 3.0, 24.0)

        # Vector hướng cột sống ước lượng từ Đầu -> Vai
        if has_head and float(np.linalg.norm(mid_shoulder - head_pt)) > 4.0:
            spine_vec = (mid_shoulder - head_pt) / float(np.linalg.norm(mid_shoulder - head_pt))
            if spine_vec[1] < -0.2:
                spine_vec = -spine_vec
        else:
            spine_vec = np.array([0.0, 1.0], dtype=np.float32)

        raw_hip_valid = (
            pts[11, 0] > 1.0
            and pts[11, 1] > 1.0
            and pts[12, 0] > 1.0
            and pts[12, 1] > 1.0
            and (
                confs[11] >= 0.12
                or confs[12] >= 0.12
                or float(np.linalg.norm(0.5 * (pts[11] + pts[12]) - mid_shoulder)) >= 6.0
            )
        )

        if not (is_valid(11, 0.18) and is_valid(12, 0.18)):
            if is_valid(11, 0.18) and not is_valid(12, 0.18):
                sh_offset = (pts[6] - pts[5]) * 0.65 if (is_valid(5, 0.20) and is_valid(6, 0.20)) else np.array([10.0, 0.0], dtype=np.float32)
                pts[12] = pts[11] + sh_offset
                confs[12] = confs[11]
            elif is_valid(12, 0.18) and not is_valid(11, 0.18):
                sh_offset = (pts[5] - pts[6]) * 0.65 if (is_valid(5, 0.20) and is_valid(6, 0.20)) else np.array([-10.0, 0.0], dtype=np.float32)
                pts[11] = pts[12] + sh_offset
                confs[11] = confs[12]
            elif raw_hip_valid:
                # Giữ nguyên tọa độ hông thô của YOLO nếu nằm trong khung hình (tránh nhảy về đứng thẳng khi đang nằm)
                pass
            elif is_valid(13, 0.15) or is_valid(14, 0.15):
                valid_k = [pts[i] for i in (13, 14) if is_valid(i, 0.15)]
                mid_k = np.mean(valid_k, axis=0)
                mid_h_est = 0.52 * mid_shoulder + 0.48 * mid_k
                pts[11] = mid_h_est + np.array([-6.0, 0.0], dtype=np.float32)
                pts[12] = mid_h_est + np.array([6.0, 0.0], dtype=np.float32)
            elif is_valid(5, 0.20) and is_valid(6, 0.20):
                mid_h_est = mid_shoulder + est_torso * spine_vec
                pts[11] = mid_h_est + (pts[5] - mid_shoulder) * 0.8
                pts[12] = mid_h_est + (pts[6] - mid_shoulder) * 0.8

        mid_hip = (pts[11] + pts[12]) / 2.0
        torso_dx = float(abs(mid_hip[0] - mid_shoulder[0]))
        torso_dy = float(mid_hip[1] - mid_shoulder[1])

        ankles_reliable_below = (
            is_valid(15, 0.50)
            and is_valid(16, 0.50)
            and float(min(pts[15, 1], pts[16, 1])) > mid_hip[1] + 35.0
            and float(max(pts[15, 1], pts[16, 1])) < 455.0
        )
        # Chỉ khôi phục hông cho trường hợp bán thân sát mép dưới webcam (mid_hip chạm đáy khung hình hoặc góc cận cảnh đứng thẳng)
        is_closeup_portrait = (mid_hip[1] > 410.0) or (sh_width > 55.0 and head_dy > 18.0)
        shoulders_level = abs(float(pts[5, 1] - pts[6, 1])) < 0.40 * max(sh_width, 15.0)
        hips_corrupted_by_bottom = (
            is_closeup_portrait
            and head_above_shoulder
            and shoulders_level
            and (is_valid(5, 0.20) or is_valid(6, 0.20))
            and (torso_dx < 0.38 * est_torso)
            and not ankles_reliable_below
            and (
                (torso_dy < 0.72 * est_torso)
                or (mid_hip[1] > 435.0 and torso_dy < 0.90 * est_torso)
                or (min(confs[11], confs[12]) < 0.40 and torso_dy < 0.85 * est_torso)
            )
        )
        if hips_corrupted_by_bottom:
            pts[11] = np.array([pts[5, 0], mid_shoulder[1] + est_torso], dtype=np.float32)
            pts[12] = np.array([pts[6, 0], mid_shoulder[1] + est_torso], dtype=np.float32)
            mid_hip = (pts[11] + pts[12]) / 2.0
            torso_dy = float(mid_hip[1] - mid_shoulder[1])

        raw_torso_size = float(np.linalg.norm(mid_shoulder - mid_hip))
        upper_upright = (raw_torso_size >= 15.0) and (torso_dy > 0.65 * raw_torso_size) and (torso_dx < 0.55 * raw_torso_size)

        legs_low_conf = (not is_valid(15, 0.45)) or (not is_valid(16, 0.45))
        legs_short = (
            float(max(pts[15, 1], pts[16, 1]) - mid_hip[1]) < 1.15 * max(raw_torso_size, 15.0)
            and float(max(abs(pts[15, 0] - mid_hip[0]), abs(pts[16, 0] - mid_hip[0]))) < 0.75 * max(raw_torso_size, 15.0)
        )
        if is_closeup_portrait and upper_upright and (legs_low_conf or legs_short) and head_above_shoulder:
            if head_dy > 0.35 * raw_torso_size:
                corrected_torso = head_dy / 0.31
                pts[11, 1] = mid_shoulder[1] + corrected_torso
                pts[12, 1] = mid_shoulder[1] + corrected_torso
                mid_hip = (pts[11] + pts[12]) / 2.0
                raw_torso_size = float(np.linalg.norm(mid_shoulder - mid_hip))

        # Chặn hiện tượng co rút chiều dài lưng 2D (2D Foreshortening Cliff) khi nằm nghiêng hướng về phía camera
        valid_mask = (pts[:, 0] > 1.0) & (pts[:, 1] > 1.0) & (confs >= 0.20)
        max_dist = float(np.max(np.linalg.norm(pts[valid_mask] - mid_hip, axis=1))) if np.any(valid_mask) else 24.0
        torso_size = max(raw_torso_size, sh_width * 1.30, 0.38 * max_dist, 22.0)

        torso_vec = (mid_hip - mid_shoulder) / max(torso_size, 22.0)

        # 3. Nội suy giải phẫu học cho khớp gối (13, 14) và cổ chân (15, 16)
        legs_stretched_horiz = any(
            is_valid(k_i, 0.20)
            and abs(float(pts[k_i, 0] - mid_hip[0])) > 0.60 * max(raw_torso_size, 20.0)
            and float(pts[k_i, 1] - mid_hip[1]) < 0.45 * max(raw_torso_size, 20.0)
            for k_i in (13, 14, 15, 16)
        )
        strict_upright_torso = (
            upper_upright
            and head_above_shoulder
            and not legs_stretched_horiz
            and (raw_torso_size >= 0.48 * max_dist)
            and (abs(torso_dx) < 0.65 * max(raw_torso_size, 15.0))
        )
        for hip_i, knee_i, ank_i in ((11, 13, 15), (12, 14, 16)):
            hip_pt = pts[hip_i]
            knee_missing = not is_valid(knee_i, 0.30)
            knee_clamped = strict_upright_torso and (
                (pts[knee_i, 1] - hip_pt[1] < 0.45 * torso_size)
                and (abs(pts[knee_i, 0] - hip_pt[0]) < 0.65 * torso_size)
                and (not is_valid(ank_i, 0.50) or pts[ank_i, 1] > 440.0 or pts[ank_i, 1] - hip_pt[1] < 0.85 * torso_size)
            )
            if knee_missing or knee_clamped:
                if strict_upright_torso:
                    pts[knee_i] = np.array([hip_pt[0], hip_pt[1] + 0.73 * torso_size], dtype=np.float32)
                elif not is_valid(knee_i, 0.15):
                    pts[knee_i] = hip_pt + 0.73 * torso_size * torso_vec

            ank_missing = not is_valid(ank_i, 0.30)
            ank_clamped = strict_upright_torso and (
                (
                    (pts[ank_i, 1] - pts[knee_i, 1] < 0.35 * torso_size)
                    or (pts[ank_i, 1] - hip_pt[1] < 0.85 * torso_size)
                )
                and (abs(pts[ank_i, 0] - hip_pt[0]) < 0.75 * torso_size)
            )
            if ank_missing or ank_clamped:
                if strict_upright_torso:
                    pts[ank_i] = np.array(
                        [pts[knee_i, 0], max(pts[knee_i, 1] + 0.69 * torso_size, hip_pt[1] + 1.42 * torso_size)],
                        dtype=np.float32,
                    )
                elif not is_valid(ank_i, 0.15):
                    pts[ank_i] = pts[knee_i] + 0.69 * torso_size * torso_vec

        # 4. Nội suy các khớp thân trên nếu bị khuất
        if not is_valid(0, 0.15):
            pts[0] = head_pt if has_head else (mid_shoulder - 0.31 * torso_size * torso_vec)
        for eye_ear in (1, 2, 3, 4):
            if not is_valid(eye_ear, 0.15):
                pts[eye_ear] = pts[0].copy()
        for sh_i, elb_i, wri_i in ((5, 7, 9), (6, 8, 10)):
            if not is_valid(elb_i, 0.15):
                pts[elb_i] = pts[sh_i] + np.array([0.0, 0.42 * torso_size], dtype=np.float32)
            if not is_valid(wri_i, 0.15):
                pts[wri_i] = pts[elb_i] + np.array([0.0, 0.38 * torso_size], dtype=np.float32)

        centered = pts - mid_hip
        normalized = np.clip(centered / torso_size, -3.0, 3.0)
        return normalized.flatten().astype(np.float32)

    @staticmethod
    def compute_upright_posture_factor(window_30x34: np.ndarray) -> float:
        """
        Kiểm tra sinh cơ học & động học (Biomechanical & Kinematic Posture Verification) trên cửa sổ 30 frames (3.0s):
        1. Nhận diện các nhóm tư thế sinh hoạt bình thường (Đứng/đi bộ, Ngồi ghế/sofa/webcam, Đứng trụ cúi nhặt đồ, Ngồi xổm).
        2. Phân biệt quá trình "Nằm xuống tự nhiên có kiểm soát (Controlled Lie-Down / Sit-to-Lie)" và "Đang nằm nghỉ tĩnh"
           với "Té ngã mất kiểm soát (Uncontrolled Fall)" dựa trên vận tốc rơi tức thời (v1, v2, v4), thời gian chuyển tiếp
           qua vùng trung gian (ngồi/chống tay), và phản xạ giữ đầu-cổ.
        """
        if window_30x34 is None or len(window_30x34) == 0:
            return 1.0

        w = np.asarray(window_30x34, dtype=np.float32).reshape(-1, 17, 2)
        if np.all(np.abs(w) < 1e-5):
            return 1.0

        sh = (w[:, 5, :] + w[:, 6, :]) / 2.0
        head_y = np.min(w[:, 0:5, 1], axis=1)
        knee = (w[:, 13, :] + w[:, 14, :]) / 2.0
        ank = (w[:, 15, :] + w[:, 16, :]) / 2.0
        shin_dy = ank[:, 1] - knee[:, 1]
        body_dy = ank[:, 1] - head_y

        frm_standing = (
            (sh[:, 1] < -0.55)
            & (np.abs(sh[:, 0]) < 0.48)
            & (head_y < sh[:, 1] + 0.08)
            & (head_y < -0.58)
            & (knee[:, 1] > -0.10)
            & (ank[:, 1] > 0.20)
            & (np.abs(ank[:, 0]) < 1.05)
        )

        frm_sitting = (
            (sh[:, 1] < -0.45)
            & (head_y < -0.55)
            & (head_y < sh[:, 1] - 0.05)
            & (np.abs(sh[:, 0]) < 0.58)
            & (knee[:, 1] > -0.85)
            & (ank[:, 1] > -0.05)
            & (shin_dy > 0.20)
            & (body_dy > 0.65)
            & (np.abs(ank[:, 0]) < 2.10)
        )

        frm_bending_on_legs = (
            (knee[:, 1] > 0.45)
            & (ank[:, 1] > 1.10)
            & (shin_dy > 0.45)
            & (body_dy > 1.15)
            & (np.abs(ank[:, 0]) < 1.05)
            & (np.abs(knee[:, 0]) < 0.90)
        )

        frm_squat_or_lean_sit = (
            (sh[:, 1] < -0.42)
            & (head_y < sh[:, 1] - 0.05)
            & (head_y < -0.50)
            & (ank[:, 1] > 0.15)
            & (body_dy > 0.55)
            & (np.abs(sh[:, 0]) < 0.60)
        )

        frm_normal = frm_standing | frm_sitting | frm_bending_on_legs | frm_squat_or_lean_sit

        n_frames = len(w)
        recent_n = min(8, n_frames)
        tail_n = min(4, n_frames)

        def _med3(arr_1d: np.ndarray) -> np.ndarray:
            if len(arr_1d) < 3:
                return arr_1d
            pad = np.pad(arr_1d, 1, mode="edge")
            return np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]], axis=-1), axis=-1)

        sh_y_med3 = _med3(sh[:, 1])
        sh_x_med3 = _med3(sh[:, 0])
        head_y_med3 = _med3(head_y)
        ank_y_med3 = _med3(ank[:, 1])

        head_k = min(10, max(1, n_frames // 3))
        tail_k = min(6, max(1, n_frames // 3))
        start_sh_y = float(np.percentile(sh_y_med3[: min(12, n_frames)], 25))
        end_sh_y = float(np.median(sh_y_med3[-tail_k:]))
        start_head_y = float(np.percentile(head_y_med3[: min(12, n_frames)], 25))
        end_head_y = float(np.median(head_y_med3[-tail_k:]))
        drop_sh_y = end_sh_y - start_sh_y
        drop_head_y = end_head_y - start_head_y

        if (
            float(np.mean(frm_normal)) >= 0.70
            and float(np.mean(frm_normal[-recent_n:])) >= 0.75
            and float(np.mean(frm_normal[-tail_n:])) >= 0.75
            and drop_sh_y < 0.30
            and drop_head_y < 0.40
        ):
            return 0.05

        frm_upright_or_seated = frm_standing | frm_sitting | frm_squat_or_lean_sit
        if (
            float(np.mean(frm_upright_or_seated[-recent_n:])) >= 0.875
            and float(np.mean(frm_upright_or_seated[-tail_n:])) >= 1.0
            and float(np.mean(sh[-tail_n:, 1])) < -0.45
            and float(np.mean(head_y[-tail_n:])) < -0.58
            and drop_sh_y < 0.28
        ):
            return 0.08

        # Kiểm tra động học với bộ lọc trung vị 3 frames (chống nhiễu nhảy khớp đơn lẻ):
        if n_frames >= 12:
            max_v1_sh = float(np.max(np.diff(sh_y_med3)))
            v2_sh = float(np.max(sh_y_med3[2:] - sh_y_med3[:-2])) if n_frames > 2 else max_v1_sh
            v3_sh = float(np.max(sh_y_med3[3:] - sh_y_med3[:-3])) if n_frames > 3 else v2_sh
            v4_sh = float(np.max(sh_y_med3[4:] - sh_y_med3[:-4])) if n_frames > 4 else v3_sh
            v4_head = float(np.max(head_y_med3[4:] - head_y_med3[:-4])) if n_frames > 4 else max_v1_sh
            v4_sh_x = float(np.max(np.abs(sh_x_med3[4:] - sh_x_med3[:-4]))) if n_frames > 4 else 0.0

            # 1. Đứng thẳng ở cuối cửa sổ -> không phải ngã
            if (
                end_sh_y < -0.75
                and end_head_y < -0.80
                and float(np.median(ank_y_med3[-tail_k:])) > 0.60
            ):
                return 0.06

            # 2. Đã nằm hoặc ngả lưng sâu sẵn từ đầu cửa sổ (đang nằm nghỉ / trở mình / lăn qua lăn lại trên giường/sàn)
            already_lying_start = (
                float(np.median(sh_y_med3[:head_k])) > -0.58
                or float(np.median(np.abs(sh_x_med3[:head_k]))) > 0.56
                or float(np.median(head_y_med3[:head_k])) > -0.60
                or float(np.median(ank_y_med3[:head_k] - head_y_med3[:head_k])) < 0.90
                or (
                    float(np.median(ank_y_med3[:head_k])) < 0.30
                    and float(np.median(sh_y_med3[:head_k])) > -0.72
                )
            )
            if already_lying_start and int(np.sum(frm_standing[:head_k])) < 3:
                return 0.05

            # 2b. Đang nằm và lăn người qua lại từ bên này sang bên kia (trục thân ngang sh_x đảo chiều mạnh qua tâm)
            lateral_roll_over = (
                float(np.max(sh_x_med3)) > 0.52
                and float(np.min(sh_x_med3)) < -0.52
                and int(np.sum(frm_standing)) < 5
            )
            sh_x_path = float(np.sum(np.abs(np.diff(sh_x_med3))))
            sh_x_net = float(abs(sh_x_med3[-1] - sh_x_med3[0]))
            oscillating_on_ground = (
                float(np.median(ank_y_med3)) < 0.55
                and int(np.sum(frm_standing)) < 4
                and sh_x_path > max(0.65, 1.45 * sh_x_net + 0.35)
            )
            if lateral_roll_over or oscillating_on_ground:
                return 0.05

            # 3. Tư thế tĩnh hoặc hạ người nằm xuống từ từ có kiểm soát (vận tốc rơi tức thời trong 0.4s thấp)
            if (
                (drop_sh_y < 0.22 and drop_head_y < 0.25 and v4_sh < 0.28)
                or (v4_sh < 0.26 and v4_head < 0.32 and max_v1_sh < 0.13 and v4_sh_x < 0.36)
            ):
                return 0.06

            # 4. Nằm xuống tự nhiên theo 2 nhịp (Ngồi xuống / hạ gối trước rồi mới ngả lưng, hoặc giữ cổ-đầu kiểm soát):
            seated_or_bent_start = (
                start_sh_y > -0.86
                or float(np.median(ank_y_med3[:head_k])) < 1.12
                or int(np.sum(frm_sitting | frm_squat_or_lean_sit)) >= 3
            )
            head_neck_controlled = (end_head_y < end_sh_y - 0.06) and (drop_head_y <= drop_sh_y + 0.10)
            trans_frames = int(np.sum((sh_y_med3 > -0.80) & (sh_y_med3 < -0.15)))
            if (
                (
                    seated_or_bent_start
                    and head_neck_controlled
                    and max_v1_sh < 0.22
                    and v3_sh < 0.40
                    and v4_head < 0.46
                )
                or (
                    trans_frames >= 11
                    and v2_sh < 0.34
                    and v4_sh < 0.48
                    and max_v1_sh < 0.20
                    and (end_head_y < end_sh_y - 0.04 or drop_head_y <= drop_sh_y + 0.12)
                )
            ):
                return 0.08

        return 1.0

    @classmethod
    def is_upright_standing_window(cls, window_30x34: np.ndarray) -> bool:
        if window_30x34 is None or len(window_30x34) == 0:
            return False
        w = np.asarray(window_30x34, dtype=np.float32).reshape(-1, 17, 2)
        sh_y = 0.5 * (w[:, 5, 1] + w[:, 6, 1])
        sh_x = 0.5 * (w[:, 5, 0] + w[:, 6, 0])
        if float(np.median(sh_y[:10])) > -0.58 or float(np.median(np.abs(sh_x[:10]))) > 0.56:
            return False
        return cls.compute_upright_posture_factor(window_30x34) < 0.5

    def create_sliding_windows(self, sequence: np.ndarray, step: int = 1) -> np.ndarray:
        n_frames = len(sequence)
        if n_frames < self.window_size:
            return np.empty((0, self.window_size, 34), dtype=np.float32)

        return np.array(
            [sequence[i : i + self.window_size] for i in range(0, n_frames - self.window_size + 1, step)],
            dtype=np.float32,
        )
