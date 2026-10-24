"""
Pipeline Step 3: Chuẩn bị Dataset cho Model 2 (Temporal Skeleton Anomaly Detection)
- Tải bộ dữ liệu té ngã thực tế: UR Fall Detection (URFD) và Le2i Fall Dataset
- Stage 0: Lọc nhanh các frame không có người bằng PersonPresenceGate (Model 0)
- Stage 1A: Sử dụng Model 1 (YOLOv8-pose) ở độ phân giải imgsz=320 để phát hiện đa người (detect_multi)
- Stage 1B: Định danh từng người qua thời gian bằng PersonTracker (ByteTrack + Keypoint/Mid-Hip Association)
- Stage 2: Gom chuỗi đặc trưng chuẩn hóa (10 Hz) theo TỪNG TRACK ID riêng biệt, sau đó mới cắt cửa sổ
  trượt (Sliding Window T=30 khung hình, 34 đặc trưng) để đảm bảo không bao giờ trộn lẫn 2 người khác nhau.
- Thực hiện Augmentation (Lật ngang khung xương - Horizontal Flip kèm hoán đổi khớp trái/phải)
- Lưu tập dữ liệu tổng hợp vào: ml_pipeline/data/dataset_le2i_mixed.npz
"""

import os
import glob
import time
import argparse
import urllib.request
import numpy as np
import cv2
import torch

from edge.engine.pose_detector import PoseDetector
from edge.engine.preprocessor import PosePreprocessor
from edge.engine.person_gate import PersonPresenceGate
from edge.engine.tracker import PersonTracker
from edge.yaml_config import resolve_asset_path


# =============================================================================
# 1. HỖ TRỢ TẢI DỮ LIỆU URFALL & GROUND TRUTH
# =============================================================================
def download_urfall_groundtruth(dest_dir: str):
    os.makedirs(dest_dir, exist_ok=True)
    csv_url = "https://fenix.ur.edu.pl/mkepski/ds/data/urfall-cam0-falls.csv"
    csv_path = os.path.join(dest_dir, "urfall-cam0-falls.csv")
    if not os.path.exists(csv_path):
        print(f"-> Đang tải ground truth nhãn URFD từ {csv_url}...")
        try:
            urllib.request.urlretrieve(csv_url, csv_path)
            print("✓ Tải nhãn URFD thành công!")
        except Exception as e:
            print(f"⚠️ Lỗi khi tải nhãn URFD: {e}")
    return csv_path


def parse_urfall_csv(csv_path: str):
    gt = {}
    if not os.path.exists(csv_path):
        return gt
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 3:
                clip_id = parts[0].strip()
                frame_idx = int(parts[1].strip())
                label = int(parts[2].strip())
                if clip_id not in gt:
                    gt[clip_id] = {}
                gt[clip_id][frame_idx] = label
    return gt


# =============================================================================
# 2. HỖ TRỢ ĐỌC ANNOTATION LE2I
# =============================================================================
def parse_le2i_annotation(txt_path: str) -> list[tuple[int, int]]:
    falls = []
    if not os.path.exists(txt_path):
        return falls
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
        if len(lines) >= 2:
            try:
                start_frame = int(lines[0])
                end_frame = int(lines[1])
                falls.append((start_frame, end_frame))
            except ValueError:
                pass
    return falls


def get_le2i_frame_state(frame_idx: int, fall_ranges: list[tuple[int, int]]) -> int:
    """
    Chuẩn hóa nhãn trạng thái từng frame của Le2i tương đồng với URFD:
      -1 : NORMAL (trước khi ngã hoặc video hoàn toàn không có cú ngã)
       0 : FALLING (đang trong quá trình ngã: start <= frame_idx <= end)
       1 : FALLEN (đang nằm trên sàn sau khi ngã: end < frame_idx <= end + 75)
       2 : POST_FALL_IGNORE (sau giai đoạn nằm sàn, bỏ qua không đưa vào tập Normal)
    """
    if not fall_ranges:
        return -1
    for (start, end) in fall_ranges:
        if start <= frame_idx <= end:
            return 0
        if end < frame_idx <= end + 75:
            return 1
        if frame_idx > end + 75:
            return 2
    return -1


def is_frame_falling(frame_idx: int, fall_ranges: list[tuple[int, int]]) -> int:
    state = get_le2i_frame_state(frame_idx, fall_ranges)
    return 1 if state in (0, 1) else 0


# =============================================================================
# 3. TRÍCH XUẤT ĐẶC TRƯNG THEO TỪNG NGƯỜI (STAGE 0 GATE -> STAGE 1 TRACKER)
# =============================================================================
def extract_video_features_by_track(
    video_path: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate | None = None,
    target_fps: float = 10.0,
) -> dict[int, tuple[list[np.ndarray], list[int]]]:
    """
    Trích xuất chuỗi đặc trưng 10 Hz từ video, tách biệt hoàn toàn theo từng Track ID:
    Trả về dict: { track_id: (list_of_34d_vectors, list_of_frame_indices) }
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    target_interval = 1.0 / target_fps
    tracker = PersonTracker(max_age=15, min_hits=1)
    if person_gate is not None and hasattr(person_gate, "reset"):
        person_gate.reset()
    tracks_data: dict[int, tuple[list[np.ndarray], list[int]]] = {}

    frame_idx = 0
    next_sample_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        current_time = (frame_idx - 1) / fps

        # Lấy mẫu theo mốc thời gian 10 Hz (cứ mỗi 100ms lấy 1 frame)
        if current_time >= next_sample_time - (0.5 / fps):
            next_sample_time += target_interval
            # UR Fall Dataset có kích thước 640x240 (nửa trái 320x240 là Depth, nửa phải 320x240 là RGB)
            h, w = frame.shape[:2]
            rgb_frame = frame[:, 320:] if (w == 640 and h == 240) else frame

            # Stage 0: Kiểm tra nhanh khung hình có người hay không
            if person_gate is not None:
                active_trks = any(t.time_since_update <= 3 for t in tracker._tracks)
                allow, _, _ = person_gate.should_process_frame(
                    rgb_frame,
                    has_active_tracks=active_trks,
                    now=current_time,
                )
                if not allow:
                    for t in tracker._tracks:
                        t.predict()
                    tracker._tracks = [t for t in tracker._tracks if t.time_since_update <= tracker.max_age]
                    continue

            # Stage 1A: Phát hiện tất cả người trong frame
            detections, _ = detector.detect_multi(rgb_frame)
            # Stage 1B: Cập nhật Multi-Person Tracker
            tracked_persons = tracker.update(detections)

            for tp in tracked_persons:
                feat = preprocessor.normalize_frame(tp.keypoints, tp.confidences)
                if tp.track_id not in tracks_data:
                    tracks_data[tp.track_id] = ([], [])
                tracks_data[tp.track_id][0].append(feat)
                tracks_data[tp.track_id][1].append(frame_idx)

    cap.release()
    return tracks_data


def _flip_window_34(w: np.ndarray) -> np.ndarray:
    """Lật ngang cửa sổ (30, 34) và hoán đổi các cặp khớp đối xứng trái/phải."""
    w_flip = w.reshape(-1, 17, 2).copy()
    w_flip[:, :, 0] = -w_flip[:, :, 0]
    for j1, j2 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
        w_flip[:, [j1, j2], :] = w_flip[:, [j2, j1], :]
    return w_flip.reshape(-1, 34).astype(np.float32)


def _is_valid_fall_window(w: np.ndarray) -> bool:
    """
    Kiểm tra cửa sổ (30, 34) có thực sự chứa QUÁ TRÌNH TÉ NGÃ ĐỘNG HỌC (Active Fall Transition) hay không.
    Loại bỏ:
      1. Các Track ID nhiễu trên đồ vật nền (ghế, cây treo đồ đứng yên suốt video).
      2. Các cửa sổ đầu cú ngã khi người vẫn đang đứng thẳng hoàn toàn trong phần lớn cửa sổ.
      3. Các cửa sổ hậu cú ngã khi người đã đứng dậy hoàn toàn ở cuối cửa sổ.
      4. Các cửa sổ đang nằm tĩnh (post-fall static lying) hoặc hạ người nằm xuống từ từ có kiểm soát
         để tránh việc model học nhầm "cứ tư thế nằm ngang = ngã".
    """
    if PosePreprocessor.is_upright_standing_window(w):
        return False

    pts = w.reshape(30, 17, 2)
    sh_y = 0.5 * (pts[:, 5, 1] + pts[:, 6, 1])
    sh_x = 0.5 * (pts[:, 5, 0] + pts[:, 6, 0])
    head_y = np.min(pts[:, 0:5, 1], axis=1)
    ank_y = 0.5 * (pts[:, 15, 1] + pts[:, 16, 1])

    # Frame không còn đứng thẳng khi vai hạ thấp, thân nghiêng ngang mạnh, đầu chúc xuống hoặc chân nằm ngang
    non_upright = (sh_y > -0.68) | (np.abs(sh_x) > 0.40) | (head_y > -0.78) | (ank_y < 0.45)
    if int(np.sum(non_upright)) < 6 or int(np.sum(non_upright[-12:])) < 5:
        return False

    # Nếu 8 frames cuối đã đứng thẳng hoàn toàn trở lại (đã đứng dậy sau khi ngã) -> không gán nhãn FALL
    if (
        int(np.sum(non_upright[-10:])) < 3
        and float(np.median(sh_y[-8:])) < -0.82
        and float(np.median(ank_y[-8:])) > 0.90
    ):
        return False

    def _med3(arr_1d: np.ndarray) -> np.ndarray:
        pad = np.pad(arr_1d, 1, mode="edge")
        return np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]], axis=-1), axis=-1)

    sh_y_m = _med3(sh_y)
    sh_x_m = _med3(sh_x)
    head_y_m = _med3(head_y)
    ank_y_m = _med3(ank_y)

    # Phải bắt đầu từ tư thế cao (đứng hoặc ngồi thẳng) ở đầu cửa sổ, không nhận cửa sổ đã nằm sẵn từ đầu
    if float(np.percentile(sh_y_m[:14], 20)) > -0.60:
        return False
    if (
        float(np.median(sh_y_m[:10])) > -0.58
        or float(np.median(np.abs(sh_x_m[:10]))) > 0.56
        or float(np.median(head_y_m[:10])) > -0.60
        or float(np.median(ank_y_m[:10] - head_y_m[:10])) < 0.90
    ):
        return False
    # Loại bỏ cửa sổ đang nằm và lăn người từ bên này sang bên kia (sh_x đảo chiều mạnh qua trục giữa)
    if float(np.max(sh_x_m)) > 0.52 and float(np.min(sh_x_m)) < -0.52:
        return False

    drop_sh_y = float(np.median(sh_y_m[-6:]) - np.percentile(sh_y_m[:12], 25))
    drop_head_y = float(np.median(head_y_m[-6:]) - np.percentile(head_y_m[:12], 25))
    v4_sh = float(np.max(sh_y_m[4:] - sh_y_m[:-4]))
    v4_head = float(np.max(head_y_m[4:] - head_y_m[:-4]))
    v4_sh_x = float(np.max(np.abs(sh_x_m[4:] - sh_x_m[:-4])))

    if drop_sh_y < 0.24 and drop_head_y < 0.30:
        return False
    if v4_sh < 0.25 and v4_head < 0.30 and v4_sh_x < 0.32:
        return False

    return True


def _build_standing_webcam_augmentations(
    upright_windows: list[np.ndarray],
    num_samples: int = 3200,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Tạo các mẫu tăng cường (Augmentation) cho các tư thế SINH HOẠT BÌNH THƯỜNG (NORMAL),
    bao gồm cả các Hard Negatives (ngồi nghiêng, cúi gập sâu, nằm xuống tự nhiên có kiểm soát, nằm nghỉ tĩnh):
      0. Đứng thẳng / đứng yên có dao động tự nhiên nhỏ (micro-sway) trước camera.
      1. Đứng hoặc ngồi xuống trước webcam bị khuất phần thân dưới (chân/đầu gối/hông chạm mép dưới ảnh).
      2. Đứng vẫy tay / giơ tay / gãi đầu / cử động hai tay trong khi trục cơ thể vẫn đứng thẳng.
      3. Ngồi xuống ghế (Standing-to-Sitting transition) & Đang ngồi trên ghế / sofa (ngồi thẳng, cúi nhẹ, ngả lưng).
      4. Đứng trụ trên hai chân nhưng cúi gập thắt lưng nhặt đồ / buộc dây giày (Standing Waist-Bend).
      5. Hard Negatives tĩnh: Ngồi tựa nghiêng sâu trước webcam, ngồi xổm hoặc nằm nghỉ tĩnh trên ghế/sofa.
      6. Nằm xuống tự nhiên có kiểm soát (Controlled Natural Lie-Down: Stand->Sit->Lie, Sit->Lie, Post-Lie Settling).
      7. Đang nằm và di chuyển lăn qua lăn lại / trở mình / co duỗi tay chân (Dynamic Lying & Rolling Back-and-Forth).
    """
    rng = np.random.default_rng(seed)
    augmented: list[np.ndarray] = []

    if not upright_windows:
        return augmented

    t_axis = np.linspace(0.0, 2.0 * np.pi, 30, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, 30, dtype=np.float32)

    for i in range(num_samples):
        base = upright_windows[int(rng.integers(0, len(upright_windows)))].reshape(30, 17, 2).copy()
        mode = i % 8

        if mode == 0:
            # Mode 0: Đứng yên / nhích nhẹ tại chỗ (Standing still with subtle sway)
            anchor = base[int(rng.integers(0, 30))].copy()
            sway_x = float(rng.uniform(0.005, 0.04)) * np.sin(t_axis + float(rng.uniform(0, 3.14)))
            sway_y = float(rng.uniform(0.003, 0.02)) * np.cos(t_axis + float(rng.uniform(0, 3.14)))
            seq = np.repeat(anchor[np.newaxis, :, :], 30, axis=0)
            seq[:, :, 0] += sway_x[:, np.newaxis]
            seq[:, 0:11, 1] += sway_y[:, np.newaxis]
            seq[:, 11:13, :] = np.array([[[-0.18, 0.0], [0.18, 0.0]]], dtype=np.float32)
            knee_y = float(rng.uniform(0.60, 0.85))
            ank_y = float(rng.uniform(1.18, 1.55))
            seq[:, 13, 1] = knee_y
            seq[:, 14, 1] = knee_y
            seq[:, 15, 1] = ank_y
            seq[:, 16, 1] = ank_y
            seq += rng.normal(0.0, 0.012, size=seq.shape).astype(np.float32)

        elif mode == 1:
            # Mode 1: Đứng hoặc ngồi xuống trước Webcam (bán thân / góc máy gần)
            seq = base.copy()
            knee_y_target = float(rng.uniform(0.55, 0.78))
            ank_y_target = float(rng.uniform(0.95, 1.48))
            hip_l_x = seq[:, 11, 0]
            hip_r_x = seq[:, 12, 0]
            seq[:, 13, 0] = hip_l_x * 1.05 + rng.normal(0.0, 0.015, size=30).astype(np.float32)
            seq[:, 14, 0] = hip_r_x * 1.05 + rng.normal(0.0, 0.015, size=30).astype(np.float32)
            seq[:, 15, 0] = hip_l_x * 1.10 + rng.normal(0.0, 0.018, size=30).astype(np.float32)
            seq[:, 16, 0] = hip_r_x * 1.10 + rng.normal(0.0, 0.018, size=30).astype(np.float32)
            seq[:, 13, 1] = knee_y_target + rng.normal(0.0, 0.015, size=30).astype(np.float32)
            seq[:, 14, 1] = knee_y_target + rng.normal(0.0, 0.015, size=30).astype(np.float32)
            seq[:, 15, 1] = ank_y_target + rng.normal(0.0, 0.020, size=30).astype(np.float32)
            seq[:, 16, 1] = ank_y_target + rng.normal(0.0, 0.020, size=30).astype(np.float32)

        elif mode == 2:
            # Mode 2: Đứng thẳng nhưng vẫy tay / giơ tay / cử động tay mạnh (Standing + Arm Movements)
            seq = base.copy()
            freq = float(rng.uniform(1.0, 2.5))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            wave = np.sin(freq * t_axis + phase)
            seq[:, 7, 0] = seq[:, 5, 0] - float(rng.uniform(0.15, 0.45))
            seq[:, 8, 0] = seq[:, 6, 0] + float(rng.uniform(0.15, 0.45))
            seq[:, 7, 1] = seq[:, 5, 1] + float(rng.uniform(-0.25, 0.45)) + 0.18 * wave
            seq[:, 8, 1] = seq[:, 6, 1] + float(rng.uniform(-0.25, 0.45)) - 0.18 * wave
            seq[:, 9, 0] = seq[:, 7, 0] + float(rng.uniform(-0.35, 0.35)) + 0.22 * wave
            seq[:, 10, 0] = seq[:, 8, 0] + float(rng.uniform(-0.35, 0.35)) - 0.22 * wave
            seq[:, 9, 1] = seq[:, 7, 1] + float(rng.uniform(-0.55, 0.35)) + 0.28 * wave
            seq[:, 10, 1] = seq[:, 8, 1] + float(rng.uniform(-0.55, 0.35)) - 0.28 * wave

        elif mode == 3:
            # Mode 3: Ngồi xuống ghế (Sit-down transition) hoặc Đang ngồi trên ghế / sofa (Seated / Reclined)
            anchor = base[int(rng.integers(0, 30))].copy()
            seq = np.repeat(anchor[np.newaxis, :, :], 30, axis=0)
            is_transition = (i % 2 == 0)
            alpha = np.clip((ramp - float(rng.uniform(0.05, 0.25))) / float(rng.uniform(0.45, 0.70)), 0.0, 1.0) if is_transition else np.ones(30, dtype=np.float32)

            sh_x_seat = float(rng.uniform(-0.55, 0.55))
            sh_y_seat = -float(np.sqrt(max(1.0 - sh_x_seat * sh_x_seat, 0.15))) * float(rng.uniform(0.55, 1.0))
            sh_y_curve = -0.98 * (1.0 - alpha) + sh_y_seat * alpha
            sh_x_curve = 0.0 * (1.0 - alpha) + sh_x_seat * alpha
            head_y_curve = sh_y_curve - float(rng.uniform(0.26, 0.48))

            knee_x_seat = float(rng.uniform(-0.65, 0.65))
            knee_y_seat = float(rng.uniform(-0.25, 0.55))
            ank_x_seat = knee_x_seat + float(rng.uniform(-0.22, 0.22))
            ank_y_seat = max(knee_y_seat + float(rng.uniform(0.45, 1.05)), float(rng.uniform(0.72, 1.45)))

            for h_idx in range(5):
                seq[:, h_idx, 0] = sh_x_curve + (h_idx - 2) * 0.03
                seq[:, h_idx, 1] = head_y_curve
            seq[:, 5, 0] = sh_x_curve - 0.22
            seq[:, 6, 0] = sh_x_curve + 0.22
            seq[:, 5, 1] = sh_y_curve
            seq[:, 6, 1] = sh_y_curve
            seq[:, 7, 0] = seq[:, 5, 0] - 0.10
            seq[:, 8, 0] = seq[:, 6, 0] + 0.10
            seq[:, 7, 1] = sh_y_curve + 0.38
            seq[:, 8, 1] = sh_y_curve + 0.38
            seq[:, 9, 0] = seq[:, 7, 0] + 0.12
            seq[:, 10, 0] = seq[:, 8, 0] - 0.12
            seq[:, 9, 1] = sh_y_curve + 0.65
            seq[:, 10, 1] = sh_y_curve + 0.65
            seq[:, 11, :] = [-0.18, 0.0]
            seq[:, 12, :] = [0.18, 0.0]
            seq[:, 13, 0] = -0.18 * (1.0 - alpha) + (knee_x_seat - 0.15) * alpha
            seq[:, 14, 0] = 0.18 * (1.0 - alpha) + (knee_x_seat + 0.15) * alpha
            seq[:, 13, 1] = 0.72 * (1.0 - alpha) + knee_y_seat * alpha
            seq[:, 14, 1] = 0.72 * (1.0 - alpha) + knee_y_seat * alpha
            seq[:, 15, 0] = -0.18 * (1.0 - alpha) + (ank_x_seat - 0.15) * alpha
            seq[:, 16, 0] = 0.18 * (1.0 - alpha) + (ank_x_seat + 0.15) * alpha
            seq[:, 15, 1] = 1.42 * (1.0 - alpha) + ank_y_seat * alpha
            seq[:, 16, 1] = 1.42 * (1.0 - alpha) + ank_y_seat * alpha
            seq += rng.normal(0.0, 0.018, size=seq.shape).astype(np.float32)

        elif mode == 4:
            # Mode 4: Đứng trụ trên hai chân nhưng cúi gập thắt lưng nhặt đồ / buộc dây giày (Standing Waist-Bend)
            anchor = base[int(rng.integers(0, 30))].copy()
            seq = np.repeat(anchor[np.newaxis, :, :], 30, axis=0)
            bend_profile = (np.maximum(np.sin(np.pi * ramp), 0.0) ** 1.2).astype(np.float32) if (i % 2 == 0) else np.ones(30, dtype=np.float32)
            sh_y_min = float(rng.uniform(-0.35, 0.12))
            sh_x_bend = float(rng.uniform(-0.75, 0.75))
            sh_y_curve = -0.96 * (1.0 - bend_profile) + sh_y_min * bend_profile
            sh_x_curve = sh_x_bend * bend_profile
            head_y_curve = sh_y_curve - float(rng.uniform(0.10, 0.32)) * (1.0 - 0.5 * bend_profile)

            knee_y_val = float(rng.uniform(0.68, 1.25))
            ank_y_val = knee_y_val + float(rng.uniform(0.65, 1.15))
            leg_x_off = float(rng.uniform(-0.35, 0.35))

            for h_idx in range(5):
                seq[:, h_idx, 0] = sh_x_curve * 1.15 + (h_idx - 2) * 0.03
                seq[:, h_idx, 1] = head_y_curve
            seq[:, 5, 0] = sh_x_curve - 0.20
            seq[:, 6, 0] = sh_x_curve + 0.20
            seq[:, 5, 1] = sh_y_curve
            seq[:, 6, 1] = sh_y_curve
            seq[:, 7, 0] = sh_x_curve - 0.18
            seq[:, 8, 0] = sh_x_curve + 0.18
            seq[:, 7, 1] = sh_y_curve + 0.45
            seq[:, 8, 1] = sh_y_curve + 0.45
            seq[:, 9, 0] = sh_x_curve - 0.15
            seq[:, 10, 0] = sh_x_curve + 0.15
            seq[:, 9, 1] = sh_y_curve + 0.85
            seq[:, 10, 1] = sh_y_curve + 0.85
            seq[:, 11, :] = [-0.18, 0.0]
            seq[:, 12, :] = [0.18, 0.0]
            seq[:, 13, 0] = leg_x_off - 0.16
            seq[:, 14, 0] = leg_x_off + 0.16
            seq[:, 13, 1] = knee_y_val
            seq[:, 14, 1] = knee_y_val
            seq[:, 15, 0] = leg_x_off - 0.18
            seq[:, 16, 0] = leg_x_off + 0.18
            seq[:, 15, 1] = ank_y_val
            seq[:, 16, 1] = ank_y_val
            seq += rng.normal(0.0, 0.018, size=seq.shape).astype(np.float32)

        elif mode == 5:
            # Mode 5: Hard Negatives tĩnh — Ngồi ngả lưng sâu / nghiêng người / ngồi xổm / nằm nghỉ tĩnh trên sofa (không có cú rơi)
            anchor = base[int(rng.integers(0, 30))].copy()
            seq = np.repeat(anchor[np.newaxis, :, :], 30, axis=0)
            sub_type = i % 3
            if sub_type == 0:
                sh_x_val = float(rng.uniform(-0.82, 0.82))
                sh_y_val = float(rng.uniform(-0.58, -0.22))
                head_y_val = sh_y_val - float(rng.uniform(0.12, 0.35))
                knee_y_val = float(rng.uniform(0.15, 0.65))
                ank_y_val = knee_y_val + float(rng.uniform(0.25, 0.75))
                leg_x_val = float(rng.uniform(-0.65, 0.65))
            elif sub_type == 1:
                sh_x_val = float(rng.uniform(-0.55, 0.55))
                sh_y_val = float(rng.uniform(-0.65, -0.25))
                head_y_val = sh_y_val - float(rng.uniform(0.18, 0.38))
                knee_y_val = float(rng.uniform(-0.25, 0.25))
                ank_y_val = float(rng.uniform(0.35, 0.85))
                leg_x_val = float(rng.uniform(-0.50, 0.50))
            else:
                sh_x_val = float(rng.uniform(-0.95, 0.95))
                sh_y_val = float(rng.uniform(-0.38, 0.12))
                head_y_val = sh_y_val - float(rng.uniform(0.05, 0.25))
                knee_y_val = float(rng.uniform(-0.15, 0.35))
                ank_y_val = knee_y_val + float(rng.uniform(-0.10, 0.45))
                leg_x_val = -sh_x_val * float(rng.uniform(0.5, 1.25))

            drift_x = float(rng.uniform(-0.04, 0.04)) * np.sin(t_axis)
            drift_y = float(rng.uniform(-0.03, 0.03)) * np.cos(t_axis)
            for h_idx in range(5):
                seq[:, h_idx, 0] = sh_x_val + (h_idx - 2) * 0.04 + drift_x
                seq[:, h_idx, 1] = head_y_val + drift_y
            seq[:, 5, 0] = sh_x_val - 0.20 + drift_x
            seq[:, 6, 0] = sh_x_val + 0.20 + drift_x
            seq[:, 5, 1] = sh_y_val + drift_y
            seq[:, 6, 1] = sh_y_val + drift_y
            seq[:, 7, 0] = sh_x_val - 0.28 + drift_x
            seq[:, 8, 0] = sh_x_val + 0.28 + drift_x
            seq[:, 7, 1] = sh_y_val + 0.30 + drift_y
            seq[:, 8, 1] = sh_y_val + 0.30 + drift_y
            seq[:, 9, 0] = sh_x_val - 0.22 + drift_x
            seq[:, 10, 0] = sh_x_val + 0.22 + drift_x
            seq[:, 9, 1] = sh_y_val + 0.50 + drift_y
            seq[:, 10, 1] = sh_y_val + 0.50 + drift_y
            seq[:, 11, :] = [-0.18, 0.0]
            seq[:, 12, :] = [0.18, 0.0]
            seq[:, 13, 0] = leg_x_val - 0.16
            seq[:, 14, 0] = leg_x_val + 0.16
            seq[:, 13, 1] = knee_y_val
            seq[:, 14, 1] = knee_y_val
            seq[:, 15, 0] = leg_x_val - 0.18
            seq[:, 16, 0] = leg_x_val + 0.18
            seq[:, 15, 1] = ank_y_val
            seq[:, 16, 1] = ank_y_val
            seq += rng.normal(0.0, 0.015, size=seq.shape).astype(np.float32)

        elif mode == 6:
            # Mode 6: Quá trình Nằm Xuống Tự Nhiên Có Kiểm Soát (Controlled Natural Lie-Down Transition: Stand->Sit->Lie / Sit->Lie / Lie-Settling)
            anchor = base[int(rng.integers(0, 30))].copy()
            seq = np.repeat(anchor[np.newaxis, :, :], 30, axis=0)
            direction = -1.0 if (i % 2 == 0) else 1.0
            sub_lie = i % 3

            if sub_lie == 0:
                # 6A: Từ ngồi trên giường/ghế/sàn từ từ ngả lưng nằm xuống (Sit -> Lie)
                sh_y_start = float(rng.uniform(-0.84, -0.58))
                sh_x_start = direction * float(rng.uniform(0.0, 0.28))
                kn_y_start = float(rng.uniform(0.10, 0.48))
                ak_y_start = float(rng.uniform(0.65, 1.08))
                t0 = float(rng.uniform(0.0, 0.28))
                dur = float(rng.uniform(0.55, 0.90))
            elif sub_lie == 1:
                # 6B: Đứng -> Ngồi hạ trọng tâm -> Nằm xuống êm (2-stage Stand -> Sit -> Lie)
                sh_y_start = float(rng.uniform(-0.98, -0.82))
                sh_x_start = 0.0
                kn_y_start = float(rng.uniform(0.45, 0.72))
                ak_y_start = float(rng.uniform(1.00, 1.38))
                t0 = float(rng.uniform(0.05, 0.20))
                dur = float(rng.uniform(0.65, 0.95))
            else:
                # 6C: Nửa sau quá trình nằm xuống và ổn định tư thế trên giường/sàn (Lie-Trans / Settling)
                sh_y_start = float(rng.uniform(-0.62, -0.25))
                sh_x_start = direction * float(rng.uniform(0.32, 0.68))
                kn_y_start = float(rng.uniform(0.05, 0.35))
                ak_y_start = float(rng.uniform(0.25, 0.75))
                t0 = 0.0
                dur = float(rng.uniform(0.45, 0.85))

            phase_u = np.clip((ramp - t0) / dur, 0.0, 1.0)
            # Đường cong S-curve mượt (cosine easing) đặc trưng cho chuyển động chủ động có kiểm soát cơ bắp
            alpha_lie = (0.5 * (1.0 - np.cos(np.pi * phase_u))).astype(np.float32)

            sh_x_end = direction * float(rng.uniform(0.68, 0.96))
            sh_y_end = float(rng.uniform(-0.26, 0.12))
            sh_x_curve = sh_x_start * (1.0 - alpha_lie) + sh_x_end * alpha_lie
            sh_y_curve = sh_y_start * (1.0 - alpha_lie) + sh_y_end * alpha_lie

            # Phản xạ giữ cổ khi nằm xuống tự nhiên: đầu luôn cao hơn vai một khoảng ổn định
            neck_lift = float(rng.uniform(0.11, 0.26))
            head_y_curve = sh_y_curve - neck_lift
            head_x_curve = sh_x_curve * float(rng.uniform(1.12, 1.28))

            kn_x_end = -direction * float(rng.uniform(0.42, 0.78))
            kn_y_end = float(rng.uniform(-0.12, 0.25))
            ak_x_end = -direction * float(rng.uniform(0.85, 1.38))
            ak_y_end = float(rng.uniform(0.02, 0.45))

            kn_x_curve = (-direction * 0.22) * (1.0 - alpha_lie) + kn_x_end * alpha_lie
            kn_y_curve = kn_y_start * (1.0 - alpha_lie) + kn_y_end * alpha_lie
            ak_x_curve = (-direction * 0.25) * (1.0 - alpha_lie) + ak_x_end * alpha_lie
            ak_y_curve = ak_y_start * (1.0 - alpha_lie) + ak_y_end * alpha_lie

            for h_idx in range(5):
                seq[:, h_idx, 0] = head_x_curve + (h_idx - 2) * 0.03
                seq[:, h_idx, 1] = head_y_curve
            seq[:, 5, 0] = sh_x_curve - 0.16
            seq[:, 6, 0] = sh_x_curve + 0.16
            seq[:, 5, 1] = sh_y_curve
            seq[:, 6, 1] = sh_y_curve
            seq[:, 7, 0] = sh_x_curve - 0.12
            seq[:, 8, 0] = sh_x_curve + 0.12
            seq[:, 7, 1] = sh_y_curve + 0.34
            seq[:, 8, 1] = sh_y_curve + 0.34
            seq[:, 9, 0] = sh_x_curve - 0.05
            seq[:, 10, 0] = sh_x_curve + 0.05
            seq[:, 9, 1] = sh_y_curve + 0.54
            seq[:, 10, 1] = sh_y_curve + 0.54
            seq[:, 11, :] = [-0.16, 0.0]
            seq[:, 12, :] = [0.16, 0.0]
            seq[:, 13, 0] = kn_x_curve - 0.10
            seq[:, 14, 0] = kn_x_curve + 0.10
            seq[:, 13, 1] = kn_y_curve
            seq[:, 14, 1] = kn_y_curve
            seq[:, 15, 0] = ak_x_curve - 0.10
            seq[:, 16, 0] = ak_x_curve + 0.10
            seq[:, 15, 1] = ak_y_curve
            seq[:, 16, 1] = ak_y_curve
            seq += rng.normal(0.0, 0.015, size=seq.shape).astype(np.float32)

        else:
            # Mode 7: Đang nằm và di chuyển lăn qua lăn lại / trở mình / nhổm vai rồi nằm xuống (Dynamic Lying & Rolling)
            anchor = base[int(rng.integers(0, 30))].copy()
            seq = np.repeat(anchor[np.newaxis, :, :], 30, axis=0)
            direction = -1.0 if (i % 2 == 0) else 1.0
            sub_roll = i % 3

            if sub_roll == 0:
                t0 = float(rng.uniform(0.05, 0.25))
                dur = float(rng.uniform(0.35, 0.70))
                phase_r = np.clip((ramp - t0) / dur, 0.0, 1.0)
                alpha_r = (0.5 * (1.0 - np.cos(np.pi * phase_r))).astype(np.float32)
                sh_x0 = direction * float(rng.uniform(0.58, 0.98))
                sh_x1 = -direction * float(rng.uniform(0.58, 0.98))
                sh_y0 = float(rng.uniform(-0.48, 0.15))
                sh_y1 = float(rng.uniform(-0.25, 0.45))
                mid_bump = float(rng.uniform(-0.35, 0.35)) * np.sin(np.pi * phase_r).astype(np.float32)
                sh_x_curve = sh_x0 * (1.0 - alpha_r) + sh_x1 * alpha_r
                sh_y_curve = sh_y0 * (1.0 - alpha_r) + sh_y1 * alpha_r + mid_bump
            elif sub_roll == 1:
                freq = float(rng.uniform(0.8, 2.2))
                ph = float(rng.uniform(0.0, 2.0 * np.pi))
                osc = np.sin(freq * t_axis + ph).astype(np.float32)
                osc2 = np.cos(freq * t_axis + ph).astype(np.float32)
                center_x = direction * float(rng.uniform(0.0, 0.75))
                amp_x = float(rng.uniform(0.25, 0.85))
                center_y = float(rng.uniform(-0.32, 0.22))
                amp_y = float(rng.uniform(0.15, 0.42))
                sh_x_curve = np.clip(center_x + amp_x * osc, -1.05, 1.05)
                sh_y_curve = np.clip(center_y + amp_y * osc2, -0.56, 0.58)
            else:
                t0 = float(rng.uniform(0.05, 0.30))
                dur = float(rng.uniform(0.22, 0.55))
                phase_r = np.clip((ramp - t0) / dur, 0.0, 1.0)
                alpha_r = (0.5 * (1.0 - np.cos(np.pi * phase_r))).astype(np.float32)
                sh_x0 = direction * float(rng.uniform(0.60, 0.96))
                sh_x1 = direction * float(rng.uniform(0.65, 1.00))
                sh_y0 = float(rng.uniform(-0.55, -0.22))
                sh_y1 = float(rng.uniform(0.05, 0.55))
                sh_x_curve = sh_x0 * (1.0 - alpha_r) + sh_x1 * alpha_r
                sh_y_curve = sh_y0 * (1.0 - alpha_r) + sh_y1 * alpha_r

            head_offset_y = float(rng.uniform(-0.18, 0.12))
            head_y_curve = sh_y_curve + head_offset_y
            head_x_curve = np.clip(sh_x_curve * float(rng.uniform(1.05, 1.25)), -1.35, 1.35)

            leg_dir = -np.sign(sh_x_curve + 1e-4 * direction)
            kn_x_curve = leg_dir * float(rng.uniform(0.35, 0.85)) + 0.12 * np.sin(t_axis).astype(np.float32)
            kn_y_curve = float(rng.uniform(-0.25, 0.40)) + 0.15 * np.cos(t_axis).astype(np.float32)
            ak_x_curve = leg_dir * float(rng.uniform(0.65, 1.40)) + 0.18 * np.sin(t_axis).astype(np.float32)
            ak_y_curve = float(rng.uniform(-0.30, 0.50)) + 0.18 * np.cos(t_axis).astype(np.float32)

            for h_idx in range(5):
                seq[:, h_idx, 0] = head_x_curve + (h_idx - 2) * 0.03
                seq[:, h_idx, 1] = head_y_curve
            seq[:, 5, 0] = sh_x_curve - 0.15
            seq[:, 6, 0] = sh_x_curve + 0.15
            seq[:, 5, 1] = sh_y_curve - 0.05 * np.sin(t_axis).astype(np.float32)
            seq[:, 6, 1] = sh_y_curve + 0.05 * np.sin(t_axis).astype(np.float32)
            seq[:, 7, 0] = sh_x_curve - 0.22
            seq[:, 8, 0] = sh_x_curve + 0.22
            seq[:, 7, 1] = sh_y_curve + 0.22
            seq[:, 8, 1] = sh_y_curve + 0.22
            seq[:, 9, 0] = sh_x_curve - 0.18 + 0.15 * np.cos(t_axis).astype(np.float32)
            seq[:, 10, 0] = sh_x_curve + 0.18 - 0.15 * np.cos(t_axis).astype(np.float32)
            seq[:, 9, 1] = sh_y_curve + 0.35
            seq[:, 10, 1] = sh_y_curve + 0.35
            seq[:, 11, :] = [-0.15, 0.0]
            seq[:, 12, :] = [0.15, 0.0]
            seq[:, 13, 0] = kn_x_curve - 0.10
            seq[:, 14, 0] = kn_x_curve + 0.10
            seq[:, 13, 1] = kn_y_curve
            seq[:, 14, 1] = kn_y_curve
            seq[:, 15, 0] = ak_x_curve - 0.10
            seq[:, 16, 0] = ak_x_curve + 0.10
            seq[:, 15, 1] = ak_y_curve
            seq[:, 16, 1] = ak_y_curve
            seq += rng.normal(0.0, 0.020, size=seq.shape).astype(np.float32)

        w_aug = np.clip(seq.reshape(30, 34), -3.0, 3.0).astype(np.float32)
        augmented.append(w_aug)

    return augmented


def extract_video_features(
    video_path: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    target_fps: float = 10.0,
):
    """Hàm tương thích ngược trả về chuỗi của Track chính (dài nhất) trong video."""
    tracks_data = extract_video_features_by_track(
        video_path, detector, preprocessor, person_gate=None, target_fps=target_fps
    )
    if not tracks_data:
        return [], []
    best_tid = max(tracks_data.keys(), key=lambda tid: len(tracks_data[tid][0]))
    return tracks_data[best_tid]


# =============================================================================
# 4. HÀM CHÍNH: TẠO HYBRID DATASET THEO TỪNG TRACK ID
# =============================================================================
def prepare_model2_dataset(
    urfall_dir: str = "edge/data/ur_fall_dataset",
    output_npz: str = "ml_pipeline/data/dataset_le2i_mixed.npz",
    model1_path: str = "edge/assets/checkpoints/yolov8n-pose.pt",
    imgsz: int = 320,
    include_le2i: bool = True,
):
    print("==========================================================================")
    print("   [STEP 3] TRÍCH XUẤT DỮ LIỆU KEYPOINTS THEO TỪNG TRACK ID CHO MODEL 2   ")
    print(f"   Stage 0 Person Gate + Stage 1 Multi-Person Tracker (imgsz={imgsz})     ")
    print("==========================================================================\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    person_gate = PersonPresenceGate(resolve_asset_path_fn=resolve_asset_path)
    detector = PoseDetector(
        model_path=model1_path,
        conf_thresh=0.25,
        device=device,
        imgsz=imgsz,
        resolve_asset_path_fn=resolve_asset_path,
    )
    preprocessor = PosePreprocessor(window_size=30)

    # 1. Trích xuất URFD
    if not glob.glob(os.path.join(urfall_dir, "*.mp4")) and os.path.exists("backend/data/ur_fall_dataset"):
        urfall_dir = "backend/data/ur_fall_dataset"
    csv_path = download_urfall_groundtruth(urfall_dir)
    urfall_gt = parse_urfall_csv(csv_path)

    ur_train_normal = []
    ur_test_fall = []

    ur_files = sorted(glob.glob(os.path.join(urfall_dir, "*.mp4")))
    print(f"-> Tìm thấy {len(ur_files)} clips trong {urfall_dir}. Bắt đầu trích xuất URFD theo từng Track ID...")

    for vpath in ur_files:
        base_name = os.path.splitext(os.path.basename(vpath))[0]
        tracks_data = extract_video_features_by_track(
            vpath, detector, preprocessor, person_gate=person_gate
        )
        clip_id = base_name.replace("-cam0", "").replace("-cam1", "")
        gt_dict = urfall_gt.get(clip_id, {})

        for tid, (feats, frames) in tracks_data.items():
            if len(feats) < 12:
                continue

            # Với các clip URFD ngắn (55-85 frames = 18-28 mẫu @ 10Hz) hoặc ngã sớm ở đầu video,
            # đệm tư thế đứng ban đầu (feats[0]) vào trước để đủ cửa sổ 30 frames
            is_adl_clip = base_name.startswith("adl-")
            if not is_adl_clip and len(feats) < 38:
                feats = [feats[0]] * 16 + feats
                frames = [frames[0]] * 16 + frames

            # Phân loại sliding window trên chuỗi của riêng Track ID này
            win_step = 1 if (is_adl_clip or len(feats) < 45) else 2
            for i in range(0, len(feats) - 30 + 1, win_step):
                w = np.array(feats[i : i + 30], dtype=np.float32)
                lbls = [gt_dict.get(f, -1) for f in frames[i : i + 30]]
                w_flip_34 = _flip_window_34(w)

                # Nếu 100% là Normal (-1)
                if all(l == -1 for l in lbls):
                    ur_train_normal.append(w)
                    ur_train_normal.append(w_flip_34)
                    if is_adl_clip:
                        for sc_aug in (0.94, 1.06):
                            ur_train_normal.append(np.clip(w * sc_aug, -3.0, 3.0).astype(np.float32))
                            ur_train_normal.append(np.clip(w_flip_34 * sc_aug, -3.0, 3.0).astype(np.float32))
                elif sum(1 for l in lbls if l in (0, 1)) >= 6 and _is_valid_fall_window(w):
                    ur_test_fall.append(w)
                    ur_test_fall.append(w_flip_34)

    print(f"✓ Trích xuất URFD hoàn tất: {len(ur_train_normal)} Normal | {len(ur_test_fall)} Fall windows.")

    # 2. Trích xuất LE2I (nếu bật)
    le2i_normal, le2i_fall = [], []
    if include_le2i:
        try:
            import kagglehub

            print("\n-> Đang tải/xác thực Le2i Fall Dataset từ KaggleHub...")
            le2i_path = kagglehub.dataset_download("tuyenldvn/falldataset-imvia")
            le2i_vids = sorted(
                glob.glob(os.path.join(le2i_path, "**", "*.avi"), recursive=True)
                + glob.glob(os.path.join(le2i_path, "**", "*.mp4"), recursive=True)
            )
            print(f"-> Tìm thấy {len(le2i_vids)} videos Le2i. Bắt đầu trích xuất theo từng Track ID...")

            for idx, vpath in enumerate(le2i_vids, 1):
                parent = os.path.dirname(os.path.dirname(vpath))
                base = os.path.splitext(os.path.basename(vpath))[0]
                txt1 = os.path.join(parent, "Annotation_files", base + ".txt")
                txt2 = os.path.join(parent, "Annotations_files", base + ".txt")
                txt = txt1 if os.path.exists(txt1) else (txt2 if os.path.exists(txt2) else "")

                falls = parse_le2i_annotation(txt)
                # Bỏ qua các thư mục Le2i không có file annotation (Lecture_room, Office)
                # để tránh việc video có người ngã nhưng falls=[] làm gán nhầm nhãn NORMAL (-1)
                if not falls:
                    continue

                tracks_data = extract_video_features_by_track(
                    vpath, detector, preprocessor, person_gate=person_gate
                )

                for tid, (feats, frames) in tracks_data.items():
                    if len(feats) < 30:
                        continue
                    for i in range(0, len(feats) - 30 + 1, 2):
                        w = np.array(feats[i : i + 30], dtype=np.float32)
                        s_lbls = [get_le2i_frame_state(f, falls) for f in frames[i : i + 30]]
                        # Chỉ nhận là NORMAL khi cả 30 frames đều trước cú ngã (-1)
                        if all(s == -1 for s in s_lbls):
                            pts = w.reshape(30, 17, 2)
                            sh_y = 0.5 * (pts[:, 5, 1] + pts[:, 6, 1])
                            ank_y = 0.5 * (pts[:, 15, 1] + pts[:, 16, 1])
                            # Tránh trường hợp annotation đánh dấu trễ khi người đã ngã nằm sàn
                            if int(np.sum((sh_y > -0.45) & (ank_y < 0.35))) < 5:
                                le2i_normal.append(w)
                                le2i_normal.append(_flip_window_34(w))
                        elif sum(1 for s in s_lbls if s in (0, 1)) >= 8 and _is_valid_fall_window(w):
                            le2i_fall.append(w)
                            le2i_fall.append(_flip_window_34(w))

                if idx % 20 == 0 or idx == len(le2i_vids):
                    print(f"   [{idx}/{len(le2i_vids)}] Le2i Normal: {len(le2i_normal)} | Fall: {len(le2i_fall)}")
        except Exception as e:
            print(f"⚠️ Bỏ qua Le2i do lỗi: {e}")

    # 3. Bổ sung Standing / Webcam Partial-Body / Arm-Waving Normal Augmentations
    base_normal = ur_train_normal + le2i_normal
    upright_pool = [w for w in base_normal if PosePreprocessor.is_upright_standing_window(w)]
    standing_aug = _build_standing_webcam_augmentations(
        upright_pool, num_samples=max(1600, int(len(base_normal) * 0.30))
    )
    print(
        f"-> Đã tạo thêm {len(standing_aug)} mẫu Standing / Webcam Partial-Body / Arm-Waving Normal Augmentations."
    )

    # 4. Tổng hợp và lưu file NPZ
    all_normal = base_normal + standing_aug
    all_fall = ur_test_fall + le2i_fall

    rng = np.random.default_rng(42)
    x_norm = np.array(all_normal, dtype=np.float32)
    x_fall = np.array(all_fall, dtype=np.float32)
    rng.shuffle(x_norm)
    rng.shuffle(x_fall)

    n_total = len(x_norm)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)

    os.makedirs(os.path.dirname(output_npz), exist_ok=True)
    np.savez_compressed(
        output_npz,
        x_train_normal=x_norm[:n_train],
        x_val_normal=x_norm[n_train : n_train + n_val],
        x_test_normal=x_norm[n_train + n_val :],
        x_val_fall=x_fall[: int(len(x_fall) * 0.2)],
        x_test_fall=x_fall[int(len(x_fall) * 0.2) :],
    )

    print("\n==========================================================================")
    print(f"✓ ĐÃ LƯU BỘ DỮ LIỆU TỔNG HỢP MODEL 2 THÀNH CÔNG TẠI: {output_npz}")
    print(f"  - Normal Train: {n_train:,} | Val: {n_val:,} | Test: {n_total - n_train - n_val:,}")
    print(f"  - Fall Total:   {len(x_fall):,} (Val: {int(len(x_fall) * 0.2):,} | Test: {len(x_fall) - int(len(x_fall) * 0.2):,})")
    print("==========================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--urfall_dir", type=str, default="edge/data/ur_fall_dataset")
    parser.add_argument("--output", type=str, default="ml_pipeline/data/dataset_le2i_mixed.npz")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--no_le2i", action="store_true", help="Chỉ trích xuất URFD, bỏ qua Le2i")
    args = parser.parse_args()

    prepare_model2_dataset(
        urfall_dir=args.urfall_dir,
        output_npz=args.output,
        imgsz=args.imgsz,
        include_le2i=not args.no_le2i,
    )

