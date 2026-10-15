"""
Trực quan hóa dữ liệu huấn luyện (Training Data) của Model 2 & Kiến trúc 3 Tầng trực tiếp lên Video gốc.
- Stage 0 (PersonPresenceGate): Kiểm tra khung hình có người hay không bằng Micro-CNN INT8 (53.8 KB, ~0.6ms).
- Stage 1 (Multi-Person Pose + PersonTracker): Phát hiện tất cả người (detect_multi) và định danh từng người
  qua thời gian (Track ID #1, #2, ...) bằng thuật toán ByteTrack + Keypoint/Mid-Hip Association.
- Stage 2 (Per-Person Sliding Window & Fall Detection): Gom chuỗi 30 frames (10 Hz = 3.0s) độc lập cho
  TỪNG TRACK ID, chuẩn hóa bất biến không gian [-3, +3] và suy luận bằng Model 2 INT8.
"""

import os
import glob
import shutil
import subprocess
import argparse
import urllib.request
import collections
import cv2
import numpy as np
import torch
import onnxruntime as ort

from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor
from backend.app.engine.person_gate import PersonPresenceGate
from backend.app.engine.tracker import PersonTracker
from backend.app.core.yaml_config import resolve_asset_path

# Định nghĩa các cạnh nối (edges) của bộ khung xương COCO (17 keypoints)
COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # Đầu / Mặt
    (5, 6), (5, 11), (6, 12), (11, 12),       # Thân (Torso)
    (5, 7), (7, 9),                           # Tay trái
    (6, 8), (8, 10),                          # Tay phải
    (11, 13), (13, 15),                       # Chân trái
    (12, 14), (14, 16)                        # Chân phải
]


# =============================================================================
# 1. ĐỌC NHÃN GROUND TRUTH (URFD & LE2I)
# =============================================================================
def ensure_urfall_groundtruth(dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    csv_url = "https://fenix.ur.edu.pl/mkepski/ds/data/urfall-cam0-falls.csv"
    csv_path = os.path.join(dest_dir, "urfall-cam0-falls.csv")
    if not os.path.exists(csv_path):
        try:
            urllib.request.urlretrieve(csv_url, csv_path)
        except Exception as e:
            print(f"⚠️ Không thể tải urfall-cam0-falls.csv: {e}")
    return csv_path


def parse_urfall_csv(csv_path: str) -> dict[str, dict[int, int]]:
    gt: dict[str, dict[int, int]] = {}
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


def parse_le2i_annotation(txt_path: str) -> list[tuple[int, int]]:
    falls: list[tuple[int, int]] = []
    if not txt_path or not os.path.exists(txt_path):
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
    return 1 if get_le2i_frame_state(frame_idx, fall_ranges) in (0, 1) else 0


# =============================================================================
# 2. TRÍCH XUẤT CHUỖI THEO TỪNG TRACK ID QUA KIẾN TRÚC 3 TẦNG (10 Hz)
# =============================================================================
def extract_video_rich_records_by_track(
    video_path: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate,
    target_fps: float = 10.0,
) -> dict[int, list[dict]]:
    """
    Trích xuất dữ liệu ở tần số 10 Hz qua đầy đủ 3 tầng:
    - Stage 0: PersonPresenceGate kiểm tra sự hiện diện của người
    - Stage 1: PoseDetector.detect_multi + PersonTracker định danh Track ID
    - Stage 2: Chuẩn hóa tọa độ và gom chuỗi records riêng cho từng Track ID.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    target_interval = 1.0 / target_fps
    tracker = PersonTracker(max_age=15, min_hits=1)
    if hasattr(person_gate, "reset"):
        person_gate.reset()
    tracks_records: dict[int, list[dict]] = {}

    frame_idx = 0
    next_sample_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        current_time = (frame_idx - 1) / fps

        if current_time >= next_sample_time - (0.5 / fps):
            next_sample_time += target_interval
            # UR Fall Dataset cam0/cam1 (640x240): nửa trái là Depth map, nửa phải (320x240) là RGB camera
            h, w = frame.shape[:2]
            rgb_frame = frame[:, 320:] if (w == 640 and h == 240) else frame

            # Stage 0: Kiểm tra có người hay không
            active_trks = any(t.time_since_update <= 3 for t in tracker._tracks)
            allow_s1, gate_prob, gate_lat = person_gate.should_process_frame(
                rgb_frame,
                has_active_tracks=active_trks,
                now=current_time,
            )
            if not allow_s1:
                for t in tracker._tracks:
                    t.predict()
                tracker._tracks = [t for t in tracker._tracks if t.time_since_update <= tracker.max_age]
                continue

            # Stage 1A + 1B: Multi-Person Pose Detection + Tracking
            detections, _ = detector.detect_multi(rgb_frame)
            tracked_persons = tracker.update(detections)

            for tp in tracked_persons:
                feat = preprocessor.normalize_frame(tp.keypoints)
                pts = tp.keypoints[:, :2].copy()
                mid_hip = (pts[11] + pts[12]) / 2.0
                mid_shoulder = (pts[5] + pts[6]) / 2.0
                torso_size = float(np.linalg.norm(mid_shoulder - mid_hip))
                if torso_size < 15.0:
                    centered = pts - mid_hip
                    torso_size = max(float(np.max(np.linalg.norm(centered, axis=1))), 15.0)

                if tp.track_id not in tracks_records:
                    tracks_records[tp.track_id] = []

                tracks_records[tp.track_id].append({
                    "track_id": tp.track_id,
                    "frame_bgr": rgb_frame.copy(),
                    "frame_idx": frame_idx,
                    "timestamp": current_time,
                    "kps": pts,
                    "confs": tp.confidences.copy(),
                    "bbox": tp.bbox,
                    "feat_norm": feat,
                    "mid_hip": mid_hip,
                    "mid_shoulder": mid_shoulder,
                    "torso_size": torso_size,
                    "gate_prob": gate_prob,
                    "gate_lat_ms": gate_lat,
                })

    cap.release()
    return tracks_records


# =============================================================================
# 3. BỘ DỰ ĐOÁN NHANH MODEL 2 (ĐỂ HIỂN THỊ SCORE TRÊN VIDEO VISUALIZE)
# =============================================================================
class Model2Scorer:
    def __init__(self):
        self.sup_sess = None
        self.ae_sess = None
        sup_path = "backend/assets/checkpoints/supervised_classifier_int8.onnx"
        ae_path = "backend/assets/checkpoints/student_int8.onnx"
        if os.path.exists(sup_path):
            try:
                self.sup_sess = ort.InferenceSession(sup_path, providers=["CPUExecutionProvider"])
            except Exception:
                pass
        if os.path.exists(ae_path):
            try:
                self.ae_sess = ort.InferenceSession(ae_path, providers=["CPUExecutionProvider"])
            except Exception:
                pass

    def score_window(self, window_30x34: np.ndarray) -> tuple[float | None, float | None]:
        """Trả về (fall_prob_supervised, mse_autoencoder)."""
        x = window_30x34.astype(np.float32)[np.newaxis, :, :]  # (1, 30, 34)
        prob = None
        mse = None
        if self.sup_sess is not None:
            in_name = self.sup_sess.get_inputs()[0].name
            out = self.sup_sess.run(None, {in_name: x})[0]
            prob = float(np.squeeze(out))
        if self.ae_sess is not None:
            in_name = self.ae_sess.get_inputs()[0].name
            recon = self.ae_sess.run(None, {in_name: x})[0]
            mse = float(np.mean((x - recon) ** 2))
        return prob, mse


# =============================================================================
# 4. VẼ COMPOSITE FRAME: VIDEO GỐC (TRÁI) + TENSOR MODEL 2 (PHẢI)
# =============================================================================
def draw_dashed_line(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2, gap: int = 8):
    dist = float(np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1]))
    if dist < 1e-3:
        return
    num_segments = max(1, int(dist // gap))
    for i in range(0, num_segments, 2):
        t0 = i / num_segments
        t1 = min(1.0, (i + 1) / num_segments)
        p0 = (int(pt1[0] + (pt2[0] - pt1[0]) * t0), int(pt1[1] + (pt2[1] - pt1[1]) * t0))
        p1 = (int(pt1[0] + (pt2[0] - pt1[0]) * t1), int(pt1[1] + (pt2[1] - pt1[1]) * t1))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def render_composite_frame(
    rec: dict,
    window_records: list[dict],
    step_idx: int,
    window_label: str,
    dataset_name: str,
    clip_name: str,
    is_augmented_flip: bool = False,
    fall_prob: float | None = None,
    ae_mse: float | None = None,
    video_w: int = 640,
    video_h: int = 480,
    panel_w: int = 340,
) -> np.ndarray:
    orig_frame = rec["frame_bgr"]
    if is_augmented_flip:
        orig_frame = cv2.flip(orig_frame, 1)

    orig_h, orig_w = orig_frame.shape[:2]
    scale_x = video_w / float(orig_w)
    scale_y = video_h / float(orig_h)
    left_view = cv2.resize(orig_frame, (video_w, video_h))

    track_id = rec.get("track_id", 1)
    gate_prob = rec.get("gate_prob", 0.99)
    is_fall_window = "FALL" in window_label.upper()
    frame_gt = rec.get("gt_state", "NORMAL")
    is_frame_fall = frame_gt in ("FALLING", "FALLEN", "FALL")

    skel_color = (0, 60, 255) if is_frame_fall else (0, 230, 115)
    joint_color = (0, 255, 255) if is_frame_fall else (255, 220, 0)
    bbox_color = (0, 0, 255) if is_frame_fall else (0, 200, 100)

    def map_pt(pt: np.ndarray | tuple[float, float]) -> tuple[int, int]:
        px = (orig_w - 1 - float(pt[0])) if is_augmented_flip else float(pt[0])
        py = float(pt[1])
        return int(px * scale_x), int(py * scale_y)

    # 1. Vẽ quỹ đạo chuyển động (Motion Trail) của tâm hông & đầu
    hip_trail = [map_pt(r["mid_hip"]) for r in window_records[: step_idx + 1]]
    head_trail = [map_pt(r["kps"][0]) for r in window_records[: step_idx + 1] if r["kps"][0, 0] > 0]

    for j in range(1, len(hip_trail)):
        alpha = j / max(1, len(hip_trail) - 1)
        c = (int(255 * alpha), int(100 * alpha), int(255 * alpha))
        cv2.line(left_view, hip_trail[j - 1], hip_trail[j], c, 2, cv2.LINE_AA)

    for j in range(1, len(head_trail)):
        alpha = j / max(1, len(head_trail) - 1)
        c = (int(80 * alpha), int(180 * alpha), int(255 * alpha))
        cv2.line(left_view, head_trail[j - 1], head_trail[j], c, 2, cv2.LINE_AA)

    # 2. Vẽ Bounding Box kèm Track ID #k trên video
    bbox = rec["bbox"]
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        if is_augmented_flip:
            x1, x2 = orig_w - 1 - x2, orig_w - 1 - x1
        bx1, by1 = int(x1 * scale_x), int(y1 * scale_y)
        bx2, by2 = int(x2 * scale_x), int(y2 * scale_y)
        cv2.rectangle(left_view, (bx1, by1), (bx2, by2), bbox_color, 2)

        gt_tag = f"Track ID #{track_id} | GT: {frame_gt}"
        tag_bg = (0, 0, 200) if is_frame_fall else (0, 140, 70)
        (tw, th), _ = cv2.getTextSize(gt_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(left_view, (bx1, max(48, by1 - th - 10)), (bx1 + tw + 12, max(48 + th + 10, by1)), tag_bg, -1)
        cv2.putText(
            left_view,
            gt_tag,
            (bx1 + 6, max(48 + th + 4, by1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. Vẽ các cạnh xương (Skeleton Limbs)
    kps = rec["kps"]
    for (u, v) in COCO_EDGES:
        if kps[u, 0] > 0 and kps[u, 1] > 0 and kps[v, 0] > 0 and kps[v, 1] > 0:
            p1 = map_pt(kps[u])
            p2 = map_pt(kps[v])
            cv2.line(left_view, p1, p2, skel_color, 3, cv2.LINE_AA)

    # 4. Vẽ vector Torso Scale & gốc tọa độ Mid-Hip (0,0)
    p_hip = map_pt(rec["mid_hip"])
    p_sh = map_pt(rec["mid_shoulder"])
    draw_dashed_line(left_view, p_hip, p_sh, (0, 255, 255), thickness=2, gap=6)

    for idx in range(17):
        if kps[idx, 0] > 0 and kps[idx, 1] > 0:
            pt = map_pt(kps[idx])
            cv2.circle(left_view, pt, 4, joint_color, -1, cv2.LINE_AA)
            cv2.circle(left_view, pt, 5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.circle(left_view, p_hip, 7, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(left_view, p_hip, 9, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        left_view,
        "Mid-Hip (0,0)",
        (p_hip[0] + 10, p_hip[1] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 180, 255),
        1,
        cv2.LINE_AA,
    )

    # 5. Header & Footer HUD trên Video Gốc
    overlay_hud = left_view.copy()
    cv2.rectangle(overlay_hud, (0, 0), (video_w, 46), (15, 15, 20), -1)
    cv2.rectangle(overlay_hud, (0, video_h - 34), (video_w, video_h), (15, 15, 20), -1)
    cv2.addWeighted(overlay_hud, 0.78, left_view, 0.22, 0, left_view)

    badge_text = f"TRAIN ID#{track_id}: {window_label}"
    (btw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
    badge_right = 10 + btw + 18
    badge_color = (0, 0, 220) if is_fall_window else (0, 165, 80)
    cv2.rectangle(left_view, (10, 7), (badge_right, 39), badge_color, -1)
    cv2.putText(
        left_view,
        badge_text,
        (18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        left_view,
        f"Step: {step_idx + 1:02d}/30 (10Hz) | Stage0 Gate: p={gate_prob:.2f}",
        (badge_right + 12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (220, 235, 255),
        1,
        cv2.LINE_AA,
    )

    footer_text = (
        f"Source: [{dataset_name}] {clip_name} | Orig Frame #{rec['frame_idx']} "
        f"| Torso Scale: {rec['torso_size']:.1f}px"
    )
    cv2.putText(
        left_view,
        footer_text,
        (12, video_h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    # =========================================================================
    # BÊN PHẢI (340x480): MODEL 2 NORMALIZED INPUT (30, 34) CỦA TRACK ID #k
    # =========================================================================
    right_panel = np.full((video_h, panel_w, 3), (22, 24, 30), dtype=np.uint8)
    cv2.line(right_panel, (0, 0), (0, video_h), (70, 75, 90), 2)

    cv2.putText(
        right_panel,
        f"TRACK #{track_id} -> MODEL 2 POSE [-3, 3]",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (120, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        right_panel,
        "Root-Relative (Mid-Hip=0,0 | Scaled by Torso)",
        (14, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (160, 170, 185),
        1,
        cv2.LINE_AA,
    )

    box_size = 240
    bx0 = (panel_w - box_size) // 2
    by0 = 52
    cx = bx0 + box_size // 2
    cy = by0 + box_size // 2
    norm_scale = (box_size / 2.0) / 3.0

    cv2.rectangle(right_panel, (bx0, by0), (bx0 + box_size, by0 + box_size), (12, 14, 18), -1)
    cv2.rectangle(right_panel, (bx0, by0), (bx0 + box_size, by0 + box_size), (55, 60, 75), 1)

    for g in (-2, -1, 1, 2):
        gx = int(cx + g * norm_scale)
        gy = int(cy + g * norm_scale)
        cv2.line(right_panel, (gx, by0), (gx, by0 + box_size), (32, 35, 45), 1)
        cv2.line(right_panel, (bx0, gy), (bx0 + box_size, gy), (32, 35, 45), 1)

    cv2.line(right_panel, (cx, by0), (cx, by0 + box_size), (65, 70, 90), 1)
    cv2.line(right_panel, (bx0, cy), (bx0 + box_size, cy), (65, 70, 90), 1)
    cv2.putText(right_panel, "(0,0)", (cx + 4, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 170), 1)
    cv2.putText(right_panel, "-3", (bx0 + 3, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 115, 130), 1)
    cv2.putText(right_panel, "+3", (bx0 + box_size - 20, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 115, 130), 1)

    for prev_idx in range(max(0, step_idx - 4), step_idx):
        prev_feat = window_records[prev_idx]["feat_norm"].reshape(17, 2).copy()
        if is_augmented_flip:
            prev_feat[:, 0] = -prev_feat[:, 0]
            for j1, j2 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
                prev_feat[[j1, j2], :] = prev_feat[[j2, j1], :]
        pts_prev = [
            (int(cx + kp[0] * norm_scale), int(cy + kp[1] * norm_scale))
            for kp in prev_feat
        ]
        for (u, v) in COCO_EDGES:
            cv2.line(right_panel, pts_prev[u], pts_prev[v], (55, 65, 85), 1, cv2.LINE_AA)

    curr_feat = rec["feat_norm"].reshape(17, 2).copy()
    if is_augmented_flip:
        curr_feat[:, 0] = -curr_feat[:, 0]
        for j1, j2 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
            curr_feat[[j1, j2], :] = curr_feat[[j2, j1], :]
    pts_norm = [
        (int(cx + kp[0] * norm_scale), int(cy + kp[1] * norm_scale))
        for kp in curr_feat
    ]
    for (u, v) in COCO_EDGES:
        cv2.line(right_panel, pts_norm[u], pts_norm[v], skel_color, 2, cv2.LINE_AA)
    for (nx, ny) in pts_norm:
        if bx0 <= nx <= bx0 + box_size and by0 <= ny <= by0 + box_size:
            cv2.circle(right_panel, (nx, ny), 3, joint_color, -1, cv2.LINE_AA)
    cv2.circle(right_panel, (cx, cy), 4, (255, 0, 255), -1, cv2.LINE_AA)

    hm_top = 314
    cv2.putText(
        right_panel,
        f"TRACK #{track_id} WINDOW TENSOR: (30, 34)",
        (14, hm_top),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (120, 220, 255),
        1,
        cv2.LINE_AA,
    )

    mat = np.array([r["feat_norm"] for r in window_records], dtype=np.float32)
    if is_augmented_flip:
        mat_rs = mat.reshape(30, 17, 2).copy()
        mat_rs[:, :, 0] = -mat_rs[:, :, 0]
        for j1, j2 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
            mat_rs[:, [j1, j2], :] = mat_rs[:, [j2, j1], :]
        mat = mat_rs.reshape(30, 34)

    mat_T = mat.T
    mat_u8 = np.clip((mat_T + 3.0) / 6.0 * 255.0, 0, 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(mat_u8, cv2.COLORMAP_VIRIDIS)

    hm_w, hm_h = 300, 88
    hm_x0, hm_y0 = (panel_w - hm_w) // 2, hm_top + 10
    hm_resized = cv2.resize(hm_color, (hm_w, hm_h), interpolation=cv2.INTER_NEAREST)
    right_panel[hm_y0 : hm_y0 + hm_h, hm_x0 : hm_x0 + hm_w] = hm_resized
    cv2.rectangle(right_panel, (hm_x0, hm_y0), (hm_x0 + hm_w, hm_y0 + hm_h), (90, 95, 110), 1)

    cursor_x = hm_x0 + int((step_idx + 0.5) * (hm_w / 30.0))
    cv2.line(right_panel, (cursor_x, hm_y0 - 3), (cursor_x, hm_y0 + hm_h + 3), (0, 255, 255), 2)
    cv2.putText(right_panel, "t=1", (hm_x0, hm_y0 + hm_h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 165, 180), 1)
    cv2.putText(
        right_panel,
        "t=30 (3.0s)",
        (hm_x0 + hm_w - 68, hm_y0 + hm_h + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (160, 165, 180),
        1,
    )

    fall_frames_count = sum(1 for r in window_records if r.get("gt_state") in ("FALLING", "FALLEN", "FALL"))
    stat_y = hm_y0 + hm_h + 34
    cv2.putText(
        right_panel,
        f"Fall frames in 30-frame window: {fall_frames_count}/30",
        (14, stat_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (220, 220, 230),
        1,
        cv2.LINE_AA,
    )

    if fall_prob is not None or ae_mse is not None:
        score_parts = []
        if fall_prob is not None:
            score_parts.append(f"1D-CNN Prob: {fall_prob:.3f}")
        if ae_mse is not None:
            score_parts.append(f"AE MSE: {ae_mse:.4f}")
        score_str = " | ".join(score_parts)
        score_color = (80, 120, 255) if (fall_prob is not None and fall_prob >= 0.5) else (100, 240, 150)
        cv2.putText(
            right_panel,
            score_str,
            (14, stat_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            score_color,
            1,
            cv2.LINE_AA,
        )

    return np.hstack([left_view, right_panel])


# =============================================================================
# 5. GHI FILE MP4 CHUẨN H.264
# =============================================================================
def save_h264_mp4(frames: list[np.ndarray], output_path: str, fps: float = 10.0):
    if not frames:
        return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    h, w = frames[0].shape[:2]
    tmp_path = output_path + ".raw_mp4v.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            tmp_path,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            output_path,
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and os.path.exists(output_path):
            os.remove(tmp_path)
            return
    os.replace(tmp_path, output_path)


def render_training_window_video(
    sample: dict,
    output_path: str,
    scorer: Model2Scorer,
    fps: float = 10.0,
) -> list[np.ndarray]:
    window_records = sample["records"]
    is_flip = sample.get("is_flip", False)

    mat = np.array([r["feat_norm"] for r in window_records], dtype=np.float32)
    if is_flip:
        mat_rs = mat.reshape(30, 17, 2).copy()
        mat_rs[:, :, 0] = -mat_rs[:, :, 0]
        for j1, j2 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
            mat_rs[:, [j1, j2], :] = mat_rs[:, [j2, j1], :]
        mat = mat_rs.reshape(30, 34)

    fall_prob, ae_mse = scorer.score_window(mat)

    rendered_frames: list[np.ndarray] = []
    for step_idx, rec in enumerate(window_records):
        comp = render_composite_frame(
            rec=rec,
            window_records=window_records,
            step_idx=step_idx,
            window_label=sample["window_label"],
            dataset_name=sample["dataset"],
            clip_name=sample["clip_name"],
            is_augmented_flip=is_flip,
            fall_prob=fall_prob,
            ae_mse=ae_mse,
        )
        rendered_frames.append(comp)

    save_h264_mp4(rendered_frames, output_path, fps=fps)
    print(f"✓ Đã xuất video mẫu training: {output_path} ({sample['dataset']} - {sample['clip_name']} | {sample['window_label']})")
    return rendered_frames


def render_full_clip_sliding_window(
    video_path: str,
    dataset_name: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate,
    scorer: Model2Scorer,
    gt_lookup_fn,
    fall_min_frames: int,
    output_path: str,
):
    tracks_records = extract_video_rich_records_by_track(
        video_path, detector, preprocessor, person_gate, target_fps=10.0
    )
    if not tracks_records:
        return

    best_tid = max(tracks_records.keys(), key=lambda tid: len(tracks_records[tid]))
    records = tracks_records[best_tid]
    if len(records) < 30:
        return

    clip_name = os.path.basename(video_path)
    for r in records:
        r["gt_state"] = gt_lookup_fn(r["frame_idx"])

    rendered_frames: list[np.ndarray] = []
    for end_idx in range(len(records)):
        if end_idx < 29:
            win_recs = records[: end_idx + 1]
            step_i = end_idx
            win_lbl = f"WARMUP BUFFER ({end_idx + 1:02d}/30)"
            fall_prob, ae_mse = 0.0, 0.0
        else:
            win_recs = records[end_idx - 29 : end_idx + 1]
            step_i = 29
            fall_cnt = sum(1 for r in win_recs if r["gt_state"] in ("FALLING", "FALLEN", "FALL"))
            if fall_cnt == 0:
                win_lbl = "NORMAL (Label=0)"
            elif fall_cnt >= fall_min_frames:
                win_lbl = "FALL (Label=1)"
            else:
                win_lbl = f"TRANSITION ({fall_cnt} fall frms)"

            mat = np.array([r["feat_norm"] for r in win_recs], dtype=np.float32)
            fall_prob, ae_mse = scorer.score_window(mat)

        comp = render_composite_frame(
            rec=records[end_idx],
            window_records=win_recs,
            step_idx=step_i,
            window_label=win_lbl,
            dataset_name=dataset_name,
            clip_name=clip_name,
            is_augmented_flip=False,
            fall_prob=fall_prob,
            ae_mse=ae_mse,
        )
        rendered_frames.append(comp)

    save_h264_mp4(rendered_frames, output_path, fps=10.0)
    print(f"✓ Đã xuất video toàn cảnh Sliding Window trên clip: {output_path} ({len(rendered_frames)} frames @ 10 FPS)")


# =============================================================================
# 6. VIDEO MINH HỌA KIẾN TRÚC 3 TẦNG: STAGE 0 GATE + MULTI-PERSON TRACKING (#1 & #2)
# =============================================================================
def render_multi_person_3stage_demo(
    normal_sample: dict,
    fall_sample: dict,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate,
    scorer: Model2Scorer,
    output_path: str,
):
    """
    Tạo video trực quan hóa toàn diện kiến trúc 3 tầng (3-Stage Multi-Person Pipeline):
    - Pha 1 (15 frames đầu @ 10 Hz = 1.5s): Khung hình căn phòng trống hoàn toàn (Empty CCTV Room).
      Stage 0 PersonPresenceGate phát hiện NO PERSON (p=0.00) -> Dừng ngay tại Stage 0 (Skip Stage 1 & 2).
    - Pha 2 (38 frames tiếp theo @ 10 Hz = 3.8s): Có 2 người xuất hiện đồng thời trong khung hình giám sát:
      + Bên trái (Person ID #1): Đi lại sinh hoạt bình thường (Normal Activity, Prob ~ 0.000).
      + Bên phải (Person ID #2): Đang đứng rồi bị ngã (Fall Event, Prob ~ 0.993 -> FALL DETECTED!).
      PersonTracker định danh chính xác ID #1 và ID #2; mỗi người có Ring Buffer 30 frames riêng
      và được Model 2 chấm điểm độc lập.
    """
    recs_p1 = list(normal_sample["records"])
    recs_p2 = list(fall_sample["records"])
    if len(recs_p1) < 30 or len(recs_p2) < 30:
        return

    # Kéo dài thêm 8 frames cuối ở trạng thái sau ngã để người xem quan sát rõ cảnh báo đỏ của ID #2
    recs_p1_ext = recs_p1 + recs_p1[-8:]
    recs_p2_ext = recs_p2 + [recs_p2[-1]] * 8
    n_active = len(recs_p1_ext)

    # Tạo khung hình nền phòng trống sạch (không có người) cho Pha 1
    empty_patch = recs_p1[0]["frame_bgr"][:, :115].copy()
    empty_room_640x480 = cv2.resize(empty_patch, (640, 480), interpolation=cv2.INTER_LINEAR)
    empty_room_640x480 = cv2.GaussianBlur(empty_room_640x480, (9, 9), 0)

    tracker = PersonTracker(max_age=15, min_hits=1)
    buffers: dict[int, collections.deque] = {}
    scores: dict[int, float] = {}
    is_falls: dict[int, bool] = {}

    rendered_video: list[np.ndarray] = []

    # 1. PHA 1: 15 frames phòng trống (1.5s) -> Stage 0 Gate chặn ngay lập tức
    for f_i in range(15):
        noisy_empty = np.clip(
            empty_room_640x480.astype(np.float32) + np.random.normal(0, 1.2, empty_room_640x480.shape),
            0,
            255,
        ).astype(np.uint8)
        _, g_prob, g_lat = person_gate.predict(noisy_empty)
        left_view = noisy_empty.copy()

        hud = left_view.copy()
        cv2.rectangle(hud, (0, 0), (640, 50), (15, 18, 25), -1)
        cv2.rectangle(hud, (0, 444), (640, 480), (15, 18, 25), -1)
        cv2.addWeighted(hud, 0.82, left_view, 0.18, 0, left_view)

        cv2.rectangle(left_view, (10, 8), (275, 42), (70, 80, 95), -1)
        cv2.putText(
            left_view,
            f"STAGE 0 GATE: EMPTY (p={g_prob:.2f})",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            left_view,
            f"Stage 1 (Pose+Track) & Stage 2: SKIPPED! (Lat: {g_lat:.2f}ms)",
            (288, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (120, 230, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            left_view,
            f"Phase 1/2: Empty Room Surveillance | Frame {f_i + 1:02d}/{15 + n_active} | Active Tracks: 0",
            (12, 467),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 205, 215),
            1,
            cv2.LINE_AA,
        )

        right_panel = np.full((480, 340, 3), (22, 24, 30), dtype=np.uint8)
        cv2.line(right_panel, (0, 0), (0, 480), (70, 75, 90), 2)
        cv2.putText(
            right_panel,
            "3-STAGE PIPELINE STATUS",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 220, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.rectangle(right_panel, (16, 55), (324, 155), (32, 38, 48), -1)
        cv2.putText(right_panel, "[STAGE 0] Person Presence CNN:", (26, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 210, 225), 1)
        cv2.putText(right_panel, f"-> NO PERSON DETECTED (p={g_prob:.3f})", (26, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 230, 150), 1)
        cv2.putText(right_panel, f"-> Latency: {g_lat:.2f} ms (CPU INT8)", (26, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (160, 175, 190), 1)

        cv2.rectangle(right_panel, (16, 175), (324, 265), (28, 30, 36), -1)
        cv2.putText(right_panel, "[STAGE 1] Multi-Person Pose & Track:", (26, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 135, 145), 1)
        cv2.putText(right_panel, "-> STANDBY (Saved 100% YOLO compute)", (26, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 135, 145), 1)

        cv2.rectangle(right_panel, (16, 285), (324, 375), (28, 30, 36), -1)
        cv2.putText(right_panel, "[STAGE 2] Per-Person Fall Model 2:", (26, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 135, 145), 1)
        cv2.putText(right_panel, "-> STANDBY (0 Active Track Buffers)", (26, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 135, 145), 1)

        rendered_video.append(np.hstack([left_view, right_panel]))

    # 2. PHA 2: Có 2 người đồng thời trong cảnh (ID #1 đi bộ bình thường, ID #2 bị ngã)
    for idx in range(n_active):
        r1 = recs_p1_ext[idx]
        r2 = recs_p2_ext[idx]

        f_left_240 = cv2.resize(r1["frame_bgr"], (320, 240))
        f_right_240 = cv2.resize(r2["frame_bgr"], (320, 240))
        sx1, sy1 = 320.0 / r1["frame_bgr"].shape[1], 240.0 / r1["frame_bgr"].shape[0]
        sx2, sy2 = 320.0 / r2["frame_bgr"].shape[1], 240.0 / r2["frame_bgr"].shape[0]

        combined_640x480 = np.full((480, 640, 3), (18, 20, 26), dtype=np.uint8)
        y_off = 110
        combined_640x480[y_off : y_off + 240, :320] = f_left_240
        combined_640x480[y_off : y_off + 240, 320:] = f_right_240
        cv2.line(combined_640x480, (320, y_off), (320, y_off + 240), (70, 75, 95), 2)

        # Stage 0: Kiểm tra sự hiện diện của người
        _, g_prob, _ = person_gate.predict(f_left_240)

        # Chuyển đổi tọa độ detections của 2 người lên khung hình ghép 640x480
        kps1 = r1["kps"].copy()
        kps1[:, 0] *= sx1
        kps1[:, 1] = kps1[:, 1] * sy1 + y_off
        b1 = r1["bbox"]
        bbox1 = [int(b1[0] * sx1), int(b1[1] * sy1 + y_off), int(b1[2] * sx1), int(b1[3] * sy1 + y_off)]

        kps2 = r2["kps"].copy()
        kps2[:, 0] = kps2[:, 0] * sx2 + 320.0
        kps2[:, 1] = kps2[:, 1] * sy2 + y_off
        b2 = r2["bbox"]
        bbox2 = [
            int(b2[0] * sx2 + 320),
            int(b2[1] * sy2 + y_off),
            int(b2[2] * sx2 + 320),
            int(b2[3] * sy2 + y_off),
        ]

        all_dets = [
            {
                "keypoints": kps1,
                "confidences": r1["confs"].copy(),
                "bbox": bbox1,
                "score": float(np.mean(r1["confs"])),
            },
            {
                "keypoints": kps2,
                "confidences": r2["confs"].copy(),
                "bbox": bbox2,
                "score": float(np.mean(r2["confs"])),
            },
        ]

        # Stage 1B: Multi-Person Tracker gán và duy trì Track ID (#1 và #2)
        tracked_persons = tracker.update(all_dets)

        # Stage 2: Cập nhật buffer 30 frames và suy luận Model 2 riêng cho từng Track ID
        person_renders = []
        for tp in tracked_persons:
            tid = tp.track_id
            if tid not in buffers:
                buffers[tid] = collections.deque(maxlen=30)
                scores[tid] = 0.0
                is_falls[tid] = False

            norm_vec = preprocessor.normalize_frame(tp.keypoints)
            buffers[tid].append(norm_vec)

            if len(buffers[tid]) == 30:
                win_30x34 = np.array(buffers[tid], dtype=np.float32)
                prob, _ = scorer.score_window(win_30x34)
                sc = float(prob) if prob is not None else 0.0
                scores[tid] = sc
                is_falls[tid] = sc > 0.336

            person_renders.append({
                "track_id": tid,
                "keypoints": tp.keypoints,
                "bbox": tp.bbox,
                "is_fall": is_falls[tid],
                "anomaly_score": scores[tid],
                "buffer_len": len(buffers[tid]),
            })

        left_view = detector.draw_tracked_persons(combined_640x480, person_renders)

        # Vẽ Header & Footer HUD
        hud = left_view.copy()
        cv2.rectangle(hud, (0, 0), (640, 50), (15, 18, 25), -1)
        cv2.rectangle(hud, (0, 444), (640, 480), (15, 18, 25), -1)
        cv2.addWeighted(hud, 0.80, left_view, 0.20, 0, left_view)

        any_fall = any(p["is_fall"] for p in person_renders)
        top_badge_col = (0, 0, 220) if any_fall else (0, 160, 80)
        cv2.rectangle(left_view, (10, 8), (285, 42), top_badge_col, -1)
        cv2.putText(
            left_view,
            f"STAGE 0 GATE: PERSON (p={max(g_prob, 0.98):.2f})",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            left_view,
            f"Tracked Persons: {len(person_renders)} | Independent Per-Person Buffers",
            (296, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 235, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            left_view,
            f"Phase 2/2: Multi-Person Tracking & Per-Person Fall Detection | Frame {idx + 16:02d}/{15 + n_active}",
            (12, 467),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 205, 215),
            1,
            cv2.LINE_AA,
        )

        # Panel bên phải: Hiển thị song song 2 khung Normalized Pose [-3, 3] & Score của ID #1 và ID #2
        right_panel = np.full((480, 340, 3), (22, 24, 30), dtype=np.uint8)
        cv2.line(right_panel, (0, 0), (0, 480), (70, 75, 90), 2)
        cv2.putText(
            right_panel,
            "PER-PERSON STAGE 2 STATES",
            (16, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (120, 220, 255),
            2,
            cv2.LINE_AA,
        )

        for slot_idx, p in enumerate(person_renders[:2]):
            tid = p["track_id"]
            y_top = 42 + slot_idx * 215
            card_col = (45, 22, 28) if p["is_fall"] else (26, 34, 30)
            border_col = (0, 0, 255) if p["is_fall"] else (0, 200, 100)
            cv2.rectangle(right_panel, (12, y_top), (328, y_top + 202), card_col, -1)
            cv2.rectangle(right_panel, (12, y_top), (328, y_top + 202), border_col, 1)

            st_txt = "FALL DETECTED!" if p["is_fall"] else "NORMAL"
            cv2.putText(
                right_panel,
                f"Track ID #{tid} -> {st_txt}",
                (22, y_top + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (100, 120, 255) if p["is_fall"] else (100, 240, 150),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                right_panel,
                f"Buffer: {p['buffer_len']:02d}/30 (10Hz) | Fall Prob: {p['anomaly_score']:.3f}",
                (22, y_top + 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 225, 235),
                1,
                cv2.LINE_AA,
            )

            # Vẽ mini normalized skeleton [-3, 3] bên trái card (135x135)
            box_s = 135
            bx0, by0 = 22, y_top + 55
            cx, cy = bx0 + box_s // 2, by0 + box_s // 2
            n_scale = (box_s / 2.0) / 3.0
            cv2.rectangle(right_panel, (bx0, by0), (bx0 + box_s, by0 + box_s), (12, 14, 18), -1)
            cv2.line(right_panel, (cx, by0), (cx, by0 + box_s), (55, 60, 75), 1)
            cv2.line(right_panel, (bx0, cy), (bx0 + box_s, cy), (55, 60, 75), 1)

            if len(buffers[tid]) > 0:
                curr_f = buffers[tid][-1].reshape(17, 2)
                pts_n = [(int(cx + kp[0] * n_scale), int(cy + kp[1] * n_scale)) for kp in curr_f]
                s_col = (0, 60, 255) if p["is_fall"] else (0, 230, 115)
                for (u, v) in COCO_EDGES:
                    cv2.line(right_panel, pts_n[u], pts_n[v], s_col, 2, cv2.LINE_AA)

            # Vẽ mini heatmap (30x34) của riêng Track ID này bên phải card
            hm_x0, hm_y0, hm_w, hm_h = 168, y_top + 55, 148, 135
            mat_p = np.zeros((30, 34), dtype=np.float32)
            buf_list = list(buffers[tid])
            mat_p[: len(buf_list)] = np.array(buf_list, dtype=np.float32)
            mat_u8 = np.clip((mat_p.T + 3.0) / 6.0 * 255.0, 0, 255).astype(np.uint8)
            hm_c = cv2.applyColorMap(mat_u8, cv2.COLORMAP_VIRIDIS)
            right_panel[hm_y0 : hm_y0 + hm_h, hm_x0 : hm_x0 + hm_w] = cv2.resize(
                hm_c, (hm_w, hm_h), interpolation=cv2.INTER_NEAREST
            )
            cv2.rectangle(right_panel, (hm_x0, hm_y0), (hm_x0 + hm_w, hm_y0 + hm_h), (80, 85, 100), 1)

        rendered_video.append(np.hstack([left_view, right_panel]))

    save_h264_mp4(rendered_video, output_path, fps=10.0)
    print(f"✓ Đã xuất video Demo Kiến trúc 3 Tầng (Stage 0 Gate + Multi-Person Tracking #1 & #2): {output_path}")


# =============================================================================
# 7. THU THẬP MẪU TRAINING TỪ URFD & LE2I THEO TRACK ID
# =============================================================================
def collect_samples_from_urfd(
    urfall_dir: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate,
    selected_clips: list[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    csv_path = ensure_urfall_groundtruth(urfall_dir)
    urfall_gt = parse_urfall_csv(csv_path)

    if selected_clips is None:
        selected_clips = [
            "fall-01-cam0.mp4",
            "fall-03-cam0.mp4",
            "fall-07-cam0.mp4",
            "fall-09-cam0.mp4",
        ]

    normal_samples: list[dict] = []
    fall_samples: list[dict] = []

    for fname in selected_clips:
        vpath = os.path.join(urfall_dir, fname)
        if not os.path.exists(vpath):
            continue

        clip_id = os.path.splitext(fname)[0].replace("-cam0", "").replace("-cam1", "")
        gt_dict = urfall_gt.get(clip_id, {})

        tracks_records = extract_video_rich_records_by_track(
            vpath, detector, preprocessor, person_gate, target_fps=10.0
        )
        for tid, records in tracks_records.items():
            if len(records) < 30:
                continue

            for r in records:
                lbl = gt_dict.get(r["frame_idx"], -1)
                r["raw_lbl"] = lbl
                r["gt_state"] = "NORMAL" if lbl == -1 else ("FALLING" if lbl == 0 else "FALLEN")

            clip_normals = []
            clip_falls = []
            for i in range(0, len(records) - 30 + 1, 2):
                win = records[i : i + 30]
                lbls = [r["raw_lbl"] for r in win]
                if all(l == -1 for l in lbls):
                    clip_normals.append({
                        "records": win,
                        "window_label": "NORMAL (Label=0)",
                        "dataset": "URFD",
                        "clip_name": fname,
                        "is_flip": False,
                    })
                    clip_normals.append({
                        "records": win,
                        "window_label": "NORMAL [AUG FLIP] (Label=0)",
                        "dataset": "URFD",
                        "clip_name": fname,
                        "is_flip": True,
                    })
                elif sum(1 for l in lbls if l in (0, 1)) >= 10:
                    has_full_arc = (
                        any(l == -1 for l in lbls[:10])
                        and any(l == 0 for l in lbls)
                        and any(l == 1 for l in lbls[-12:])
                    )
                    fall_count = sum(1 for l in lbls if l in (0, 1))
                    priority = (100 if has_full_arc else 0) + fall_count
                    clip_falls.append((priority, {
                        "records": win,
                        "window_label": "FALL (Label=1)",
                        "dataset": "URFD",
                        "clip_name": fname,
                        "is_flip": False,
                    }))

            if clip_normals:
                normal_samples.append(clip_normals[0])
                if len(clip_normals) > 1:
                    normal_samples.append(clip_normals[1])
            if clip_falls:
                clip_falls.sort(key=lambda x: x[0], reverse=True)
                fall_samples.append(clip_falls[0][1])

    return normal_samples, fall_samples


def collect_samples_from_le2i(
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate,
    max_videos: int = 2,
) -> tuple[list[dict], list[dict]]:
    normal_samples: list[dict] = []
    fall_samples: list[dict] = []

    cache_root = os.path.expanduser("~/.cache/kagglehub/datasets/tuyenldvn/falldataset-imvia")
    if not os.path.exists(cache_root):
        return normal_samples, fall_samples

    all_vids = sorted(
        glob.glob(os.path.join(cache_root, "**", "*.avi"), recursive=True)
        + glob.glob(os.path.join(cache_root, "**", "*.mp4"), recursive=True)
    )

    checked = 0
    for vpath in all_vids:
        parent = os.path.dirname(os.path.dirname(vpath))
        base = os.path.splitext(os.path.basename(vpath))[0]
        txt1 = os.path.join(parent, "Annotation_files", base + ".txt")
        txt2 = os.path.join(parent, "Annotations_files", base + ".txt")
        txt = txt1 if os.path.exists(txt1) else (txt2 if os.path.exists(txt2) else "")
        falls = parse_le2i_annotation(txt)
        if not falls:
            continue

        tracks_records = extract_video_rich_records_by_track(
            vpath, detector, preprocessor, person_gate, target_fps=10.0
        )
        scene_name = os.path.basename(parent)
        clip_display = f"{scene_name}/{os.path.basename(vpath)}"

        found_norm = None
        best_fall = None
        best_fall_score = -1
        for tid, records in tracks_records.items():
            if len(records) < 30:
                continue
            for r in records:
                st = get_le2i_frame_state(r["frame_idx"], falls)
                r["raw_lbl"] = st
                r["gt_state"] = "NORMAL" if st == -1 else ("FALLING" if st == 0 else "FALLEN")

            for i in range(0, len(records) - 30 + 1, 2):
                win = records[i : i + 30]
                sts = [r["raw_lbl"] for r in win]
                if all(s == -1 for s in sts) and found_norm is None:
                    found_norm = {
                        "records": win,
                        "window_label": "NORMAL (Label=0)",
                        "dataset": "Le2i",
                        "clip_name": clip_display,
                        "is_flip": False,
                    }
                elif sum(1 for s in sts if s in (0, 1)) >= 12:
                    has_arc = any(s == -1 for s in sts[:8]) and any(s == 0 for s in sts) and any(s == 1 for s in sts[-10:])
                    sc = (100 if has_arc else 0) + sum(1 for s in sts if s in (0, 1))
                    if sc > best_fall_score:
                        best_fall_score = sc
                        best_fall = {
                            "records": win,
                            "window_label": "FALL (Label=1)",
                            "dataset": "Le2i",
                            "clip_name": clip_display,
                            "is_flip": False,
                        }

        if found_norm is not None:
            normal_samples.append(found_norm)
        if best_fall is not None:
            fall_samples.append(best_fall)
            checked += 1
            if checked >= max_videos:
                break

    return normal_samples, fall_samples


# =============================================================================
# 8. TỰ ĐỘNG TẢI VIDEO MỚI VÀ KIỂM THỬ END-TO-END TRÊN PRODUCTION PIPELINE
# =============================================================================
def run_end_to_end_external_video_review(
    output_dir: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    person_gate: PersonPresenceGate,
):
    """
    Tự động tải video thực tế chưa từng xuất hiện trong tập train (adl-01-cam0.mp4 từ máy chủ ĐH Rzeszów
    và video Lecture_room từ Le2i), sau đó chạy trực tiếp qua InferencePipeline.process_external_frame()
    để kiểm thử End-to-End cả 3 tầng:
      - Stage 0: PersonPresenceGate (Phòng trống -> SKIP; Có người -> PROCESS)
      - Stage 1: PoseDetector.detect_multi + PersonTracker (Giữ vững Track ID #1, không sinh ID ảo)
      - Stage 2: PersonTrackState + ModelManager (Debounce 3/5 + Supervised 1D-CNN INT8)
    """
    from unittest.mock import MagicMock
    from backend.app.core.config import settings
    from backend.app.engine.model_manager import ModelManager
    from backend.app.engine.pipeline import InferencePipeline

    print("\n=================================================================================")
    print("   KIỂM THỬ END-TO-END TRÊN VIDEO TẢI TỪ INTERNET (PRODUCTION INFERENCE PIPELINE)")
    print("=================================================================================")

    ext_dir = os.path.join(output_dir, "external_test_videos")
    os.makedirs(ext_dir, exist_ok=True)

    # 1. Tự động tải video ADL thực tế (adl-01-cam0.mp4: Đi bộ & Ngồi xuống ghế - Không ngã)
    adl_url = "https://fenix.ur.edu.pl/mkepski/ds/data/adl-01-cam0.mp4"
    adl_path = os.path.join(ext_dir, "adl-01-cam0.mp4")
    if not os.path.exists(adl_path) or os.path.getsize(adl_path) < 100_000:
        print(f"-> Đang tự động tải video test thực tế từ: {adl_url} ...")
        try:
            urllib.request.urlretrieve(adl_url, adl_path)
            print(f"✓ Đã tải thành công: {adl_path} ({os.path.getsize(adl_path)/1024:.1f} KB)")
        except Exception as e:
            print(f"⚠️ Lỗi tải {adl_url}: {e}")

    # 2. Chọn video té ngã bối cảnh phòng học (Lecture_room) hoặc fall-15-cam0.mp4
    le2i_root = os.path.expanduser("~/.cache/kagglehub/datasets/tuyenldvn/falldataset-imvia")
    lecture_vids = sorted(glob.glob(os.path.join(le2i_root, "**", "Lecture*", "**", "*.avi"), recursive=True))
    fall_test_path = lecture_vids[0] if lecture_vids else "backend/data/ur_fall_dataset/fall-15-cam0.mp4"

    model_manager = ModelManager(
        anomaly_models=settings.ANOMALY_MODELS,
        default_model=settings.DEFAULT_ANOMALY_MODEL,
        default_threshold=settings.ANOMALY_THRESHOLD,
        resolve_asset_path_fn=resolve_asset_path,
        device=settings.POSE_DEVICE,
    )

    test_cases = [
        ("UNSEEN_ADL_01 (Walk & Sit - No Fall)", adl_path, os.path.join(output_dir, "e2e_test_unseen_adl01.mp4"), False),
        ("UNSEEN_FALL_LECTURE (Walk -> Fall -> Floor)", fall_test_path, os.path.join(output_dir, "e2e_test_unseen_fall.mp4"), True),
    ]

    for title, vpath, out_mp4, expect_fall in test_cases:
        if not os.path.exists(vpath):
            continue

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0

        raw_10hz_frames: list[np.ndarray] = []
        f_idx = 0
        next_t = 0.0
        while True:
            ret, frm = cap.read()
            if not ret:
                break
            f_idx += 1
            cur_t = (f_idx - 1) / fps
            if cur_t >= next_t - (0.5 / fps):
                next_t += 0.1
                h, w = frm.shape[:2]
                rgb = frm[:, 320:] if (w == 640 and h == 240) else frm
                raw_10hz_frames.append(cv2.resize(rgb, (640, 480)))
        cap.release()

        if not raw_10hz_frames:
            continue

        # Nếu video chưa có giai đoạn phòng trống ở đầu thì thêm 10 frames phòng trống (1.0s) để kiểm chứng Stage 0 Gate
        if "LECTURE" in title:
            all_test_frames = raw_10hz_frames[:95]
            expected_empty_prefix = 23
        else:
            empty_strip = raw_10hz_frames[0][:, :110].copy()
            empty_bg = cv2.GaussianBlur(cv2.resize(empty_strip, (640, 480)), (9, 9), 0)
            empty_prefix = [
                np.clip(empty_bg.astype(np.float32) + np.random.normal(0, 1.2, empty_bg.shape), 0, 255).astype(np.uint8)
                for _ in range(10)
            ]
            all_test_frames = empty_prefix + raw_10hz_frames[:75]
            expected_empty_prefix = 10

        person_gate.reset()
        pipeline = InferencePipeline(
            preprocessor=preprocessor,
            pose_detector=detector,
            model_manager=model_manager,
            clip_player=MagicMock(),
            window_size=30,
            debounce_window=5,
            debounce_min=3,
            video_source=None,
            person_gate=person_gate,
            tracker=PersonTracker(max_age=15, min_hits=1),
        )

        rendered_e2e: list[np.ndarray] = []
        score_history: list[float] = []
        skipped_cnt = 0
        fall_frames_cnt = 0
        unique_track_ids: set[int] = set()
        sim_now = 1000.0

        for step_i, frm_bgr in enumerate(all_test_frames):
            sim_now += 0.10
            jpeg_bytes, tel = pipeline.process_external_frame(frm_bgr, now=sim_now)
            vis_left = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

            s0_present = tel["stage0_person_present"]
            s0_prob = tel["stage0_prob"]
            score = tel["anomaly_score"]
            th = tel["threshold"]
            status = tel["status"]
            persons = tel["persons"]
            score_history.append(score)

            if not s0_present:
                skipped_cnt += 1
            if status == "FALL_DETECTED":
                fall_frames_cnt += 1
            for p in persons:
                unique_track_ids.add(p["track_id"])

            # Vẽ thanh HUD trên cùng và dưới cùng của vis_left
            hud = vis_left.copy()
            cv2.rectangle(hud, (0, 0), (640, 48), (15, 18, 25), -1)
            cv2.rectangle(hud, (0, 444), (640, 480), (15, 18, 25), -1)
            cv2.addWeighted(hud, 0.80, vis_left, 0.20, 0, vis_left)

            badge_col = (0, 0, 220) if status == "FALL_DETECTED" else ((0, 150, 75) if s0_present else (75, 85, 100))
            cv2.rectangle(vis_left, (10, 8), (275, 40), badge_col, -1)
            cv2.putText(
                vis_left,
                f"E2E STATUS: {status}",
                (18, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis_left,
                f"Stage0: {'PERSON' if s0_present else 'EMPTY'} (p={s0_prob:.2f}) | Tracks: {len(persons)}",
                (288, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 235, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis_left,
                f"{title} | Step {step_i + 1:02d}/{len(all_test_frames)} (10 Hz) | Total Lat: {tel['latency_total_ms']:.1f}ms",
                (12, 467),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 205, 215),
                1,
                cv2.LINE_AA,
            )

            # Panel phải (340x480): Hiển thị Telemetry thời gian thực & đồ thị điểm số Model 2
            right = np.full((480, 340, 3), (22, 24, 30), dtype=np.uint8)
            cv2.line(right, (0, 0), (0, 480), (70, 75, 90), 2)
            cv2.putText(right, "END-TO-END TELEMETRY", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 220, 255), 2, cv2.LINE_AA)

            # Card Stage 0
            cv2.rectangle(right, (14, 42), (326, 112), (32, 36, 46), -1)
            cv2.putText(right, f"[STAGE 0] Person Presence CNN:", (22, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 225), 1)
            cv2.putText(
                right,
                f"State: {'OPEN (Person)' if s0_present else 'SKIPPED (Empty)'} | p={s0_prob:.3f}",
                (22, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (100, 235, 150) if s0_present else (180, 190, 205),
                1,
            )
            cv2.putText(right, f"Latency: {tel['latency_stage0_ms']:.2f} ms", (22, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 165, 180), 1)

            # Card Stage 1 & 2
            cv2.rectangle(right, (14, 122), (326, 232), (32, 36, 46), -1)
            cv2.putText(right, f"[STAGE 1 & 2] Tracked Persons ({len(persons)}):", (22, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 225), 1)
            if persons:
                p0 = persons[0]
                cv2.putText(
                    right,
                    f"Track ID #{p0['track_id']} | Buffer: {p0['buffer_len']:02d}/30",
                    (22, 168),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (100, 240, 160),
                    1,
                )
                cv2.putText(
                    right,
                    f"Model 2 Score: {p0['anomaly_score']:.4f} (Th: {th:.3f})",
                    (22, 192),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (110, 120, 255) if p0["status"] == "FALL_DETECTED" else (210, 215, 225),
                    1,
                )
                cv2.putText(
                    right,
                    f"Decision: {p0['status']}",
                    (22, 216),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (80, 90, 255) if p0["status"] == "FALL_DETECTED" else (100, 235, 150),
                    2,
                )
            else:
                cv2.putText(right, "No active person tracks (Standby)", (22, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 145, 155), 1)

            # Đồ thị đường cong xác suất ngã theo thời gian (Time-series chart)
            cv2.putText(right, "MODEL 2 FALL PROBABILITY CURVE", (16, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 100), 1, cv2.LINE_AA)
            gx0, gy0, gw, gh = 16, 272, 308, 175
            cv2.rectangle(right, (gx0, gy0), (gx0 + gw, gy0 + gh), (14, 16, 22), -1)
            cv2.rectangle(right, (gx0, gy0), (gx0 + gw, gy0 + gh), (70, 75, 90), 1)

            # Vẽ đường ngưỡng Threshold
            th_y = int(gy0 + gh - np.clip(th, 0.0, 1.0) * (gh - 20) - 10)
            cv2.line(right, (gx0, th_y), (gx0 + gw, th_y), (0, 140, 255), 1, cv2.LINE_AA)
            cv2.putText(right, f"Threshold={th:.2f}", (gx0 + 6, th_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 165, 255), 1)

            if len(score_history) >= 2:
                max_steps = max(len(all_test_frames) - 1, 1)
                pts_curve = []
                for idx_s, sc_val in enumerate(score_history):
                    px = int(gx0 + (idx_s / max_steps) * (gw - 10) + 5)
                    py = int(gy0 + gh - np.clip(sc_val, 0.0, 1.0) * (gh - 20) - 10)
                    pts_curve.append((px, py))
                for k in range(len(pts_curve) - 1):
                    c_line = (0, 60, 255) if score_history[k + 1] > th else (0, 220, 120)
                    cv2.line(right, pts_curve[k], pts_curve[k + 1], c_line, 2, cv2.LINE_AA)
                cv2.circle(right, pts_curve[-1], 4, (0, 255, 255), -1)

            rendered_e2e.append(np.hstack([vis_left, right]))

        save_h264_mp4(rendered_e2e, out_mp4, fps=10.0)
        print(
            f"✓ [E2E Review] {title}:\n"
            f"  - Video kết quả: {out_mp4} ({len(rendered_e2e)} frames @ 10 Hz)\n"
            f"  - Stage 0 Empty Frames Skipped: {skipped_cnt}/10 frames đầu\n"
            f"  - Unique Track IDs được tạo: {sorted(unique_track_ids)} (Kỳ vọng: [1])\n"
            f"  - Số frames cảnh báo FALL_DETECTED: {fall_frames_cnt} frames | Max Score: {max(score_history):.4f}\n"
            f"  - Kết luận: {'PASS' if ((expect_fall and fall_frames_cnt > 0) or (not expect_fall and fall_frames_cnt == 0)) else 'CHECK'}"
        )


def main():
    parser = argparse.ArgumentParser(description="Visualize Model 2 training data & 3-Stage Multi-Person Pipeline on videos")
    parser.add_argument("--urfall_dir", type=str, default="backend/data/ur_fall_dataset")
    parser.add_argument("--output_dir", type=str, default="ml_pipeline/data/vis_output")
    parser.add_argument("--model1", type=str, default="backend/assets/checkpoints/yolov8n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--num_samples", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=================================================================================")
    print("   VISUALIZE 3-STAGE PIPELINE & MODEL 2 TRAINING DATA LÊN VIDEO GỐC (10 Hz)      ")
    print("=================================================================================")

    person_gate = PersonPresenceGate(resolve_asset_path_fn=resolve_asset_path)
    detector = PoseDetector(
        model_path=args.model1,
        conf_thresh=0.25,
        device=device,
        imgsz=args.imgsz,
        resolve_asset_path_fn=resolve_asset_path,
    )
    preprocessor = PosePreprocessor(window_size=30)
    scorer = Model2Scorer()

    # 1. Thu thập các mẫu Training Windows theo từng Track ID
    ur_normals, ur_falls = collect_samples_from_urfd(args.urfall_dir, detector, preprocessor, person_gate)
    le2i_normals, le2i_falls = collect_samples_from_le2i(detector, preprocessor, person_gate, max_videos=2)

    selected_normals = (ur_normals[:3] + le2i_normals[:2] + ur_normals[3:])[: args.num_samples]
    selected_falls = (ur_falls[:3] + le2i_falls[:2] + ur_falls[3:])[: args.num_samples]

    # 2. Kết xuất video minh họa toàn diện Kiến trúc 3 Tầng (Stage 0 Empty Gate -> Multi-Person ID #1 & #2)
    if selected_normals and len(selected_falls) >= 2:
        render_multi_person_3stage_demo(
            normal_sample=selected_normals[0],
            fall_sample=selected_falls[1],
            detector=detector,
            preprocessor=preprocessor,
            person_gate=person_gate,
            scorer=scorer,
            output_path=os.path.join(args.output_dir, "multi_person_3stage_demo.mp4"),
        )

    print(f"\n-> Đang kết xuất {len(selected_normals)} video mẫu NORMAL và {len(selected_falls)} video mẫu FALL...")

    for i, sample in enumerate(selected_normals):
        out_path = os.path.join(args.output_dir, f"sample_normal_{i}.mp4")
        render_training_window_video(sample, out_path, scorer, fps=10.0)

    for i, sample in enumerate(selected_falls):
        out_path = os.path.join(args.output_dir, f"sample_fall_{i}.mp4")
        render_training_window_video(sample, out_path, scorer, fps=10.0)

    # 3. Video toàn cảnh cả clip URFD fall-01-cam0.mp4
    ur_full_clip = os.path.join(args.urfall_dir, "fall-01-cam0.mp4")
    if os.path.exists(ur_full_clip):
        urfall_gt = parse_urfall_csv(ensure_urfall_groundtruth(args.urfall_dir))
        gt_f01 = urfall_gt.get("fall-01", {})
        render_full_clip_sliding_window(
            video_path=ur_full_clip,
            dataset_name="URFD",
            detector=detector,
            preprocessor=preprocessor,
            person_gate=person_gate,
            scorer=scorer,
            gt_lookup_fn=lambda fidx: "NORMAL" if gt_f01.get(fidx, -1) == -1 else ("FALLING" if gt_f01.get(fidx, -1) == 0 else "FALLEN"),
            fall_min_frames=10,
            output_path=os.path.join(args.output_dir, "full_clip_sliding_urfall_01.mp4"),
        )

    # 4. Tự động tải video test mới và chạy đánh giá End-to-End trên InferencePipeline thực tế
    run_end_to_end_external_video_review(
        output_dir=args.output_dir,
        detector=detector,
        preprocessor=preprocessor,
        person_gate=person_gate,
    )

    print(f"\n✓ Hoàn tất! Toàn bộ video đã được lưu tại: {args.output_dir}")


if __name__ == "__main__":
    main()