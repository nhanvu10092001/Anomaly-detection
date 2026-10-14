"""
Trực quan hóa dữ liệu huấn luyện (Training Data) của Model 2 trực tiếp lên trên Video gốc.
- Trích xuất các cửa sổ trượt 30 frames (tần số lấy mẫu chuẩn 10 Hz = 3.0 giây) giống hệt Bước 3 (03_prepare_dataset_model2.py).
- Vẽ đè (overlay) trực tiếp lên khung hình video gốc:
  + 17 điểm khớp COCO (Keypoints) + Khung xương (Skeleton Limbs) + Bounding Box từ Model 1 (imgsz=320)
  + Gốc tọa độ tâm hông Mid-Hip (0, 0) & Vector chuẩn hóa tỷ lệ thân người (Torso Scale)
  + Quỹ đạo chuyển động (Motion Trail) trong cửa sổ 30 frames
  + Nhãn Ground Truth từng frame và nhãn Cửa sổ huấn luyện Model 2 (NORMAL vs FALL)
- Đồng thời hiển thị bảng đối chiếu bên phải (Side-by-Side HUD):
  + Khung xương đã chuẩn hóa bất biến không gian [-3, +3] (input thực tế của Model 2)
  + Bản đồ nhiệt (Heatmap) của Tensor (30 x 34) cùng con trỏ thời gian thực t/30 và điểm dự đoán Model 2.
"""

import os
import glob
import shutil
import subprocess
import argparse
import urllib.request
import cv2
import numpy as np
import torch
import onnxruntime as ort

from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor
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
# 1. ĐỌC NHÃN GROUND TRUTH (URFD & LE2I) GIỐNG HỆT 03_prepare_dataset_model2.py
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


def is_frame_falling(frame_idx: int, fall_ranges: list[tuple[int, int]]) -> int:
    for (start, end) in fall_ranges:
        if start <= frame_idx <= end:
            return 1
    return 0


# =============================================================================
# 2. TRÍCH XUẤT VIDEO KÈM FRAME GỐC, KEYPOINTS & TENSOR CHUẨN HÓA (10 Hz)
# =============================================================================
def extract_video_rich_records(
    video_path: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    target_fps: float = 10.0,
) -> list[dict]:
    """
    Trích xuất chuỗi mẫu ở tần số 10 Hz từ video, giữ lại:
    - frame_bgr: khung hình gốc
    - frame_idx: chỉ số frame gốc trên video
    - timestamp: thời gian (giây)
    - kps: (17, 2) tọa độ khớp xương trên ảnh gốc
    - confs: (17,) độ tự tin
    - bbox: [x1, y1, x2, y2]
    - feat_norm: (34,) vector đã chuẩn hóa đưa vào Model 2
    - mid_hip: (2,) tọa độ tâm hông trên ảnh gốc
    - mid_shoulder: (2,) tọa độ tâm vai trên ảnh gốc
    - torso_size: độ dài thân người (px) dùng để chia tỷ lệ
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    target_interval = 1.0 / target_fps
    records: list[dict] = []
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
            kps, confs, bbox, _ = detector.detect(rgb_frame)
            if kps is not None and confs is not None:
                feat = preprocessor.normalize_frame(kps)
                pts = kps[:, :2].copy()
                mid_hip = (pts[11] + pts[12]) / 2.0
                mid_shoulder = (pts[5] + pts[6]) / 2.0
                torso_size = float(np.linalg.norm(mid_shoulder - mid_hip))
                if torso_size < 15.0:
                    centered = pts - mid_hip
                    torso_size = max(float(np.max(np.linalg.norm(centered, axis=1))), 15.0)

                records.append({
                    "frame_bgr": rgb_frame.copy(),
                    "frame_idx": frame_idx,
                    "timestamp": current_time,
                    "kps": pts,
                    "confs": confs.copy(),
                    "bbox": bbox,
                    "feat_norm": feat,
                    "mid_hip": mid_hip,
                    "mid_shoulder": mid_shoulder,
                    "torso_size": torso_size,
                })

    cap.release()
    return records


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
    """
    Tạo frame tổng hợp kích thước (480, 980, 3):
    - Bên trái (640x480): Khung hình video gốc đã overlay 17 keypoints, skeleton,
      bounding box, gốc tọa độ Mid-Hip (0,0), vector Torso Scale, quỹ đạo 30 frames và nhãn.
    - Bên phải (340x480):
      + Khung trên: Khung xương chuẩn hóa [-3, +3] trong hệ tọa độ tâm hông (Input thực sự của Model 2).
      + Khung dưới: Heatmap ma trận (30 x 34) + thanh thời gian t/30 + điểm dự đoán Model 2.
    """
    orig_frame = rec["frame_bgr"]
    if is_augmented_flip:
        orig_frame = cv2.flip(orig_frame, 1)

    orig_h, orig_w = orig_frame.shape[:2]
    scale_x = video_w / float(orig_w)
    scale_y = video_h / float(orig_h)
    left_view = cv2.resize(orig_frame, (video_w, video_h))

    is_fall_window = "FALL" in window_label.upper()
    frame_gt = rec.get("gt_state", "NORMAL")
    is_frame_fall = frame_gt in ("FALLING", "FALLEN", "FALL")

    # Bảng màu theo trạng thái
    skel_color = (0, 60, 255) if is_frame_fall else (0, 230, 115)
    joint_color = (0, 255, 255) if is_frame_fall else (255, 220, 0)
    bbox_color = (0, 0, 255) if is_frame_fall else (0, 200, 100)

    def map_pt(pt: np.ndarray | tuple[float, float]) -> tuple[int, int]:
        px = (orig_w - 1 - float(pt[0])) if is_augmented_flip else float(pt[0])
        py = float(pt[1])
        return int(px * scale_x), int(py * scale_y)

    # 1. Vẽ quỹ đạo chuyển động (Motion Trail) của tâm hông & đầu từ đầu window đến frame hiện tại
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

    # 2. Vẽ Bounding Box trên video
    bbox = rec["bbox"]
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        if is_augmented_flip:
            x1, x2 = orig_w - 1 - x2, orig_w - 1 - x1
        bx1, by1 = int(x1 * scale_x), int(y1 * scale_y)
        bx2, by2 = int(x2 * scale_x), int(y2 * scale_y)
        cv2.rectangle(left_view, (bx1, by1), (bx2, by2), bbox_color, 2)

        gt_tag = f"GT Frame: {frame_gt}"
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

    # 3. Vẽ các cạnh xương (Skeleton Limbs) trên video
    kps = rec["kps"]
    for (u, v) in COCO_EDGES:
        if kps[u, 0] > 0 and kps[u, 1] > 0 and kps[v, 0] > 0 and kps[v, 1] > 0:
            p1 = map_pt(kps[u])
            p2 = map_pt(kps[v])
            cv2.line(left_view, p1, p2, skel_color, 3, cv2.LINE_AA)

    # 4. Vẽ vector Torso Scale (Mid-Hip -> Mid-Shoulder) và gốc tọa độ Mid-Hip (0,0)
    p_hip = map_pt(rec["mid_hip"])
    p_sh = map_pt(rec["mid_shoulder"])
    draw_dashed_line(left_view, p_hip, p_sh, (0, 255, 255), thickness=2, gap=6)

    # Vẽ 17 khớp xương
    for idx in range(17):
        if kps[idx, 0] > 0 and kps[idx, 1] > 0:
            pt = map_pt(kps[idx])
            cv2.circle(left_view, pt, 4, joint_color, -1, cv2.LINE_AA)
            cv2.circle(left_view, pt, 5, (0, 0, 0), 1, cv2.LINE_AA)

    # Đánh dấu nổi bật gốc tọa độ Mid-Hip (Root = 0,0)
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

    badge_text = f"TRAIN: {window_label}"
    (btw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    badge_right = 10 + btw + 20
    badge_color = (0, 0, 220) if is_fall_window else (0, 165, 80)
    cv2.rectangle(left_view, (10, 7), (badge_right, 39), badge_color, -1)
    cv2.putText(
        left_view,
        badge_text,
        (18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        left_view,
        f"Step: {step_idx + 1:02d}/30 (10 Hz | {step_idx * 0.1:.1f}s / 3.0s)",
        (badge_right + 14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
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
    # BÊN PHẢI (340x480): MODEL 2 NORMALIZED INPUT (30, 34) & FEATURE HEATMAP
    # =========================================================================
    right_panel = np.full((video_h, panel_w, 3), (22, 24, 30), dtype=np.uint8)
    cv2.line(right_panel, (0, 0), (0, video_h), (70, 75, 90), 2)

    # Tiêu đề khung trên
    cv2.putText(
        right_panel,
        "MODEL 2 INPUT: NORMALIZED POSE [-3, 3]",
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

    # Hộp tọa độ chuẩn hóa [-3, +3]
    box_size = 240
    bx0 = (panel_w - box_size) // 2
    by0 = 52
    cx = bx0 + box_size // 2
    cy = by0 + box_size // 2
    norm_scale = (box_size / 2.0) / 3.0  # [-3, 3] -> [-120, +120] px

    cv2.rectangle(right_panel, (bx0, by0), (bx0 + box_size, by0 + box_size), (12, 14, 18), -1)
    cv2.rectangle(right_panel, (bx0, by0), (bx0 + box_size, by0 + box_size), (55, 60, 75), 1)

    # Vẽ lưới tọa độ [-2, -1, 0, +1, +2]
    for g in (-2, -1, 1, 2):
        gx = int(cx + g * norm_scale)
        gy = int(cy + g * norm_scale)
        cv2.line(right_panel, (gx, by0), (gx, by0 + box_size), (32, 35, 45), 1)
        cv2.line(right_panel, (bx0, gy), (bx0 + box_size, gy), (32, 35, 45), 1)

    # Trục (0, 0) qua tâm hông
    cv2.line(right_panel, (cx, by0), (cx, by0 + box_size), (65, 70, 90), 1)
    cv2.line(right_panel, (bx0, cy), (bx0 + box_size, cy), (65, 70, 90), 1)
    cv2.putText(right_panel, "(0,0)", (cx + 4, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 170), 1)
    cv2.putText(right_panel, "-3", (bx0 + 3, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 115, 130), 1)
    cv2.putText(right_panel, "+3", (bx0 + box_size - 20, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 115, 130), 1)

    # Vẽ bóng mờ (Ghost Trail) của 4 frames trước đó trong không gian chuẩn hóa
    for prev_idx in range(max(0, step_idx - 4), step_idx):
        prev_feat = window_records[prev_idx]["feat_norm"].reshape(17, 2).copy()
        if is_augmented_flip:
            prev_feat[:, 0] = -prev_feat[:, 0]
        pts_prev = [
            (int(cx + kp[0] * norm_scale), int(cy + kp[1] * norm_scale))
            for kp in prev_feat
        ]
        for (u, v) in COCO_EDGES:
            cv2.line(right_panel, pts_prev[u], pts_prev[v], (55, 65, 85), 1, cv2.LINE_AA)

    # Vẽ bộ xương chuẩn hóa tại frame hiện tại
    curr_feat = rec["feat_norm"].reshape(17, 2).copy()
    if is_augmented_flip:
        curr_feat[:, 0] = -curr_feat[:, 0]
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

    # =========================================================================
    # KHUNG DƯỚI BÊN PHẢI: HEATMAP TENSOR (30 x 34) & MODEL 2 PREDICTION
    # =========================================================================
    hm_top = 314
    cv2.putText(
        right_panel,
        "SLIDING WINDOW TENSOR SHAPE: (30, 34)",
        (14, hm_top),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (120, 220, 255),
        1,
        cv2.LINE_AA,
    )

    mat = np.array([r["feat_norm"] for r in window_records], dtype=np.float32)  # (30, 34)
    if is_augmented_flip:
        mat_rs = mat.reshape(30, 17, 2).copy()
        mat_rs[:, :, 0] = -mat_rs[:, :, 0]
        mat = mat_rs.reshape(30, 34)

    # Chuyển (30, 34) -> ảnh (34, 30) chuẩn hóa [0, 255] để vẽ colormap
    mat_T = mat.T  # (34 features, 30 time steps)
    mat_u8 = np.clip((mat_T + 3.0) / 6.0 * 255.0, 0, 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(mat_u8, cv2.COLORMAP_VIRIDIS)

    hm_w, hm_h = 300, 88
    hm_x0, hm_y0 = (panel_w - hm_w) // 2, hm_top + 10
    hm_resized = cv2.resize(hm_color, (hm_w, hm_h), interpolation=cv2.INTER_NEAREST)
    right_panel[hm_y0 : hm_y0 + hm_h, hm_x0 : hm_x0 + hm_w] = hm_resized
    cv2.rectangle(right_panel, (hm_x0, hm_y0), (hm_x0 + hm_w, hm_y0 + hm_h), (90, 95, 110), 1)

    # Vạch con trỏ thời gian hiện tại (step_idx / 30)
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

    # Hiển thị thống kê số frame ngã trong window & điểm dự đoán từ Model 2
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
# 5. GHI FILE MP4 CHUẨN H.264 (ĐỂ XEM ĐƯỢC TRÊN BROWSER & IDE)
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
    print(f"✓ Đã xuất video mẫu training: {output_path} ({ sample['dataset'] } - { sample['clip_name'] } | { sample['window_label'] })")
    return rendered_frames


def render_full_clip_sliding_window(
    video_path: str,
    dataset_name: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    scorer: Model2Scorer,
    gt_lookup_fn,
    fall_min_frames: int,
    output_path: str,
):
    """
    Tạo video chạy xuyên suốt cả clip gốc (10 Hz) để thấy rõ cách cửa sổ trượt 30 frames
    di chuyển từ giai đoạn đi đứng bình thường (NORMAL WINDOW) sang giai đoạn té ngã (FALL WINDOW).
    """
    records = extract_video_rich_records(video_path, detector, preprocessor, target_fps=10.0)
    if len(records) < 30:
        return

    clip_name = os.path.basename(video_path)
    for r in records:
        r["gt_state"] = gt_lookup_fn(r["frame_idx"])

    rendered_frames: list[np.ndarray] = []
    for end_idx in range(29, len(records)):
        win_recs = records[end_idx - 29 : end_idx + 1]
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
            rec=win_recs[-1],
            window_records=win_recs,
            step_idx=29,
            window_label=win_lbl,
            dataset_name=dataset_name,
            clip_name=clip_name,
            is_augmented_flip=False,
            fall_prob=fall_prob,
            ae_mse=ae_mse,
        )
        rendered_frames.append(comp)

    save_h264_mp4(rendered_frames, output_path, fps=10.0)
    print(f"✓ Đã xuất video toàn cảnh Sliding Window trên clip: {output_path} ({len(rendered_frames)} windows @ 10 FPS)")


# =============================================================================
# 6. CHƯƠNG TRÌNH CHÍNH: THU THẬP MẪU TRAINING TỪ VIDEO & XUẤT VISUALIZATION
# =============================================================================
def collect_samples_from_urfd(
    urfall_dir: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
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

        records = extract_video_rich_records(vpath, detector, preprocessor, target_fps=10.0)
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
                # Mẫu Augmentation Lật ngang (Horizontal Flip) giống trong 03_prepare_dataset_model2.py
                clip_normals.append({
                    "records": win,
                    "window_label": "NORMAL [AUG FLIP] (Label=0)",
                    "dataset": "URFD",
                    "clip_name": fname,
                    "is_flip": True,
                })
            elif sum(1 for l in lbls if l in (0, 1)) >= 10:
                # Ưu tiên cửa sổ có cả quá trình chuyển tiếp từ đứng (-1) sang ngã (0, 1)
                has_transition = any(l == -1 for l in lbls[:10]) and any(l == 0 for l in lbls)
                clip_falls.append((1 if has_transition else 0, {
                    "records": win,
                    "window_label": "FALL (Label=1)",
                    "dataset": "URFD",
                    "clip_name": fname,
                    "is_flip": False,
                }))

        if clip_normals:
            normal_samples.append(clip_normals[0])  # Bản gốc
            if len(clip_normals) > 1:
                normal_samples.append(clip_normals[1])  # Bản Flip Augmentation
        if clip_falls:
            clip_falls.sort(key=lambda x: x[0], reverse=True)
            fall_samples.append(clip_falls[0][1])

    return normal_samples, fall_samples


def collect_samples_from_le2i(
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    max_videos: int = 3,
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

        records = extract_video_rich_records(vpath, detector, preprocessor, target_fps=10.0)
        if len(records) < 30:
            continue

        scene_name = os.path.basename(parent)
        clip_display = f"{scene_name}/{os.path.basename(vpath)}"

        for r in records:
            falling = is_frame_falling(r["frame_idx"], falls)
            r["raw_lbl"] = falling
            r["gt_state"] = "FALLING" if falling == 1 else "NORMAL"

        found_norm = None
        found_fall = None
        for i in range(0, len(records) - 30 + 1, 2):
            win = records[i : i + 30]
            f_cnt = sum(r["raw_lbl"] for r in win)
            if f_cnt == 0 and found_norm is None:
                found_norm = {
                    "records": win,
                    "window_label": "NORMAL (Label=0)",
                    "dataset": "Le2i",
                    "clip_name": clip_display,
                    "is_flip": False,
                }
            elif f_cnt >= 8 and any(r["raw_lbl"] == 0 for r in win[:8]):
                found_fall = {
                    "records": win,
                    "window_label": "FALL (Label=1)",
                    "dataset": "Le2i",
                    "clip_name": clip_display,
                    "is_flip": False,
                }

        if found_norm is not None:
            normal_samples.append(found_norm)
        if found_fall is not None:
            fall_samples.append(found_fall)
            checked += 1
            if checked >= max_videos:
                break

    return normal_samples, fall_samples


def main():
    parser = argparse.ArgumentParser(description="Visualize Model 2 training data overlaid on real videos")
    parser.add_argument("--urfall_dir", type=str, default="backend/data/ur_fall_dataset")
    parser.add_argument("--output_dir", type=str, default="ml_pipeline/data/vis_output")
    parser.add_argument("--model1", type=str, default="backend/assets/checkpoints/yolov8n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--num_samples", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=================================================================================")
    print("   VISUALIZE DỮ LIỆU HUẤN LUYỆN MODEL 2 TRỰC TIẾP LÊN VIDEO GỐC (10 Hz, T=30)    ")
    print("=================================================================================")

    detector = PoseDetector(
        model_path=args.model1,
        conf_thresh=0.25,
        device=device,
        imgsz=args.imgsz,
        resolve_asset_path_fn=resolve_asset_path,
    )
    preprocessor = PosePreprocessor(window_size=30)
    scorer = Model2Scorer()

    ur_normals, ur_falls = collect_samples_from_urfd(args.urfall_dir, detector, preprocessor)
    le2i_normals, le2i_falls = collect_samples_from_le2i(detector, preprocessor, max_videos=2)

    # Kết hợp đa dạng mẫu từ cả URFD (Gốc + Flip Augmentation) và Le2i
    selected_normals = (ur_normals[:3] + le2i_normals[:2] + ur_normals[3:])[: args.num_samples]
    selected_falls = (ur_falls[:3] + le2i_falls[:2] + ur_falls[3:])[: args.num_samples]

    print(f"\n-> Đang kết xuất {len(selected_normals)} video mẫu NORMAL và {len(selected_falls)} video mẫu FALL...")

    for i, sample in enumerate(selected_normals):
        out_path = os.path.join(args.output_dir, f"sample_normal_{i}.mp4")
        render_training_window_video(sample, out_path, scorer, fps=10.0)

    for i, sample in enumerate(selected_falls):
        out_path = os.path.join(args.output_dir, f"sample_fall_{i}.mp4")
        render_training_window_video(sample, out_path, scorer, fps=10.0)

    # Render thêm 1 video chạy toàn bộ clip URFD (fall-01-cam0.mp4) để thấy cửa sổ trượt 30 frames hoạt động liên tục
    ur_full_clip = os.path.join(args.urfall_dir, "fall-01-cam0.mp4")
    if os.path.exists(ur_full_clip):
        urfall_gt = parse_urfall_csv(ensure_urfall_groundtruth(args.urfall_dir))
        gt_f01 = urfall_gt.get("fall-01", {})
        render_full_clip_sliding_window(
            video_path=ur_full_clip,
            dataset_name="URFD",
            detector=detector,
            preprocessor=preprocessor,
            scorer=scorer,
            gt_lookup_fn=lambda fidx: "NORMAL" if gt_f01.get(fidx, -1) == -1 else ("FALLING" if gt_f01.get(fidx, -1) == 0 else "FALLEN"),
            fall_min_frames=10,
            output_path=os.path.join(args.output_dir, "full_clip_sliding_urfall_01.mp4"),
        )

    print(f"\n✓ Hoàn tất! Toàn bộ video đã được lưu tại: {args.output_dir}")


if __name__ == "__main__":
    main()