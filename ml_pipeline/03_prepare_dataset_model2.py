"""
Pipeline Step 3: Chuẩn bị Dataset cho Model 2 (Temporal Skeleton Anomaly Detection)
- Tải bộ dữ liệu té ngã thực tế: UR Fall Detection (URFD) và Le2i Fall Dataset
- Sử dụng Model 1 (YOLOv8-pose) ở độ phân giải imgsz=320 để trích xuất 17 keypoints
- Chuẩn hóa bất biến không gian (Root-relative normalization & BBox scaling)
- Cắt trượt chuỗi cử động (Sliding Window T=30 khung hình, 34 đặc trưng)
- Thực hiện Augmentation (Lật ngang khung xương - Horizontal Flip)
- Lưu tập dữ liệu tổng hợp vào: ml_pipeline/data/dataset_le2i_mixed.npz
"""

import os
import glob
import time
import argparse
import numpy as np
import cv2
import torch
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor
from backend.app.core.yaml_config import resolve_asset_path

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

def is_frame_falling(frame_idx: int, fall_ranges: list[tuple[int, int]]) -> int:
    for (start, end) in fall_ranges:
        if start <= frame_idx <= end:
            return 1
    return 0

# =============================================================================
# 3. TRÍCH XUẤT ĐẶC TRƯNG CHUNG TỪ VIDEO
# =============================================================================
def extract_video_features(
    video_path: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor,
    target_fps: float = 10.0
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    target_interval = 1.0 / target_fps
    feature_vectors = []
    frame_indices = []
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
            kps, confs, bbox, _ = detector.detect(rgb_frame)
            if kps is not None and confs is not None:
                feat = preprocessor.normalize_frame(kps)
                feature_vectors.append(feat)
                frame_indices.append(frame_idx)

    cap.release()
    return feature_vectors, frame_indices

# =============================================================================
# 4. HÀM CHÍNH: TẠO HYBRID DATASET
# =============================================================================
def prepare_model2_dataset(
    urfall_dir: str = "backend/data/ur_fall_dataset",
    output_npz: str = "ml_pipeline/data/dataset_le2i_mixed.npz",
    model1_path: str = "backend/assets/checkpoints/yolov8n-pose.pt",
    imgsz: int = 320,
    include_le2i: bool = True
):
    print("==========================================================================")
    print("   [STEP 3] TRÍCH XUẤT DỮ LIỆU KEYPOINTS CHO MODEL 2 (ANOMALY DETECTOR)   ")
    print(f"   Sử dụng Model 1 trích xuất tại độ phân giải: {imgsz}x{imgsz}          ")
    print("==========================================================================\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = PoseDetector(
        model_path=model1_path,
        conf_thresh=0.25,
        device=device,
        imgsz=imgsz,
        resolve_asset_path_fn=resolve_asset_path
    )
    preprocessor = PosePreprocessor(window_size=30)

    # 1. Trích xuất URFD
    csv_path = download_urfall_groundtruth(urfall_dir)
    urfall_gt = parse_urfall_csv(csv_path)

    ur_train_normal, ur_val_normal, ur_test_normal = [], [], []
    ur_val_fall, ur_test_fall = [], []

    ur_files = sorted(glob.glob(os.path.join(urfall_dir, "*.mp4")))
    print(f"-> Tìm thấy {len(ur_files)} clips trong {urfall_dir}. Bắt đầu trích xuất URFD...")

    for vpath in ur_files:
        base_name = os.path.splitext(os.path.basename(vpath))[0]
        feats, frames = extract_video_features(vpath, detector, preprocessor)
        if len(feats) < 30:
            continue

        clip_id = base_name.replace("-cam0", "").replace("-cam1", "")
        gt_dict = urfall_gt.get(clip_id, {})

        # Phân loại sliding window
        for i in range(0, len(feats) - 30 + 1, 2):
            w = np.array(feats[i : i + 30])
            lbls = [gt_dict.get(f, -1) for f in frames[i : i + 30]]

            # Nếu 100% là Normal (-1)
            if all(l == -1 for l in lbls):
                ur_train_normal.append(w)
                # Augmentation: Flip ngang + hoán đổi cặp khớp trái/phải COCO
                w_flip = w.reshape(-1, 17, 2).copy()
                w_flip[:, :, 0] = -w_flip[:, :, 0]
                for j1, j2 in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
                    w_flip[:, [j1, j2], :] = w_flip[:, [j2, j1], :]
                ur_train_normal.append(w_flip.reshape(-1, 34))
            elif sum(1 for l in lbls if l in (0, 1)) >= 10:
                ur_test_fall.append(w)

    print(f"✓ Trích xuất URFD hoàn tất: {len(ur_train_normal)} Normal | {len(ur_test_fall)} Fall windows.")

    # 2. Trích xuất LE2I (nếu bật)
    le2i_normal, le2i_fall = [], []
    if include_le2i:
        try:
            import kagglehub
            print("\n-> Đang tải/xác thực Le2i Fall Dataset từ KaggleHub...")
            le2i_path = kagglehub.dataset_download("tuyenldvn/falldataset-imvia")
            le2i_vids = glob.glob(os.path.join(le2i_path, "**", "*.avi"), recursive=True) + \
                        glob.glob(os.path.join(le2i_path, "**", "*.mp4"), recursive=True)
            print(f"-> Tìm thấy {len(le2i_vids)} videos Le2i. Bắt đầu trích xuất...")

            for idx, vpath in enumerate(le2i_vids, 1):
                parent = os.path.dirname(os.path.dirname(vpath))
                base = os.path.splitext(os.path.basename(vpath))[0]
                txt1 = os.path.join(parent, "Annotation_files", base + ".txt")
                txt2 = os.path.join(parent, "Annotations_files", base + ".txt")
                txt = txt1 if os.path.exists(txt1) else (txt2 if os.path.exists(txt2) else "")

                falls = parse_le2i_annotation(txt)
                feats, frames = extract_video_features(vpath, detector, preprocessor)
                if len(feats) < 30:
                    continue

                for i in range(0, len(feats) - 30 + 1, 2):
                    w = np.array(feats[i : i + 30])
                    f_lbls = [is_frame_falling(f, falls) for f in frames[i : i + 30]]
                    if sum(f_lbls) == 0:
                        le2i_normal.append(w)
                    elif sum(f_lbls) >= 4:
                        le2i_fall.append(w)

                if idx % 20 == 0 or idx == len(le2i_vids):
                    print(f"   [{idx}/{len(le2i_vids)}] Le2i Normal: {len(le2i_normal)} | Fall: {len(le2i_fall)}")
        except Exception as e:
            print(f"⚠️ Bỏ qua Le2i do lỗi: {e}")

    # 3. Tổng hợp và lưu file NPZ
    all_normal = ur_train_normal + le2i_normal
    all_fall = ur_test_fall + le2i_fall

    x_norm = np.array(all_normal, dtype=np.float32)
    x_fall = np.array(all_fall, dtype=np.float32)
    np.random.shuffle(x_norm)
    np.random.shuffle(x_fall)

    # Chia train/val/test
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
        x_test_fall=x_fall[int(len(x_fall) * 0.2) :]
    )

    print("\n==========================================================================")
    print(f"✓ ĐÃ LƯU BỘ DỮ LIỆU TỔNG HỢP MODEL 2 THÀNH CÔNG TẠI: {output_npz}")
    print(f"  - Normal Train: {n_train:,} | Val: {n_val:,} | Test: {n_total - n_train - n_val:,}")
    print(f"  - Fall Test:    {len(x_fall):,}")
    print("==========================================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--urfall_dir", type=str, default="backend/data/ur_fall_dataset")
    parser.add_argument("--output", type=str, default="ml_pipeline/data/dataset_le2i_mixed.npz")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--no_le2i", action="store_true", help="Chỉ trích xuất URFD, bỏ qua Le2i")
    args = parser.parse_args()

    prepare_model2_dataset(
        urfall_dir=args.urfall_dir,
        output_npz=args.output,
        imgsz=args.imgsz,
        include_le2i=not args.no_le2i
    )
