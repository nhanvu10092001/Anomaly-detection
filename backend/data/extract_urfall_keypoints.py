import os
import glob
import time
import argparse
import numpy as np
import cv2
import torch
from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor

def flip_skeleton_window(window: np.ndarray) -> np.ndarray:
    """
    Data Augmentation: Lật đối xứng ngang bộ khung xương (Horizontal Flip).
    - Đảo ngược trục x: x = -x
    - Hoán đổi các cặp khớp trái <-> phải COCO (mắt, tai, vai, khuỷu, cổ tay, hông, gối, mắt cá).
    """
    w_reshaped = window.reshape(-1, 17, 2).copy()
    w_reshaped[:, :, 0] = -w_reshaped[:, :, 0]
    
    pairs = [
        (1, 2),   # Mắt trái <-> phải
        (3, 4),   # Tai trái <-> phải
        (5, 6),   # Vai trái <-> phải
        (7, 8),   # Khuỷu tay trái <-> phải
        (9, 10),  # Cổ tay trái <-> phải
        (11, 12), # Hông trái <-> phải
        (13, 14), # Đầu gối trái <-> phải
        (15, 16)  # Mắt cá chân trái <-> phải
    ]
    for j1, j2 in pairs:
        tmp = w_reshaped[:, j1, :].copy()
        w_reshaped[:, j1, :] = w_reshaped[:, j2, :]
        w_reshaped[:, j2, :] = tmp
        
    return w_reshaped.reshape(-1, 34)

def load_urfall_labels(csv_path: str) -> dict[str, dict[int, int]]:
    """
    Đọc ground truth labels từ CSV UR Fall Detection:
    -1: Hoạt động bình thường (không nằm)
     0: Cú ngã đang diễn ra (falling dynamic)
     1: Đang nằm dưới sàn (lying on ground)
    """
    labels = {}
    if not os.path.exists(csv_path):
        return labels
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            vid, frame_idx, lbl = parts[0], int(parts[1]), int(parts[2])
            if vid not in labels:
                labels[vid] = {}
            labels[vid][frame_idx] = lbl
    return labels

def extract_video_features(
    video_path: str,
    detector: PoseDetector,
    preprocessor: PosePreprocessor
) -> tuple[np.ndarray, list[int]]:
    """
    Trích xuất vector khung xương chuẩn hóa và danh sách frame index tương ứng.
    Áp dụng forward-fill tối đa 3 frames khi mất dấu để duy trì tính thời gian liên tục.
    """
    cap = cv2.VideoCapture(video_path)
    frames_vecs = []
    frame_indices = []
    f_idx = 0
    last_valid_vec = None
    missed_count = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        f_idx += 1

        h, w = frame.shape[:2]
        rgb_frame = frame[:, 320:] if w == 640 else frame

        keypoints, confs, _, _ = detector.detect(rgb_frame)
        if keypoints is not None and confs is not None and np.mean(confs) > 0.25:
            norm_vec = preprocessor.normalize_frame(keypoints)
            frames_vecs.append(norm_vec)
            frame_indices.append(f_idx)
            last_valid_vec = norm_vec
            missed_count = 0
        elif last_valid_vec is not None and missed_count < 3:
            frames_vecs.append(last_valid_vec)
            frame_indices.append(f_idx)
            missed_count += 1

    cap.release()
    if len(frames_vecs) == 0:
        return np.empty((0, 34), dtype=np.float32), []
    return np.array(frames_vecs, dtype=np.float32), frame_indices

def main():
    parser = argparse.ArgumentParser(description="Trích xuất Keypoints từ UR Fall Dataset bằng YOLOv8-pose theo Ground Truth")
    parser.add_argument("--data_dir", type=str, default="backend/data/ur_fall_dataset", help="Thư mục video URFD")
    parser.add_argument("--output_path", type=str, default="backend/data/dataset.npz", help="File output .npz")
    parser.add_argument("--window_size", type=int, default=30, help="Độ dài cửa sổ trượt (T=30)")
    parser.add_argument("--step_normal", type=int, default=2, help="Bước nhảy sliding window cho Normal")
    parser.add_argument("--step_fall", type=int, default=1, help="Bước nhảy sliding window cho Fall")
    parser.add_argument("--augment", action="store_true", default=True, help="Bật Horizontal Flip data augmentation")
    args = parser.parse_args()

    print("==========================================================================")
    print("  TRÍCH XUẤT KEYPOINTS & TẠO DATASET TỪ VIDEO THỰC TẾ (URFD + GROUND TRUTH)")
    print(f"  Thư mục video: {args.data_dir}")
    print(f"  File lưu kết quả: {args.output_path}")
    print(f"  Cửa sổ trượt T={args.window_size}, Stride Normal={args.step_normal}, Stride Fall={args.step_fall}")
    print("==========================================================================\n")

    fall_csv_path = os.path.join(args.data_dir, "urfall-cam0-falls.csv")
    fall_labels_dict = load_urfall_labels(fall_csv_path)
    print(f"-> Nạp ground truth từ {fall_csv_path}: {len(fall_labels_dict)} kịch bản có nhãn.")

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Khởi tạo Model 1 (YOLOv8-pose) trên Device: {device}...")
    detector = PoseDetector(model_path="yolov8n-pose.pt", conf_thresh=0.25, device=device)
    preprocessor = PosePreprocessor(window_size=args.window_size)

    adl_videos = sorted(glob.glob(os.path.join(args.data_dir, "adl-*.mp4")))
    fall_videos = sorted(glob.glob(os.path.join(args.data_dir, "fall-*.mp4")))

    print(f"-> Tìm thấy: {len(adl_videos)} video hoạt động thường (ADL) và {len(fall_videos)} video té ngã (Fall)")

    normal_windows = []
    fall_windows = []

    # 1. Trích xuất video hoạt động bình thường (ADL)
    print("\n-> [1/2] Đang xử lý các video hoạt động bình thường (Normal ADLs)...")
    t0 = time.time()
    for idx, vpath in enumerate(adl_videos, 1):
        vecs, _ = extract_video_features(vpath, detector, preprocessor)
        if len(vecs) >= args.window_size:
            w_list = preprocessor.create_sliding_windows(vecs, step=args.step_normal)
            normal_windows.extend(w_list)
            if args.augment:
                aug_list = [flip_skeleton_window(w) for w in w_list]
                normal_windows.extend(aug_list)

        if idx % 10 == 0 or idx == len(adl_videos):
            print(f"   [{idx:02d}/{len(adl_videos)}] {os.path.basename(vpath)}: Đã tích lũy {len(normal_windows)} normal windows")

    print(f"✓ Hoàn tất ADLs trong {time.time() - t0:.1f}s.")

    # 2. Trích xuất video té ngã theo Ground Truth Labels
    print("\n-> [2/2] Đang phân tách video té ngã (Tách Normal trước ngã và Cú ngã thực sự)...")
    t1 = time.time()
    for idx, vpath in enumerate(fall_videos, 1):
        fname = os.path.basename(vpath)
        # Lấy base id ví dụ: fall-01 từ fall-01-cam0.mp4
        base_id = fname.split("-cam")[0] if "-cam" in fname else fname.split(".")[0]
        lbls = fall_labels_dict.get(base_id, {})

        vecs, frame_indices = extract_video_features(vpath, detector, preprocessor)
        if len(vecs) < args.window_size:
            continue

        n_frames = len(vecs)
        # Trượt cửa sổ và phân loại theo Ground Truth
        for start_i in range(0, n_frames - args.window_size + 1, args.step_fall):
            win_vecs = vecs[start_i : start_i + args.window_size]
            win_frames = frame_indices[start_i : start_i + args.window_size]
            
            # Kiểm tra nhãn của các frame trong window
            win_labels = [lbls.get(f, -1) for f in win_frames]
            
            has_falling = (0 in win_labels)
            has_transition = (-1 in win_labels and 1 in win_labels)

            if has_falling or has_transition:
                # Cửa sổ chứa sự cố té ngã (Fall anomaly)
                fall_windows.append(win_vecs)
                if args.augment:
                    fall_windows.append(flip_skeleton_window(win_vecs))
            elif all(l == -1 for l in win_labels) and (start_i % args.step_normal == 0):
                # Cửa sổ đi bộ / đứng hoàn toàn bình thường trước cú ngã -> nạp vào Normal
                normal_windows.append(win_vecs)
                if args.augment:
                    normal_windows.append(flip_skeleton_window(win_vecs))

        if idx % 15 == 0 or idx == len(fall_videos):
            print(f"   [{idx:02d}/{len(fall_videos)}] {fname}: Normal windows={len(normal_windows)}, Fall windows={len(fall_windows)}")

    print(f"✓ Hoàn tất xử lý video té ngã trong {time.time() - t1:.1f}s.")

    normal_windows = np.array(normal_windows, dtype=np.float32)
    fall_windows = np.array(fall_windows, dtype=np.float32)

    print("\n--------------------------------------------------------------------------")
    print(f"Tổng hợp dữ liệu chuẩn hóa:")
    print(f"  - Tổng số Normal Windows thu được: {len(normal_windows)}")
    print(f"  - Tổng số Fall Windows thực sự:    {len(fall_windows)}")
    print("--------------------------------------------------------------------------")

    # 3. Phân chia tập dữ liệu (Dataset Splitting)
    np.random.seed(42)
    indices = np.random.permutation(len(normal_windows))
    normal_windows = normal_windows[indices]

    n_train = int(len(normal_windows) * 0.70)
    n_val = int(len(normal_windows) * 0.15)

    x_train_normal = normal_windows[:n_train]
    x_val_normal = normal_windows[n_train : n_train + n_val]
    x_test_normal = normal_windows[n_train + n_val :]
    x_test_fall = fall_windows

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    np.savez_compressed(
        args.output_path,
        x_train_normal=x_train_normal,
        x_val_normal=x_val_normal,
        x_test_normal=x_test_normal,
        x_test_fall=x_test_fall
    )

    backup_path = os.path.join(os.path.dirname(args.output_path), "dataset_urfall.npz")
    np.savez_compressed(
        backup_path,
        x_train_normal=x_train_normal,
        x_val_normal=x_val_normal,
        x_test_normal=x_test_normal,
        x_test_fall=x_test_fall
    )

    print(f"✓ ĐÃ LƯU BỘ DỮ LIỆU CHUẨN XÁC VÀO:")
    print(f"  -> {args.output_path}")
    print(f"  -> {backup_path}")
    print("--------------------------------------------------------------------------")
    print(f"  - x_train_normal: {x_train_normal.shape}  (Cử động thường dùng train)")
    print(f"  - x_val_normal:   {x_val_normal.shape}    (Dùng xác định threshold 99%)")
    print(f"  - x_test_normal:  {x_test_normal.shape}   (Test độ chính xác cử động thường)")
    print(f"  - x_test_fall:    {x_test_fall.shape}     (Test phát hiện té ngã)")
    print("==========================================================================")

if __name__ == "__main__":
    main()
