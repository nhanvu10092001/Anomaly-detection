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

def classify_window(win_labels: list[int], min_fall_frames: int = 10) -> str:
    """
    Phân loại 1 window theo nhãn từng frame (-1 normal, 0 falling, 1 lying):
    - "normal":     100% frame là -1.
    - "fall":       có >= min_fall_frames frame thuộc giai đoạn ngã/nằm VÀ có chuyển tiếp
                    (chứa frame 0, hoặc chứa cả frame -1 lẫn 1) => window thực sự chứa cú ngã.
    - "lying_only": toàn bộ là giai đoạn nằm (1) - người đã ngã xong, không phải sự kiện ngã -> loại.
    - "ambiguous":  chỉ vài frame (< min_fall_frames) chạm vào giai đoạn ngã -> loại để không
                    làm nhiễm bẩn cả tập Normal lẫn tập Fall.
    """
    n_abnormal = sum(1 for l in win_labels if l != -1)
    if n_abnormal == 0:
        return "normal"
    if n_abnormal < min_fall_frames:
        return "ambiguous"
    if 0 in win_labels or (-1 in win_labels and 1 in win_labels):
        return "fall"
    return "lying_only"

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
    parser.add_argument("--min_fall_frames", type=int, default=10, help="Số frame ngã/nằm tối thiểu để window được tính là Fall")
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
    if not fall_labels_dict:
        # Thiếu nhãn => mọi frame mặc định "normal" => window té ngã bị nhét vào tập Normal.
        raise SystemExit(
            f"Không tìm thấy ground truth '{fall_csv_path}'. "
            "Chạy `python backend/data/download_ur_fall.py` để tải đủ dữ liệu trước."
        )

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Khởi tạo Model 1 (YOLOv8-pose) trên Device: {device}...")
    from backend.app.core.yaml_config import resolve_asset_path
    detector = PoseDetector(
        model_path="backend/assets/checkpoints/yolov8n-pose.pt",
        conf_thresh=0.25,
        device=device,
        imgsz=320,
        resolve_asset_path_fn=resolve_asset_path
    )
    preprocessor = PosePreprocessor(window_size=args.window_size)

    adl_videos = sorted(glob.glob(os.path.join(args.data_dir, "adl-*.mp4")))
    fall_videos = sorted(glob.glob(os.path.join(args.data_dir, "fall-*.mp4")))

    print(f"-> Tìm thấy: {len(adl_videos)} video hoạt động thường (ADL) và {len(fall_videos)} video té ngã (Fall)")

    # Mỗi video là 1 "group": các window chồng lấn của cùng video KHÔNG được tách sang
    # train/val/test khác nhau (rò rỉ dữ liệu => val_errors thấp giả tạo => threshold quá thấp).
    groups: dict[str, dict[str, list]] = {}

    def add_windows(group: str, kind: str, win_vecs: np.ndarray):
        g = groups.setdefault(group, {"normal": [], "fall": [], "is_fall_video": False})
        g[kind].append(win_vecs)
        if args.augment:
            g[kind].append(flip_skeleton_window(win_vecs))

    # 1. Trích xuất video hoạt động bình thường (ADL): toàn bộ window đều là Normal
    print("\n-> [1/2] Đang xử lý các video hoạt động bình thường (Normal ADLs)...")
    t0 = time.time()
    for idx, vpath in enumerate(adl_videos, 1):
        vecs, _ = extract_video_features(vpath, detector, preprocessor)
        if len(vecs) >= args.window_size:
            for w in preprocessor.create_sliding_windows(vecs, step=args.step_normal):
                add_windows(os.path.basename(vpath), "normal", w)

        if idx % 10 == 0 or idx == len(adl_videos):
            n_acc = sum(len(g["normal"]) for g in groups.values())
            print(f"   [{idx:02d}/{len(adl_videos)}] {os.path.basename(vpath)}: Đã tích lũy {n_acc} normal windows")

    print(f"✓ Hoàn tất ADLs trong {time.time() - t0:.1f}s.")

    # 2. Trích xuất video té ngã theo Ground Truth Labels
    print("\n-> [2/2] Đang phân tách video té ngã (Tách Normal trước ngã và Cú ngã thực sự)...")
    t1 = time.time()
    skipped = {"lying_only": 0, "ambiguous": 0}
    for idx, vpath in enumerate(fall_videos, 1):
        fname = os.path.basename(vpath)
        # Lấy base id ví dụ: fall-01 từ fall-01-cam0.mp4
        base_id = fname.split("-cam")[0] if "-cam" in fname else fname.split(".")[0]
        lbls = fall_labels_dict.get(base_id)
        if lbls is None:
            print(f"   ! Bỏ qua {fname}: không có nhãn ground truth cho '{base_id}'")
            continue

        vecs, frame_indices = extract_video_features(vpath, detector, preprocessor)
        if len(vecs) < args.window_size:
            continue

        groups.setdefault(fname, {"normal": [], "fall": [], "is_fall_video": True})["is_fall_video"] = True
        for start_i in range(0, len(vecs) - args.window_size + 1, args.step_fall):
            win_vecs = vecs[start_i : start_i + args.window_size]
            win_frames = frame_indices[start_i : start_i + args.window_size]
            kind = classify_window([lbls.get(f, -1) for f in win_frames], args.min_fall_frames)

            if kind == "normal":
                if start_i % args.step_normal == 0:
                    add_windows(fname, "normal", win_vecs)
            elif kind == "fall":
                add_windows(fname, "fall", win_vecs)
            else:
                skipped[kind] += 1

        if idx % 15 == 0 or idx == len(fall_videos):
            n_n = sum(len(g["normal"]) for g in groups.values())
            n_f = sum(len(g["fall"]) for g in groups.values())
            print(f"   [{idx:02d}/{len(fall_videos)}] {fname}: Normal windows={n_n}, Fall windows={n_f}")

    print(f"✓ Hoàn tất xử lý video té ngã trong {time.time() - t1:.1f}s.")
    print(f"  (Loại bỏ window mơ hồ/không dùng: {skipped})")

    # 3. Phân chia tập dữ liệu THEO VIDEO (70% / 15% / 15%)
    names = sorted(groups)
    rng = np.random.RandomState(42)
    rng.shuffle(names)
    n_val_v = max(1, int(len(names) * 0.15))
    n_test_v = max(1, int(len(names) * 0.15))
    split_of = {}
    for i, name in enumerate(names):
        split_of[name] = "val" if i < n_val_v else ("test" if i < n_val_v + n_test_v else "train")

    buckets = {"train": [], "val": [], "test": []}
    val_fall, test_fall = [], []
    for name, g in groups.items():
        sp = split_of[name]
        buckets[sp].extend(g["normal"])
        # Fall windows của video thuộc tập train vẫn chỉ dùng để TEST (không bao giờ đưa vào train)
        (val_fall if sp == "val" else test_fall).extend(g["fall"])

    if len(val_fall) == 0 and len(test_fall) > 1:
        # Không có video ngã nào rơi vào val: lấy 25% fall windows (theo khối liên tiếp, không xáo trộn)
        cut = max(1, len(test_fall) // 4)
        val_fall, test_fall = test_fall[:cut], test_fall[cut:]

    def to_arr(lst):
        return np.array(lst, dtype=np.float32) if lst else np.empty((0, args.window_size, 34), dtype=np.float32)

    x_train_normal = to_arr(buckets["train"])
    x_val_normal = to_arr(buckets["val"])
    x_test_normal = to_arr(buckets["test"])
    x_val_fall = to_arr(val_fall)
    x_test_fall = to_arr(test_fall)

    # Shuffle trong tập train (an toàn vì đã tách theo video)
    x_train_normal = x_train_normal[rng.permutation(len(x_train_normal))]

    print("\n--------------------------------------------------------------------------")
    print(f"Tổng hợp dữ liệu chuẩn hóa ({len(names)} video):")
    print(f"  - Normal: train={len(x_train_normal)} | val={len(x_val_normal)} | test={len(x_test_normal)}")
    print(f"  - Fall:   val={len(x_val_fall)} | test={len(x_test_fall)}")
    print("--------------------------------------------------------------------------")

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    arrays = {
        "x_train_normal": x_train_normal,
        "x_val_normal": x_val_normal,
        "x_test_normal": x_test_normal,
        "x_val_fall": x_val_fall,
        "x_test_fall": x_test_fall,
    }
    np.savez_compressed(args.output_path, **arrays)

    backup_path = os.path.join(os.path.dirname(args.output_path), "dataset_urfall.npz")
    np.savez_compressed(backup_path, **arrays)

    print("✓ ĐÃ LƯU BỘ DỮ LIỆU CHUẨN XÁC VÀO:")
    print(f"  -> {args.output_path}")
    print(f"  -> {backup_path}")
    print("--------------------------------------------------------------------------")
    for k, v in arrays.items():
        print(f"  - {k}: {v.shape}")
    print("==========================================================================")

if __name__ == "__main__":
    main()
