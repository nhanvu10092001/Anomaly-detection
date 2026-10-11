import os
import glob
import time
import numpy as np
import kagglehub
import cv2
import torch
from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor

def parse_le2i_annotation(txt_path: str) -> list[tuple[int, int]]:
    """Đọc file annotation của Le2i, dòng 1: start, dòng 2: end."""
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
            except:
                pass
    return falls

def is_frame_falling(frame_idx: int, falls: list[tuple[int, int]]) -> int:
    for start, end in falls:
        if start <= frame_idx <= end:
            return 1
    return -1

def classify_window(win_labels: list[int], min_fall_frames: int = 10) -> str:
    n_abnormal = sum(1 for l in win_labels if l != -1)
    if n_abnormal == 0:
        return "normal"
    if n_abnormal >= min_fall_frames:
        return "fall"
    return "ambiguous"

def extract_features(video_path: str, detector: PoseDetector, preprocessor: PosePreprocessor):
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
        keypoints, confs, _, _ = detector.detect(frame)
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
    print("==========================================================================")
    print("   QUÁ TRÌNH TỰ ĐỘNG: EXTRACT KEYPOINTS TỪ LE2I VÀ MIX VỚI URFD ")
    print("==========================================================================")
    
    path = kagglehub.dataset_download("tuyenldvn/falldataset-imvia")
    print(f"-> Đã tìm thấy dataset tại: {path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"-> Khởi tạo YOLOv8-pose trên {device}...")
    from backend.app.core.yaml_config import resolve_asset_path
    detector = PoseDetector(
        model_path="backend/assets/checkpoints/yolov8n-pose.pt",
        conf_thresh=0.25,
        device=device,
        imgsz=320,
        resolve_asset_path_fn=resolve_asset_path
    )
    preprocessor = PosePreprocessor(window_size=30)
    
    video_files = glob.glob(os.path.join(path, "**", "*.avi"), recursive=True) + glob.glob(os.path.join(path, "**", "*.mp4"), recursive=True)
    print(f"-> Tìm thấy {len(video_files)} video. Bắt đầu trích xuất...")
    
    le2i_normal = []
    le2i_fall = []
    
    for idx, vpath in enumerate(video_files, 1):
        dir_name = os.path.dirname(vpath)
        base_name = os.path.splitext(os.path.basename(vpath))[0]
        parent_dir = os.path.dirname(dir_name)
        
        # Check both Annotation_files and Annotations_files
        txt_path1 = os.path.join(parent_dir, "Annotation_files", base_name + ".txt")
        txt_path2 = os.path.join(parent_dir, "Annotations_files", base_name + ".txt")
        
        if os.path.exists(txt_path1):
            txt_path = txt_path1
        elif os.path.exists(txt_path2):
            txt_path = txt_path2
        else:
            txt_path = ""
            
        falls = parse_le2i_annotation(txt_path)
        
        vecs, frame_indices = extract_features(vpath, detector, preprocessor)
        if len(vecs) < 30:
            continue
            
        for start_i in range(0, len(vecs) - 30 + 1, 2):
            win_vecs = vecs[start_i : start_i + 30]
            win_frames = frame_indices[start_i : start_i + 30]
            labels = [is_frame_falling(f, falls) for f in win_frames]
            kind = classify_window(labels, 10)
            
            if kind == "normal":
                le2i_normal.append(win_vecs)
                w_reshaped = win_vecs.reshape(-1, 17, 2).copy()
                w_reshaped[:, :, 0] = -w_reshaped[:, :, 0]
                le2i_normal.append(w_reshaped.reshape(-1, 34))
            elif kind == "fall":
                le2i_fall.append(win_vecs)
                
        if idx % 10 == 0:
            print(f"   [{idx}/{len(video_files)}] Đã trích xuất {len(le2i_normal)} Normal và {len(le2i_fall)} Fall windows.")
            
    print("\n-> Đang mix dữ liệu Le2i với URFD...")
    urfd_path = "ml_pipeline/data/dataset.npz"
    if os.path.exists(urfd_path):
        data = np.load(urfd_path)
        x_train_norm = data["x_train_normal"]
        x_val_norm = data["x_val_normal"]
        x_test_norm = data["x_test_normal"]
        x_val_fall = data["x_val_fall"] if "x_val_fall" in data and len(data["x_val_fall"]) > 0 else np.empty((0, 30, 34), dtype=np.float32)
        x_test_fall = data["x_test_fall"]
    else:
        print("Không tìm thấy URFD dataset.")
        x_train_norm, x_val_norm, x_test_norm, x_val_fall, x_test_fall = [], [], [], [], []

    le2i_n = np.array(le2i_normal, dtype=np.float32) if le2i_normal else np.empty((0,30,34), dtype=np.float32)
    le2i_f = np.array(le2i_fall, dtype=np.float32) if le2i_fall else np.empty((0,30,34), dtype=np.float32)
    
    if len(le2i_n) > 0:
        new_train_norm = np.concatenate([x_train_norm, le2i_n])
    else:
        new_train_norm = x_train_norm
        
    if len(le2i_f) > 0:
        new_test_fall = np.concatenate([x_test_fall, le2i_f])
    else:
        new_test_fall = x_test_fall
        
    np.random.shuffle(new_train_norm)
    
    output_path = "ml_pipeline/data/dataset_le2i_mixed.npz"
    np.savez_compressed(
        output_path,
        x_train_normal=new_train_norm,
        x_val_normal=x_val_norm,
        x_test_normal=x_test_norm,
        x_val_fall=x_val_fall,
        x_test_fall=new_test_fall
    )
    print(f"✓ Đã lưu Hybrid Dataset tại: {output_path}")
    print(f"  - Tổng Normal Train: {len(new_train_norm)}")
    print(f"  - Tổng Fall Test: {len(new_test_fall)}")
    
    print("\n==========================================================================")
    print("   BẮT ĐẦU HUẤN LUYỆN LẠI MÔ HÌNH VỚI DỮ LIỆU MIXED (LE2I + URFD)")
    print("==========================================================================")
    
    from ml_pipeline.models.train_model2_pipeline import run_pipeline
    run_pipeline(
        data_path=output_path,
        output_dir="backend/assets/checkpoints",
        teacher_epochs=30,
        distill_epochs=20,
        finetune_epochs=10,
        batch_size=64,
        lr=1e-3
    )
    print("\n✓ HOÀN TẤT TOÀN BỘ QUY TRÌNH (DOWNLOAD -> EXTRACT -> MIX -> TRAIN).")
    
if __name__ == "__main__":
    main()
