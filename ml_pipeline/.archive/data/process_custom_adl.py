import os
import glob
import numpy as np
import time
import argparse
from backend.app.engine.pose_detector import PoseDetector
from backend.app.engine.preprocessor import PosePreprocessor
from ml_pipeline.data.extract_urfall_keypoints import extract_video_features, flip_skeleton_window

def main():
    parser = argparse.ArgumentParser(description="Trích xuất Keypoints từ thư mục video ADL (UP-Fall, Le2i, tự quay) và trộn vào Dataset.")
    parser.add_argument("--video_dir", type=str, required=True, help="Đường dẫn đến thư mục chứa các video ADL bình thường vừa tải về")
    parser.add_argument("--output_path", type=str, default="ml_pipeline/data/dataset_ultimate.npz", help="File dataset cuối cùng")
    parser.add_argument("--base_dataset", type=str, default="ml_pipeline/data/dataset_hybrid.npz", help="File dataset gốc để trộn chung")
    args = parser.parse_args()

    print("==========================================================================")
    print(f"  TRÍCH XUẤT KEYPOINTS TỪ VIDEO ADL & TRỘN VỚI TẬP DỮ LIỆU CŨ")
    print(f"  Thư mục chứa video: {args.video_dir}")
    print("==========================================================================")
    
    if not os.path.exists(args.video_dir):
        print(f"Lỗi: Không tìm thấy thư mục {args.video_dir}")
        return
        
    video_files = glob.glob(os.path.join(args.video_dir, "**", "*.avi"), recursive=True)
    video_files += glob.glob(os.path.join(args.video_dir, "**", "*.mp4"), recursive=True)
    
    # Lọc bỏ các video ngã nếu có lẫn vào (thường tên file có chữ fall)
    adl_videos = [v for v in video_files if "fall" not in os.path.basename(v).lower()]
    print(f"-> Đã tìm thấy {len(adl_videos)} video ADL (Bình thường).")
    
    if len(adl_videos) == 0:
        print("Không tìm thấy video nào. Hãy kiểm tra lại thư mục.")
        return
        
    import torch
    from backend.app.core.yaml_config import resolve_asset_path
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    detector = PoseDetector("backend/assets/checkpoints/yolov8n-pose.pt", conf_thresh=0.25, device=device, imgsz=320, resolve_asset_path_fn=resolve_asset_path)
    preprocessor = PosePreprocessor(window_size=30)
    
    new_normal_windows = []
    
    print("-> Đang chạy YOLOv8-pose trên các video ADL... (sẽ tốn thời gian tùy số lượng video)")
    for idx, vpath in enumerate(adl_videos, 1):
        vecs, _ = extract_video_features(vpath, detector, preprocessor)
        if len(vecs) >= 30:
            for w in preprocessor.create_sliding_windows(vecs, step=2):
                new_normal_windows.append(w)
                new_normal_windows.append(flip_skeleton_window(w)) # Data augmentation ngang
        if idx % 5 == 0 or idx == len(adl_videos):
            print(f"   [{idx}/{len(adl_videos)}] Đã xử lý: {os.path.basename(vpath)} - Tích lũy: {len(new_normal_windows)} windows")

    if not new_normal_windows:
        print("Không trích xuất được window nào. Có thể video không có người hoặc quá ngắn.")
        return
        
    new_normal_arr = np.array(new_normal_windows, dtype=np.float32)
    print(f"✓ Hoàn tất trích xuất! Thu được {len(new_normal_arr)} mẫu Normal mới.")
    
    print(f"-> Đang kết hợp với tập {args.base_dataset}...")
    data = np.load(args.base_dataset)
    x_train_norm_old = data["x_train_normal"]
    
    x_train_norm_combined = np.concatenate([x_train_norm_old, new_normal_arr], axis=0)
    np.random.shuffle(x_train_norm_combined)
    
    np.savez_compressed(
        args.output_path,
        x_train_normal=x_train_norm_combined,
        x_val_normal=data["x_val_normal"],
        x_test_normal=data["x_test_normal"],
        x_val_fall=data["x_val_fall"],
        x_test_fall=data["x_test_fall"]
    )
    print(f"✓ Đã trộn thành công! Lưu tại: {args.output_path}")
    print("-> Hãy đổi biến data_path trong train_model2_pipeline.py thành file này và chạy Train!")

if __name__ == "__main__":
    main()
