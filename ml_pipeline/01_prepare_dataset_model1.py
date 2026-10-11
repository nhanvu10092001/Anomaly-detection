"""
Pipeline Step 1: Chuẩn bị Dataset cho Model 1 (COCO Keypoints / Pose)
- Xác thực thư mục dữ liệu cục bộ /home/si/study/aiot/datasets/coco-pose
- Kiểm tra danh sách ảnh train/val (hỗ trợ full hoặc subset)
- Tạo tự động file cấu hình YAML chuẩn cho Ultralytics YOLOv8-pose
"""

import os
import argparse
from pathlib import Path

def prepare_coco_pose_dataset(
    dataset_dir: str = "/home/si/study/aiot/datasets/coco-pose",
    output_yaml: str = "ml_pipeline/data/coco-pose.yaml",
    use_full: bool = True
):
    print("==========================================================================")
    print("   [STEP 1] CHUẨN BỊ BỘ DỮ LIỆU HUẤN LUYỆN MODEL 1 (COCO POSE ESTIMATOR)  ")
    print("==========================================================================\n")

    dataset_path = Path(dataset_dir).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset tại: {dataset_path}")

    print(f"-> Thư mục dataset COCO-Pose: {dataset_path}")

    # Kiểm tra file danh sách ảnh
    train_txt = dataset_path / ("train2017.txt" if use_full else "train_subset.txt")
    val_txt = dataset_path / ("val2017.txt" if use_full else "val_subset.txt")

    if not train_txt.exists():
        # Fallback tìm kiếm trong thư mục images
        train_img_dir = dataset_path / "images" / "train2017"
        if train_img_dir.exists():
            print(f"-> Đang tạo file index {train_txt} từ {train_img_dir}...")
            imgs = sorted([str(p) for p in train_img_dir.glob("*.jpg")])
            with open(train_txt, "w") as f:
                f.write("\n".join(imgs) + "\n")
        else:
            raise FileNotFoundError(f"Không tìm thấy file danh sách ảnh train: {train_txt}")

    if not val_txt.exists():
        val_img_dir = dataset_path / "images" / "val2017"
        if val_img_dir.exists():
            print(f"-> Đang tạo file index {val_txt} từ {val_img_dir}...")
            imgs = sorted([str(p) for p in val_img_dir.glob("*.jpg")])
            with open(val_txt, "w") as f:
                f.write("\n".join(imgs) + "\n")
        else:
            raise FileNotFoundError(f"Không tìm thấy file danh sách ảnh val: {val_txt}")

    # Đếm số lượng ảnh
    with open(train_txt, "r") as f:
        num_train = sum(1 for line in f if line.strip())
    with open(val_txt, "r") as f:
        num_val = sum(1 for line in f if line.strip())

    print(f"✓ Đã xác thực dữ liệu: {num_train:,} ảnh Train | {num_val:,} ảnh Validation")

    # Tạo nội dung file YAML chuẩn cho Ultralytics
    yaml_content = f"""# Cấu hình Dataset chuẩn COCO Keypoints chạy cục bộ (Auto-generated)
path: {dataset_path}
train: {train_txt.name}
val: {val_txt.name}

# 17 Keypoints (x, y, visibility)
kpt_shape: [17, 3]
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

names:
  0: person
"""

    out_yaml_path = Path(output_yaml).resolve()
    out_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"✓ Đã tạo file cấu hình dataset thành công tại: {out_yaml_path}")
    print("==========================================================================\n")
    return str(out_yaml_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset cho Model 1")
    parser.add_argument("--data_dir", type=str, default="/home/si/study/aiot/datasets/coco-pose")
    parser.add_argument("--output_yaml", type=str, default="ml_pipeline/data/coco-pose.yaml")
    parser.add_argument("--subset", action="store_true", help="Sử dụng tập con subset nhỏ để chạy nhanh")
    args = parser.parse_args()

    prepare_coco_pose_dataset(
        dataset_dir=args.data_dir,
        output_yaml=args.output_yaml,
        use_full=not args.subset
    )
