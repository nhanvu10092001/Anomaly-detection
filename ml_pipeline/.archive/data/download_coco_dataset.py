import os
import sys
import argparse
from ultralytics.data.utils import check_det_dataset

def ensure_coco_dataset(dataset_name: str = "coco-pose.yaml"):
    print("==========================================================================")
    print(f"      KIỂM TRA VÀ TẢI BỘ DATASET CHUẨN: {dataset_name}                    ")
    print("==========================================================================\n")

    print(f"-> Đang kết nối và xác thực tập dữ liệu '{dataset_name}'...")
    try:
        # check_det_dataset sẽ tự động kiểm tra thư mục dataset trên máy,
        # nếu chưa có sẽ tự động tải các file zip labels và images từ server chính thức về và giải nén.
        data_dict = check_det_dataset(dataset_name)
        train_path = data_dict.get("train", "")
        val_path = data_dict.get("val", "")
        print(f"✓ Đã xác thực bộ dataset chuẩn thành công!")
        print(f"  - Đường dẫn tập Train: {train_path}")
        print(f"  - Đường dẫn tập Val:   {val_path}")
        print(f"  - Số lượng classes:    {data_dict.get('nc', 1)} (Person Keypoints)")
        print(f"  - Kích thước keypoint: {data_dict.get('kpt_shape', [17, 3])}")
    except Exception as e:
        print(f"-> [Lỗi khi tải dataset]: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tự động tải bộ dataset chuẩn COCO Keypoints")
    parser.add_argument("--data", type=str, default="coco8-pose.yaml", help="coco-pose.yaml (Full 19GB) hoặc coco8-pose.yaml (Mini 4 images)")
    args = parser.parse_args()

    ensure_coco_dataset(args.data)
