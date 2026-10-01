import os
import concurrent.futures
import urllib.request
from pathlib import Path

def download_single_image(args):
    img_name, split, base_dir = args
    url = f"http://images.cocodataset.org/{split}/{img_name}"
    dest_path = os.path.join(base_dir, "images", split, img_name)

    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        return True

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
                with open(dest_path, "wb") as f:
                    f.write(data)
            return True
        except Exception:
            pass
    return False

def prepare_subset(num_train: int = 400, num_val: int = 80):
    dataset_dir = "/home/si/study/datasets/coco-pose"
    labels_train_dir = os.path.join(dataset_dir, "labels", "train2017")
    labels_val_dir = os.path.join(dataset_dir, "labels", "val2017")

    print("==========================================================================")
    print("      TẢI ĐA LUỒNG TẬP ẢNH CHUẨN MS COCO KEYPOINTS (PERSON POSES)         ")
    print("==========================================================================\n")

    # Lấy danh sách ảnh có nhãn khớp xương
    train_txt_names = sorted(os.listdir(labels_train_dir))[:num_train]
    val_txt_names = sorted(os.listdir(labels_val_dir))[:num_val]

    train_imgs = [f.replace(".txt", ".jpg") for f in train_txt_names]
    val_imgs = [f.replace(".txt", ".jpg") for f in val_txt_names]

    print(f"-> Chuẩn bị tải {len(train_imgs)} ảnh Train và {len(val_imgs)} ảnh Val...")

    tasks = [(img, "train2017", dataset_dir) for img in train_imgs] + \
            [(img, "val2017", dataset_dir) for img in val_imgs]

    success = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        for res in executor.map(download_single_image, tasks):
            if res:
                success += 1

    print(f"✓ Đã tải thành công {success}/{len(tasks)} ảnh COCO chuẩn về đĩa!")

    # Tạo file list train_subset.txt và val_subset.txt
    train_subset_txt = os.path.join(dataset_dir, "train_subset.txt")
    val_subset_txt = os.path.join(dataset_dir, "val_subset.txt")

    with open(train_subset_txt, "w") as f:
        for img in train_imgs:
            img_path = os.path.join(dataset_dir, "images", "train2017", img)
            if os.path.exists(img_path) and os.path.getsize(img_path) > 1000:
                f.write(img_path + "\n")

    with open(val_subset_txt, "w") as f:
        for img in val_imgs:
            img_path = os.path.join(dataset_dir, "images", "val2017", img)
            if os.path.exists(img_path) and os.path.getsize(img_path) > 1000:
                f.write(img_path + "\n")

    # Tạo file yaml cấu hình riêng cho tập local
    yaml_content = f"""# Cấu hình Dataset chuẩn COCO Keypoints chạy cục bộ
path: {dataset_dir}
train: {train_subset_txt}
val: {val_subset_txt}

kpt_shape: [17, 3]
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

names:
  0: person
"""
    yaml_path = "backend/data/coco_standard_local.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    # Xóa file cache cũ bị lỗi nếu có
    for cache_f in [
        f"{labels_train_dir}.cache",
        f"{labels_val_dir}.cache",
        os.path.join(dataset_dir, "train_subset.cache"),
        os.path.join(dataset_dir, "val_subset.cache")
    ]:
        if os.path.exists(cache_f):
            try:
                os.remove(cache_f)
            except Exception:
                pass

    print(f"✓ Đã tạo cấu hình huấn luyện chuẩn: {yaml_path}")
    return yaml_path

if __name__ == "__main__":
    prepare_subset()
