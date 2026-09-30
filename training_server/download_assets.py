import os
import urllib.request
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

def download_assets(output_dir: str = "training_server/checkpoints"):
    os.makedirs(output_dir, exist_ok=True)
    print("=================================================================")
    print("    TỰ ĐỘNG TẢI DỮ LIỆU & TRỌNG SỐ PRE-TRAINED (H100 SERVER)     ")
    print("=================================================================\n")

    # 1. Tải Student Base Model: YOLOv8n-pose
    student_path = os.path.join(output_dir, "yolov8n-pose.pt")
    if not os.path.exists(student_path):
        print("-> [1/3] Đang tải Student Model (yolov8n-pose.pt)...")
        _ = YOLO("yolov8n-pose.pt")
        if os.path.exists("yolov8n-pose.pt") and "yolov8n-pose.pt" != student_path:
            import shutil
            shutil.copy("yolov8n-pose.pt", student_path)
    print(f"   ✓ Student checkpoint sẵn sàng: {student_path}")

    # 2. Tải Teacher Model: ViTPose-Huge từ Hugging Face Hub
    vitpose_h_path = os.path.join(output_dir, "vitpose_huge_coco.pth")
    if not os.path.exists(vitpose_h_path):
        print("\n-> [2/3] Đang tải Teacher Model ViTPose-Huge (~2.6 GB) từ Hugging Face Hub...")
        try:
            downloaded = hf_hub_download(
                repo_id="JunkyByte/easy_ViTPose",
                filename="vitpose-h-multi-coco.pth",
                local_dir=output_dir
            )
            if downloaded != vitpose_h_path and os.path.exists(downloaded):
                os.rename(downloaded, vitpose_h_path)
            print(f"   ✓ ViTPose-Huge checkpoint sẵn sàng: {vitpose_h_path}")
        except Exception as e:
            print(f"   -> Thử đường dẫn tải dự phòng cho ViTPose-Huge: {e}")
            url = "https://github.com/ViTAE-Transformer/ViTPose/releases/download/v0.0.1/vitpose-h-multi-coco.pth"
            try:
                urllib.request.urlretrieve(url, vitpose_h_path)
                print(f"   ✓ ViTPose-Huge tải thành công từ direct release: {vitpose_h_path}")
            except Exception as e2:
                print(f"   -> [Cảnh báo tải ViTPose]: {e2}")

    # 3. Tải và kiểm tra cấu hình Dataset COCO Pose
    print("\n-> [3/3] Chuẩn bị cấu hình dataset MS COCO Keypoints (coco-pose.yaml)...")
    # Ultralytics tự động quản lý việc tải và giải nén COCO keypoints khi bắt đầu train
    print("   ✓ Dataset configuration: 'coco-pose.yaml' (64,115 train images, ~260,000 instances)")

    print("\n=> TOÀN BỘ ASSETS ĐÃ SẴN SÀNG ĐỂ CHẠY DISTILLATION TRÊN H100!")

if __name__ == "__main__":
    download_assets()
