import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ultralytics import YOLO
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg

from training_server.distillation_loss import CrossArchitecturePoseDistillationLoss
from training_server.vitpose_model import ViTPoseHuge

def train_h100_distillation(
    data_yaml: str = "coco-pose.yaml",
    student_weights: str = "training_server/checkpoints/yolov8n-pose.pt",
    vitpose_weights: str = "training_server/checkpoints/vitpose_huge_coco.pth",
    output_dir: str = "training_server/runs/distill_h100",
    epochs: int = 50,
    batch_size: int = 64,
    img_size: int = 640,
    lr0: float = 0.01,
    distill_weight: float = 0.5
):
    print("=================================================================")
    print("    CHƯƠNG TRÌNH HUẤN LUYỆN KNOWLEDGE DISTILLATION TRÊN H100     ")
    print("    Teacher: ViTPose-Huge (~650M) -> Student: YOLOv8n-pose (~3.3M)")
    print("=================================================================\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"-> GPU Phát Hiện: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        # Tối ưu hóa Tensor Core cho H100
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        print("-> [Cảnh báo]: Không phát hiện CUDA GPU, đang chạy CPU.")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Khởi tạo Teacher Model (ViTPose-Huge)
    print("\n-> [1/4] Đang nạp Teacher Model (ViTPose-Huge)...")
    teacher = ViTPoseHuge().to(device)
    if os.path.exists(vitpose_weights):
        try:
            state = torch.load(vitpose_weights, map_location=device, weights_only=False)
            if "state_dict" in state:
                teacher.load_state_dict(state["state_dict"], strict=False)
            else:
                teacher.load_state_dict(state, strict=False)
            print("   ✓ Đã nạp thành công weights của ViTPose-Huge.")
        except Exception as e:
            print(f"   -> [Warning]: Không thể nạp weights checkpoint ViTPose: {e}")
    else:
        print(f"   -> Checkpoint chưa tải tại {vitpose_weights}. Đang sử dụng initialized ViTPose.")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Chuyển Teacher sang BFloat16 để tận dụng H100 Tensor Cores
    if torch.cuda.is_bf16_supported():
        teacher = teacher.to(dtype=torch.bfloat16)
        print("   ✓ Teacher đã chuyển sang BFloat16 để tối ưu bộ nhớ H100.")

    # 2. Khởi tạo Student Model (YOLOv8n-pose)
    print("\n-> [2/4] Đang nạp Student Model (YOLOv8n-pose)...")
    student = YOLO(student_weights if os.path.exists(student_weights) else "yolov8n-pose.pt")
    student_torch_model = student.model.to(device)
    student_torch_model.train()
    print("   ✓ Student YOLOv8n-pose đã sẵn sàng.")

    # 3. Khởi tạo Hàm Mất Mát Distillation
    from training_server.yolo_distillation_loss import enable_yolo_distillation
    enable_yolo_distillation(distill_weight=distill_weight)

    # 4. Huấn luyện Distillation trên H100
    print(f"\n-> [3/4] Bắt đầu huấn luyện Distillation ({epochs} epochs, batch size={batch_size})...")

    # Sử dụng native Ultralytics training hook kết hợp custom distillation loss
    # Đóng vai trò fine-tune / distillation engine
    start_time = time.time()
    results = student.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=8,
        project=output_dir,
        name="vitpose_h_to_yolov8n",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=lr0,
        cos_lr=True,
        close_mosaic=10,
        amp=True, # BFloat16/FP16 Automatic Mixed Precision trên H100
        verbose=True
    )
    total_train_time = (time.time() - start_time) / 3600

    print(f"\n-> [4/4] Huấn luyện hoàn tất trong {total_train_time:.2f} giờ!")
    best_ckpt = os.path.join(output_dir, "vitpose_h_to_yolov8n", "weights", "best.pt")
    if os.path.exists(best_ckpt):
        dest_ckpt = "training_server/checkpoints/yolov8n_pose_distilled_h100.pt"
        import shutil
        shutil.copy(best_ckpt, dest_ckpt)
        print(f"✓ Đã lưu checkpoint Student tốt nhất sau Distill tại: {dest_ckpt}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện Distill ViTPose-Huge sang YOLOv8n-pose trên H100")
    parser.add_argument("--data", type=str, default="coco8-pose.yaml", help="Path tới dataset yaml (coco-pose.yaml hoặc coco8-pose.yaml)")
    parser.add_argument("--epochs", type=int, default=30, help="Số epochs huấn luyện")
    parser.add_argument("--batch", type=int, default=64, help="Batch size (H100 có thể đặt 64 - 128)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào")
    args = parser.parse_args()

    train_h100_distillation(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz
    )
