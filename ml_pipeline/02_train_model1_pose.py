"""
Pipeline Step 2: Huấn luyện, Lượng tử hóa và Đánh giá Model 1 (YOLOv8n-pose)
- Tinh chỉnh (Fine-tune) mô hình YOLOv8n-pose trực tiếp trên tập dữ liệu COCO-Pose
- Cố định kích thước ảnh huấn luyện và xuất ở imgsz=320
- Đánh giá chất lượng (mAP) trực tiếp ngay sau khi huấn luyện xong
- Xuất sang ONNX FP32 và ONNX Runtime INT8 (Dynamic Quantization)
- Tự động đồng bộ các checkpoint sinh ra vào edge/assets/checkpoints/
"""

import os
import time
import shutil
import argparse
import torch
from ultralytics import YOLO

def train_and_compress_model1(
    data_yaml: str = "ml_pipeline/data/coco-pose.yaml",
    model_weights: str = "edge/assets/checkpoints/yolov8n-pose.pt",
    epochs: int = 15,
    batch_size: int = 16,
    img_size: int = 320,
    checkpoints_dir: str = "edge/assets/checkpoints"
):
    print("==========================================================================")
    print("   [STEP 2] HUẤN LUYỆN, LƯỢNG TỬ HÓA VÀ ĐÁNH GIÁ MODEL 1 (YOLO POSE)      ")
    print(f"   Kích thước ảnh mặc định (imgsz) xuyên suốt: {img_size}x{img_size}   ")
    print("==========================================================================\n")

    os.makedirs(checkpoints_dir, exist_ok=True)
    project_run_dir = os.path.abspath("ml_pipeline/data/runs")

    # =========================================================================
    # GIAI ĐOẠN 1: HUẤN LUYỆN MÔ HÌNH YOLOV8N-POSE
    # =========================================================================
    print(f"-> [1/4] BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH YOLOV8N-POSE ({epochs} Epochs)...")

    model = YOLO(model_weights)
    start_train = time.time()

    # Bắt đầu vòng lặp huấn luyện
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=4,
        project=project_run_dir,
        name="yolov8n_pose_320",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.01,
        amp=True,
        verbose=True
    )
    total_time = (time.time() - start_train) / 60
    print(f"✓ Huấn luyện Model 1 hoàn tất trong {total_time:.1f} phút!\n")

    # =========================================================================
    # GIAI ĐOẠN 2: EVALUATION (ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH)
    # =========================================================================
    print("-> [2/4] BẮT ĐẦU ĐÁNH GIÁ CHẤT LƯỢNG (EVALUATION)...")
    best_pt = os.path.join(project_run_dir, "yolov8n_pose_320", "weights", "best.pt")
    if not os.path.exists(best_pt):
        print("   ⚠️ Không tìm thấy weights/best.pt, sẽ dùng lại trọng số đầu vào!")
        best_pt = model_weights

    # Đánh giá trực tiếp trên tập validation bằng imgsz đã định
    eval_model = YOLO(best_pt)
    metrics = eval_model.val(data=data_yaml, imgsz=img_size, task="pose")
    map50_pose = metrics.pose.map50
    map50_95_pose = metrics.pose.map

    print(f"   ✓ Kết quả Đánh giá Pose Estimation (imgsz={img_size}):")
    print(f"     - Pose mAP@50:    {map50_pose:.4f}")
    print(f"     - Pose mAP@50-95: {map50_95_pose:.4f}")

    if map50_pose < 0.50:
        print("\n❌ CẢNH BÁO: Mô hình chưa đạt tiêu chuẩn chất lượng (mAP50 < 0.50). Vui lòng huấn luyện thêm!")
    else:
        print("\n✅ CHÚC MỪNG: Mô hình đã vượt qua Cổng Kiểm Định Chất Lượng (Evaluation Gate)!\n")

    # =========================================================================
    # GIAI ĐOẠN 3: LƯỢNG TỬ HÓA VÀ XUẤT ONNX
    # =========================================================================
    print("-> [3/4] XUẤT SANG ONNX FP32 VÀ LƯỢNG TỬ HÓA INT8...")

    # Export sang ONNX FP32
    onnx_path = eval_model.export(format="onnx", imgsz=img_size, opset=14, simplify=True)

    # Lượng tử hóa sang INT8
    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8_path = onnx_path.replace(".onnx", "_int8.onnx")
    quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QInt8)

    size_pt_mb = os.path.getsize(best_pt) / (1024 * 1024)
    size_int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
    print(f"   ✓ Model PyTorch gốc: {size_pt_mb:.2f} MB")
    print(f"   ✓ Model ONNX INT8:   {size_int8_mb:.2f} MB (Tỷ lệ nén: {size_pt_mb / size_int8_mb:.2f}x)\n")

    # =========================================================================
    # GIAI ĐOẠN 4: ĐỒNG BỘ CHECKPOINTS SANG BACKEND
    # =========================================================================
    print("-> [4/4] ĐỒNG BỘ CHECKPOINTS SANG HỆ THỐNG BACKEND...")
    shutil.copy(best_pt, os.path.join(checkpoints_dir, "yolov8n-pose.pt"))
    if os.path.exists(onnx_path):
        shutil.copy(onnx_path, os.path.join(checkpoints_dir, "yolov8n-pose.onnx"))
    if os.path.exists(int8_path):
        shutil.copy(int8_path, os.path.join(checkpoints_dir, "yolov8n-pose_int8.onnx"))

    print(f"✓ Đã đồng bộ hoàn tất vào thư mục: {checkpoints_dir}/")
    print("==========================================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="ml_pipeline/data/coco-pose.yaml")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=320)
    args = parser.parse_args()

    train_and_compress_model1(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz
    )