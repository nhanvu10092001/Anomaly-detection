"""
Pipeline Step 4: Huấn luyện, Nén và Cập nhật Threshold cho Model 2 (Anomaly Detector)
- Pha 1: Huấn luyện Teacher Deep Bi-GRU AutoEncoder
- Pha 2: Chuyển giao tri thức Knowledge Distillation sang Student 1D-CNN
- Pha 3: Cắt tỉa (Pruning) 25% trọng số dư thừa và Fine-tuning
- Pha 4: Xuất ONNX FP32 và Lượng tử hóa Dynamic INT8 sang backend/assets/checkpoints/
- Pha 5: Tự động tính toán Optimal F0.5 Threshold và đồng bộ vào cả backend/config.yaml và edge/config.yaml
"""

import os
import re
import argparse
from ml_pipeline.models.train_model2_pipeline import run_pipeline

def sync_threshold_to_edge():
    """Tự động đồng bộ các giá trị threshold mới từ backend/config.yaml sang edge/config.yaml."""
    backend_cfg = "backend/config.yaml"
    edge_cfg = "edge/config.yaml"
    if not os.path.exists(backend_cfg) or not os.path.exists(edge_cfg):
        return

    with open(backend_cfg, "r", encoding="utf-8") as f:
        content = f.read()

    match = re.search(r"anomaly_models:\n(?:  .*(?:\n|$))*", content)
    if match:
        anomaly_block = match.group(0).rstrip("\n") + "\n\n"
        with open(edge_cfg, "r", encoding="utf-8") as f:
            edge_content = f.read()
        edge_content = re.sub(r"anomaly_models:\n(?:  .*(?:\n|$))*\n*", anomaly_block, edge_content)
        with open(edge_cfg, "w", encoding="utf-8") as f:
            f.write(edge_content)
        print("✓ Đã đồng bộ tự động Threshold sang edge/config.yaml!")

def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Model 2: Temporal Anomaly AutoEncoder Full Pipeline")
    parser.add_argument("--data", type=str, default="ml_pipeline/data/dataset_le2i_mixed.npz", help="Đường dẫn file .npz đã chuẩn bị")
    parser.add_argument("--output_dir", type=str, default="backend/assets/checkpoints", help="Thư mục lưu trọng số")
    parser.add_argument("--epochs_t", type=int, default=25, help="Epochs Teacher Bi-GRU")
    parser.add_argument("--epochs_d", type=int, default=20, help="Epochs Distillation")
    parser.add_argument("--epochs_ft", type=int, default=10, help="Epochs Fine-tuning sau Pruning")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    print("==========================================================================")
    print("   [STEP 4] HUẤN LUYỆN MODEL 2: TEMPORAL ANOMALY DETECTOR FULL PIPELINE   ")
    print("==========================================================================\n")

    # Kích hoạt toàn bộ Pipeline
    run_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        teacher_epochs=args.epochs_t,
        distill_epochs=args.epochs_d,
        finetune_epochs=args.epochs_ft,
        batch_size=args.batch,
        lr=args.lr
    )

    # Đồng bộ sang edge/config.yaml
    sync_threshold_to_edge()

if __name__ == "__main__":
    main()
