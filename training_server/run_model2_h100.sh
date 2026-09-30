#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "    CHẠY HUẤN LUYỆN SOTA ST-TRANSFORMER MODEL 2 TRÊN SERVER H100         "
echo "    Teacher: Spatial-Temporal Transformer -> Student: Compact 1D-CNN     "
echo "=========================================================================="

# 1. Kiểm tra GPU H100
nvidia-smi --query-gpu=name,memory.total --format=csv

# 2. Cài đặt dependencies nếu cần
pip install -r training_server/requirements_h100.txt

# 3. Chạy pipeline với batch size lớn 128 và BFloat16 trên H100
PYTHONPATH=. python backend/models/train_st_transformer_distill.py \
    --epochs_t 50 \
    --epochs_d 40 \
    --batch 128

echo -e "\n✓ Quá trình huấn luyện ST-Transformer và Distillation trên H100 đã hoàn tất!"
echo "✓ Checkpoints đã lưu tại: backend/models/checkpoints/"
