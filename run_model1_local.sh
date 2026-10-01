#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "    CHẠY GIẢI PHÁP A (TEACHER CACHING & OFFLINE DISTILLATION)            "
echo "    Teacher: ViTPose-Huge (650M) -> Student: YOLOv8n-pose (RTX 3070)      "
echo "=========================================================================="

# Cho phép chọn dataset:
# - Mặc định test nhanh: coco8-pose.yaml
# - Dataset chuẩn đầy đủ: coco-pose.yaml (64,115 ảnh)
DATASET=${1:-"coco8-pose.yaml"}
EPOCHS=${2:-15}
BATCH_SIZE=${3:-16}

# BƯỚC 1: TỰ ĐỘNG TẢI VÀ XÁC THỰC BỘ DATASET CHUẨN
echo -e "\n-> [BƯỚC 1/3] Tự động tải và kiểm tra bộ dataset chuẩn ($DATASET)..."
PYTHONPATH=. backend/.venv/bin/python backend/data/download_coco_dataset.py --data "$DATASET"

# BƯỚC 2: CHẠY TEACHER CACHING & OFFLINE DISTILLATION VỚI VITPOSE-HUGE
echo -e "\n-> [BƯỚC 2/3] Chạy huấn luyện Distillation từ ViTPose-Huge..."
PYTHONPATH=. backend/.venv/bin/python backend/models/compression/train_vitpose_cache_distill.py \
    --data "$DATASET" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE"

# BƯỚC 3: ĐO KIỂM & ĐÁNH GIÁ CHẤT LƯỢNG
echo -e "\n-> [BƯỚC 3/3] Đánh giá mAP và độ trễ suy luận sau khi Distillation..."
PYTHONPATH=. backend/.venv/bin/python backend/models/evaluate_quantization_comparison.py

echo -e "\n✓ Hoàn tất toàn bộ quy trình Mô hình 1!"
