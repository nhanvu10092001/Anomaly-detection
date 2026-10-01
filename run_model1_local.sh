#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "    CHẠY GIẢI PHÁP A (TEACHER CACHING & OFFLINE DISTILLATION)            "
echo "    Teacher: ViTPose-Huge (650M) -> Student: YOLOv8n-pose (RTX 3070)      "
echo "=========================================================================="

DATASET=${1:-"coco8-pose.yaml"}
EPOCHS=${2:-15}
BATCH_SIZE=${3:-16}

PYTHONPATH=. backend/.venv/bin/python backend/models/compression/train_vitpose_cache_distill.py \
    --data "$DATASET" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE"
