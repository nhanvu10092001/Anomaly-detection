#!/usr/bin/env bash
set -e

echo "=== CHẠY HUẤN LUYỆN SOTA ST-TRANSFORMER DISTILLATION TRÊN GPU CỤC BỘ (RTX 3070) ==="
PYTHONPATH=. backend/.venv/bin/python backend/models/train_st_transformer_distill.py \
    --epochs_t 30 \
    --epochs_d 25 \
    --batch 64
