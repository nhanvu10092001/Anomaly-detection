#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "      HỆ THỐNG HUẤN LUYỆN KNOWLEDGE DISTILLATION TRÊN NVIDIA H100        "
echo "      Teacher: ViTPose-Huge (650M) -> Student: YOLOv8n-pose (3.3M)       "
echo "=========================================================================="

DATASET_CONFIG=${1:-"coco-pose.yaml"}
EPOCHS=${2:-50}
BATCH_SIZE=${3:-64}

# 1. Kiểm tra thông số GPU H100
echo -e "\n-> [BƯỚC 1/6] Kiểm tra phần cứng GPU H100..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi

# 2. Cài đặt các thư viện cần thiết
echo -e "\n-> [BƯỚC 2/6] Kiểm tra và cài đặt Python dependencies..."
pip install --upgrade pip
pip install -r training_server/requirements_h100.txt

# 3. Kéo bộ dataset chuẩn về máy (MS COCO Keypoints)
echo -e "\n-> [BƯỚC 3/6] Tự động tải bộ dataset chuẩn ($DATASET_CONFIG)..."
python backend/data/download_coco_dataset.py --data "$DATASET_CONFIG"

# 4. Tải trọng số Pretrained ViTPose-Huge
echo -e "\n-> [BƯỚC 4/6] Tải trọng số Pretrained ViTPose-Huge (~2.6 GB)..."
python training_server/download_assets.py

# 5. Chạy chương trình huấn luyện Distillation trên H100
echo -e "\n-> [BƯỚC 5/6] Bắt đầu huấn luyện Knowledge Distillation..."
python training_server/train_distill_h100.py \
    --data "$DATASET_CONFIG" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE" \
    --imgsz 640

# 6. Đánh giá và lượng tử hóa sang ONNX INT8
echo -e "\n-> [BƯỚC 6/6] Đánh giá mAP và tự động xuất ONNX INT8 cho Edge Device..."
python training_server/evaluate_and_compare.py --data "$DATASET_CONFIG"

echo -e "\n=========================================================================="
echo "    TOÀN BỘ QUY TRÌNH DISTILLATION TRÊN SERVER H100 ĐÃ HOÀN TẤT THÀNH CÔNG!"
echo "    File checkpoint sẵn sàng đem về Edge: training_server/checkpoints/"
echo "=========================================================================="
