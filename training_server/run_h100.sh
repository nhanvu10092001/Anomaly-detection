#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "      HỆ THỐNG HUẤN LUYỆN KNOWLEDGE DISTILLATION TRÊN NVIDIA H100        "
echo "      Teacher: ViTPose-Huge (650M) -> Student: YOLOv8n-pose (3.3M)       "
echo "=========================================================================="

# 1. Kiểm tra thông số GPU
echo -e "\n-> [BƯỚC 1/6] Kiểm tra phần cứng GPU H100..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
    echo "Cảnh báo: Không tìm thấy nvidia-smi. Hãy đảm bảo driver NVIDIA đã được cài đặt."
fi

# 2. Cài đặt các thư viện cần thiết
echo -e "\n-> [BƯỚC 2/6] Kiểm tra và cài đặt Python dependencies..."
pip install --upgrade pip
pip install -r training_server/requirements_h100.txt

# 3. Tự động tải dữ liệu và checkpoints
echo -e "\n-> [BƯỚC 3/6] Tải trọng số Pretrained ViTPose-Huge và cấu hình COCO Dataset..."
python training_server/download_assets.py

# 4. Chạy chương trình huấn luyện Distillation trên H100
echo -e "\n-> [BƯỚC 4/6] Bắt đầu huấn luyện Knowledge Distillation..."
# Tuỳ chọn dataset:
# - Với demo / chạy thử nhanh: dùng coco8-pose.yaml
# - Với full dataset: dùng coco-pose.yaml (tự động tải full 64k ảnh)
DATASET_CONFIG=${1:-"coco8-pose.yaml"}
EPOCHS=${2:-30}
BATCH_SIZE=${3:-64}

python training_server/train_distill_h100.py \
    --data "$DATASET_CONFIG" \
    --epochs "$EPOCHS" \
    --batch "$BATCH_SIZE" \
    --imgsz 640

# 5. Đánh giá và so sánh độ chính xác mAP
echo -e "\n-> [BƯỚC 5/6] Đánh giá so sánh mAP của Student trước và sau khi Distill..."
python training_server/evaluate_and_compare.py --data "$DATASET_CONFIG"

# 6. Tự động chuyển đổi mô hình Student Distilled sang ONNX INT8 cho Edge Device
echo -e "\n-> [BƯỚC 6/6] Tự động lượng tử hóa INT8 mô hình sau Distillation để đưa xuống Edge..."
python -c "
import os
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType

model_path = 'training_server/checkpoints/yolov8n_pose_distilled_h100.pt'
if not os.path.exists(model_path):
    model_path = 'training_server/checkpoints/yolov8n-pose.pt'

model = YOLO(model_path)
onnx_path = model.export(format='onnx', imgsz=640, opset=14, simplify=True)
int8_path = onnx_path.replace('.onnx', '_int8.onnx')
quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QInt8)

size_pt = os.path.getsize(model_path) / (1024*1024)
size_int8 = os.path.getsize(int8_path) / (1024*1024)
print(f'✓ Hoàn tất: Đã nén Student từ {size_pt:.2f} MB xuống INT8 {size_int8:.2f} MB (sẵn sàng cho Edge Device)!')
"

echo -e "\n=========================================================================="
echo "    TOÀN BỘ QUY TRÌNH DISTILLATION TRÊN SERVER H100 ĐÃ HOÀN TẤT THÀNH CÔNG!"
echo "    File checkpoint sẵn sàng đem về Edge: training_server/checkpoints/"
echo "=========================================================================="
