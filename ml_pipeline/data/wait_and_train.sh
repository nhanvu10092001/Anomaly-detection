#!/bin/bash
echo "Đang đợi quá trình tải Le2i từ Kaggle hoàn tất..."
while pgrep -f "download_kaggle.py" > /dev/null; do
    sleep 30
    echo -n "."
done
echo -e "\n✓ Quá trình tải đã hoàn thành! Bắt đầu trích xuất và train model..."
PYTHONPATH=. backend/.venv/bin/python ml_pipeline/data/process_le2i_and_retrain.py
