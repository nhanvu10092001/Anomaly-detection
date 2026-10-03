#!/usr/bin/env bash
# ==============================================================================
# BỘ CÔNG CỤ TỰ ĐỘNG TẢI TẬP DỮ LIỆU TOÀN DIỆN CHO DỰ ÁN AIOT
# Lựa chọn:
#   [1] Dataset cho Model 1: MS COCO 2017 Keypoints (~19 GB)
#   [2] Dataset cho Model 2: UR Fall Detection Dataset (Video té ngã thực nghiệm)
#   [3] Tải toàn bộ cả 2 tập dữ liệu
# ==============================================================================

set -e

GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${CYAN}==========================================================================${NC}"
echo -e "${CYAN}        HỆ THỐNG TỰ ĐỘNG TẢI DATASET CHO DỰ ÁN AIOT FALL DETECTION        ${NC}"
echo -e "${CYAN}==========================================================================${NC}\n"

function download_model1() {
    echo -e "${YELLOW}>>> BẮT ĐẦU TẢI DATASET CHO MODEL 1: MS COCO 2017 KEYPOINTS <<<${NC}"
    ./download_full_coco_pose.sh "/home/si/study/datasets"
}

function download_model2() {
    echo -e "${YELLOW}>>> BẮT ĐẦU TẢI DATASET CHO MODEL 2: UR FALL DETECTION DATASET <<<${NC}"
    PYTHONPATH=. backend/.venv/bin/python backend/data/download_fall_datasets.py
    echo -e "${GREEN}✓ Đã tải xong dữ liệu video té ngã thực nghiệm.${NC}"
    echo -e "${YELLOW}-> Đang trích xuất 17 khớp xương và cắt sliding window T=30...${NC}"
    PYTHONPATH=. backend/.venv/bin/python backend/data/preprocess_pipeline.py
    echo -e "${GREEN}✓ Đã cập nhật xong file tensor huấn luyện tại: backend/data/dataset.npz${NC}"
}

# Xử lý các cờ dòng lệnh (flags)
if [ "$1" == "--model1" ] || [ "$1" == "--coco" ]; then
    download_model1
    exit 0
elif [ "$1" == "--model2" ] || [ "$1" == "--fall" ]; then
    download_model2
    exit 0
elif [ "$1" == "--all" ]; then
    download_model1
    echo ""
    download_model2
    echo -e "\n${GREEN}✓ ĐÃ HOÀN TẤT TẢI TOÀN BỘ DATASETS CHO CẢ 2 MÔ HÌNH!${NC}"
    exit 0
fi

# Nếu không truyền tham số, hiển thị menu chọn
echo "Hãy chọn tập dữ liệu bạn muốn tải về:"
echo -e "  ${CYAN}[1]${NC} Tải trọn bộ MS COCO Keypoints Dataset (~19 GB cho Model 1 YOLO-Pose / ViTPose)"
echo -e "  ${CYAN}[2]${NC} Tải UR Fall Detection Dataset (Video té ngã và sinh hoạt cho Model 2 Anomaly Detector)"
echo -e "  ${CYAN}[3]${NC} Tải toàn bộ cả 2 tập dữ liệu"
echo -e "  ${CYAN}[4]${NC} Thoát"
echo ""
read -p "Nhập lựa chọn của bạn [1-4]: " CHOICE

case $CHOICE in
    1)
        download_model1
        ;;
    2)
        download_model2
        ;;
    3)
        download_model1
        echo ""
        download_model2
        echo -e "\n${GREEN}✓ ĐÃ HOÀN TẤT TẢI TOÀN BỘ DATASETS CHO CẢ 2 MÔ HÌNH!${NC}"
        ;;
    4)
        echo "Đã hủy thao tác."
        exit 0
        ;;
    *)
        echo -e "${RED}Lựa chọn không hợp lệ!${NC}"
        exit 1
        ;;
esac
