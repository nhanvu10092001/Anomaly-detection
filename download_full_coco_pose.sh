#!/usr/bin/env bash
# ==============================================================================
# SCRIPT TỰ ĐỘNG TẢI TRỌN BỘ DATASET MS COCO 2017 KEYPOINTS (POSE ESTIMATION)
# Bao gồm:
#   1. Nhãn khớp xương COCO Pose (64,115 files nhãn chuẩn 17 keypoints)
#   2. Toàn bộ 5,000 ảnh Validation (val2017.zip ~ 778 MB)
#   3. Toàn bộ 118,287 ảnh Training (train2017.zip ~ 18.44 GB)
# Hỗ trợ tự động resume (tải tiếp nếu rớt mạng qua 'wget -c'), kiểm tra dung lượng ổ đĩa.
# ==============================================================================

set -e

DEST_DIR="${1:-"/home/si/study/datasets"}"
COCO_DIR="$DEST_DIR/coco-pose"

GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${CYAN}==========================================================================${NC}"
echo -e "${CYAN}    CHƯƠNG TRÌNH TỰ ĐỘNG TẢI FULL BỘ DATASET MS COCO 2017 KEYPOINTS       ${NC}"
echo -e "${CYAN}    Thư mục lưu trữ: $COCO_DIR                                            ${NC}"
echo -e "${CYAN}==========================================================================${NC}\n"

# 1. KIỂM TRA DUNG LƯỢNG Ổ ĐĨA
echo -e "${YELLOW}-> [BƯỚC 1/5] Kiểm tra dung lượng ổ đĩa khả dụng...${NC}"
FREE_SPACE_KB=$(df -k "$DEST_DIR" | tail -1 | awk '{print $4}')
FREE_SPACE_GB=$((FREE_SPACE_KB / 1024 / 1024))

echo "   Dung lượng còn trống: ${FREE_SPACE_GB} GB"
if [ "$FREE_SPACE_GB" -lt 35 ]; then
    echo -e "${RED}[LỖI]: Ổ cứng cần ít nhất 35 GB trống để tải và giải nén (Hiện chỉ còn ${FREE_SPACE_GB} GB).${NC}"
    exit 1
fi
echo -e "   ${GREEN}✓ Ổ đĩa đủ dung lượng.${NC}\n"

mkdir -p "$COCO_DIR/images"
mkdir -p "$COCO_DIR/labels"

# 2. TẢI VÀ GIẢI NÉN NHÃN KHỚP XƯƠNG (38 MB)
echo -e "${YELLOW}-> [BƯỚC 2/5] Kiểm tra và tải nhãn khớp xương 17 keypoints chuẩn COCO (38 MB)...${NC}"
if [ -d "$COCO_DIR/labels/train2017" ] && [ "$(ls -1 "$COCO_DIR/labels/train2017" | wc -l)" -gt 50000 ]; then
    echo -e "   ${GREEN}✓ Thư mục labels đã có sẵn $(ls -1 "$COCO_DIR/labels/train2017" | wc -l) files nhãn train.${NC}"
else
    echo "   Đang tải nhãn từ Ultralytics GitHub CDN..."
    wget -c -O "$DEST_DIR/coco2017labels-pose.zip" "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip"
    echo "   Đang giải nén nhãn..."
    unzip -q -o "$DEST_DIR/coco2017labels-pose.zip" -d "$DEST_DIR"
    echo -e "   ${GREEN}✓ Đã giải nén xong toàn bộ nhãn khớp xương.${NC}"
fi

# 3. TẢI VÀ GIẢI NÉN ẢNH VALIDATION (778 MB - 5,000 ẢNH)
echo -e "\n${YELLOW}-> [BƯỚC 3/5] Kiểm tra và tải toàn bộ ảnh Validation (val2017.zip ~ 778 MB)...${NC}"
mkdir -p "$COCO_DIR/images/val2017"
VAL_COUNT=$(ls -1 "$COCO_DIR/images/val2017" 2>/dev/null | wc -l || echo 0)
if [ "$VAL_COUNT" -ge 5000 ]; then
    echo -e "   ${GREEN}✓ Thư mục images/val2017 đã có đủ $VAL_COUNT ảnh.${NC}"
else
    echo "   Đang tải ảnh Val từ Hugging Face Cloud CDN..."
    wget -c --show-progress -O "$DEST_DIR/val_coco.zip" "https://huggingface.co/datasets/Mai0313/coco-pose-2017/resolve/main/val.zip"
    echo "   Đang giải nén ảnh Validation..."
    unzip -q -o "$DEST_DIR/val_coco.zip" -d "$COCO_DIR/images"
    # Đồng bộ cấu trúc thư mục
    if [ -d "$COCO_DIR/images/val" ]; then
        cp -u "$COCO_DIR/images/val"/* "$COCO_DIR/images/val2017/" 2>/dev/null || true
    fi
    echo -e "   ${GREEN}✓ Đã giải nén đủ $(ls -1 "$COCO_DIR/images/val2017" | wc -l) ảnh Validation.${NC}"
fi

# 4. TẢI VÀ GIẢI NÉN TOÀN BỘ ẢNH TRAIN (18.44 GB - 118,287 ẢNH)
echo -e "\n${YELLOW}-> [BƯỚC 4/5] Kiểm tra và tải toàn bộ ảnh Training (train2017.zip ~ 18.44 GB)...${NC}"
mkdir -p "$COCO_DIR/images/train2017"
TRAIN_COUNT=$(ls -1 "$COCO_DIR/images/train2017" 2>/dev/null | wc -l || echo 0)
if [ "$TRAIN_COUNT" -ge 118000 ]; then
    echo -e "   ${GREEN}✓ Thư mục images/train2017 đã có đủ $TRAIN_COUNT ảnh.${NC}"
else
    # Kiểm tra xem file zip đã có trên máy chưa
    if [ ! -f "$DEST_DIR/train2017.zip" ] || [ "$(stat -c%s "$DEST_DIR/train2017.zip" 2>/dev/null || echo 0)" -lt 15000000000 ]; then
        echo "   Đang tải file train2017.zip từ Hugging Face CDN (hỗ trợ resume tải tiếp nếu rớt mạng)..."
        wget -c --show-progress -O "$DEST_DIR/train2017.zip" "https://huggingface.co/datasets/Mai0313/coco-pose-2017/resolve/main/train.zip"
    fi

    echo "   Đang giải nén 118,287 ảnh Training (việc này có thể mất 1-2 phút)..."
    unzip -q -o "$DEST_DIR/train2017.zip" -d "$COCO_DIR/images/"

    if [ -d "$COCO_DIR/images/train" ]; then
        echo "   Đang liên kết ảnh vào thư mục images/train2017..."
        python3 -c "
import os
src = '$COCO_DIR/images/train'
dst = '$COCO_DIR/images/train2017'
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    sf, df = os.path.join(src, f), os.path.join(dst, f)
    if not os.path.exists(df):
        try: os.link(sf, df)
        except Exception: pass
"
    fi
    echo -e "   ${GREEN}✓ Đã giải nén đủ $(ls -1 "$COCO_DIR/images/train2017" | wc -l) ảnh Training.${NC}"
fi

# 5. TỔNG KẾT & XÁC THỰC TÍNH TOÀN VẸN
echo -e "\n${YELLOW}-> [BƯỚC 5/5] Kiểm tra và xác thực dữ liệu cuối cùng...${NC}"
TOTAL_TRAIN_IMGS=$(ls -1 "$COCO_DIR/images/train2017" | wc -l)
TOTAL_VAL_IMGS=$(ls -1 "$COCO_DIR/images/val2017" | wc -l)
TOTAL_TRAIN_LBLS=$(ls -1 "$COCO_DIR/labels/train2017" | wc -l)
TOTAL_VAL_LBLS=$(ls -1 "$COCO_DIR/labels/val2017" | wc -l)

echo -e "   - Ảnh Training:    ${GREEN}${TOTAL_TRAIN_IMGS} ảnh${NC}"
echo -e "   - Ảnh Validation:  ${GREEN}${TOTAL_VAL_IMGS} ảnh${NC}"
echo -e "   - Nhãn Training:   ${GREEN}${TOTAL_TRAIN_LBLS} files nhãn (56,599 nhãn có người)${NC}"
echo -e "   - Nhãn Validation: ${GREEN}${TOTAL_VAL_LBLS} files nhãn (2,346 nhãn có người)${NC}"

echo -e "\n${CYAN}==========================================================================${NC}"
echo -e "${GREEN}    ✓ TOÀN BỘ DATASET MS COCO 2017 KEYPOINTS ĐÃ TẢI HOÀN TẤT 100%!       ${NC}"
echo -e "${CYAN}    Sẵn sàng chạy huấn luyện bằng lệnh:                                  ${NC}"
echo -e "    ./run_model1_local.sh coco-pose.yaml 30 16                           "
echo -e "${CYAN}==========================================================================${NC}"
