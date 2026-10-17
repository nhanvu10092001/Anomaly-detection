# Thiết kế: Knowledge Distillation thật cho Stage 1 (ViTPose-Huge → YOLOv8n-pose)

Ngày: 2026-10-17 · Phụ trách: phần Pose & Distill · Branch: `feat/stage1-vitpose-distill` · Hạn: tuần sau (trình bày với nhóm 2026-10-18)

## 1. Vì sao làm

README và `BENCHMARK_REPORT.md` nói Stage 1 được distill từ **ViTPose-Huge** sang YOLOv8n-pose, nhưng code hiện tại không distill thật. `ml_pipeline/models/compression/yolo_distillation_loss.py` không nạp teacher nào; `distill_loss` chỉ là `(0.6·pose_loss + 0.4·kobj_loss)·w`, tính từ loss của chính student so với ground truth, tức chỉ là nhân thêm hệ số vào loss sẵn có. Tên run trong script là `vitpose_cached_distill`, nên ý định ban đầu của tác giả có vẻ là cache output của ViTPose, nhưng phần đó chưa được viết.

Mục tiêu: hiện thực đúng điều tài liệu mô tả, tức distill từ ViTPose-Huge (giữ nguyên teacher theo quyết định của người dùng), và **chứng minh bằng số liệu** distill có giúp gì so với fine-tune thường trong cùng điều kiện.

## 2. Mục tiêu / Không làm / Phản mục tiêu

**Mục tiêu**
- ViTPose-Huge thật sự là teacher: output của nó đi vào loss của student.
- Có bảng so sánh công bằng giữa các thí nghiệm (mục 5), đo ở cả FP32 và INT8.
- Nếu bản distill thắng, có `yolov8n-pose_int8.onnx` mới chạy được trên edge mà không phải sửa `edge/`.

**Không làm**
- Train lại Stage 2 (script 03 → 05). Chỉ ghi chú để người phụ trách Stage 2 biết rằng đổi model pose làm phân bố keypoint thay đổi.
- Distill ở tầng feature hoặc distill dày đặc theo từng ô (dense). ViTPose là model top-down nên không có feature map tương ứng với YOLO.
- Đổi `imgsz`, số keypoint, kiến trúc student hoặc cách quantize (vẫn `quantize_dynamic` QInt8).

**Phản mục tiêu (dù chạy được vẫn coi là thất bại)**
- Lại có một "distill_loss" không dùng output của ViTPose.
- So sánh không công bằng (khác dữ liệu, epoch, seed hoặc siêu tham số giữa E1 và E2).
- Làm đẹp số liệu. Nếu distill không thắng thì báo cáo đúng như vậy.
- Model mới làm hỏng edge (sai input/output, sai thứ tự keypoint).
- Tắt mosaic hoặc augmentation chỉ để distill chạy được. Nếu bắt buộc phải tắt thì phải tắt ở cả E1, và ghi rõ trong báo cáo.

## 3. Ràng buộc

- **Không có GPU local.** Mọi việc train, cache teacher và đánh giá chạy trên **Kaggle Notebook**: GPU T4 hoặc P100, khoảng 30 giờ/tuần, tối đa 12 giờ mỗi phiên.
- **Chưa có dữ liệu COCO.** Dùng bộ COCO 2017 có sẵn trên Kaggle (ảnh + `person_keypoints_*.json`).
- Máy local (Windows, Python 3.14): viết code và smoke test trên `coco8-pose`. Cần một venv Python 3.11 hoặc 3.12 vì torch/ultralytics/transformers có thể chưa hỗ trợ 3.14.
- Đầu ra phải tương thích với `edge/engine/pose_detector.py`: nạp qua `ultralytics.YOLO(path, task="pose")`, `imgsz=320`, output gồm bbox + 17×(x, y, conf).
- Code dựa vào API nội bộ của Ultralytics. Phải chốt cứng phiên bản `ultralytics` (và `transformers`), ghi vào notebook và báo cáo.

## 4. Thiết kế distillation (đã quyết định)

### 4.1 Teacher và cache offline
- **Teacher: ViTPose-Huge**, top-down, input crop 256×192, output heatmap 17 keypoint, train trên COCO. Nguồn ưu tiên: checkpoint trên HuggingFace dùng được với `transformers` (`VitPoseForPoseEstimation`). Builder phải xác nhận đúng là bản **Huge** train trên COCO; nếu HF chỉ có ViTPose++-Huge thì dùng bản đó và ghi rõ. Phương án dự phòng: checkpoint chính thức qua mmpose.
- **Bbox cho teacher là bbox ground truth của COCO** (bỏ `iscrowd=1`). Không cần detector riêng, và bbox ở đây là chính xác nhất có thể.
- **Chạy teacher một lần (offline)** trên mọi người trong tập train con. Với mỗi người, lưu 17 điểm `(x, y, score)` theo tọa độ ảnh gốc. Chạy FP16, batch nhiều crop. Ước tính khoảng 55 nghìn người cho khoảng 20 nghìn ảnh, chạy dưới 1 giờ trên T4; builder đo thực tế.
- **Kiểm tra teacher:** chạy ViTPose-Huge với bbox GT trên val2017 và tính keypoint AP bằng COCO eval. Kết quả phải xấp xỉ con số công bố (khoảng 0.79 trở lên). Nếu thấp hơn nhiều thì đang có lỗi tiền xử lý (crop/scale), phải sửa trước khi train.
- ~~Bonus: giữ người `num_keypoints=0` để học từ teacher.~~ **Cập nhật khi lập plan:** thí nghiệm chính bỏ những người này (giống `convert_coco` của Ultralytics), vì nếu giữ lại thì loss `kobj` gốc sẽ dạy E1 rằng keypoint của họ "không thấy", làm so sánh E1/E2 không công bằng. Phần này chuyển thành thí nghiệm phụ E3, chỉ làm nếu còn quota.

### 4.2 Cho nhãn teacher đi qua augmentation
- Nhãn teacher được gắn **theo từng người**, cùng chỗ với nhãn gốc, nên mosaic, random perspective, flip… biến đổi nó y hệt keypoint GT. Không cần tắt augmentation.
- Cách làm (lựa chọn của Claude): mở rộng mảng keypoint trong dataset thành **34 điểm = 17 GT + 17 teacher** (`flip_idx` mở rộng tương ứng), bằng một Dataset/Trainer tùy biến. Model student **vẫn có head 17 keypoint**; trainer tùy biến không được để `kpt_shape` của data ghi đè lên model. Criterion tách mảng 34 điểm ra thành GT và teacher. Score của teacher được lưu ở cột thứ 3 (thay cho visibility) và phải sống sót qua augmentation; builder kiểm tra kỹ chỗ Ultralytics xử lý cột visibility (vd đặt về 0 khi điểm ra ngoài ảnh).
- Nếu cách 34 điểm gặp trở ngại không vượt qua được với phiên bản Ultralytics đã chốt, builder được phép chọn cách khác để mang nhãn teacher qua augmentation, miễn là vẫn giữ mosaic như E1.

### 4.3 KD loss
- Dùng lại assigner TAL của `v8PoseLoss`: với mỗi anchor dương đã được gán cho người thứ `g`, lấy keypoint teacher của người `g`.
- **L_kpt:** lỗi vị trí giữa keypoint student và keypoint teacher, dạng OKS giống pose loss gốc (hoặc L1 chuẩn hóa theo diện tích bbox), có trọng số theo `score` của teacher, bỏ các điểm có score < `τ` (mặc định 0.3).
- **L_vis:** BCE giữa logit visibility của student và `score` của teacher (soft target).
- **Tổng loss** = loss gốc `v8PoseLoss` + `λ_kd · (w_kpt·L_kpt + w_vis·L_vis)`. KD được cộng thêm, không thay loss gốc. Với người không có keypoint GT, loss pose gốc vẫn bằng 0 như hiện tại, chỉ KD là có tác dụng.
- Các cột log riêng `kd_kpt`, `kd_vis` phải hiện trong log train và `results.csv`.
- File: viết lại `ml_pipeline/models/compression/yolo_distillation_loss.py`. ViTPose **không** có mặt lúc train, nên checkpoint student không thể bị dính teacher.

## 5. Thí nghiệm

Đánh giá trên **toàn bộ COCO val2017 person keypoints**, `imgsz=320`. Chỉ số: pose mAP50, pose mAP50-95, box mAP50, độ trễ CPU/ảnh của bản INT8.

| # | Tên | Mô tả |
|---|-----|-------|
| T | Teacher | ViTPose-Huge + bbox GT trên val (chỉ để kiểm tra, không so trực tiếp với YOLO vì top-down dùng bbox GT) |
| Edge | Edge hiện tại | `edge/assets/checkpoints/yolov8n-pose_int8.onnx` đang dùng |
| E0 | Pretrained | `yolov8n-pose.pt` gốc, không train thêm |
| E1 | Baseline | Fine-tune E0 trên tập train con, loss gốc |
| E2 | Distill | Giống E1, cộng thêm KD loss từ ViTPose-Huge |

- E1 và E2 giống nhau về tập con, epoch, seed, optimizer, lr, augmentation. Chỉ khác nhau ở KD loss.
- E0, E1, E2 mỗi cái có 2 dòng kết quả: FP32 và INT8.
- **"Thắng"** (lựa chọn của Claude): pose mAP50-95 của E2-INT8 cao hơn cả E1-INT8 và Edge hiện tại.
- **Giới hạn:** mỗi thí nghiệm chỉ chạy một seed, nên chênh lệch dưới khoảng 0.3 điểm mAP phải ghi là "không phân biệt được với nhiễu".
- Ghi chú để trình bày: E0 vốn đã train trên toàn bộ COCO, nên E1 có thể thấp hơn E0. Câu hỏi chính là E2 có hơn E1 và E0 không. Kỳ vọng thực tế là chênh khoảng 0–2 điểm mAP.

## 6. Dữ liệu

- Tập train con: chọn ngẫu nhiên có seed khoảng **20.000 ảnh** có người từ `train2017`. Lưu danh sách ảnh ra file, dùng chung cho cache teacher, E1 và E2. Kích thước chính xác do builder chốt sau lần chạy thử đo tốc độ (1 epoch), sao cho T + cache + E1 + E2 + đánh giá nằm trong khoảng 30 giờ/tuần, mỗi lần chạy dưới 12 giờ.
- Chuyển COCO JSON sang nhãn YOLO-pose (`ultralytics.data.converter.convert_coco(..., use_keypoints=True)` hoặc tương đương), bỏ người có `num_keypoints=0` (xem cập nhật ở 4.1). `flip_idx` giống `ml_pipeline/data/coco-pose-full.yaml`. Thứ tự người trong file nhãn phải khớp với thứ tự trong cache teacher (khớp theo annotation id).
- `01_prepare_dataset_model1.py`: nhận đường dẫn Kaggle, tạo tập con, sinh nhãn và YAML. Bỏ đường dẫn mặc định đang hard-code `/home/si/...`.

## 7. Sản phẩm bàn giao (trên branch `feat/stage1-vitpose-distill`)

1. `ml_pipeline/models/compression/vitpose_teacher.py` (hoặc script `01b_cache_vitpose_teacher.py`): chạy ViTPose-Huge trên bbox GT, ghi cache, và đánh giá teacher trên val.
2. `ml_pipeline/models/compression/yolo_distillation_loss.py`: criterion KD thật + Dataset/Trainer tùy biến.
3. `ml_pipeline/01_prepare_dataset_model1.py`: hỗ trợ Kaggle + tạo tập con + gộp nhãn teacher.
4. `ml_pipeline/02_train_model1_pose.py`: thêm cờ `--teacher-cache`, `--kd-weight`, `--no-kd` (cho E1), `--seed`, `--name`, `--deploy`. Chỉ copy vào `edge/assets/checkpoints/` khi có `--deploy`.
5. Script đánh giá: Edge/E0/E1/E2 ở FP32 + INT8, xuất bảng.
6. Notebook Kaggle `ml_pipeline/kaggle/stage1_distill.ipynb`: chạy lại được từ đầu đến cuối, có chốt phiên bản thư viện.
7. Test đơn vị cho criterion, chạy được trên CPU với dữ liệu giả hoặc `coco8-pose`. Tối thiểu: KD loss = 0 khi keypoint student khớp teacher; augmentation (flip/mosaic) biến đổi keypoint teacher giống keypoint GT; model student vẫn có head 17 keypoint.
8. `ml_pipeline/models/STAGE1_DISTILL_REPORT.md`: số liệu thật, cấu hình, phiên bản. Sửa các câu không đúng thực tế trong README / BENCHMARK (vd "YOLOv8m-pose" teacher, các con số chưa được đo lại).
9. Nếu thắng: thay `edge/assets/checkpoints/yolov8n-pose_int8.onnx`, chạy thử `edge_agent.py` với một video.
10. Cập nhật mục "Pose & Distill" trong `CLAUDE.md`.

## 8. Lịch (gợi ý)

- **2026-10-18:** trình bày thiết kế với nhóm. Ở local: viết Dataset 34 điểm + criterion KD + test trên `coco8-pose` (dùng nhãn teacher giả).
- **Ngày 2:** Kaggle: chuẩn bị dữ liệu, chạy ViTPose-Huge kiểm tra trên val (T), cache teacher cho tập con, đánh giá Edge + E0.
- **Ngày 3–5:** chạy thử đo tốc độ → E1 → E2 (mỗi cái một phiên), đánh giá FP32/INT8.
- **Ngày 6:** báo cáo, deploy nếu thắng, sửa tài liệu, mở PR.

## 9. Để lại cho builder

- Giá trị `τ`, `λ_kd`, `w_*`, dạng loss vị trí, số epoch, batch: chọn hợp lý, ghi vào config và báo cáo.
- Checkpoint ViTPose-Huge cụ thể và cách tiền xử lý crop (theo processor của checkpoint).
- Định dạng file cache teacher.
- Chi tiết tích hợp với phiên bản Ultralytics đã chốt.
