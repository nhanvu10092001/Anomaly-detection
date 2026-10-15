"""
Pipeline Step 0: Huấn luyện và Lượng tử hóa Stage 0 Person Presence Classifier (Model 0)
- Mục tiêu: Phân loại nhanh khung hình camera (1 = Có người, 0 = Phòng trống / Không có người)
  để chỉ kích hoạt Stage 1 (Pose + Tracking) và Stage 2 (Anomaly/Fall Detection) khi thực sự có người.
- Nguồn dữ liệu:
  + Positive (1): Khung hình chứa người từ UR Fall Dataset, Le2i Fall Dataset và COCO-Pose.
  + Negative (0): Khung hình phòng trống thực tế (trước khi người vào / sau khi người ra),
    khung hình nền phòng CCTV tái tạo bằng Inpainting / Temporal Median Background,
    các vùng cắt nền không chứa người và ảnh COCO không có người.
- Xuất mô hình:
  + backend/assets/checkpoints/person_gate_fp32.onnx
  + backend/assets/checkpoints/person_gate_int8.onnx
"""

import os
import glob
import time
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from backend.app.engine.pose_detector import PoseDetector
from backend.app.core.yaml_config import resolve_asset_path
from ml_pipeline.models.architectures.person_gate_cnn import (
    PersonPresenceCNN,
    PersonGateONNXWrapper,
)


def preprocess_img_128(frame_bgr: np.ndarray, img_size: int = 128) -> np.ndarray:
    """Chuyển đổi frame BGR sang tensor CHW RGB float32 trong [0, 1] kích thước (3, 128, 128)."""
    resized = cv2.resize(frame_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return chw


def build_clean_empty_room_bg(frames_and_boxes: list[tuple[np.ndarray, list[int] | None]]) -> np.ndarray | None:
    """
    Tái tạo khung hình căn phòng trống hoàn toàn sạch (không còn bóng mờ của người)
    từ chuỗi frames của cùng 1 góc máy CCTV bằng cách chỉ lấy các pixel nằm ngoài bounding box người.
    """
    if not frames_and_boxes:
        return None
    h, w = frames_and_boxes[0][0].shape[:2]
    accum = np.zeros((h, w, 3), dtype=np.float64)
    counts = np.zeros((h, w, 1), dtype=np.float64)

    for frm, bbox in frames_and_boxes:
        mask_valid = np.ones((h, w, 1), dtype=np.float64)
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            px = max(12, int((x2 - x1) * 0.25))
            py = max(12, int((y2 - y1) * 0.20))
            mx1, my1 = max(0, x1 - px), max(0, y1 - py)
            mx2, my2 = min(w, x2 + px), min(h, y2 + py)
            mask_valid[my1:my2, mx1:mx2, 0] = 0.0
        accum += frm.astype(np.float64) * mask_valid
        counts += mask_valid

    # Những vùng luôn có người đứng thì lấp bằng màu nền lân cận
    valid = counts[:, :, 0] > 0
    if not np.any(valid):
        return None
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    safe_counts = np.maximum(counts, 1.0)
    bg_avg = (accum / safe_counts).astype(np.uint8)
    bg[valid] = bg_avg[valid]
    if np.any(~valid):
        hole_mask = (~valid).astype(np.uint8) * 255
        bg = cv2.inpaint(bg_avg, hole_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return bg


def extract_non_person_crops(frame_bgr: np.ndarray, bbox: list[int]) -> list[np.ndarray]:
    """Cắt các vùng nền lớn bên trái/phải không giao với bounding box người."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    crops = []
    if x1 >= int(w * 0.35):
        crops.append(frame_bgr[:, : max(64, x1 - 12)])
    if (w - x2) >= int(w * 0.35):
        crops.append(frame_bgr[:, min(w - 64, x2 + 12) :])
    return [c for c in crops if c.shape[0] >= 60 and c.shape[1] >= 60]


def collect_gate_dataset(
    urfall_dir: str = "backend/data/ur_fall_dataset",
    model1_path: str = "backend/assets/checkpoints/yolov8n-pose.pt",
    img_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = PoseDetector(
        model_path=model1_path,
        conf_thresh=0.25,
        device=device,
        imgsz=320,
        resolve_asset_path_fn=resolve_asset_path,
    )

    pos_samples: list[np.ndarray] = []
    neg_samples: list[np.ndarray] = []

    # 1. Thu thập từ UR Fall Dataset (cam0 RGB)
    ur_files = sorted(glob.glob(os.path.join(urfall_dir, "*-cam0.mp4")))[:24]
    print(f"-> [Stage 0 Dataset] Quét {len(ur_files)} videos từ URFD...")
    for vpath in ur_files:
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue
        f_idx = 0
        clip_fb: list[tuple[np.ndarray, list[int] | None]] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            f_idx += 1
            if f_idx % 8 != 0:
                continue

            h, w = frame.shape[:2]
            rgb_frame = frame[:, 320:] if (w == 640 and h == 240) else frame

            kps, confs, bbox, _ = detector.detect(rgb_frame)
            if kps is not None and bbox is not None and confs is not None and float(np.mean(confs)) >= 0.18:
                clip_fb.append((rgb_frame, bbox))
                pos_samples.append(preprocess_img_128(rgb_frame, img_size))
                pos_samples.append(preprocess_img_128(cv2.flip(rgb_frame, 1), img_size))
                # Oversample các tư thế đang ngã / nằm dưới sàn để Stage 0 đạt ~100% recall khi người nằm bất động
                bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if bw >= 0.8 * bh or bbox[1] >= int(rgb_frame.shape[0] * 0.38):
                    for alpha in (0.92, 1.08):
                        aug_p = np.clip(rgb_frame.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                        pos_samples.append(preprocess_img_128(aug_p, img_size))
                        pos_samples.append(preprocess_img_128(cv2.flip(aug_p, 1), img_size))
                for crop in extract_non_person_crops(rgb_frame, bbox):
                    neg_samples.append(preprocess_img_128(crop, img_size))

        cap.release()
        clean_bg = build_clean_empty_room_bg(clip_fb)
        if clean_bg is not None:
            for alpha in (0.88, 0.94, 1.0, 1.06, 1.12):
                aug_bg = np.clip(clean_bg.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                neg_samples.append(preprocess_img_128(aug_bg, img_size))
                neg_samples.append(preprocess_img_128(cv2.flip(aug_bg, 1), img_size))

    # 2. Thu thập từ tất cả các bối cảnh phòng của Le2i Dataset (Coffee_room, Home, Lecture_room, Office)
    le2i_root = os.path.expanduser("~/.cache/kagglehub/datasets/tuyenldvn/falldataset-imvia")
    if os.path.exists(le2i_root):
        all_le2i_vids = sorted(
            glob.glob(os.path.join(le2i_root, "**", "*.avi"), recursive=True)
            + glob.glob(os.path.join(le2i_root, "**", "*.mp4"), recursive=True)
        )
        le2i_vids = all_le2i_vids[::5]  # Lấy mẫu đều khắp 6 bối cảnh phòng khác nhau (~38 videos)
        print(f"-> [Stage 0 Dataset] Quét {len(le2i_vids)} videos trải đều mọi phòng từ Le2i...")
        for vpath in le2i_vids:
            cap = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                continue
            f_idx = 0
            clip_fb = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                f_idx += 1
                if f_idx % 15 != 0:
                    continue

                kps, confs, bbox, _ = detector.detect(frame)
                if kps is not None and bbox is not None and confs is not None and float(np.mean(confs)) >= 0.18:
                    clip_fb.append((frame, bbox))
                    pos_samples.append(preprocess_img_128(frame, img_size))
                    pos_samples.append(preprocess_img_128(cv2.flip(frame, 1), img_size))
                    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    if bw >= 0.8 * bh or bbox[1] >= int(frame.shape[0] * 0.38):
                        for alpha in (0.92, 1.08):
                            aug_p = np.clip(frame.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                            pos_samples.append(preprocess_img_128(aug_p, img_size))
                            pos_samples.append(preprocess_img_128(cv2.flip(aug_p, 1), img_size))
                    for crop in extract_non_person_crops(frame, bbox):
                        neg_samples.append(preprocess_img_128(crop, img_size))
            cap.release()
            clean_bg = build_clean_empty_room_bg(clip_fb)
            if clean_bg is not None:
                for alpha in (0.88, 0.94, 1.0, 1.06, 1.12):
                    aug_bg = np.clip(clean_bg.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                    neg_samples.append(preprocess_img_128(aug_bg, img_size))
                    neg_samples.append(preprocess_img_128(cv2.flip(aug_bg, 1), img_size))

    # 3. Thu thập cả ảnh CÓ NGƯỜI (Positive) và KHÔNG NGƯỜI (Negative) đa dạng bối cảnh từ COCO val2017
    coco_img_dir = "datasets/coco-pose/images/val2017"
    coco_lbl_dir = "datasets/coco-pose/labels/val2017"
    if os.path.exists(coco_img_dir) and os.path.exists(coco_lbl_dir):
        all_jpgs = sorted(glob.glob(os.path.join(coco_img_dir, "*.jpg")))
        coco_pos_cnt = 0
        coco_neg_cnt = 0
        for jpath in all_jpgs:
            stem = os.path.splitext(os.path.basename(jpath))[0]
            lpath = os.path.join(coco_lbl_dir, stem + ".txt")
            has_person = os.path.exists(lpath) and os.path.getsize(lpath) > 0
            if has_person and coco_pos_cnt < 400:
                img = cv2.imread(jpath)
                if img is not None:
                    pos_samples.append(preprocess_img_128(img, img_size))
                    coco_pos_cnt += 1
            elif (not has_person) and coco_neg_cnt < 400:
                img = cv2.imread(jpath)
                if img is not None:
                    neg_samples.append(preprocess_img_128(img, img_size))
                    coco_neg_cnt += 1
            if coco_pos_cnt >= 400 and coco_neg_cnt >= 400:
                break

    print(f"✓ Tổng hợp mẫu Stage 0: {len(pos_samples):,} Positive (Có người) | {len(neg_samples):,} Negative (Không người)")

    X = np.array(pos_samples + neg_samples, dtype=np.float32)
    Y = np.array([1.0] * len(pos_samples) + [0.0] * len(neg_samples), dtype=np.float32)
    return X, Y


def train_person_gate(
    output_dir: str = "backend/assets/checkpoints",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1.5e-3,
):
    print("==========================================================================")
    print("   [STAGE 0] HUẤN LUYỆN PERSON PRESENCE GATE CLASSIFIER (128x128 INT8)    ")
    print("==========================================================================\n")

    np.random.seed(42)
    torch.manual_seed(42)

    X, Y = collect_gate_dataset()
    idx = np.random.permutation(len(X))
    X, Y = X[idx], Y[idx]

    n_val = int(len(X) * 0.15)
    X_val, Y_val = X[:n_val], Y[:n_val]
    X_train, Y_train = X[n_val:], Y[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(Y_train).unsqueeze(1))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(Y_val).unsqueeze(1))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PersonPresenceCNN().to(device)
    n_pos = float(np.sum(Y_train == 1.0))
    n_neg = float(np.sum(Y_train == 0.0))
    pos_weight = torch.tensor([max(0.5, min(2.0, n_neg / max(1.0, n_pos)))], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = 0.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            if torch.rand(1).item() < 0.5:
                scale = 0.85 + 0.30 * torch.rand((bx.size(0), 1, 1, 1), device=device)
                bx = torch.clamp(bx * scale, 0.0, 1.0)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        preds_all, targets_all = [], []
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device)
                probs = torch.sigmoid(model(vx)).cpu().numpy().flatten()
                preds_all.extend(probs)
                targets_all.extend(vy.numpy().flatten())

        preds_arr = np.array(preds_all) >= 0.35
        targs_arr = np.array(targets_all) >= 0.5
        tp = float(np.sum(preds_arr & targs_arr))
        fp = float(np.sum(preds_arr & (~targs_arr)))
        fn = float(np.sum((~preds_arr) & targs_arr))
        acc = float(np.mean(preds_arr == targs_arr))
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)

        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 5 == 0 or ep == epochs:
            print(
                f"   Epoch [{ep:02d}/{epochs:02d}] | Loss: {train_loss / len(X_train):.4f} "
                f"| Val Acc: {acc * 100:.2f}% | Prec: {prec * 100:.2f}% | Recall: {rec * 100:.2f}% | F1: {f1 * 100:.2f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(output_dir, exist_ok=True)
    pt_path = os.path.join(output_dir, "person_gate.pt")
    fp32_onnx_path = os.path.join(output_dir, "person_gate_fp32.onnx")
    int8_onnx_path = os.path.join(output_dir, "person_gate_int8.onnx")

    torch.save(model.state_dict(), pt_path)

    model.eval().cpu()
    wrapper = PersonGateONNXWrapper(model).eval()
    dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy,
        fp32_onnx_path,
        input_names=["image"],
        output_names=["prob"],
        dynamic_axes={"image": {0: "batch"}, "prob": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Gộp external data nếu có để file ONNX độc lập
    onnx_model = onnx.load(fp32_onnx_path)
    onnx.save_model(onnx_model, fp32_onnx_path, save_as_external_data=False)
    if os.path.exists(fp32_onnx_path + ".data"):
        os.remove(fp32_onnx_path + ".data")

    quantize_dynamic(
        model_input=fp32_onnx_path,
        model_output=int8_onnx_path,
        weight_type=QuantType.QUInt8,
    )

    # Đo tốc độ suy luận thực tế trên CPU ONNX Runtime
    sess = ort.InferenceSession(int8_onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    test_in = np.zeros((1, 3, 128, 128), dtype=np.float32)
    for _ in range(10):
        sess.run(None, {in_name: test_in})
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, {in_name: test_in})
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    size_kb = os.path.getsize(int8_onnx_path) / 1024.0
    print("\n==========================================================================")
    print(f"✓ ĐÃ XUẤT THÀNH CÔNG MODEL 0 (PERSON PRESENCE GATE INT8): {int8_onnx_path}")
    print(f"  - Kích thước: {size_kb:.1f} KB | Best Val F1: {best_f1 * 100:.2f}% | CPU Latency: {avg_ms:.3f} ms/frame")
    print("==========================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    train_person_gate(epochs=args.epochs, batch_size=args.batch)
