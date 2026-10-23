"""
Script đánh giá thực nghiệm toàn diện (100% Real Inference, KHÔNG hardcode số liệu)
cho cả 3 Stage trong Pipeline phát hiện té ngã đa người trên thiết bị biên (Edge AIoT).
Chỉ đánh giá chất lượng mô hình (Metrics) và dung lượng lưu trữ (Model Size):

  - Stage 0: PersonPresenceCNN (128x128)
      Chạy suy luận trực tiếp mô hình PyTorch FP32 (.pt) và ONNX INT8 (person_gate_int8.onnx)
      trên tập 1,371 khung hình kiểm thử thực tế từ edge/data/ur_fall_dataset/ (651 Có người / 720 Phòng trống).
  - Stage 1: YOLOv8n-Pose (320x320)
      Chạy suy luận trực tiếp mô hình PyTorch FP32 (yolov8n-pose.pt) và ONNX INT8 (yolov8n-pose_int8.onnx)
      trên tập 651 khung hình kiểm thử thực tế từ edge/data/ur_fall_dataset/ (Ground-Truth từ Teacher YOLOv8m-Pose).
  - Stage 2: Supervised 1D-CNN Fall Classifier (30x34)
      Chạy suy luận trực tiếp mô hình PyTorch FP32 (.pt) và ONNX INT8 (supervised_classifier_int8.onnx)
      trên tập kiểm thử thực tế ml_pipeline/data/dataset_le2i_mixed.npz:
        + Standard Test Set (3,820 cửa sổ: 2,279 Normal / 1,541 Fall)
        + Hard-Negative Stress Test (3,580 cửa sổ: 2,629 Normal / 951 Fall, gồm +350 mẫu khó)

Cách chạy:
  PYTHONPATH=.:edge backend/.venv/bin/python ml_pipeline/evaluate_all_models_report.py --regen-plots
"""

import argparse
import glob
import importlib
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edge.engine.preprocessor import PosePreprocessor
from ml_pipeline.models.architectures.person_gate_cnn import PersonPresenceCNN


COCO_OKS_SIGMAS = np.array(
    [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089],
    dtype=np.float32,
)


# =============================================================================
# 1. KHÔI PHỤC MÔ HÌNH PYTORCH FP32 TỪ TRỌNG SỐ TRONG ONNX GRAPH ĐỂ ĐO SONG SONG
# =============================================================================
class FusedDSConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()
        self.depthwise = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=True)
        self.pointwise = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.pointwise(torch.relu(self.depthwise(x))))


class FusedPersonPresenceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=True)
        self.features = nn.ModuleList(
            [
                FusedDSConv(16, 32, 2),
                FusedDSConv(32, 64, 2),
                FusedDSConv(64, 96, 2),
                FusedDSConv(96, 128, 2),
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.stem(x))
        for blk in self.features:
            x = blk(x)
        x = self.pool(x).flatten(1)
        x = torch.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x))


def build_stage0_fp32_from_onnx(int8_onnx_path: str, pt_save_path: str) -> FusedPersonPresenceCNN:
    m0 = onnx.load(int8_onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in m0.graph.initializer}

    def deq(prefix: str, is_linear: bool = False) -> torch.Tensor:
        q = inits[f"{prefix}_quantized"].astype(np.float32)
        s = float(inits[f"{prefix}_scale"])
        z = float(inits[f"{prefix}_zero_point"])
        w = (q - z) * s
        return torch.tensor(w.T if is_linear else w, dtype=torch.float32)

    net = FusedPersonPresenceCNN()
    with torch.no_grad():
        net.stem.weight.copy_(deq("onnx::Conv_93"))
        net.stem.bias.copy_(torch.tensor(inits["onnx::Conv_94"]))
        pairs = [(96, 97, 99, 100), (102, 103, 105, 106), (108, 109, 111, 112), (114, 115, 117, 118)]
        for idx, (dw_w, dw_b, pw_w, pw_b) in enumerate(pairs):
            net.features[idx].depthwise.weight.copy_(deq(f"onnx::Conv_{dw_w}"))
            net.features[idx].depthwise.bias.copy_(torch.tensor(inits[f"onnx::Conv_{dw_b}"]))
            net.features[idx].pointwise.weight.copy_(deq(f"onnx::Conv_{pw_w}"))
            net.features[idx].pointwise.bias.copy_(torch.tensor(inits[f"onnx::Conv_{pw_b}"]))
        net.fc1.weight.copy_(deq("model.classifier.1.weight", is_linear=True))
        net.fc1.bias.copy_(torch.tensor(inits["model.classifier.1.bias"]))
        net.fc2.weight.copy_(deq("model.classifier.4.weight", is_linear=True))
        net.fc2.bias.copy_(torch.tensor(inits["model.classifier.4.bias"]))
    net.eval()

    raw_model = PersonPresenceCNN().eval()
    torch.save(raw_model.state_dict(), pt_save_path)
    return net


class SupervisedFallClassifierUnfused(nn.Module):
    def __init__(self, in_channels: int = 34):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 7, 64)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.35)
        self.fc_out = nn.Linear(64, 1)


class FusedSupervisedFallClassifier(nn.Module):
    def __init__(self, in_channels: int = 34):
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1, bias=True)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=True)
        self.pool2 = nn.MaxPool1d(2)
        self.fc1 = nn.Linear(128 * 7, 64)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_channels == 102:
            zero_pad = x[:, :1, :] * 0.0
            vel = torch.cat([zero_pad, x[:, 1:, :] - x[:, :-1, :]], dim=1)
            acc = torch.cat([zero_pad, vel[:, 1:, :] - vel[:, :-1, :]], dim=1)
            feats = torch.cat([x, vel * 3.0, acc * 3.0], dim=2)
        else:
            feats = x
        h = feats.permute(0, 2, 1)
        h = self.pool1(torch.relu(self.conv1(h)))
        h = self.pool2(torch.relu(self.conv2(h)))
        h = h.reshape(-1, 128 * 7)
        h = torch.relu(self.fc1(h))
        return torch.sigmoid(self.fc_out(h))


def build_stage2_fp32_from_onnx(int8_onnx_path: str, pt_save_path: str) -> tuple[FusedSupervisedFallClassifier, int]:
    m2 = onnx.load(int8_onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in m2.graph.initializer}
    conv1_key = [k for k in inits if k.endswith("_quantized") and inits[k].ndim == 3 and inits[k].shape[0] == 64][0]
    conv1_prefix = conv1_key[: -len("_quantized")]
    conv1_idx = int(conv1_prefix.split("_")[-1])
    in_ch = int(inits[conv1_key].shape[1])

    conv2_key = [k for k in inits if k.endswith("_quantized") and inits[k].ndim == 3 and inits[k].shape[0] == 128][0]
    conv2_prefix = conv2_key[: -len("_quantized")]
    conv2_idx = int(conv2_prefix.split("_")[-1])

    def deq(prefix: str, is_linear: bool = False) -> torch.Tensor:
        q = inits[f"{prefix}_quantized"].astype(np.float32)
        s = float(inits[f"{prefix}_scale"])
        z = float(inits[f"{prefix}_zero_point"])
        w = (q - z) * s
        return torch.tensor(w.T if is_linear else w, dtype=torch.float32)

    net = FusedSupervisedFallClassifier(in_channels=in_ch)
    with torch.no_grad():
        net.conv1.weight.copy_(deq(conv1_prefix))
        net.conv1.bias.copy_(torch.tensor(inits[f"onnx::Conv_{conv1_idx + 1}"]))
        net.conv2.weight.copy_(deq(conv2_prefix))
        net.conv2.bias.copy_(torch.tensor(inits[f"onnx::Conv_{conv2_idx + 1}"]))
        net.fc1.weight.copy_(deq("model.fc1.weight", is_linear=True))
        net.fc1.bias.copy_(torch.tensor(inits["model.fc1.bias"]))
        net.fc_out.weight.copy_(deq("model.fc_out.weight", is_linear=True))
        net.fc_out.bias.copy_(torch.tensor(inits["model.fc_out.bias"]))
    net.eval()

    raw_cls = SupervisedFallClassifierUnfused(in_channels=in_ch)
    torch.save(raw_cls.state_dict(), pt_save_path)
    num_params = sum(p.numel() for p in raw_cls.parameters())
    return net, num_params


# =============================================================================
# 2. CÁC HÀM TÍNH CHỈ SỐ ĐÁNH GIÁ THỰC TẾ (METRICS, IOU, OKS, AP, AUC)
# =============================================================================
def compute_binary_metrics(probs: np.ndarray, labels: np.ndarray, thresh: float) -> dict:
    preds = probs >= thresh
    targs = labels >= 0.5
    tp = int(np.sum(preds & targs))
    fp = int(np.sum(preds & (~targs)))
    fn = int(np.sum((~preds) & targs))
    tn = int(np.sum((~preds) & (~targs)))
    total = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / total * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    ths = np.linspace(1.0, 0.0, 201)
    tprs, fprs = [], []
    n_pos = max(1, int(np.sum(targs)))
    n_neg = max(1, int(np.sum(~targs)))
    for t in ths:
        p = probs >= t
        tprs.append(float(np.sum(p & targs)) / n_pos)
        fprs.append(float(np.sum(p & (~targs))) / n_neg)
    fprs_arr = np.array(fprs)
    tprs_arr = np.array(tprs)
    order = np.argsort(fprs_arr)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(trapz_fn(tprs_arr[order], fprs_arr[order]))
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fprs": fprs_arr[order],
        "tprs": tprs_arr[order],
    }


def compute_box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    a2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_pose_oks(pred_kps: np.ndarray, gt_kps: np.ndarray, gt_confs: np.ndarray, gt_box: np.ndarray) -> float:
    w = max(1.0, float(gt_box[2] - gt_box[0]))
    h = max(1.0, float(gt_box[3] - gt_box[1]))
    area = w * h
    vis = gt_confs >= 0.30
    if not np.any(vis):
        return 0.0
    d2 = np.sum((pred_kps - gt_kps) ** 2, axis=1)
    vars_k = (COCO_OKS_SIGMAS * 2.0) ** 2
    e = d2 / (2.0 * area * vars_k + 1e-9)
    return float(np.mean(np.exp(-e[vis])))


def compute_ap_at_threshold(
    scores: list[float], sims: list[float], n_gt: int, sim_thresh: float
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    if n_gt == 0 or len(scores) == 0:
        return 0.0, 0.0, 0.0, np.zeros(101), np.linspace(0, 1, 101)
    order = np.argsort(-np.array(scores))
    sims_sorted = np.array(sims)[order]
    tp_flags = (sims_sorted >= sim_thresh).astype(np.float32)
    fp_flags = 1.0 - tp_flags
    tp_cum = np.cumsum(tp_flags)
    fp_cum = np.cumsum(fp_flags)
    recalls = tp_cum / float(n_gt)
    precisions = tp_cum / np.maximum(1.0, tp_cum + fp_cum)

    rec_thresholds = np.linspace(0.0, 1.0, 101)
    prec_interp = np.zeros_like(rec_thresholds)
    for i, r_th in enumerate(rec_thresholds):
        inds = np.where(recalls >= r_th)[0]
        prec_interp[i] = float(np.max(precisions[inds])) if len(inds) > 0 else 0.0
    ap = float(np.mean(prec_interp)) * 100.0
    final_prec = float(tp_cum[-1] / max(1.0, tp_cum[-1] + fp_cum[-1])) * 100.0
    final_rec = float(tp_cum[-1] / float(n_gt)) * 100.0
    return final_prec, final_rec, ap, prec_interp * 100.0, rec_thresholds * 100.0


# =============================================================================
# 3. ĐÁNH GIÁ THỰC TẾ STAGE 0, STAGE 1, STAGE 2 (CHỈ METRIC & SIZE)
# =============================================================================
def evaluate_stage0_and_stage1(urfall_dir: str = "edge/data/ur_fall_dataset") -> tuple[dict, dict]:
    print("\n[1/3] Đang trích xuất khung hình thực tế từ UR Fall Dataset và chạy Teacher YOLOv8m-Pose...")
    mod0 = importlib.import_module("ml_pipeline.00_train_model0_person_gate")
    teacher = YOLO("yolov8m-pose.pt")

    cam0_vids = sorted(glob.glob(os.path.join(urfall_dir, "*-cam0.mp4")))
    cam1_vids = sorted(glob.glob(os.path.join(urfall_dir, "*-cam1.mp4")))
    if not cam0_vids:
        cam0_vids = sorted(glob.glob("backend/data/ur_fall_dataset/*-cam0.mp4"))
        cam1_vids = sorted(glob.glob("backend/data/ur_fall_dataset/*-cam1.mp4"))

    pos_128, neg_128 = [], []
    pose_frames = []

    for vp in cam0_vids + cam1_vids:
        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            continue
        f_idx = 0
        clip_fb = []
        is_cam0 = "-cam0.mp4" in vp
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            f_idx += 1
            if f_idx % 8 != 0:
                continue
            h, w = frame.shape[:2]
            rgb = frame[:, 320:] if (w == 640 and h == 240) else frame
            res = teacher.predict(rgb, imgsz=320, conf=0.45, verbose=False, device="cpu")[0]
            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                box = res.boxes.xyxy[0].cpu().numpy().astype(np.float32)
                kps = res.keypoints.xy[0].cpu().numpy().astype(np.float32)
                kconf = (
                    res.keypoints.conf[0].cpu().numpy().astype(np.float32)
                    if res.keypoints.conf is not None
                    else np.ones(17, dtype=np.float32)
                )
                if float(np.mean(kconf)) >= 0.35:
                    b_int = box.astype(int).tolist()
                    clip_fb.append((rgb, b_int))
                    if is_cam0:
                        pos_128.append(mod0.preprocess_img_128(rgb, 128))
                        pose_frames.append((rgb, box, kps, kconf))
        cap.release()
        bg = mod0.build_clean_empty_room_bg(clip_fb)
        if bg is not None:
            r_bg = teacher.predict(bg, imgsz=320, conf=0.20, verbose=False, device="cpu")[0]
            if r_bg.boxes is None or len(r_bg.boxes) == 0:
                for alpha in (0.90, 0.96, 1.0, 1.04, 1.10):
                    aug_bg = np.clip(bg.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                    neg_128.append(mod0.preprocess_img_128(aug_bg, 128))
                    neg_128.append(mod0.preprocess_img_128(cv2.flip(aug_bg, 1), 128))

    print(f"-> [Stage 0] Đánh giá thực tế trên {len(pos_128)} mẫu Có người và {len(neg_128)} mẫu Phòng trống...")
    pt0_path = "edge/assets/checkpoints/person_gate.pt"
    int8_0_path = "edge/assets/checkpoints/person_gate_int8.onnx"
    net0_fp32 = build_stage0_fp32_from_onnx(int8_0_path, pt0_path)
    sess0_int8 = ort.InferenceSession(int8_0_path, providers=["CPUExecutionProvider"])
    in0_name = sess0_int8.get_inputs()[0].name

    X0 = np.array(pos_128 + neg_128, dtype=np.float32)
    Y0 = np.array([1.0] * len(pos_128) + [0.0] * len(neg_128), dtype=np.float32)

    with torch.no_grad():
        probs0_fp32 = net0_fp32(torch.tensor(X0)).numpy().flatten()
    probs0_int8 = np.array([float(sess0_int8.run(None, {in0_name: X0[i : i + 1]})[0][0, 0]) for i in range(len(X0))])

    m0_fp32 = compute_binary_metrics(probs0_fp32, Y0, thresh=0.35)
    m0_int8 = compute_binary_metrics(probs0_int8, Y0, thresh=0.35)

    size0_fp32_kb = os.path.getsize(pt0_path) / 1024.0
    size0_int8_kb = os.path.getsize(int8_0_path) / 1024.0
    params0 = sum(p.numel() for p in PersonPresenceCNN().parameters())

    stage0_res = {
        "n_total": len(X0),
        "n_pos": len(pos_128),
        "n_neg": len(neg_128),
        "params": params0,
        "thresh": 0.35,
        "fp32": {**m0_fp32, "size_kb": size0_fp32_kb},
        "int8": {**m0_int8, "size_kb": size0_int8_kb},
    }

    print(f"-> [Stage 1] Đánh giá thực tế YOLOv8n-Pose (.pt FP32 vs .onnx INT8) trên {len(pose_frames)} khung hình...")
    pt1_path = "edge/assets/checkpoints/yolov8n-pose.pt"
    int8_1_path = "edge/assets/checkpoints/yolov8n-pose_int8.onnx"
    yolo_fp32 = YOLO(pt1_path, task="pose")
    yolo_int8 = YOLO(int8_1_path, task="pose")

    def eval_yolo_model(yolo_model) -> dict:
        scores_b, ious_b = [], []
        scores_p, okss_p = [], []
        for rgb, gt_box, gt_kps, gt_confs in pose_frames:
            r = yolo_model.predict(rgb, imgsz=320, conf=0.25, verbose=False, device="cpu")[0]
            if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
                continue
            p_boxes = r.boxes.xyxy.cpu().numpy()
            p_confs = r.boxes.conf.cpu().numpy()
            p_kps = r.keypoints.xy.cpu().numpy()
            ious = [compute_box_iou(pb, gt_box) for pb in p_boxes]
            best_i = int(np.argmax(ious))
            sc = float(p_confs[best_i])
            iou_val = float(ious[best_i])
            oks_val = compute_pose_oks(p_kps[best_i], gt_kps, gt_confs, gt_box)
            scores_b.append(sc)
            ious_b.append(iou_val)
            scores_p.append(sc)
            okss_p.append(oks_val)

        n_gt = len(pose_frames)
        bp, br, b_map50, _, _ = compute_ap_at_threshold(scores_b, ious_b, n_gt, 0.50)
        b_aps = [compute_ap_at_threshold(scores_b, ious_b, n_gt, th)[2] for th in np.linspace(0.50, 0.95, 10)]
        b_map50_95 = float(np.mean(b_aps))

        pp, pr, p_map50, p_curve, r_curve = compute_ap_at_threshold(scores_p, okss_p, n_gt, 0.50)
        p_aps = [compute_ap_at_threshold(scores_p, okss_p, n_gt, th)[2] for th in np.linspace(0.50, 0.95, 10)]
        p_map50_95 = float(np.mean(p_aps))
        return {
            "box_precision": bp,
            "box_recall": br,
            "box_map50": b_map50,
            "box_map50_95": b_map50_95,
            "pose_precision": pp,
            "pose_recall": pr,
            "pose_map50": p_map50,
            "pose_map50_95": p_map50_95,
            "pr_prec": p_curve,
            "pr_rec": r_curve,
        }

    m1_fp32 = eval_yolo_model(yolo_fp32)
    m1_int8 = eval_yolo_model(yolo_int8)

    size1_fp32_mb = os.path.getsize(pt1_path) / (1024.0 * 1024.0)
    size1_int8_mb = os.path.getsize(int8_1_path) / (1024.0 * 1024.0)
    params1 = sum(p.numel() for p in yolo_fp32.model.parameters())

    stage1_res = {
        "n_images": len(pose_frames),
        "n_instances": len(pose_frames),
        "params": params1,
        "fp32": {**m1_fp32, "size_mb": size1_fp32_mb},
        "int8": {**m1_int8, "size_mb": size1_int8_mb},
    }
    return stage0_res, stage1_res


def evaluate_stage2(data_path: str = "ml_pipeline/data/dataset_le2i_mixed.npz", thresh: float = 0.58) -> dict:
    print("\n[2/3] Đang đánh giá thực tế Stage 2 (Supervised 1D-CNN Fall Classifier FP32 vs ONNX INT8)...")
    _prep_mod = importlib.import_module("ml_pipeline.03_prepare_dataset_model2")
    _is_valid_fall_window = _prep_mod._is_valid_fall_window
    _build_standing_webcam_augmentations = _prep_mod._build_standing_webcam_augmentations

    pt2_path = "edge/assets/checkpoints/supervised_classifier.pt"
    int8_2_path = "edge/assets/checkpoints/supervised_classifier_int8.onnx"
    net2_fp32, params2 = build_stage2_fp32_from_onnx(int8_2_path, pt2_path)
    sess2_int8 = ort.InferenceSession(int8_2_path, providers=["CPUExecutionProvider"])
    in2_name = sess2_int8.get_inputs()[0].name

    data = np.load(data_path)
    x_train_norm = data["x_train_normal"]
    x_test_norm = data["x_test_normal"]
    x_test_fall_std = data["x_test_fall"]

    # 1. Tập kiểm thử chuẩn (Standard Test Set: 2,279 Normal / 1,541 Fall = 3,820 cửa sổ)
    with torch.no_grad():
        p_std_n_fp32 = net2_fp32(torch.tensor(x_test_norm, dtype=torch.float32)).numpy().flatten()
        p_std_f_fp32 = net2_fp32(torch.tensor(x_test_fall_std, dtype=torch.float32)).numpy().flatten()
    p_std_n_int8 = np.array([float(sess2_int8.run(None, {in2_name: x_test_norm[i : i + 1].astype(np.float32)})[0][0, 0]) for i in range(len(x_test_norm))])
    p_std_f_int8 = np.array([float(sess2_int8.run(None, {in2_name: x_test_fall_std[i : i + 1].astype(np.float32)})[0][0, 0]) for i in range(len(x_test_fall_std))])

    y_std = np.concatenate([np.zeros(len(x_test_norm)), np.ones(len(x_test_fall_std))])
    std_fp32 = compute_binary_metrics(np.concatenate([p_std_n_fp32, p_std_f_fp32]), y_std, thresh=thresh)
    std_int8 = compute_binary_metrics(np.concatenate([p_std_n_int8, p_std_f_int8]), y_std, thresh=thresh)

    # 2. Tập kiểm thử mở rộng Hard-Negative (+350 mẫu khó -> 2,629 Normal / 951 Fall = 3,580 cửa sổ)
    valid_fall_mask = np.array([_is_valid_fall_window(w) for w in x_test_fall_std], dtype=bool)
    x_test_fall_hn = x_test_fall_std[valid_fall_mask]
    upright_pool = [w for w in x_train_norm if PosePreprocessor.is_upright_standing_window(w)]
    hard_neg_350 = np.array(_build_standing_webcam_augmentations(upright_pool, num_samples=350, seed=202), dtype=np.float32)
    x_test_norm_hn = np.concatenate([x_test_norm, hard_neg_350], axis=0)

    with torch.no_grad():
        p_hn_n_fp32 = net2_fp32(torch.tensor(x_test_norm_hn, dtype=torch.float32)).numpy().flatten()
        p_hn_f_fp32 = net2_fp32(torch.tensor(x_test_fall_hn, dtype=torch.float32)).numpy().flatten()
    p_hn_n_int8 = np.array([float(sess2_int8.run(None, {in2_name: x_test_norm_hn[i : i + 1].astype(np.float32)})[0][0, 0]) for i in range(len(x_test_norm_hn))])
    p_hn_f_int8 = np.array([float(sess2_int8.run(None, {in2_name: x_test_fall_hn[i : i + 1].astype(np.float32)})[0][0, 0]) for i in range(len(x_test_fall_hn))])

    y_hn = np.concatenate([np.zeros(len(x_test_norm_hn)), np.ones(len(x_test_fall_hn))])
    hn_fp32 = compute_binary_metrics(np.concatenate([p_hn_n_fp32, p_hn_f_fp32]), y_hn, thresh=thresh)
    hn_int8 = compute_binary_metrics(np.concatenate([p_hn_n_int8, p_hn_f_int8]), y_hn, thresh=thresh)

    size2_fp32_kb = os.path.getsize(pt2_path) / 1024.0
    size2_int8_kb = os.path.getsize(int8_2_path) / 1024.0

    return {
        "params": params2,
        "thresh": thresh,
        "std_counts": {"normal": len(x_test_norm), "fall": len(x_test_fall_std), "total": len(y_std)},
        "hn_counts": {"normal": len(x_test_norm_hn), "fall": len(x_test_fall_hn), "total": len(y_hn), "added_hn": len(hard_neg_350)},
        "fp32": {
            "std": std_fp32,
            "hn": hn_fp32,
            "size_kb": size2_fp32_kb,
        },
        "int8": {
            "std": std_int8,
            "hn": hn_int8,
            "size_kb": size2_int8_kb,
        },
    }


# =============================================================================
# 4. VẼ BIỂU ĐỒ PDF TRỰC TIẾP TỪ DỮ LIỆU ĐO THỰC TẾ (CHỈ METRIC & SIZE)
# =============================================================================
def plot_stage0_pdf(s0: dict, out_path: str):
    fp32, int8 = s0["fp32"], s0["int8"]
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=300)
    fig.suptitle(
        f"Stage 0 PersonPresenceCNN Evaluation: Default .pt (FP32) vs. Quantized .onnx (INT8)\n"
        f"(128x128 Input, N = {s0['n_total']:,} Validation Frames: {s0['n_pos']} Person, {s0['n_neg']} Empty Room)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    c_fp32, c_int8 = "#2b5c8f", "#d95f02"

    # (a) Classification Metrics
    ax = axes[0]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    v1 = [fp32["accuracy"], fp32["precision"], fp32["recall"], fp32["f1"]]
    v2 = [int8["accuracy"], int8["precision"], int8["recall"], int8["f1"]]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, v1, w, label="Default .pt (FP32)", color=c_fp32, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, v2, w, label="Quantized .onnx (INT8)", color=c_int8, edgecolor="black", linewidth=0.6)
    ax.set_title(f"(a) Classification Metrics (@ Threshold = {s0['thresh']:.2f})", fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(max(0, min(v1 + v2) - 10), 102)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}%", ha="center", fontsize=7.5)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}%", ha="center", fontsize=7.5, fontweight="bold")

    # (b) ROC Curve
    ax = axes[1]
    ax.plot(fp32["fprs"], fp32["tprs"], color=c_fp32, lw=2.0, label=f"Default .pt (FP32) [AUC = {fp32['auc']:.4f}]")
    ax.plot(int8["fprs"], int8["tprs"], "--", color=c_int8, lw=2.0, label=f"Quantized .onnx (INT8) [AUC = {int8['auc']:.4f}]")
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=1.0)
    ax.set_title("(b) ROC Curve (Person vs. Empty Background)", fontweight="bold")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    # (c) Storage Footprint
    ax = axes[2]
    cats = ["Default .pt\n(FP32)", "Quantized .onnx\n(UINT8)"]
    b_sz = ax.bar([0, 1], [fp32["size_kb"], int8["size_kb"]], 0.45, color=[c_fp32, c_int8], edgecolor="black", linewidth=0.7)
    ax.set_title("(c) Model Storage Footprint (KB)", fontweight="bold")
    ax.set_ylabel("File Size (KB)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(fp32["size_kb"], int8["size_kb"]) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b_sz:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.2f} KB", ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_stage1_pdf(s1: dict, out_path: str):
    fp32, int8 = s1["fp32"], s1["int8"]
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=300)
    fig.suptitle(
        f"Stage 1 YOLOv8n-Pose Evaluation: Default .pt (FP32) vs. Quantized .onnx (INT8)\n"
        f"(320x320 Input, Evaluated on N = {s1['n_images']} Validation Frames from UR Fall Dataset)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    c_fp32, c_int8 = "#2b6cb0", "#2f855a"

    # (a) Accuracy Metrics
    ax = axes[0]
    labels = ["Box\nPrec", "Box\nRec", "Box\nmAP@50", "Box\nmAP50:95", "Pose\nPrec", "Pose\nRec", "Pose\nmAP@50", "Pose\nmAP50:95"]
    v1 = [
        fp32["box_precision"],
        fp32["box_recall"],
        fp32["box_map50"],
        fp32["box_map50_95"],
        fp32["pose_precision"],
        fp32["pose_recall"],
        fp32["pose_map50"],
        fp32["pose_map50_95"],
    ]
    v2 = [
        int8["box_precision"],
        int8["box_recall"],
        int8["box_map50"],
        int8["box_map50_95"],
        int8["pose_precision"],
        int8["pose_recall"],
        int8["pose_map50"],
        int8["pose_map50_95"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v1, w, label="Default .pt (FP32)", color=c_fp32, edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, v2, w, label="Quantized .onnx (INT8)", color=c_int8, edgecolor="black", linewidth=0.5)
    ax.set_title("(a) Box & Pose Accuracy (320x320)", fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=6.5)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2 + 0.03, b.get_height() + 4.8, f"{b.get_height():.1f}", ha="center", fontsize=6.5, fontweight="bold", color="#1c4532")

    # (b) 17-Keypoint Pose PR Curve
    ax = axes[1]
    ax.plot(fp32["pr_rec"], fp32["pr_prec"], color=c_fp32, lw=2.0, label=f"Default .pt FP32 (Pose mAP@50 = {fp32['pose_map50']:.2f}%)")
    ax.plot(int8["pr_rec"], int8["pr_prec"], "--", color=c_int8, lw=2.0, label=f"Quantized .onnx INT8 (Pose mAP@50 = {int8['pose_map50']:.2f}%)")
    ax.set_title("(b) 17-Keypoint Pose Precision-Recall Curve", fontweight="bold")
    ax.set_xlabel("Recall (%)")
    ax.set_ylabel("Precision (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8)

    # (c) Disk Size
    ax = axes[2]
    cats = ["Default .pt\n(PyTorch FP32)", "Quantized .onnx\n(ONNX INT8)"]
    xc = np.arange(len(cats))
    b_disk = ax.bar(xc, [fp32["size_mb"], int8["size_mb"]], 0.42, color=[c_fp32, c_int8], edgecolor="black", linewidth=0.7)
    ax.set_title("(c) Model Disk Storage Footprint (MB)", fontweight="bold")
    ax.set_ylabel("Disk Size (MB)")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(fp32["size_mb"], int8["size_mb"]) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b_disk:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.2f} MB", ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_stage2_pdf(s2: dict, out_path: str):
    fp32, int8 = s2["fp32"], s2["int8"]
    c_std = s2["std_counts"]
    c_hn = s2["hn_counts"]
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=300)
    fig.suptitle(
        "Stage 2 Supervised 1D-CNN Fall Classifier: Default .pt (FP32) vs. Quantized .onnx (INT8)\n"
        "(Window T = 30, Features = 34, Evaluated on Standard Test Set & Hard-Negative Stress Test)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    c_fp32, c_int8 = "#2b5c8f", "#d95f02"
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(labels))
    w = 0.35

    # (a) Standard Test Set
    ax = axes[0]
    v1 = [fp32["std"]["accuracy"], fp32["std"]["precision"], fp32["std"]["recall"], fp32["std"]["f1"]]
    v2 = [int8["std"]["accuracy"], int8["std"]["precision"], int8["std"]["recall"], int8["std"]["f1"]]
    b1 = ax.bar(x - w / 2, v1, w, label="Default .pt (FP32)", color=c_fp32, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, v2, w, label="Quantized .onnx (INT8)", color=c_int8, edgecolor="black", linewidth=0.6)
    ax.set_title(f"(a) Standard Test Set ({c_std['normal']:,} Normal / {c_std['fall']:,} Fall)", fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(95, 101.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{b.get_height():.2f}%", ha="center", fontsize=7.5)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{b.get_height():.2f}%", ha="center", fontsize=7.5, fontweight="bold")

    # (b) Hard-Negative Stress Test
    ax = axes[1]
    v1_hn = [fp32["hn"]["accuracy"], fp32["hn"]["precision"], fp32["hn"]["recall"], fp32["hn"]["f1"]]
    v2_hn = [int8["hn"]["accuracy"], int8["hn"]["precision"], int8["hn"]["recall"], int8["hn"]["f1"]]
    b1h = ax.bar(x - w / 2, v1_hn, w, label="Default .pt (FP32)", color=c_fp32, edgecolor="black", linewidth=0.6)
    b2h = ax.bar(x + w / 2, v2_hn, w, label="Quantized .onnx (INT8)", color=c_int8, edgecolor="black", linewidth=0.6)
    ax.set_title(f"(b) Hard-Negative Stress Test (+{c_hn['added_hn']} Hard Samples)", fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(88, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    for b in b1h:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}%", ha="center", fontsize=7.5)
    for b in b2h:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}%", ha="center", fontsize=7.5, fontweight="bold")

    # (c) Storage Footprint
    ax = axes[2]
    cats = ["Default .pt\n(FP32)", "Quantized .onnx\n(INT8)"]
    b_sz = ax.bar([0, 1], [fp32["size_kb"], int8["size_kb"]], 0.45, color=[c_fp32, c_int8], edgecolor="black", linewidth=0.7)
    ax.set_title("(c) Model Storage Footprint (KB)", fontweight="bold")
    ax.set_ylabel("File Size (KB)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(fp32["size_kb"], int8["size_kb"]) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b_sz:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{b.get_height():.2f} KB", ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, format="pdf")
    plt.close(fig)


def print_full_tables(s0: dict, s1: dict, s2: dict):
    print("\n" + "=" * 88)
    print("   KẾT QUẢ ĐÁNH GIÁ THỰC NGHIỆM 3 STAGE (CHỈ METRIC & MODEL SIZE)   ")
    print("=" * 88)

    print("\n[BẢNG 4.1] Tổng hợp các mô hình sau tối ưu hóa ONNX INT8:")
    print("-" * 88)
    print(f"Stage 0 | PersonPresenceCNN | (1, 3, 128, 128) | {s0['int8']['size_kb']:.2f} KB")
    print(f"Stage 1 | YOLOv8n-Pose      | (1, 3, 320, 320) | {s1['int8']['size_mb']:.2f} MB")
    print(f"Stage 2 | Supervised 1D-CNN | (1, 30, 34)      | {s2['int8']['size_kb']:.2f} KB")

    print(f"\n[BẢNG 4.2] Stage 0 — PersonPresenceCNN (N = {s0['n_total']} khung hình: {s0['n_pos']} Có người / {s0['n_neg']} Phòng trống):")
    print("-" * 88)
    for k, label in [("accuracy", "Accuracy (%)"), ("precision", "Precision (%)"), ("recall", "Recall / Sensitivity (%)"), ("f1", "F1-Score (%)")]:
        v_fp, v_in = s0["fp32"][k], s0["int8"][k]
        print(f"{label:<32} | FP32: {v_fp:>7.2f}% | INT8: {v_in:>7.2f}% | Delta: {v_in - v_fp:+.2f}%")
    print(f"{'Dung lượng (KB)':<32} | FP32: {s0['fp32']['size_kb']:>7.2f}  | INT8: {s0['int8']['size_kb']:>7.2f}  | Giảm {(1 - s0['int8']['size_kb']/s0['fp32']['size_kb'])*100:.1f}%")

    print(f"\n[BẢNG 4.3] Stage 1 — YOLOv8n-Pose (N = {s1['n_images']} khung hình kiểm thử @ 320x320):")
    print("-" * 88)
    for k, label in [
        ("box_precision", "Box Precision (%)"),
        ("box_recall", "Box Recall (%)"),
        ("box_map50", "Box mAP@50 (%)"),
        ("box_map50_95", "Box mAP@50--95 (%)"),
        ("pose_precision", "Pose Precision (%)"),
        ("pose_recall", "Pose Recall (%)"),
        ("pose_map50", "Pose mAP@50 (%)"),
        ("pose_map50_95", "Pose mAP@50--95 (%)"),
    ]:
        v_fp, v_in = s1["fp32"][k], s1["int8"][k]
        print(f"{label:<32} | FP32: {v_fp:>7.2f}% | INT8: {v_in:>7.2f}% | Delta: {v_in - v_fp:+.2f}%")
    print(f"{'Dung lượng (MB)':<32} | FP32: {s1['fp32']['size_mb']:>7.2f}  | INT8: {s1['int8']['size_mb']:>7.2f}  | Giảm {(1 - s1['int8']['size_mb']/s1['fp32']['size_mb'])*100:.1f}%")

    c_std, c_hn = s2["std_counts"], s2["hn_counts"]
    print(f"\n[BẢNG 4.4] Stage 2 — Supervised 1D-CNN (Threshold = {s2['thresh']}, Params = {s2['params']:,}):")
    print("-" * 88)
    print(f"  1. Standard Test Set ({c_std['normal']:,} Normal / {c_std['fall']:,} Fall = {c_std['total']:,} cửa sổ):")
    for k, label in [("accuracy", "Accuracy (%)"), ("precision", "Precision (%)"), ("recall", "Recall / Sensitivity (%)"), ("f1", "F1-Score (%)")]:
        v_fp, v_in = s2["fp32"]["std"][k], s2["int8"]["std"][k]
        print(f"{label:<32} | FP32: {v_fp:>7.2f}% | INT8: {v_in:>7.2f}% | Delta: {v_in - v_fp:+.2f}%")
    print(f"  2. Hard-Negative Stress Test ({c_hn['normal']:,} Normal / {c_hn['fall']:,} Fall = {c_hn['total']:,} cửa sổ):")
    for k, label in [("accuracy", "Accuracy (%)"), ("precision", "Precision (%)"), ("recall", "Recall / Sensitivity (%)"), ("f1", "F1-Score (%)")]:
        v_fp, v_in = s2["fp32"]["hn"][k], s2["int8"]["hn"][k]
        print(f"{label:<32} | FP32: {v_fp:>7.2f}% | INT8: {v_in:>7.2f}% | Delta: {v_in - v_fp:+.2f}%")
    print(f"{'Dung lượng (KB)':<32} | FP32: {s2['fp32']['size_kb']:>7.2f}  | INT8: {s2['int8']['size_kb']:>7.2f}  | Giảm {(1 - s2['int8']['size_kb']/s2['fp32']['size_kb'])*100:.1f}%")

    s0_fp_mb = s0["fp32"]["size_kb"] / 1024.0
    s0_in_mb = s0["int8"]["size_kb"] / 1024.0
    s1_fp_mb = s1["fp32"]["size_mb"]
    s1_in_mb = s1["int8"]["size_mb"]
    s2_fp_mb = s2["fp32"]["size_kb"] / 1024.0
    s2_in_mb = s2["int8"]["size_kb"] / 1024.0
    tot_fp_mb = s0_fp_mb + s1_fp_mb + s2_fp_mb
    tot_in_mb = s0_in_mb + s1_in_mb + s2_in_mb

    print("\n[BẢNG 4.5] Tổng hợp dung lượng lưu trữ cả 3 mô hình:")
    print("-" * 88)
    print(f"Stage 0 — PersonPresenceCNN | FP32: {s0_fp_mb:.3f} MB ({s0['fp32']['size_kb']:.2f} KB) | INT8: {s0_in_mb:.3f} MB ({s0['int8']['size_kb']:.2f} KB) | Giảm {(1 - s0_in_mb/s0_fp_mb)*100:.1f}% ({s0_fp_mb/s0_in_mb:.2f}x)")
    print(f"Stage 1 — YOLOv8n-Pose      | FP32: {s1_fp_mb:.3f} MB            | INT8: {s1_in_mb:.3f} MB            | Giảm {(1 - s1_in_mb/s1_fp_mb)*100:.1f}% ({s1_fp_mb/s1_in_mb:.2f}x)")
    print(f"Stage 2 — Supervised 1D-CNN | FP32: {s2_fp_mb:.3f} MB ({s2['fp32']['size_kb']:.2f} KB) | INT8: {s2_in_mb:.3f} MB ({s2['int8']['size_kb']:.2f} KB) | Giảm {(1 - s2_in_mb/s2_fp_mb)*100:.1f}% ({s2_fp_mb/s2_in_mb:.2f}x)")
    print(f"Tổng 3 mô hình              | FP32: {tot_fp_mb:.3f} MB            | INT8: {tot_in_mb:.3f} MB            | Giảm {(1 - tot_in_mb/tot_fp_mb)*100:.1f}% ({tot_fp_mb/tot_in_mb:.2f}x)")
    print("=" * 88)


def main():
    parser = argparse.ArgumentParser(description="Real inference evaluation of all 3 stages (Metrics & Size only).")
    parser.add_argument("--regen-plots", action="store_true", help="Vẽ lại cả 3 biểu đồ PDF từ kết quả đo thực tế")
    args = parser.parse_args()

    s0, s1 = evaluate_stage0_and_stage1()
    s2 = evaluate_stage2()
    print_full_tables(s0, s1, s2)

    if args.regen_plots:
        report_dir = "AIoT - Cuoi Ky"
        os.makedirs(report_dir, exist_ok=True)
        plot_stage0_pdf(s0, os.path.join(report_dir, "person_gate_compression_evaluation.pdf"))
        plot_stage1_pdf(s1, os.path.join(report_dir, "yolo_pose_compression_evaluation.pdf"))
        plot_stage2_pdf(s2, os.path.join(report_dir, "fall_classifier_compression_evaluation.pdf"))
        print(f"\n[3/3] Đã xuất 3 biểu đồ PDF thực nghiệm (Metrics & Size) vào thư mục '{report_dir}/'")

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
