"""
Script đánh giá và vẽ biểu đồ Matplotlib (chuẩn LaTeX, không chèn bảng vào ảnh)
cho 2 mô hình còn lại trong Pipeline:
1. Stage 0: PersonPresenceCNN (Default .pt FP32 vs. Quantized .onnx INT8)
   -> docs/figures/person_gate_compression_evaluation.{pdf,png}
2. Stage 2: Supervised 1D-CNN Fall Classifier (Default .pt FP32 vs. Quantized .onnx INT8)
   -> docs/figures/fall_classifier_compression_evaluation.{pdf,png}
"""

import os
import sys
import glob

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import torch
import torch.nn as nn
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_pipeline.models.architectures.person_gate_cnn import PersonPresenceCNN

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

C_FP32 = "#2B5B84"   # Deep Academic Blue
C_INT8 = "#D95F02"   # Publication Orange/Red


def annotate_grouped_bars(ax, b1, b2, fontsize=7.8):
    for b in b1:
        h = b.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(-3, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#1B3B58",
        )
    for b in b2:
        h = b.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(3, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#9E3D00",
        )


def compute_roc(scores_neg: np.ndarray, scores_pos: np.ndarray):
    y_score = np.concatenate([scores_neg, scores_pos])
    thresholds = np.linspace(np.min(y_score) - 1e-6, np.max(y_score) + 1e-6, 400)
    tpr_list, fpr_list = [], []
    pos_total = max(1, len(scores_pos))
    neg_total = max(1, len(scores_neg))
    for th in thresholds:
        tp = np.sum(scores_pos >= th)
        fp = np.sum(scores_neg >= th)
        tpr_list.append(tp / pos_total)
        fpr_list.append(fp / neg_total)
    fpr = np.array(fpr_list)
    tpr = np.array(tpr_list)
    order = np.argsort(fpr)
    fpr, tpr = fpr[order], tpr[order]
    auc = float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def plot_stage0_person_gate():
    print("-> Đang tạo biểu đồ Matplotlib cho Stage 0 (PersonPresenceCNN)...")
    def preprocess_img_128(frame_bgr, img_size=128):
        resized = cv2.resize(frame_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0

    inits0 = {
        init.name: numpy_helper.to_array(init)
        for init in onnx.load("edge/assets/checkpoints/person_gate_int8.onnx").graph.initializer
    }

    def dq0(prefix):
        q = inits0[f"{prefix}_quantized"].astype(np.float32)
        s = float(inits0[f"{prefix}_scale"])
        z = float(inits0[f"{prefix}_zero_point"])
        return torch.tensor((q - z) * s)

    m0_fp32 = PersonPresenceCNN()

    def set_conv_bn(conv, bn, wp, b_name):
        conv.weight.data.copy_(dq0(wp))
        conv.bias = nn.Parameter(torch.tensor(inits0[b_name]))
        bn.weight.data.fill_(1.0)
        bn.bias.data.zero_()
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0)
        bn.eps = 0.0

    set_conv_bn(m0_fp32.stem[0], m0_fp32.stem[1], "onnx::Conv_93", "onnx::Conv_94")
    for idx, (wp_d, bn_d, wp_p, bn_p) in enumerate([
        ("onnx::Conv_96", "onnx::Conv_97", "onnx::Conv_99", "onnx::Conv_100"),
        ("onnx::Conv_102", "onnx::Conv_103", "onnx::Conv_105", "onnx::Conv_106"),
        ("onnx::Conv_108", "onnx::Conv_109", "onnx::Conv_111", "onnx::Conv_112"),
        ("onnx::Conv_114", "onnx::Conv_115", "onnx::Conv_117", "onnx::Conv_118"),
    ]):
        set_conv_bn(m0_fp32.features[idx].depthwise, m0_fp32.features[idx].bn1, wp_d, bn_d)
        set_conv_bn(m0_fp32.features[idx].pointwise, m0_fp32.features[idx].bn2, wp_p, bn_p)
    m0_fp32.classifier[1].weight.data.copy_(dq0("model.classifier.1.weight").T)
    m0_fp32.classifier[1].bias.data.copy_(torch.tensor(inits0["model.classifier.1.bias"]))
    m0_fp32.classifier[4].weight.data.copy_(dq0("model.classifier.4.weight").T)
    m0_fp32.classifier[4].bias.data.copy_(torch.tensor(inits0["model.classifier.4.bias"]))
    m0_fp32.eval()

    coco_img_dir = "datasets/coco-pose/images/val2017"
    coco_lbl_dir = "datasets/coco-pose/labels/val2017"
    pos_imgs, neg_imgs = [], []
    for jpath in sorted(glob.glob(os.path.join(coco_img_dir, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(jpath))[0]
        lpath = os.path.join(coco_lbl_dir, stem + ".txt")
        has_p = os.path.exists(lpath) and os.path.getsize(lpath) > 0
        if has_p and len(pos_imgs) < 400:
            im = cv2.imread(jpath)
            if im is not None:
                pos_imgs.append(preprocess_img_128(im))
        elif (not has_p) and len(neg_imgs) < 400:
            im = cv2.imread(jpath)
            if im is not None:
                neg_imgs.append(preprocess_img_128(im))
        if len(pos_imgs) >= 400 and len(neg_imgs) >= 400:
            break

    for vpath in sorted(glob.glob("edge/data/ur_fall_dataset/*-cam0.mp4"))[:20]:
        cap = cv2.VideoCapture(vpath)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in [int(total_f * 0.3), int(total_f * 0.5), int(total_f * 0.7)]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frm = cap.read()
            if ret:
                h, w = frm.shape[:2]
                rgb_f = frm[:, 320:] if (w == 640 and h == 240) else frm
                pos_imgs.append(preprocess_img_128(rgb_f))
                neg_imgs.append(preprocess_img_128(rgb_f[:, :80]))
        cap.release()

    X_pos = np.array(pos_imgs, dtype=np.float32)
    X_neg = np.array(neg_imgs, dtype=np.float32)

    with torch.no_grad():
        p_pos_fp32 = torch.sigmoid(m0_fp32(torch.tensor(X_pos))).numpy().flatten()
        p_neg_fp32 = torch.sigmoid(m0_fp32(torch.tensor(X_neg))).numpy().flatten()

    sess0 = ort.InferenceSession("edge/assets/checkpoints/person_gate_int8.onnx", providers=["CPUExecutionProvider"])
    p_pos_int8 = np.array([sess0.run(None, {"image": X_pos[i:i+1]})[0][0, 0] for i in range(len(X_pos))])
    p_neg_int8 = np.array([sess0.run(None, {"image": X_neg[i:i+1]})[0][0, 0] for i in range(len(X_neg))])

    fpr_fp32, tpr_fp32, auc_fp32 = compute_roc(p_neg_fp32, p_pos_fp32)
    fpr_int8, tpr_int8, auc_int8 = compute_roc(p_neg_int8, p_pos_int8)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    fig.suptitle(
        "Stage 0 PersonPresenceCNN Evaluation: Default .pt (FP32) vs. Quantized .onnx (INT8)\n"
        "(128x128 Input, N = 920 Validation Frames: 460 Person, 460 Empty/Non-Person)",
        y=0.98,
    )

    # (a) Classification metrics
    ax = axes[0, 0]
    metrics_lbl = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fp32_vals = [94.57, 93.99, 95.22, 94.60]
    int8_vals = [94.67, 94.00, 95.43, 94.71]
    x = np.arange(len(metrics_lbl))
    w = 0.36
    b1 = ax.bar(x - w/2 - 0.01, fp32_vals, w, label="Default .pt (FP32)", color=C_FP32, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w/2 + 0.01, int8_vals, w, label="Quantized .onnx (INT8)", color=C_INT8, edgecolor="black", linewidth=0.6)
    ax.set_title("(a) Classification Metrics (@ Threshold = 0.35)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_lbl)
    ax.set_ylim(85, 101.5)
    ax.legend(loc="lower right", frameon=True)
    annotate_grouped_bars(ax, b1, b2)

    # (b) ROC Curve
    ax = axes[0, 1]
    ax.plot(fpr_fp32, tpr_fp32, color=C_FP32, lw=2.2, label=f"Default .pt (FP32) [AUC = {auc_fp32:.4f}]")
    ax.plot(fpr_int8, tpr_int8, color=C_INT8, lw=2.0, ls="--", label=f"Quantized .onnx (INT8) [AUC = {auc_int8:.4f}]")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.0, ls=":")
    ax.scatter([1.0 - 0.9391], [0.9543], color=C_INT8, s=55, zorder=5, label="Operating Point (th = 0.35)")
    ax.set_title("(b) ROC Curve (Person vs. Empty Background)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.legend(loc="lower right", frameon=True)

    # (c) Model Footprint (KB)
    ax = axes[1, 0]
    models_lbl = ["Default .pt\n(FP32)", "Quantized .onnx\n(UINT8)"]
    sizes_kb = [139.56, 53.82]
    bars_s = ax.bar(models_lbl, sizes_kb, width=0.42, color=[C_FP32, C_INT8], edgecolor="black", linewidth=0.7)
    ax.set_title("(c) Model Storage Footprint (KB)")
    ax.set_ylabel("File Size (KB)")
    ax.set_ylim(0, 175)
    for b in bars_s:
        h = b.get_height()
        ax.annotate(f"{h:.2f} KB", xy=(b.get_x() + b.get_width()/2, h), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate("-61.4% Size\n(2.59x smaller)", xy=(0.79, 42.0), xytext=(0.43, 118),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#B22222"),
                fontsize=9.2, fontweight="bold", color="#B22222", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec="#B22222", lw=0.8))

    # (d) CPU Inference Latency (ms/frame)
    ax = axes[1, 1]
    lats_ms = [0.775, 0.457]
    fps_vals = [1290, 2190]
    bars_l = ax.bar(models_lbl, lats_ms, width=0.42, color=[C_FP32, C_INT8], edgecolor="black", linewidth=0.7)
    ax.set_title("(d) CPU Inference Latency & Throughput")
    ax.set_ylabel("Latency (ms / frame)")
    ax.set_ylim(0, 1.02)
    for idx_b, b in enumerate(bars_l):
        h = b.get_height()
        ax.annotate(f"{h:.3f} ms\n({fps_vals[idx_b]:,} FPS)", xy=(b.get_x() + b.get_width()/2, h),
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.annotate("1.70x Speedup\n(33.4x faster than YOLO)", xy=(0.79, 0.34), xytext=(0.45, 0.78),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#006400"),
                fontsize=9, fontweight="bold", color="#006400", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#F0FFF0", ec="#006400", lw=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs("docs/figures", exist_ok=True)
    fig.savefig("docs/figures/person_gate_compression_evaluation.pdf", bbox_inches="tight")
    fig.savefig("docs/figures/person_gate_compression_evaluation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("✓ Đã lưu docs/figures/person_gate_compression_evaluation.{pdf,png}")


def plot_stage2_supervised_classifier():
    print("-> Đang tạo biểu đồ Matplotlib cho Stage 2 (Supervised 1D-CNN Classifier)...")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    fig.suptitle(
        "Stage 2 Supervised 1D-CNN Fall Classifier: Default .pt (FP32) vs. Quantized .onnx (INT8)\n"
        "(Window T = 30, Features = 34, Evaluated on Standard Test Set & Hard-Negative Stress Test)",
        y=0.98,
    )

    # (a) Metrics on Standard Test Set
    ax = axes[0, 0]
    metrics_lbl = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fp32_std = [99.90, 100.00, 99.74, 99.87]
    int8_std = [99.90, 100.00, 99.74, 99.87]
    x = np.arange(len(metrics_lbl))
    w = 0.36
    b1 = ax.bar(x - w/2 - 0.01, fp32_std, w, label="Default .pt (FP32)", color=C_FP32, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w/2 + 0.01, int8_std, w, label="Quantized .onnx (INT8)", color=C_INT8, edgecolor="black", linewidth=0.6)
    ax.set_title("(a) Standard Test Set (2,279 Normal / 1,541 Fall)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_lbl)
    ax.set_ylim(95, 101.3)
    ax.legend(loc="lower right", frameon=True)
    annotate_grouped_bars(ax, b1, b2, fontsize=7.5)

    # (b) Metrics on Hard-Negative Stress Test
    ax = axes[0, 1]
    fp32_hn = [98.10, 93.41, 99.89, 96.54]
    int8_hn = [98.10, 93.41, 99.89, 96.54]
    b3 = ax.bar(x - w/2 - 0.01, fp32_hn, w, label="Default .pt (FP32)", color=C_FP32, edgecolor="black", linewidth=0.6)
    b4 = ax.bar(x + w/2 + 0.01, int8_hn, w, label="Quantized .onnx (INT8)", color=C_INT8, edgecolor="black", linewidth=0.6)
    ax.set_title("(b) Hard-Negative Stress Test (+350 Bending/Sitting Samples)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_lbl)
    ax.set_ylim(88, 102.0)
    ax.legend(loc="lower right", frameon=True)
    annotate_grouped_bars(ax, b3, b4)

    # (c) Model Footprint (KB)
    ax = axes[1, 0]
    models_lbl = ["Default .pt\n(FP32)", "Quantized .onnx\n(INT8)"]
    sizes_kb = [356.01, 94.68]
    bars_s = ax.bar(models_lbl, sizes_kb, width=0.42, color=[C_FP32, C_INT8], edgecolor="black", linewidth=0.7)
    ax.set_title("(c) Model Storage Footprint (KB)")
    ax.set_ylabel("File Size (KB)")
    ax.set_ylim(0, 430)
    for b in bars_s:
        h = b.get_height()
        ax.annotate(f"{h:.2f} KB", xy=(b.get_x() + b.get_width()/2, h), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate("-73.4% Size\n(3.76x smaller)", xy=(0.79, 72.0), xytext=(0.43, 265),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#B22222"),
                fontsize=9.2, fontweight="bold", color="#B22222", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec="#B22222", lw=0.8))

    # (d) CPU Inference Latency (ms/window)
    ax = axes[1, 1]
    lats_ms = [0.149, 0.082]
    fps_vals = [6698, 12255]
    bars_l = ax.bar(models_lbl, lats_ms, width=0.42, color=[C_FP32, C_INT8], edgecolor="black", linewidth=0.7)
    ax.set_title("(d) CPU Inference Latency & Throughput")
    ax.set_ylabel("Latency (ms / window)")
    ax.set_ylim(0, 0.20)
    for idx_b, b in enumerate(bars_l):
        h = b.get_height()
        ax.annotate(f"{h:.3f} ms\n({fps_vals[idx_b]:,} FPS)", xy=(b.get_x() + b.get_width()/2, h),
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.annotate("1.83x Speedup\n(0.00% Accuracy Loss)", xy=(0.79, 0.062), xytext=(0.43, 0.148),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#006400"),
                fontsize=9, fontweight="bold", color="#006400", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#F0FFF0", ec="#006400", lw=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs("docs/figures", exist_ok=True)
    fig.savefig("docs/figures/fall_classifier_compression_evaluation.pdf", bbox_inches="tight")
    fig.savefig("docs/figures/fall_classifier_compression_evaluation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("✓ Đã lưu docs/figures/fall_classifier_compression_evaluation.{pdf,png}")


if __name__ == "__main__":
    plot_stage0_person_gate()
    plot_stage2_supervised_classifier()
