"""
Pipeline Step 5 (Alternative): Huấn luyện Supervised 1D-CNN Binary Classifier cho Model 2
Thay vì dùng Anomaly AutoEncoder, chúng ta dùng học có giám sát (Supervised Learning)
vì tập dữ liệu Le2i + URFD hiện đã có đủ hàng ngàn mẫu Fall và Normal.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

# =============================================================================
# MÔ HÌNH PHÂN LOẠI 1D-CNN ĐỘNG HỌC (POSITION + VELOCITY + ACCELERATION)
# =============================================================================
class SupervisedFallClassifier(nn.Module):
    def __init__(self, seq_len=30, num_features=34):
        super().__init__()
        # Kết hợp [Position (34), Velocity (34), Acceleration (34)] -> 102 kênh đầu vào
        in_channels = num_features * 3
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)  # Length: 30 -> 15

        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)  # Length: 15 -> 7

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 7, 64)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.35)
        self.fc_out = nn.Linear(64, 1)  # Output: Logit của nhãn Fall (1)

    def forward(self, x):
        # x: (B, 30, 34)
        zero_pad = x[:, :1, :] * 0.0
        vel = torch.cat([zero_pad, x[:, 1:, :] - x[:, :-1, :]], dim=1)
        acc = torch.cat([zero_pad, vel[:, 1:, :] - vel[:, :-1, :]], dim=1)
        feats = torch.cat([x, vel * 3.0, acc * 3.0], dim=2)  # (B, 30, 102)

        h = feats.permute(0, 2, 1)  # (B, 102, 30)
        h = self.pool1(self.relu1(self.bn1(self.conv1(h))))
        h = self.pool2(self.relu2(self.bn2(self.conv2(h))))
        h = h.reshape(-1, 128 * 7)
        h = self.dropout(self.relu3(self.fc1(h)))
        out = self.fc_out(h)
        return out  # Trả về logit, dùng BCEWithLogitsLoss


class ONNXExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x))


def run_supervised_pipeline(data_path="ml_pipeline/data/dataset_le2i_mixed.npz", epochs=40, batch_size=64):
    print("==========================================================================")
    print("   HUẤN LUYỆN SUPERVISED 1D-CNN BINARY CLASSIFIER (MÔ HÌNH ĐỘNG HỌC MỚI)  ")
    print("==========================================================================\n")

    import importlib
    from edge.engine.preprocessor import PosePreprocessor
    _prep_mod = importlib.import_module("ml_pipeline.03_prepare_dataset_model2")
    _is_valid_fall_window = _prep_mod._is_valid_fall_window
    _build_standing_webcam_augmentations = _prep_mod._build_standing_webcam_augmentations
    _flip_window_34 = _prep_mod._flip_window_34

    if not os.path.exists(data_path) and os.path.exists("backend/data/dataset.npz"):
        print(f"-> Không tìm thấy {data_path}, chuyển sang sử dụng: backend/data/dataset.npz")
        data_path = "backend/data/dataset.npz"

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(data_path)

    x_train_norm = data["x_train_normal"]
    x_val_norm = data["x_val_normal"]
    x_test_norm = data["x_test_normal"]
    x_val_fall_raw = data.get("x_val_fall", np.empty((0, 30, 34), dtype=np.float32))
    x_test_fall_raw = data["x_test_fall"]

    all_fall = (
        np.concatenate([x_val_fall_raw, x_test_fall_raw], axis=0)
        if len(x_val_fall_raw) > 0
        else x_test_fall_raw
    )

    # 1. Lọc sạch tập Fall: loại bỏ các cửa sổ đứng thẳng trước khi ngã hoặc nhiễu tĩnh không phải ngã
    valid_fall_mask = np.array([_is_valid_fall_window(w) for w in all_fall], dtype=bool)
    removed_fall = int(np.sum(~valid_fall_mask))
    if removed_fall > 0:
        print(f"-> Đã lọc bỏ {removed_fall}/{len(all_fall)} cửa sổ chưa ngã / đứng thẳng / tĩnh nhiễu khỏi nhãn Fall.")
        all_fall = all_fall[valid_fall_mask]

    # Xáo trộn cố định trước khi chia Train/Val/Test cho Fall để phân phối đồng đều giữa các video
    rng = np.random.default_rng(42)
    perm_fall = rng.permutation(len(all_fall))
    all_fall = all_fall[perm_fall]

    n_fall = len(all_fall)
    n_fall_train = int(n_fall * 0.70)
    n_fall_val = int(n_fall * 0.15)
    x_train_fall = all_fall[:n_fall_train]
    x_val_fall = all_fall[n_fall_train : n_fall_train + n_fall_val]
    x_test_fall = all_fall[n_fall_train + n_fall_val :]

    # Tăng cường lật ngang cho tập Train Fall
    x_train_fall_flipped = np.array([_flip_window_34(w) for w in x_train_fall], dtype=np.float32)
    x_train_fall = np.concatenate([x_train_fall, x_train_fall_flipped], axis=0)

    # 2. Bổ sung Hard-Negative Normal Augmentations (ngồi nghiêng, cúi sâu nhặt đồ, ngồi xổm, nằm nghỉ tĩnh & quá trình tự nằm xuống từ từ)
    upright_pool = [w for w in x_train_norm if PosePreprocessor.is_upright_standing_window(w)]
    hard_neg_train = np.array(
        _build_standing_webcam_augmentations(upright_pool, num_samples=3500, seed=42),
        dtype=np.float32,
    )
    hard_neg_val = np.array(
        _build_standing_webcam_augmentations(upright_pool, num_samples=700, seed=101),
        dtype=np.float32,
    )
    hard_neg_test = np.array(
        _build_standing_webcam_augmentations(upright_pool, num_samples=350, seed=202),
        dtype=np.float32,
    )
    x_train_norm = np.concatenate([x_train_norm, hard_neg_train], axis=0)
    x_val_norm = np.concatenate([x_val_norm, hard_neg_val], axis=0)
    x_test_norm = np.concatenate([x_test_norm, hard_neg_test], axis=0)
    print(
        f"-> Đã bổ sung {len(hard_neg_train)} mẫu Hard-Negative Normal vào Train, "
        f"{len(hard_neg_val)} vào Val, và {len(hard_neg_test)} vào Test."
    )

    print(f"-> Dữ liệu Train: {len(x_train_norm)} Normal | {len(x_train_fall)} Fall")
    print(f"-> Dữ liệu Val:   {len(x_val_norm)} Normal | {len(x_val_fall)} Fall")
    print(f"-> Dữ liệu Test:  {len(x_test_norm)} Normal | {len(x_test_fall)} Fall")

    # Tạo nhãn: 0 cho Normal, 1 cho Fall
    X_train = np.concatenate([x_train_norm, x_train_fall], axis=0)
    Y_train = np.concatenate([np.zeros(len(x_train_norm)), np.ones(len(x_train_fall))])

    idx = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[idx], Y_train[idx]

    t_x_train = torch.tensor(X_train, dtype=torch.float32)
    t_y_train = torch.tensor(Y_train, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(t_x_train, t_y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SupervisedFallClassifier().to(device)
    # Ưu tiên giảm Dương tính giả (False Positive): pos_weight <= 0.90
    raw_ratio = len(x_train_norm) / max(1, len(x_train_fall))
    pos_w_val = float(min(0.90, max(0.65, np.sqrt(raw_ratio) * 0.55)))
    pos_weight = torch.tensor([pos_w_val], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    t_val_norm = torch.tensor(x_val_norm, dtype=torch.float32).to(device)
    t_val_fall = torch.tensor(x_val_fall, dtype=torch.float32).to(device)
    best_state = None
    best_val_score = -1.0

    print(f"\n-> Bắt đầu huấn luyện (pos_weight={pos_w_val:.3f})...")
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            p_vn = torch.sigmoid(model(t_val_norm)).squeeze(1).cpu().numpy()
            p_vf = torch.sigmoid(model(t_val_fall)).squeeze(1).cpu().numpy()
            tp = float(np.sum(p_vf >= 0.55))
            fp = float(np.sum(p_vn >= 0.55))
            fn = float(np.sum(p_vf < 0.55))
            prec = tp / (tp + fp + 1e-7)
            rec = tp / (tp + fn + 1e-7)
            beta2 = 0.5 ** 2
            f05 = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-7)
            if f05 > best_val_score and rec >= 0.80:
                best_val_score = f05
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep % 5 == 0 or ep == epochs:
            print(
                f"   Epoch [{ep:02d}/{epochs:02d}] - Loss: {total_loss/len(X_train):.4f} "
                f"| Val Prec@0.55: {prec*100:.1f}% | Val Rec@0.55: {rec*100:.1f}% | F0.5: {f05*100:.1f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    print("\n-> Chuyển đổi và lượng tử hóa sang ONNX INT8...")
    model.eval()
    model.cpu()
    wrapper = ONNXExportWrapper(model)
    wrapper.eval()
    dummy_input = torch.randn(1, 30, 34)

    out_dir = "edge/assets/checkpoints"
    os.makedirs(out_dir, exist_ok=True)
    fp32_path = os.path.join(out_dir, "supervised_classifier_fp32.onnx")
    int8_path = os.path.join(out_dir, "supervised_classifier_int8.onnx")

    torch.onnx.export(
        wrapper, dummy_input, fp32_path,
        export_params=True, opset_version=14,
        dynamo=False, do_constant_folding=True,
        input_names=["input_skeleton"], output_names=["fall_probability"],
        dynamic_axes={"input_skeleton": {0: "batch_size"}, "fall_probability": {0: "batch_size"}}
    )
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

    # Đánh giá trên tập Val & Test
    sess = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    print("\n-> Đánh giá mô hình Supervised INT8 trên tập Validation & Test...")
    val_preds_norm = np.array([
        float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0]) * PosePreprocessor.compute_upright_posture_factor(x)
        for x in x_val_norm
    ])
    val_preds_fall = np.array([
        float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0]) * PosePreprocessor.compute_upright_posture_factor(x)
        for x in x_val_fall
    ])

    preds_norm = np.array([
        float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0]) * PosePreprocessor.compute_upright_posture_factor(x)
        for x in x_test_norm
    ])
    preds_fall = np.array([
        float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0]) * PosePreprocessor.compute_upright_posture_factor(x)
        for x in x_test_fall
    ])

    # Tìm ngưỡng Threshold tối ưu F0.5 trên miền hợp lý [0.58, 0.78] để ưu tiên chống báo giả
    beta2 = 0.5 ** 2
    best_score, best_th = -1.0, 0.58
    for th in np.linspace(0.58, 0.78, 41):
        tp = float(np.sum(val_preds_fall >= th))
        fn = float(np.sum(val_preds_fall < th))
        fp = float(np.sum(val_preds_norm >= th))
        prec = tp / (tp + fp + 1e-7)
        rec = tp / (tp + fn + 1e-7)
        f05 = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-7)
        if f05 > best_score and rec >= 0.80:
            best_score = f05
            best_th = float(th)

    tp = float(np.sum(preds_fall >= best_th))
    fn = float(np.sum(preds_fall < best_th))
    fp = float(np.sum(preds_norm >= best_th))
    tn = float(np.sum(preds_norm < best_th))
    best_prec = tp / (tp + fp + 1e-7)
    best_rec = tp / (tp + fn + 1e-7)
    best_f1 = 2 * best_prec * best_rec / (best_prec + best_rec + 1e-7)
    best_acc = (tp + tn) / max(1.0, tp + tn + fp + fn)

    upright_test_mask = np.array([PosePreprocessor.is_upright_standing_window(x) for x in x_test_norm], dtype=bool)
    upright_fp_rate = (
        float(np.mean(preds_norm[upright_test_mask] >= best_th)) * 100.0
        if np.any(upright_test_mask)
        else 0.0
    )
    overall_fp_rate = float(np.mean(preds_norm >= best_th)) * 100.0

    print("==========================================================================")
    print("           KẾT QUẢ MÔ HÌNH PHÂN LOẠI NHỊ PHÂN SUPERVISED (INT8)          ")
    print("==========================================================================")
    print(f"  -> Ngưỡng phân loại (Threshold tối ưu): {best_th:.6f}")
    print(f"  -> Độ chính xác (Accuracy):             {best_acc*100:.2f}%")
    print(f"  -> Độ chuẩn xác (Precision):            {best_prec*100:.2f}%")
    print(f"  -> Bắt trúng cú ngã (Recall):           {best_rec*100:.2f}%")
    print(f"  -> F1-Score tổng thể:                   {best_f1*100:.2f}%")
    print(f"  -> Tỷ lệ báo giả tổng thể (Normal FP):  {overall_fp_rate:.2f}%")
    print(f"  -> Tỷ lệ báo giả khi đứng (Standing FP): {upright_fp_rate:.2f}%")
    print(f"  -> Kích thước mô hình INT8:             {os.path.getsize(int8_path)/1024:.1f} KB")
    print("==========================================================================")

    import re
    edge_cfg = "edge/config.yaml"
    if os.path.exists(edge_cfg):
        with open(edge_cfg, "r", encoding="utf-8") as f:
            content = f.read()

        new_model_block = f"""  supervised_classifier:
    name: Supervised 1D-CNN Classifier INT8 (ONNX Runtime)
    path: assets/checkpoints/supervised_classifier_int8.onnx
    size_str: {os.path.getsize(int8_path)/1024:.1f} KB
    threshold: {best_th:.6f}
"""
        if "supervised_classifier:" in content:
            content = re.sub(
                r'  supervised_classifier:\n(?:    .*\n)*',
                new_model_block,
                content
            )
        else:
            content = re.sub(r'(anomaly_models:\n)', r'\1' + new_model_block, content)
        content = re.sub(r'default_anomaly_model:.*', r'default_anomaly_model: supervised_classifier', content)
        with open(edge_cfg, "w", encoding="utf-8") as f:
            f.write(content)
        print("✓ Đã cấu hình Supervised Classifier làm model mặc định trong edge/config.yaml")

if __name__ == "__main__":
    run_supervised_pipeline()
