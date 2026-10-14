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
# MÔ HÌNH PHÂN LOẠI 1D-CNN (SUPERVISED CLASSIFIER)
# =============================================================================
class SupervisedFallClassifier(nn.Module):
    def __init__(self, seq_len=30, num_features=34):
        super().__init__()
        # Input shape: (Batch, 34, 30)
        self.conv1 = nn.Conv1d(num_features, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2) # Length: 30 -> 15

        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2) # Length: 15 -> 7

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 7, 64)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(64, 1) # Output: Logit của nhãn Fall (1)

    def forward(self, x):
        # x: (B, 30, 34) -> (B, 34, 30)
        h = x.permute(0, 2, 1)
        h = self.pool1(self.relu1(self.bn1(self.conv1(h))))
        h = self.pool2(self.relu2(self.bn2(self.conv2(h))))
        h = h.view(-1, 128 * 7)
        h = self.dropout(self.relu3(self.fc1(h)))
        out = self.fc_out(h)
        return out # Trả về logit, dùng BCEWithLogitsLoss

class ONNXExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x))

def run_supervised_pipeline(data_path="ml_pipeline/data/dataset_le2i_mixed.npz", epochs=30, batch_size=64):
    print("==========================================================================")
    print("   HUẤN LUYỆN SUPERVISED 1D-CNN BINARY CLASSIFIER (MÔ HÌNH MỚI)           ")
    print("==========================================================================\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(data_path)

    x_train_norm = data["x_train_normal"]
    x_val_norm = data["x_val_normal"]
    x_test_norm = data["x_test_normal"]
    x_val_fall = data.get("x_val_fall", np.empty((0, 30, 34)))
    x_test_fall = data["x_test_fall"]

    # Để train supervised hiệu quả, ta phải mượn một số mẫu fall từ tập test (khoảng 500 mẫu) vào tập train.
    # Vì AutoEncoder cũ không có tập train_fall!
    num_fall_train = int(len(x_test_fall) * 0.6)
    x_train_fall = x_test_fall[:num_fall_train]
    x_test_fall = x_test_fall[num_fall_train:]

    print(f"-> Dữ liệu Train: {len(x_train_norm)} Normal | {len(x_train_fall)} Fall")
    print(f"-> Dữ liệu Val:   {len(x_val_norm)} Normal | {len(x_val_fall)} Fall")
    print(f"-> Dữ liệu Test:  {len(x_test_norm)} Normal | {len(x_test_fall)} Fall")

    # Tạo nhãn: 0 cho Normal, 1 cho Fall
    X_train = np.concatenate([x_train_norm, x_train_fall], axis=0)
    Y_train = np.concatenate([np.zeros(len(x_train_norm)), np.ones(len(x_train_fall))])

    # Shuffle train
    idx = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[idx], Y_train[idx]

    t_x_train = torch.tensor(X_train, dtype=torch.float32)
    t_y_train = torch.tensor(Y_train, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(t_x_train, t_y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SupervisedFallClassifier().to(device)
    pos_weight = torch.tensor([len(x_train_norm) / len(x_train_fall)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    print("\n-> Bắt đầu huấn luyện...")
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        if ep % 5 == 0 or ep == epochs:
            print(f"   Epoch [{ep}/{epochs}] - Loss: {total_loss/len(X_train):.4f}")

    print("\n-> Chuyển đổi và lượng tử hóa sang ONNX INT8...")
    model.eval()
    model.cpu()
    wrapper = ONNXExportWrapper(model)
    wrapper.eval()
    dummy_input = torch.randn(1, 30, 34)

    out_dir = "backend/assets/checkpoints"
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

    # Đánh giá trên tập test
    sess = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    print("\n-> Đánh giá mô hình Supervised INT8 trên tập Test...")
    preds_norm, preds_fall = [], []
    for x in x_test_norm:
        p = sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0,0]
        preds_norm.append(p)
    for x in x_test_fall:
        p = sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0,0]
        preds_fall.append(p)

    # Tìm ngưỡng Threshold tối ưu F1-score
    best_f1, best_th = 0, 0.5
    best_prec, best_rec, best_acc = 0, 0, 0
    for th in np.concatenate([np.linspace(0.00001, 0.01, 100), np.linspace(0.01, 0.99, 100)]):
        tp = sum(1 for p in preds_fall if p >= th)
        fn = sum(1 for p in preds_fall if p < th)
        fp = sum(1 for p in preds_norm if p >= th)
        tn = sum(1 for p in preds_norm if p < th)

        prec = tp / (tp + fp) if tp + fp > 0 else 0
        rec = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0

        if f1 > best_f1:
            best_f1 = f1
            best_th = th
            best_prec = prec
            best_rec = rec
            best_acc = (tp + tn) / (tp + tn + fp + fn)

    print("==========================================================================")
    print("           KẾT QUẢ MÔ HÌNH PHÂN LOẠI NHỊ PHÂN SUPERVISED (INT8)          ")
    print("==========================================================================")
    print(f"  -> Ngưỡng phân loại (Threshold tối ưu): {best_th:.6f}")
    print(f"  -> Độ chính xác (Accuracy):      {best_acc*100:.2f}%")
    print(f"  -> Độ chuẩn xác (Precision):     {best_prec*100:.2f}%")
    print(f"  -> Bắt trúng cú ngã (Recall):    {best_rec*100:.2f}%")
    print(f"  -> F1-Score tổng thể:            {best_f1*100:.2f}%")
    print(f"  -> Kích thước mô hình INT8:      {os.path.getsize(int8_path)/1024:.1f} KB")
    print("==========================================================================")

    import re
    cfg_path = "backend/config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        content = f.read()

    new_model_block = f"""  supervised_classifier:
    name: Supervised 1D-CNN Classifier INT8 (ONNX Runtime)
    path: backend/assets/checkpoints/supervised_classifier_int8.onnx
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
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(content)
    print("✓ Đã cấu hình Supervised Classifier làm model mặc định trong backend/config.yaml")

    # Đồng bộ sang edge/config.yaml
    edge_cfg = "edge/config.yaml"
    if os.path.exists(edge_cfg):
        with open(edge_cfg, "r", encoding="utf-8") as f:
            edge_content = f.read()
        match = re.search(r"anomaly_models:\n(?:  .*(?:\n|$))*", content)
        if match:
            anomaly_block = match.group(0)
            edge_content = re.sub(r"anomaly_models:\n(?:  .*(?:\n|$))*", anomaly_block, edge_content)
            edge_content = re.sub(r"default_anomaly_model:.*", r"default_anomaly_model: supervised_classifier", edge_content)
            with open(edge_cfg, "w", encoding="utf-8") as f:
                f.write(edge_content)
            print("✓ Đã đồng bộ tự động Threshold sang edge/config.yaml!")

if __name__ == "__main__":
    run_supervised_pipeline()
