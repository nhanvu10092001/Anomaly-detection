import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from backend.models.architectures.teacher_autoencoder import TeacherAutoEncoder

def train_teacher(
    data_path: str = "backend/data/dataset.npz",
    checkpoint_path: str = "backend/models/checkpoints/teacher_autoencoder.pt",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    print(f"=== HUẤN LUYỆN TEACHER MODEL TRÊN DEVICE: {device} ===")
    data = np.load(data_path)
    x_train = torch.tensor(data["x_train_normal"], dtype=torch.float32)
    x_val = torch.tensor(data["x_val_normal"], dtype=torch.float32)
    x_test_normal = torch.tensor(data["x_test_normal"], dtype=torch.float32)
    x_test_fall = torch.tensor(data["x_test_fall"], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False)

    model = TeacherAutoEncoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon, _ = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_x)
        train_loss /= len(x_train)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                recon, _ = model(batch_x)
                loss = criterion(recon, batch_x)
                val_loss += loss.item() * len(batch_x)
        val_loss /= len(x_val)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    # Tính toán Anomaly Threshold trên tập Validation (Percentile 99)
    model.eval()
    with torch.no_grad():
        recon_val, _ = model(x_val.to(device))
        val_errors = torch.mean((recon_val - x_val.to(device)) ** 2, dim=(1, 2)).cpu().numpy()
        threshold = float(np.percentile(val_errors, 99.0))

    # Đánh giá trên tập test normal vs test fall
    with torch.no_grad():
        recon_norm, _ = model(x_test_normal.to(device))
        recon_fall, _ = model(x_test_fall.to(device))

        err_norm = torch.mean((recon_norm - x_test_normal.to(device)) ** 2, dim=(1, 2)).cpu().numpy()
        err_fall = torch.mean((recon_fall - x_test_fall.to(device)) ** 2, dim=(1, 2)).cpu().numpy()

        # Normal được gán nhãn 0, Fall được gán nhãn 1
        y_true = np.concatenate([np.zeros(len(err_norm)), np.ones(len(err_fall))])
        y_pred = np.concatenate([err_norm > threshold, err_fall > threshold]).astype(int)

        accuracy = np.mean(y_true == y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        f1 = 2 * precision * recall / (precision + recall + 1e-7)

    print("\n--- KẾT QUẢ ĐÁNH GIÁ TEACHER MODEL ---")
    print(f"-> Ngưỡng Anomaly Threshold: {threshold:.6f}")
    print(f"-> MSE Normal trung bình:   {np.mean(err_norm):.6f}")
    print(f"-> MSE Fall trung bình:     {np.mean(err_fall):.6f}")
    print(f"-> Accuracy: {accuracy*100:.2f}% | Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1-Score: {f1*100:.2f}%\n")

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "threshold": threshold,
        "metrics": {"accuracy": accuracy, "f1": f1, "precision": precision, "recall": recall},
        "model_type": "TeacherAutoEncoder"
    }, checkpoint_path)
    print(f"-> Đã lưu Teacher checkpoint thành công tại: {checkpoint_path}")

if __name__ == "__main__":
    train_teacher()
