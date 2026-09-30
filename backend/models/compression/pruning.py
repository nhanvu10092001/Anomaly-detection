import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset
from backend.models.architectures.student_autoencoder import StudentAutoEncoder

def prune_and_finetune(
    data_path: str = "backend/data/dataset.npz",
    student_ckpt: str = "backend/models/checkpoints/distilled_student.pt",
    pruned_ckpt: str = "backend/models/checkpoints/pruned_student.pt",
    prune_amount: float = 0.25,  # Cắt tỉa 25% weights
    finetune_epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    print(f"=== PRUNING & FINE-TUNING (STUDENT MODEL) TRÊN {device} ===")
    data = np.load(data_path)
    x_train = torch.tensor(data["x_train_normal"], dtype=torch.float32)
    x_val = torch.tensor(data["x_val_normal"], dtype=torch.float32)
    x_test_normal = torch.tensor(data["x_test_normal"], dtype=torch.float32)
    x_test_fall = torch.tensor(data["x_test_fall"], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True)

    # 1. Tải Distilled Student model
    model = StudentAutoEncoder().to(device)
    checkpoint = torch.load(student_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    print("-> Đã tải Distilled Student checkpoint thành công.")

    # 2. Áp dụng L1 Unstructured Pruning trên các lớp Conv1d và Linear
    modules_to_prune = [
        (model.enc_conv1, "weight"),
        (model.enc_conv2, "weight"),
        (model.fc_latent, "weight"),
        (model.fc_dec, "weight"),
        (model.dec_convtrans, "weight"),
        (model.dec_out, "weight"),
    ]

    for module, param_name in modules_to_prune:
        prune.l1_unstructured(module, name=param_name, amount=prune_amount)

    # Tính toán tỷ lệ sparsity (độ thưa)
    total_weights = 0
    zero_weights = 0
    for module, param_name in modules_to_prune:
        w = getattr(module, param_name)
        total_weights += w.numel()
        zero_weights += torch.sum(w == 0).item()
    print(f"-> Đã cắt tỉa {zero_weights}/{total_weights} trọng số (Sparsity: {zero_weights/total_weights*100:.1f}%)")

    # 3. Fine-tuning để phục hồi độ chính xác
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(1, finetune_epochs + 1):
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

        if epoch % 5 == 0 or epoch == finetune_epochs:
            print(f"Fine-tune Epoch [{epoch:02d}/{finetune_epochs:02d}] - Loss: {train_loss:.6f}")

    # 4. Gỡ bỏ reparameterization để biến weights thành dạng thưa vĩnh viễn (permanent)
    for module, param_name in modules_to_prune:
        prune.remove(module, param_name)

    # 5. Đánh giá chất lượng sau Pruning
    model.eval()
    with torch.no_grad():
        recon_val, _ = model(x_val.to(device))
        val_errors = torch.mean((recon_val - x_val.to(device)) ** 2, dim=(1, 2)).cpu().numpy()
        threshold = float(np.percentile(val_errors, 99.0))

        recon_norm, _ = model(x_test_normal.to(device))
        recon_fall, _ = model(x_test_fall.to(device))

        err_norm = torch.mean((recon_norm - x_test_normal.to(device)) ** 2, dim=(1, 2)).cpu().numpy()
        err_fall = torch.mean((recon_fall - x_test_fall.to(device)) ** 2, dim=(1, 2)).cpu().numpy()

        y_true = np.concatenate([np.zeros(len(err_norm)), np.ones(len(err_fall))])
        y_pred = np.concatenate([err_norm > threshold, err_fall > threshold]).astype(int)

        accuracy = np.mean(y_true == y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        f1 = 2 * precision * recall / (precision + recall + 1e-7)

    print("\n--- KẾT QUẢ ĐÁNH GIÁ PRUNED STUDENT MODEL ---")
    print(f"-> Ngưỡng Anomaly Threshold: {threshold:.6f}")
    print(f"-> MSE Normal trung bình:   {np.mean(err_norm):.6f}")
    print(f"-> MSE Fall trung bình:     {np.mean(err_fall):.6f}")
    print(f"-> Accuracy: {accuracy*100:.2f}% | Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1-Score: {f1*100:.2f}%\n")

    os.makedirs(os.path.dirname(pruned_ckpt), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "threshold": threshold,
        "metrics": {"accuracy": accuracy, "f1": f1, "precision": precision, "recall": recall},
        "model_type": "PrunedStudentAutoEncoder",
        "sparsity": zero_weights / total_weights
    }, pruned_ckpt)
    print(f"-> Đã lưu Pruned Student checkpoint thành công tại: {pruned_ckpt}")

if __name__ == "__main__":
    prune_and_finetune()
