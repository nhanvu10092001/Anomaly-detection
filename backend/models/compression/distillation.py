import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from backend.models.architectures.teacher_autoencoder import TeacherAutoEncoder
from backend.models.architectures.student_autoencoder import StudentAutoEncoder

def train_distillation(
    data_path: str = "backend/data/dataset.npz",
    teacher_ckpt: str = "backend/models/checkpoints/teacher_autoencoder.pt",
    student_ckpt: str = "backend/models/checkpoints/distilled_student.pt",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    alpha: float = 1.0,  # Hệ số Reconstruction Loss
    beta: float = 0.5,   # Hệ số Teacher Output Mimic Loss
    gamma: float = 0.3,  # Hệ số Latent Feature Alignment Loss
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    print(f"=== HUẤN LUYỆN KNOWLEDGE DISTILLATION (TEACHER -> STUDENT) TRÊN {device} ===")
    data = np.load(data_path)
    x_train = torch.tensor(data["x_train_normal"], dtype=torch.float32)
    x_val = torch.tensor(data["x_val_normal"], dtype=torch.float32)
    x_test_normal = torch.tensor(data["x_test_normal"], dtype=torch.float32)
    x_test_fall = torch.tensor(data["x_test_fall"], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False)

    # 1. Tải Teacher model (đóng băng trọng số)
    teacher = TeacherAutoEncoder().to(device)
    teacher_state = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    teacher.load_state_dict(teacher_state["state_dict"])
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    print("-> Đã tải và đóng băng Teacher Model thành công.")

    # 2. Khởi tạo Student model
    student = StudentAutoEncoder().to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    mse_loss = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        student.train()
        train_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()

            with torch.no_grad():
                teacher_recon, teacher_z = teacher(batch_x)

            student_recon, _, student_z_proj = student(batch_x, return_projected=True)

            loss_recon = mse_loss(student_recon, batch_x)
            loss_mimic = mse_loss(student_recon, teacher_recon)
            loss_latent = mse_loss(student_z_proj, teacher_z)

            total_loss = alpha * loss_recon + beta * loss_mimic + gamma * loss_latent
            total_loss.backward()
            optimizer.step()
            train_loss += total_loss.item() * len(batch_x)
        train_loss /= len(x_train)

        if epoch % 5 == 0 or epoch == epochs:
            student.eval()
            val_loss = 0.0
            with torch.no_grad():
                for (batch_x,) in val_loader:
                    batch_x = batch_x.to(device)
                    s_recon, _ = student(batch_x)
                    val_loss += mse_loss(s_recon, batch_x).item() * len(batch_x)
            val_loss /= len(x_val)
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Total Distill Loss: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

    # Đánh giá Anomaly Threshold và chỉ số chất lượng của Student Model
    student.eval()
    with torch.no_grad():
        recon_val, _ = student(x_val.to(device))
        val_errors = torch.mean((recon_val - x_val.to(device)) ** 2, dim=(1, 2)).cpu().numpy()
        threshold = float(np.percentile(val_errors, 99.0))

        recon_norm, _ = student(x_test_normal.to(device))
        recon_fall, _ = student(x_test_fall.to(device))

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

    print("\n--- KẾT QUẢ ĐÁNH GIÁ DISTILLED STUDENT MODEL ---")
    print(f"-> Ngưỡng Anomaly Threshold: {threshold:.6f}")
    print(f"-> MSE Normal trung bình:   {np.mean(err_norm):.6f}")
    print(f"-> MSE Fall trung bình:     {np.mean(err_fall):.6f}")
    print(f"-> Accuracy: {accuracy*100:.2f}% | Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1-Score: {f1*100:.2f}%\n")

    os.makedirs(os.path.dirname(student_ckpt), exist_ok=True)
    torch.save({
        "state_dict": student.state_dict(),
        "threshold": threshold,
        "metrics": {"accuracy": accuracy, "f1": f1, "precision": precision, "recall": recall},
        "model_type": "DistilledStudentAutoEncoder"
    }, student_ckpt)
    print(f"-> Đã lưu Distilled Student checkpoint thành công tại: {student_ckpt}")

if __name__ == "__main__":
    train_distillation()
