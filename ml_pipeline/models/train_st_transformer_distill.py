import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from backend.models.architectures.st_transformer_autoencoder import STTransformerAutoEncoder
from backend.models.architectures.student_autoencoder import StudentAutoEncoder

def run_end_to_end_model2_pipeline(
    data_path: str = "backend/data/dataset.npz",
    output_dir: str = "backend/models/checkpoints",
    teacher_epochs: int = 30,
    distill_epochs: int = 25,
    finetune_epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3
):
    print("==========================================================================")
    print("   HUẤN LUYỆN SOTA SPATIAL-TEMPORAL TRANSFORMER -> DISTILLATION -> INT8   ")
    print("==========================================================================\n")

    os.makedirs(output_dir, exist_ok=True)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"-> GPU Kích Hoạt: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        amp_dtype = torch.bfloat16 if ("H100" in gpu_name or torch.cuda.is_bf16_supported()) else torch.float16
        print(f"-> Chế độ Mixed Precision: {amp_dtype}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("-> Kích hoạt Apple Silicon GPU (Metal Performance Shaders - MPS).")
        amp_dtype = torch.float32
    else:
        device = torch.device("cpu")
        print("-> Đang chạy trên CPU.")
        amp_dtype = torch.float32

    # Nạp dữ liệu
    print(f"\n-> Nạp dữ liệu từ {data_path}...")
    data = np.load(data_path)
    x_train = torch.tensor(data["x_train_normal"], dtype=torch.float32)
    x_val = torch.tensor(data["x_val_normal"], dtype=torch.float32)
    x_test_normal = torch.tensor(data["x_test_normal"], dtype=torch.float32)
    x_test_fall = torch.tensor(data["x_test_fall"], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False)

    mse_loss = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # =========================================================================
    # GIAI ĐOẠN 1: HUẤN LUYỆN SOTA TEACHER (ST-TRANSFORMER AUTOENCODER)
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(f" [BƯỚC 1/4] HUẤN LUYỆN SOTA TEACHER: ST-TRANSFORMER AUTOENCODER ({teacher_epochs} Epochs)")
    print("-------------------------------------------------------------------------")

    teacher = STTransformerAutoEncoder(embed_dim=128, depth=4, num_heads=8).to(device)
    optimizer_t = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    for epoch in range(1, teacher_epochs + 1):
        teacher.train()
        t_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer_t.zero_grad()
            with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=(device.type == "cuda")):
                recon, _ = teacher(batch_x)
                loss = mse_loss(recon, batch_x)

            scaler.scale(loss).backward()
            scaler.step(optimizer_t)
            scaler.update()
            t_loss += loss.item() * len(batch_x)
        t_loss /= len(x_train)

        if epoch % 10 == 0 or epoch == teacher_epochs:
            teacher.eval()
            v_loss = 0.0
            with torch.no_grad():
                for (batch_x,) in val_loader:
                    batch_x = batch_x.to(device)
                    recon, _ = teacher(batch_x)
                    v_loss += mse_loss(recon, batch_x).item() * len(batch_x)
            v_loss /= len(x_val)
            print(f"Teacher Epoch [{epoch:02d}/{teacher_epochs:02d}] - Train Loss: {t_loss:.6f} | Val MSE: {v_loss:.6f}")

    teacher_time = time.time() - t0
    print(f"✓ Huấn luyện Teacher hoàn thành trong {teacher_time:.1f}s")

    teacher_ckpt_path = os.path.join(output_dir, "st_transformer_teacher.pt")
    torch.save({"state_dict": teacher.state_dict(), "type": "STTransformer"}, teacher_ckpt_path)
    torch.save({"state_dict": teacher.state_dict(), "type": "STTransformer"}, os.path.join(output_dir, "teacher_autoencoder.pt"))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # =========================================================================
    # GIAI ĐOẠN 2: KNOWLEDGE DISTILLATION SANG STUDENT (COMPACT 1D-CNN)
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(f" [BƯỚC 2/4] KNOWLEDGE DISTILLATION (ST-TRANSFORMER -> STUDENT) ({distill_epochs} Epochs)")
    print("-------------------------------------------------------------------------")

    student = StudentAutoEncoder().to(device)
    optimizer_s = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    for epoch in range(1, distill_epochs + 1):
        student.train()
        s_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer_s.zero_grad()
            with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=(device.type == "cuda")):
                with torch.no_grad():
                    teacher_recon, teacher_z = teacher(batch_x)

                student_recon, _, student_z_proj = student(batch_x, return_projected=True)
                loss_recon = mse_loss(student_recon, batch_x)
                loss_mimic = mse_loss(student_recon, teacher_recon)
                loss_latent = mse_loss(student_z_proj, teacher_z)

                total_distill_loss = loss_recon + 0.5 * loss_mimic + 0.3 * loss_latent

            scaler.scale(total_distill_loss).backward()
            scaler.step(optimizer_s)
            scaler.update()
            s_loss += total_distill_loss.item() * len(batch_x)
        s_loss /= len(x_train)

        if epoch % 10 == 0 or epoch == distill_epochs:
            print(f"Distill Epoch [{epoch:02d}/{distill_epochs:02d}] - Loss: {s_loss:.6f}")

    distill_time = time.time() - t0
    print(f"✓ Chưng cất tri thức hoàn tất trong {distill_time:.1f}s")
    student_distill_ckpt = os.path.join(output_dir, "st_distilled_student.pt")
    torch.save({"state_dict": student.state_dict(), "type": "DistilledStudent"}, student_distill_ckpt)
    torch.save({"state_dict": student.state_dict(), "type": "DistilledStudent"}, os.path.join(output_dir, "distilled_student.pt"))

    # =========================================================================
    # GIAI ĐOẠN 3: PRUNING & FINE-TUNING STUDENT
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(f" [BƯỚC 3/4] CẮT TỈA TRỌNG SỐ (PRUNING 25%) VÀ FINE-TUNING ({finetune_epochs} Epochs)")
    print("-------------------------------------------------------------------------")

    modules_to_prune = [
        (student.enc_conv1, "weight"),
        (student.enc_conv2, "weight"),
        (student.fc_latent, "weight"),
        (student.fc_dec, "weight"),
        (student.dec_convtrans, "weight"),
        (student.dec_out, "weight"),
    ]
    for module, param_name in modules_to_prune:
        prune.l1_unstructured(module, name=param_name, amount=0.25)

    optimizer_ft = torch.optim.AdamW(student.parameters(), lr=1e-4)
    for epoch in range(1, finetune_epochs + 1):
        student.train()
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer_ft.zero_grad()
            recon, _ = student(batch_x)
            loss = mse_loss(recon, batch_x)
            loss.backward()
            optimizer_ft.step()

    for module, param_name in modules_to_prune:
        prune.remove(module, param_name)
    print("✓ Đã hoàn tất Pruning 25% trọng số dư thừa.")
    torch.save({"state_dict": student.state_dict(), "type": "PrunedStudent"}, os.path.join(output_dir, "st_pruned_student.pt"))
    torch.save({"state_dict": student.state_dict(), "type": "PrunedStudent"}, os.path.join(output_dir, "pruned_student.pt"))

    # =========================================================================
    # GIAI ĐOẠN 4: ONNX EXPORT & INT8 QUANTIZATION
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(" [BƯỚC 4/4] XUẤT SANG ONNX VÀ LƯỢNG TỬ HÓA INT8 (ONNX RUNTIME)")
    print("-------------------------------------------------------------------------")

    class ExportWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            recon, _ = self.m(x)
            return recon

    student_cpu = student.to("cpu").eval()
    dummy_input = torch.randn(1, 30, 34, dtype=torch.float32)

    onnx_fp32_path = os.path.join(output_dir, "st_student_fp32.onnx")
    onnx_int8_path = os.path.join(output_dir, "st_student_int8.onnx")

    torch.onnx.export(
        ExportWrapper(student_cpu),
        dummy_input,
        onnx_fp32_path,
        opset_version=14,
        dynamo=False,
        input_names=["input_skeleton"],
        output_names=["reconstructed_skeleton"],
        dynamic_axes={"input_skeleton": {0: "batch_size"}, "reconstructed_skeleton": {0: "batch_size"}}
    )

    quantize_dynamic(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        weight_type=QuantType.QInt8
    )
    import shutil
    shutil.copy2(onnx_int8_path, os.path.join(output_dir, "student_int8.onnx"))

    size_teacher_kb = os.path.getsize(teacher_ckpt_path) / 1024
    size_int8_kb = os.path.getsize(onnx_int8_path) / 1024
    print(f"✓ Đã lượng tử hóa INT8 thành công!")
    print(f"  - Kích thước Teacher (ST-Transformer): {size_teacher_kb:.1f} KB")
    print(f"  - Kích thước Student (ONNX INT8):      {size_int8_kb:.1f} KB")
    print(f"  - Tỷ lệ nén: {size_teacher_kb / size_int8_kb:.1f}x nhỏ hơn!")

    # =========================================================================
    # ĐÁNH GIÁ CHẤT LƯỢNG PHÁT HIỆN TÉ NGÃ
    # =========================================================================
    sess_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
    inp_name = sess_int8.get_inputs()[0].name

    # Tính threshold trên tập validation
    val_np = x_val.numpy()
    val_recons = [sess_int8.run(None, {inp_name: s[np.newaxis, ...]})[0].squeeze(0) for s in val_np]
    val_errors = np.mean((val_np - np.array(val_recons)) ** 2, axis=(1, 2))
    threshold = float(np.percentile(val_errors, 99.0))

    # Đánh giá trên test normal vs test fall
    test_norm_np = x_test_normal.numpy()
    test_fall_np = x_test_fall.numpy()

    norm_recons = [sess_int8.run(None, {inp_name: s[np.newaxis, ...]})[0].squeeze(0) for s in test_norm_np]
    fall_recons = [sess_int8.run(None, {inp_name: s[np.newaxis, ...]})[0].squeeze(0) for s in test_fall_np]

    err_norm = np.mean((test_norm_np - np.array(norm_recons)) ** 2, axis=(1, 2))
    err_fall = np.mean((test_fall_np - np.array(fall_recons)) ** 2, axis=(1, 2))

    y_true = np.concatenate([np.zeros(len(err_norm)), np.ones(len(err_fall))])
    y_pred = np.concatenate([err_norm > threshold, err_fall > threshold]).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)

    print("\n==========================================================================")
    print("     KẾT QUẢ CUỐI CÙNG SAU DISTILLATION TỪ SOTA ST-TRANSFORMER            ")
    print("==========================================================================")
    print(f"-> Ngưỡng Anomaly Threshold: {threshold:.6f}")
    print(f"-> MSE Normal trung bình:   {np.mean(err_norm):.6f}")
    print(f"-> MSE Fall trung bình:     {np.mean(err_fall):.6f}")
    print(f"-> Accuracy: {np.mean(y_true == y_pred)*100:.2f}% | Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1-Score: {f1*100:.2f}%")
    print("==========================================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs_t", type=int, default=30)
    parser.add_argument("--epochs_d", type=int, default=25)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    run_end_to_end_model2_pipeline(
        teacher_epochs=args.epochs_t,
        distill_epochs=args.epochs_d,
        batch_size=args.batch
    )
