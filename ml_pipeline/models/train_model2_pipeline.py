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

from ml_pipeline.models.architectures.teacher_autoencoder import TeacherAutoEncoder
from ml_pipeline.models.architectures.student_autoencoder import StudentAutoEncoder

class ONNXExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        recon, _ = self.model(x)
        return recon

def find_best_threshold(err_normal: np.ndarray, err_fall: np.ndarray | None = None) -> float:
    """
    Tìm threshold tối ưu.
    - Nếu có err_fall (validation falls): Quét phân vị 95% -> 99.5% của lỗi bình thường để tối đa hóa F0.5
      (Precision có trọng số gấp đôi Recall vì báo động giả liên tục tệ hơn bỏ sót 1 vài window ngã;
      hệ thống chạy 10 FPS nên mỗi 1% FP ~ 1 cảnh báo giả mỗi 10 giây).
    - Nếu chỉ có err_normal: Lấy phân vị 99.0% của cử động bình thường.
    """
    if err_fall is not None and len(err_fall) > 0:
        beta2 = 0.5 ** 2
        percentiles = np.linspace(97.5, 99.7, 100)
        best_thresh = float(np.percentile(err_normal, 99.0))
        best_score = -1.0
        for p in percentiles:
            cand = float(np.percentile(err_normal, p))
            tp = np.sum(err_fall > cand)
            fp = np.sum(err_normal > cand)
            fn = np.sum(err_fall <= cand)
            prec = tp / (tp + fp + 1e-7)
            rec = tp / (tp + fn + 1e-7)
            score = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-7)
            if score > best_score:
                best_score = score
                best_thresh = cand
        return best_thresh
    else:
        return float(np.percentile(err_normal, 99.0))

def evaluate_model(model_or_session, x_normal, x_fall, threshold, is_onnx=False, device="cpu"):
    """Đánh giá độ chính xác, MSE, Precision, Recall, F1 trên tập test."""
    if is_onnx:
        input_name = model_or_session.get_inputs()[0].name
        normal_recons = [model_or_session.run(None, {input_name: s[np.newaxis, ...]})[0].squeeze(0) for s in x_normal]
        fall_recons = [model_or_session.run(None, {input_name: s[np.newaxis, ...]})[0].squeeze(0) for s in x_fall]
        err_normal = np.mean((x_normal - np.array(normal_recons)) ** 2, axis=(1, 2))
        err_fall = np.mean((x_fall - np.array(fall_recons)) ** 2, axis=(1, 2))
    else:
        model_or_session.eval()
        with torch.no_grad():
            t_norm = torch.tensor(x_normal, dtype=torch.float32).to(device)
            t_fall = torch.tensor(x_fall, dtype=torch.float32).to(device)
            r_norm, _ = model_or_session(t_norm)
            r_fall, _ = model_or_session(t_fall)
            err_normal = torch.mean((r_norm - t_norm) ** 2, dim=(1, 2)).cpu().numpy()
            err_fall = torch.mean((r_fall - t_fall) ** 2, dim=(1, 2)).cpu().numpy()

    y_true = np.concatenate([np.zeros(len(err_normal)), np.ones(len(err_fall))])
    y_pred = np.concatenate([err_normal > threshold, err_fall > threshold]).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    acc = (tp + tn) / len(y_true)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)

    return {
        "mse_normal": float(np.mean(err_normal)),
        "mse_fall": float(np.mean(err_fall)),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "separation_ratio": float(np.mean(err_fall) / (np.mean(err_normal) + 1e-8))
    }

def run_pipeline(
    data_path: str = "ml_pipeline/data/dataset_le2i_mixed.npz",
    output_dir: str = "backend/assets/checkpoints",
    teacher_epochs: int = 25,
    distill_epochs: int = 25,
    finetune_epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3
):
    print("==========================================================================")
    print("   HUẤN LUYỆN MODEL 2: TEACHER -> DISTILLATION -> PRUNING -> INT8         ")
    print(f"   Dữ liệu nguồn: {data_path}")
    print(f"   Thư mục lưu Checkpoint: {output_dir}")
    print("==========================================================================\n")

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu") # CPU cho các mạng nhỏ này là tối ưu nhất (20-60ms/step)

    # 1. Nạp dữ liệu thực tế
    print(f"-> Nạp dữ liệu thực tế từ {data_path}...")
    data = np.load(data_path)
    x_train_norm = data["x_train_normal"]
    x_val_norm = data["x_val_normal"]
    x_test_norm = data["x_test_normal"]
    x_test_fall = data["x_test_fall"]

    if "x_val_fall" in data and len(data["x_val_fall"]) > 0:
        x_val_fall = data["x_val_fall"]
    else:
        # Tách 25% fall cho validation threshold tuning
        n_vf = max(1, int(len(x_test_fall) * 0.25))
        x_val_fall = x_test_fall[:n_vf]
        x_test_fall = x_test_fall[n_vf:]

    print(f"   Train Normal: {x_train_norm.shape}")
    print(f"   Val Normal:   {x_val_norm.shape}")
    print(f"   Val Fall:     {x_val_fall.shape}")
    print(f"   Test Normal:  {x_test_norm.shape}")
    print(f"   Test Fall:    {x_test_fall.shape}")

    t_train = torch.tensor(x_train_norm, dtype=torch.float32)
    t_val = torch.tensor(x_val_norm, dtype=torch.float32)
    t_val_fall = torch.tensor(x_val_fall, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(t_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(t_val), batch_size=batch_size, shuffle=False)
    mse_loss = nn.MSELoss()

    benchmark_results = {}

    # =========================================================================
    # GIAI ĐOẠN 1: HUẤN LUYỆN TEACHER MODEL (DEEP BI-GRU)
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(f" [BƯỚC 1/4] HUẤN LUYỆN TEACHER MODEL (DEEP BI-GRU) ({teacher_epochs} Epochs)")
    print("-------------------------------------------------------------------------")
    teacher = TeacherAutoEncoder().to(device)
    optimizer_t = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    for epoch in range(1, teacher_epochs + 1):
        teacher.train()
        t_loss = 0.0
        for (bx,) in train_loader:
            optimizer_t.zero_grad()
            recon, _ = teacher(bx)
            loss = mse_loss(recon, bx)
            loss.backward()
            optimizer_t.step()
            t_loss += loss.item() * len(bx)
        t_loss /= len(t_train)

        if epoch % 5 == 0 or epoch == teacher_epochs:
            teacher.eval()
            with torch.no_grad():
                val_losses = [mse_loss(teacher(v_bx)[0], v_bx).item() for (v_bx,) in val_loader]
                val_loss = np.mean(val_losses)
            print(f"Teacher Epoch [{epoch:02d}/{teacher_epochs:02d}] - Train Loss: {t_loss:.6f} | Val MSE: {val_loss:.6f}")

    teacher_time = time.time() - t0
    print(f"✓ Huấn luyện Teacher hoàn thành trong {teacher_time:.1f}s")

    # Xác định ngưỡng Anomaly Threshold cho Teacher
    teacher.eval()
    with torch.no_grad():
        r_val, _ = teacher(t_val)
        val_errors = torch.mean((r_val - t_val) ** 2, dim=(1, 2)).numpy()
        r_vfall, _ = teacher(t_val_fall)
        val_fall_errors = torch.mean((r_vfall - t_val_fall) ** 2, dim=(1, 2)).numpy()
        teacher_thresh = find_best_threshold(val_errors, val_fall_errors)

    metrics_t = evaluate_model(teacher, x_test_norm, x_test_fall, teacher_thresh, is_onnx=False)
    print(f"-> Teacher Threshold: {teacher_thresh:.6f} | F1: {metrics_t['f1']*100:.2f}% | Recall: {metrics_t['recall']*100:.2f}% | Ratio (Fall/Norm): {metrics_t['separation_ratio']:.1f}x")

    teacher_ckpt = os.path.join(output_dir, "teacher_autoencoder.pt")
    torch.save({
        "state_dict": teacher.state_dict(),
        "threshold": teacher_thresh,
        "metrics": metrics_t,
        "type": "TeacherAutoEncoder"
    }, teacher_ckpt)
    # Lưu thêm alias st_transformer_teacher.pt
    torch.save({
        "state_dict": teacher.state_dict(),
        "threshold": teacher_thresh,
        "metrics": metrics_t,
        "type": "TeacherAutoEncoder"
    }, os.path.join(output_dir, "st_transformer_teacher.pt"))

    # =========================================================================
    # GIAI ĐOẠN 2: KNOWLEDGE DISTILLATION (TEACHER -> STUDENT 1D-CNN)
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(f" [BƯỚC 2/4] KNOWLEDGE DISTILLATION (TEACHER -> STUDENT 1D-CNN) ({distill_epochs} Epochs)")
    print("-------------------------------------------------------------------------")
    student = StudentAutoEncoder().to(device)
    optimizer_s = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

    # Đóng băng Teacher
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    t0 = time.time()
    for epoch in range(1, distill_epochs + 1):
        student.train()
        s_loss = 0.0
        for (bx,) in train_loader:
            optimizer_s.zero_grad()
            with torch.no_grad():
                t_recon, t_z = teacher(bx)

            s_recon, _, s_z_proj = student(bx, return_projected=True)
            loss_recon = mse_loss(s_recon, bx)
            loss_mimic = mse_loss(s_recon, t_recon)
            loss_latent = mse_loss(s_z_proj, t_z)

            loss_total = loss_recon + 0.5 * loss_mimic + 0.3 * loss_latent
            loss_total.backward()
            optimizer_s.step()
            s_loss += loss_total.item() * len(bx)
        s_loss /= len(t_train)

        if epoch % 5 == 0 or epoch == distill_epochs:
            print(f"Distill Epoch [{epoch:02d}/{distill_epochs:02d}] - Loss: {s_loss:.6f}")

    distill_time = time.time() - t0
    print(f"✓ Chưng cất tri thức hoàn thành trong {distill_time:.1f}s")

    student.eval()
    with torch.no_grad():
        r_val, _ = student(t_val)
        val_errors = torch.mean((r_val - t_val) ** 2, dim=(1, 2)).numpy()
        r_vfall, _ = student(t_val_fall)
        val_fall_errors = torch.mean((r_vfall - t_val_fall) ** 2, dim=(1, 2)).numpy()
        distill_thresh = find_best_threshold(val_errors, val_fall_errors)

    metrics_s = evaluate_model(student, x_test_norm, x_test_fall, distill_thresh, is_onnx=False)
    print(f"-> Distilled Student Threshold: {distill_thresh:.6f} | F1: {metrics_s['f1']*100:.2f}% | Recall: {metrics_s['recall']*100:.2f}% | Ratio: {metrics_s['separation_ratio']:.1f}x")

    distill_ckpt = os.path.join(output_dir, "distilled_student.pt")
    torch.save({
        "state_dict": student.state_dict(),
        "threshold": distill_thresh,
        "metrics": metrics_s,
        "type": "DistilledStudent"
    }, distill_ckpt)
    torch.save({
        "state_dict": student.state_dict(),
        "threshold": distill_thresh,
        "metrics": metrics_s,
        "type": "DistilledStudent"
    }, os.path.join(output_dir, "st_distilled_student.pt"))

    # =========================================================================
    # GIAI ĐOẠN 3: PRUNING 25% WEIGHTS & FINE-TUNING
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
        for (bx,) in train_loader:
            optimizer_ft.zero_grad()
            recon, _ = student(bx)
            loss = mse_loss(recon, bx)
            loss.backward()
            optimizer_ft.step()

    for module, param_name in modules_to_prune:
        prune.remove(module, param_name)
    print("✓ Đã hoàn tất Pruning 25% trọng số dư thừa.")

    student.eval()
    with torch.no_grad():
        r_val, _ = student(t_val)
        val_errors = torch.mean((r_val - t_val) ** 2, dim=(1, 2)).numpy()
        r_vfall, _ = student(t_val_fall)
        val_fall_errors = torch.mean((r_vfall - t_val_fall) ** 2, dim=(1, 2)).numpy()
        pruned_thresh = find_best_threshold(val_errors, val_fall_errors)

    metrics_p = evaluate_model(student, x_test_norm, x_test_fall, pruned_thresh, is_onnx=False)
    print(f"-> Pruned Student Threshold: {pruned_thresh:.6f} | F1: {metrics_p['f1']*100:.2f}% | Recall: {metrics_p['recall']*100:.2f}%")

    pruned_ckpt = os.path.join(output_dir, "pruned_student.pt")
    torch.save({
        "state_dict": student.state_dict(),
        "threshold": pruned_thresh,
        "metrics": metrics_p,
        "type": "PrunedStudent"
    }, pruned_ckpt)
    torch.save({
        "state_dict": student.state_dict(),
        "threshold": pruned_thresh,
        "metrics": metrics_p,
        "type": "PrunedStudent"
    }, os.path.join(output_dir, "st_pruned_student.pt"))

    # =========================================================================
    # GIAI ĐOẠN 4: XUẤT SANG ONNX VÀ LƯỢNG TỬ HÓA INT8
    # =========================================================================
    print("\n-------------------------------------------------------------------------")
    print(" [BƯỚC 4/4] XUẤT SANG ONNX VÀ LƯỢNG TỬ HÓA INT8 (ONNX RUNTIME)")
    print("-------------------------------------------------------------------------")
    wrapper = ONNXExportWrapper(student)
    dummy_input = torch.randn(1, 30, 34, dtype=torch.float32)

    onnx_fp32_path = os.path.join(output_dir, "student_fp32.onnx")
    onnx_int8_path = os.path.join(output_dir, "student_int8.onnx")

    torch.onnx.export(
        wrapper,
        dummy_input,
        onnx_fp32_path,
        export_params=True,
        opset_version=14,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input_skeleton"],
        output_names=["reconstructed_skeleton"],
        dynamic_axes={"input_skeleton": {0: "batch_size"}, "reconstructed_skeleton": {0: "batch_size"}}
    )

    quantize_dynamic(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        weight_type=QuantType.QInt8
    )
    # Lưu thêm alias st_student_int8.onnx và pruned_student_int8.onnx (dùng trong config.yaml)
    import shutil
    shutil.copy2(onnx_int8_path, os.path.join(output_dir, "st_student_int8.onnx"))
    shutil.copy2(onnx_int8_path, os.path.join(output_dir, "pruned_student_int8.onnx"))

    size_teacher_kb = os.path.getsize(teacher_ckpt) / 1024
    size_int8_kb = os.path.getsize(onnx_int8_path) / 1024
    print(f"✓ Đã lượng tử hóa INT8 thành công!")
    print(f"  - Kích thước Teacher (Deep Bi-GRU): {size_teacher_kb:.1f} KB")
    print(f"  - Kích thước Student (ONNX INT8):   {size_int8_kb:.1f} KB")
    print(f"  - Tỷ lệ nén: {size_teacher_kb / size_int8_kb:.1f}x nhỏ hơn!")

    # Đánh giá INT8 trên ONNX Runtime
    sess_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
    inp_name = sess_int8.get_inputs()[0].name
    val_recons = [sess_int8.run(None, {inp_name: s[np.newaxis, ...]})[0].squeeze(0) for s in x_val_norm]
    val_errors = np.mean((x_val_norm - np.array(val_recons)) ** 2, axis=(1, 2))
    vfall_recons = [sess_int8.run(None, {inp_name: s[np.newaxis, ...]})[0].squeeze(0) for s in x_val_fall]
    vfall_errors = np.mean((x_val_fall - np.array(vfall_recons)) ** 2, axis=(1, 2))
    int8_thresh = find_best_threshold(val_errors, vfall_errors)

    metrics_i8 = evaluate_model(sess_int8, x_test_norm, x_test_fall, int8_thresh, is_onnx=True)

    # Đo độ trễ suy luận trên 500 lần lặp
    t_start = time.perf_counter()
    sample_in = x_test_norm[0][np.newaxis, ...]
    for _ in range(500):
        _ = sess_int8.run(None, {inp_name: sample_in})
    lat_ms = (time.perf_counter() - t_start) / 500 * 1000
    fps = 1000.0 / lat_ms

    print("\n==========================================================================")
    print("      KẾT QUẢ CUỐI CÙNG SAU KHI NÉN & QUANTIZATION INT8 TRÊN URFD        ")
    print("==========================================================================")
    print(f"  -> Ngưỡng Anomaly Threshold (INT8): {int8_thresh:.6f}")
    print(f"  -> MSE Cử động bình thường (Normal): {metrics_i8['mse_normal']:.6f}")
    print(f"  -> MSE Sự cố té ngã (Fall):          {metrics_i8['mse_fall']:.6f}  (GẤP {metrics_i8['separation_ratio']:.1f} LẦN)")
    print(f"  -> Độ chính xác (Accuracy):          {metrics_i8['accuracy']*100:.2f}%")
    print(f"  -> Độ chuẩn xác (Precision):         {metrics_i8['precision']*100:.2f}%")
    print(f"  -> Bắt trúng cú ngã (Recall):        {metrics_i8['recall']*100:.2f}%")
    print(f"  -> F1-Score tổng thể:                {metrics_i8['f1']*100:.2f}%")
    print(f"  -> Độ trễ suy luận CPU (Latency):    {lat_ms:.3f} ms")
    print(f"  -> Tốc độ suy luận (Throughput):     {fps:.0f} FPS")
    print("==========================================================================\n")

    # Cập nhật thresholds mới vào backend/config.yaml
    update_model_manager_thresholds(teacher_thresh, distill_thresh, int8_thresh, int8_thresh)

def update_model_manager_thresholds(th_t, th_d, th_p, th_i8):
    """Cập nhật ngưỡng mới vào backend/config.yaml (mục anomaly_models), giữ nguyên comment."""
    import re
    cfg_path = "backend/config.yaml"
    if not os.path.exists(cfg_path):
        return
    with open(cfg_path, "r", encoding="utf-8") as f:
        content = f.read()

    for key, val in (("teacher_big", th_t), ("distilled_student", th_d), ("pruned_student", th_i8), ("int8_quantized", th_i8)):
        content = re.sub(rf'(\n  {key}:\n(?:    .*\n)*?    threshold:\s*)([0-9.]+)', rf'\g<1>{val:.6f}', content)

    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(content)
    print("✓ Đã cập nhật tự động ngưỡng Threshold mới vào backend/config.yaml")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs_t", type=int, default=25, help="Số epochs Teacher")
    parser.add_argument("--epochs_d", type=int, default=25, help="Số epochs Distillation")
    parser.add_argument("--epochs_ft", type=int, default=10, help="Số epochs Fine-tuning sau Pruning")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    args = parser.parse_args()

    run_pipeline(
        teacher_epochs=args.epochs_t,
        distill_epochs=args.epochs_d,
        finetune_epochs=args.epochs_ft,
        batch_size=args.batch
    )
