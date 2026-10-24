"""
Pipeline Step 4: Huấn luyện và Lượng tử hóa INT8 mô hình SDFA (Stage 2)
Dựa trên bài báo: "SDFA: Structure Aware Discriminative Feature Aggregation for Efficient Human Fall Detection in Video"
(Sania Zahan, Ghulam Mubashar Hassan, Ajmal Mian — IEEE Transactions on Industrial Informatics / arXiv:2503.07008).

Kiến trúc gồm:
  1. Early Joint-Motion Stream Fusion (Tọa độ khớp 2D + Vận tốc/Gia tốc khớp)
  2. 2 lớp Spatial Graph Convolutional Network (SGCN 17x17 COCO + Learnable Matrix M_l + Spatial Max-Pool Residual)
  3. 2 lớp Separable Temporal Convolutional Network (Sep-TCN 3x1 stride 1 & 5x1 stride 2 + Temporal Max-Pool Residual)
  4. Randomized Spatio-Temporal Masking (chống Overfit tư thế tĩnh khi huấn luyện)
  5. Global Average Pooling & Classification Head -> Lượng tử hóa động sang ONNX INT8 cho Edge CPU.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import shutil
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml_pipeline.models.architectures.sdfa_fall_net import (
    SDFAFallClassifier,
    SDFAONNXWrapper,
)

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
if hasattr(torch.backends, "nnpack"):
    torch.backends.nnpack.enabled = False


def run_supervised_pipeline(
    data_path: str = "ml_pipeline/data/dataset_le2i_mixed.npz",
    epochs: int = 25,
    batch_size: int = 128,
):
    print("==========================================================================")
    print("   HUẤN LUYỆN MÔ HÌNH SDFA (SGCN + SEP-TCN + JOINT-MOTION FUSION) STAGE 2 ")
    print("   Paper: Zahan et al., IEEE TII 2023/2025 (arXiv:2503.07008)             ")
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
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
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

    # Bổ sung các cửa sổ té ngã từ các clip URFD ngắn (55-85 frames = 18-28 mẫu @ 10Hz) trong edge/data/ur_fall_dataset
    urfall_dir = "edge/data/ur_fall_dataset"
    if os.path.exists(urfall_dir):
        import glob
        from edge.engine.pose_detector import PoseDetector
        from edge.yaml_config import resolve_asset_path

        urfall_gt = _prep_mod.parse_urfall_csv(os.path.join(urfall_dir, "urfall-cam0-falls.csv"))
        detector = PoseDetector(
            model_path="edge/assets/checkpoints/yolov8n-pose_int8.onnx",
            conf_thresh=0.25,
            imgsz=320,
            resolve_asset_path_fn=resolve_asset_path,
        )
        prep_inst = PosePreprocessor(window_size=30)
        short_ur_falls = []
        ur_adl_normals = []
        for vpath in sorted(glob.glob(os.path.join(urfall_dir, "*.mp4"))):
            base_name = os.path.splitext(os.path.basename(vpath))[0]
            is_adl = base_name.startswith("adl-")
            clip_id = base_name.replace("-cam0", "").replace("-cam1", "")
            gt_dict = urfall_gt.get(clip_id, {})
            tracks = _prep_mod.extract_video_features_by_track(
                vpath, detector, prep_inst, person_gate=None
            )
            for _, (feats, frames) in tracks.items():
                if len(feats) >= 12:
                    p_feats = [feats[0]] * 18 + feats
                    p_frames = [frames[0]] * 18 + frames
                    for i in range(0, len(p_feats) - 30 + 1, 1):
                        w = np.array(p_feats[i : i + 30], dtype=np.float32)
                        lbls = [gt_dict.get(f, -1) for f in p_frames[i : i + 30]]
                        if is_adl:
                            ur_adl_normals.append(w)
                            ur_adl_normals.append(_flip_window_34(w))
                        elif sum(1 for l in lbls if l in (0, 1)) >= 6 and _is_valid_fall_window(w):
                            short_ur_falls.append(w)
        if ur_adl_normals:
            ur_adl_arr = np.array(ur_adl_normals, dtype=np.float32)
            x_train_norm = np.concatenate([x_train_norm, ur_adl_arr], axis=0)
            print(f"-> Đã bổ sung {len(ur_adl_arr)} cửa sổ Normal từ các video URFD (adl-* & pre-fall) vào tập Train Normal.")
        if short_ur_falls:
            short_ur_arr = np.array(short_ur_falls, dtype=np.float32)
            all_fall = np.concatenate([all_fall, short_ur_arr, short_ur_arr], axis=0)
            print(f"-> Đã bổ sung {len(short_ur_arr)} cửa sổ té ngã từ các video URFD vào tập Fall.")

    # 1. Lọc sạch tập Fall: loại bỏ các cửa sổ đã nằm sẵn / lăn qua lăn lại / tĩnh nhiễu khỏi nhãn Fall
    valid_fall_mask = np.array([_is_valid_fall_window(w) for w in all_fall], dtype=bool)
    rejected_fall = all_fall[~valid_fall_mask]
    removed_fall = int(np.sum(~valid_fall_mask))
    if removed_fall > 0:
        print(
            f"-> Đã lọc bỏ {removed_fall}/{len(all_fall)} cửa sổ đã nằm sẵn / lăn qua lăn lại / tĩnh nhiễu khỏi nhãn Fall."
        )
        all_fall = all_fall[valid_fall_mask]

    # Thu thập các cửa sổ thực tế đang nằm và di chuyển/lăn qua lăn lại trên sàn từ tập bị loại để đưa vào Normal
    real_lying_neg = []
    for w in rejected_fall:
        pts = w.reshape(30, 17, 2)
        sh_y = 0.5 * (pts[:, 5, 1] + pts[:, 6, 1])
        sh_x = 0.5 * (pts[:, 5, 0] + pts[:, 6, 0])
        if (
            float(np.median(sh_y[:10])) > -0.58
            or float(np.median(np.abs(sh_x[:10]))) > 0.56
            or (float(np.max(sh_x)) > 0.52 and float(np.min(sh_x)) < -0.52)
        ):
            real_lying_neg.append(w)

    rng = np.random.default_rng(42)
    perm_fall = rng.permutation(len(all_fall))
    all_fall = all_fall[perm_fall]

    n_fall = len(all_fall)
    n_fall_train = int(n_fall * 0.70)
    n_fall_val = int(n_fall * 0.15)
    x_train_fall = all_fall[:n_fall_train]
    x_val_fall = all_fall[n_fall_train : n_fall_train + n_fall_val]
    x_test_fall = all_fall[n_fall_train + n_fall_val :]

    x_train_fall_flipped = np.array([_flip_window_34(w) for w in x_train_fall], dtype=np.float32)
    x_train_fall = np.concatenate([x_train_fall, x_train_fall_flipped], axis=0)

    # 2. Bổ sung Hard-Negative Normal Augmentations (Mode 0-7, bao gồm Mode 7: Nằm lăn qua lăn lại)
    upright_pool = [w for w in x_train_norm if PosePreprocessor.is_upright_standing_window(w)]
    hard_neg_train = np.array(
        _build_standing_webcam_augmentations(upright_pool, num_samples=4000, seed=42),
        dtype=np.float32,
    )
    hard_neg_val = np.array(
        _build_standing_webcam_augmentations(upright_pool, num_samples=800, seed=101),
        dtype=np.float32,
    )
    hard_neg_test = np.array(
        _build_standing_webcam_augmentations(upright_pool, num_samples=400, seed=202),
        dtype=np.float32,
    )
    if len(real_lying_neg) > 0:
        real_lying_arr = np.array(real_lying_neg, dtype=np.float32)
        perm_rl = rng.permutation(len(real_lying_arr))
        real_lying_arr = real_lying_arr[perm_rl]
        n_rl_tr = int(len(real_lying_arr) * 0.70)
        n_rl_va = int(len(real_lying_arr) * 0.15)
        hard_neg_train = np.concatenate([hard_neg_train, real_lying_arr[:n_rl_tr]], axis=0)
        hard_neg_val = np.concatenate([hard_neg_val, real_lying_arr[n_rl_tr : n_rl_tr + n_rl_va]], axis=0)
        hard_neg_test = np.concatenate([hard_neg_test, real_lying_arr[n_rl_tr + n_rl_va :]], axis=0)
        print(
            f"-> Đã đưa {len(real_lying_arr)} cửa sổ thực tế đang nằm/lăn trên sàn sang nhãn Normal (Chống Overfit tư thế nằm)."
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

    X_train = np.concatenate([x_train_norm, x_train_fall], axis=0)
    Y_train = np.concatenate([np.zeros(len(x_train_norm)), np.ones(len(x_train_fall))])

    idx = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[idx], Y_train[idx]

    t_x_train = torch.tensor(X_train, dtype=torch.float32)
    t_y_train = torch.tensor(Y_train, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(t_x_train, t_y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SDFAFallClassifier().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    raw_ratio = len(x_train_norm) / max(1, len(x_train_fall))
    pos_w_val = float(min(1.65, max(1.15, np.sqrt(raw_ratio) * 0.55)))
    pos_weight = torch.tensor([pos_w_val], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    t_val_norm = torch.tensor(x_val_norm, dtype=torch.float32).to(device)
    t_val_fall = torch.tensor(x_val_fall, dtype=torch.float32).to(device)
    best_state = None
    best_val_score = -1.0

    print(f"\n-> Bắt đầu huấn luyện SDFA ({n_params:,} params, device={device}, pos_weight={pos_w_val:.3f})...")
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
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        model.eval()
        with torch.no_grad():
            p_vn = np.concatenate(
                [
                    torch.sigmoid(model(t_val_norm[i : i + 64])).squeeze(1).cpu().numpy()
                    for i in range(0, len(t_val_norm), 64)
                ]
            )
            p_vf = np.concatenate(
                [
                    torch.sigmoid(model(t_val_fall[i : i + 64])).squeeze(1).cpu().numpy()
                    for i in range(0, len(t_val_fall), 64)
                ]
            )
            tp = float(np.sum(p_vf >= 0.55))
            fp = float(np.sum(p_vn >= 0.55))
            fn = float(np.sum(p_vf < 0.55))
            prec = tp / (tp + fp + 1e-7)
            rec = tp / (tp + fn + 1e-7)
            beta2 = 0.5**2
            f05 = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-7)
            if f05 > best_val_score and rec >= 0.85:
                best_val_score = f05
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep % 5 == 0 or ep == epochs:
            print(
                f"   Epoch [{ep:02d}/{epochs:02d}] - Loss: {total_loss/len(X_train):.4f} "
                f"| Val Prec@0.55: {prec*100:.1f}% | Val Rec@0.55: {rec*100:.1f}% | F0.5: {f05*100:.1f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    print("\n-> Chuyển đổi và lượng tử hóa mô hình SDFA sang ONNX INT8...")
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType

    model.eval()
    model.cpu()
    wrapper = SDFAONNXWrapper(model)
    wrapper.eval()
    dummy_input = torch.randn(1, 30, 34)

    out_dir = "edge/assets/checkpoints"
    os.makedirs(out_dir, exist_ok=True)
    sdfa_pt_path = os.path.join(out_dir, "sdfa_fall_net.pt")
    fp32_path = os.path.join(out_dir, "sdfa_fall_net_fp32.onnx")
    sdfa_int8_path = os.path.join(out_dir, "sdfa_fall_net_int8.onnx")

    # Lưu checkpoint PyTorch FP32 chưa lượng tử hóa để phục vụ bước Evaluation đối sánh FP32 vs INT8
    torch.save(model.state_dict(), sdfa_pt_path)
    print(f"✓ Đã lưu checkpoint PyTorch FP32 (chưa quantize) tại: {sdfa_pt_path} ({os.path.getsize(sdfa_pt_path)/1024:.2f} KB)")

    torch.onnx.export(
        wrapper,
        dummy_input,
        fp32_path,
        export_params=True,
        opset_version=14,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input_skeleton"],
        output_names=["fall_probability"],
        dynamic_axes={"input_skeleton": {0: "batch_size"}, "fall_probability": {0: "batch_size"}},
    )
    quantize_dynamic(fp32_path, sdfa_int8_path, weight_type=QuantType.QInt8)
    print(f"✓ Đã lưu checkpoint ONNX INT8 tại: {sdfa_int8_path} ({os.path.getsize(sdfa_int8_path)/1024:.2f} KB)")

    sess = ort.InferenceSession(sdfa_int8_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    print("\n-> Đánh giá mô hình SDFA ONNX INT8 trên tập Validation & Test...")
    val_preds_norm = np.array(
        [
            float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0])
            * PosePreprocessor.compute_upright_posture_factor(x)
            for x in x_val_norm
        ]
    )
    val_preds_fall = np.array(
        [
            float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0])
            * PosePreprocessor.compute_upright_posture_factor(x)
            for x in x_val_fall
        ]
    )

    preds_norm = np.array(
        [
            float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0])
            * PosePreprocessor.compute_upright_posture_factor(x)
            for x in x_test_norm
        ]
    )
    preds_fall = np.array(
        [
            float(sess.run(None, {inp_name: x[np.newaxis, ...]})[0][0, 0])
            * PosePreprocessor.compute_upright_posture_factor(x)
            for x in x_test_fall
        ]
    )

    beta2 = 0.5**2
    best_score, best_th = -1.0, 0.58
    for th in np.linspace(0.58, 0.78, 41):
        tp = float(np.sum(val_preds_fall >= th))
        fn = float(np.sum(val_preds_fall < th))
        fp = float(np.sum(val_preds_norm >= th))
        prec = tp / (tp + fp + 1e-7)
        rec = tp / (tp + fn + 1e-7)
        f05 = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-7)
        if f05 > best_score and rec >= 0.85:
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
    size_kb = os.path.getsize(sdfa_int8_path) / 1024.0

    print("==========================================================================")
    print("           KẾT QUẢ MÔ HÌNH SDFA (SGCN + SEP-TCN) ONNX INT8               ")
    print("==========================================================================")
    print(f"  -> Ngưỡng phân loại (Threshold tối ưu): {best_th:.6f}")
    print(f"  -> Độ chính xác (Accuracy):             {best_acc*100:.2f}%")
    print(f"  -> Độ chuẩn xác (Precision):            {best_prec*100:.2f}%")
    print(f"  -> Bắt trúng cú ngã (Recall):           {best_rec*100:.2f}%")
    print(f"  -> F1-Score tổng thể:                   {best_f1*100:.2f}%")
    print(f"  -> Tỷ lệ báo giả tổng thể (Normal FP):  {overall_fp_rate:.2f}%")
    print(f"  -> Tỷ lệ báo giả khi đứng (Standing FP): {upright_fp_rate:.2f}%")
    print(f"  -> Kích thước mô hình INT8:             {size_kb:.1f} KB")
    print("==========================================================================")

    edge_cfg = "edge/config.yaml"
    if os.path.exists(edge_cfg):
        with open(edge_cfg, "r", encoding="utf-8") as f:
            content = f.read()

        sdfa_block = f"""anomaly_models:
  sdfa_classifier:
    name: SDFA SGCN + Sep-TCN Fall Classifier INT8 (ONNX Runtime)
    path: assets/checkpoints/sdfa_fall_net_int8.onnx
    size_str: {size_kb:.1f} KB
    threshold: {best_th:.6f}
"""
        import re

        content = re.sub(r"default_anomaly_model:.*", "default_anomaly_model: sdfa_classifier", content)
        content = re.sub(r"anomaly_models:\n(?:  .*\n)*", sdfa_block, content)
        with open(edge_cfg, "w", encoding="utf-8") as f:
            f.write(content)
        print("✓ Đã cấu hình SDFA (sdfa_classifier) làm model Stage 2 mặc định trong edge/config.yaml")


if __name__ == "__main__":
    run_supervised_pipeline()
