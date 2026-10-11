import numpy as np
import os

def add_jitter(window: np.ndarray, noise_level=0.01) -> np.ndarray:
    noise = np.random.normal(loc=0.0, scale=noise_level, size=window.shape)
    return (window + noise).astype(np.float32)

def simulate_fast_adl(window: np.ndarray, speedup_factor=2.0) -> np.ndarray:
    T, F = window.shape
    aug_window = np.zeros_like(window)
    fast_indices = np.linspace(0, T-1, int(T / speedup_factor))
    normal_indices = np.linspace(0, T-1, T)
    for i in range(F):
        fast_vals = np.interp(fast_indices, normal_indices, window[:, i])
        length = len(fast_vals)
        aug_window[:length, i] = fast_vals
        aug_window[length:, i] = fast_vals[-1]
    return aug_window.astype(np.float32)

def create_hybrid_dataset(input_path="ml_pipeline/data/dataset.npz", output_path="ml_pipeline/data/dataset_hybrid.npz"):
    print("==========================================================================")
    print("   TẠO BỘ DATASET HYBRID: TỰ ĐỘNG SINH HARD NEGATIVES (FAST ADL)         ")
    print("==========================================================================")
    data = np.load(input_path)
    
    x_train_norm = data["x_train_normal"]
    x_val_norm = data["x_val_normal"]
    x_test_norm = data["x_test_normal"]
    x_test_fall = data["x_test_fall"]
    
    print(f"-> Dữ liệu ADL ban đầu (Normal Train): {len(x_train_norm)} mẫu")
    augmented_train = [x_train_norm]
    print("-> Đang sinh thêm các tình huống Hard Negatives (ngồi thụp nhanh, nhặt đồ nhanh)...")
    for w in x_train_norm:
        augmented_train.append(np.expand_dims(add_jitter(w, 0.02), axis=0))
        augmented_train.append(np.expand_dims(simulate_fast_adl(w, speedup_factor=2.0), axis=0))
        augmented_train.append(np.expand_dims(simulate_fast_adl(w, speedup_factor=3.0), axis=0))
    
    x_train_norm_hybrid = np.concatenate(augmented_train, axis=0)
    np.random.shuffle(x_train_norm_hybrid)
    print(f"-> Dữ liệu ADL sau khi Mix (Hybrid Normal Train): {len(x_train_norm_hybrid)} mẫu (Gấp 4 lần gốc)")
    
    np.savez_compressed(
        output_path,
        x_train_normal=x_train_norm_hybrid,
        x_val_normal=x_val_norm,
        x_test_normal=x_test_norm,
        x_test_fall=x_test_fall
    )
    print(f"✓ Đã lưu bộ dữ liệu Hybrid xịn vào: {output_path}")

if __name__ == "__main__":
    create_hybrid_dataset()
