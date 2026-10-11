import numpy as np
import os

def add_jitter(window: np.ndarray, noise_level=0.01) -> np.ndarray:
    noise = np.random.normal(loc=0.0, scale=noise_level, size=window.shape)
    return (window + noise).astype(np.float32)

def temporal_interpolate(window: np.ndarray) -> np.ndarray:
    T, F = window.shape
    aug_window = np.zeros_like(window)
    indices = np.linspace(0, T-1, T)
    stretch_indices = np.linspace(0, T-1 - (T//3), T)
    for i in range(F):
        aug_window[:, i] = np.interp(indices, stretch_indices, window[:len(stretch_indices), i])
    return aug_window.astype(np.float32)

def augment_dataset(input_path="ml_pipeline/data/dataset.npz", output_path="ml_pipeline/data/dataset_augmented.npz"):
    print(f"Loading {input_path}...")
    data = np.load(input_path)
    
    x_train_norm = data["x_train_normal"]
    x_val_norm = data["x_val_normal"]
    x_test_norm = data["x_test_normal"]
    x_test_fall = data["x_test_fall"]
    
    print(f"Original Train Normal: {x_train_norm.shape}")
    
    augmented_train = [x_train_norm]
    for w in x_train_norm:
        augmented_train.append(np.expand_dims(add_jitter(w, 0.015), axis=0))
        augmented_train.append(np.expand_dims(temporal_interpolate(w), axis=0))
    
    x_train_norm_aug = np.concatenate(augmented_train, axis=0)
    np.random.shuffle(x_train_norm_aug)
    print(f"Augmented Train Normal: {x_train_norm_aug.shape}")
    
    np.savez_compressed(
        output_path,
        x_train_normal=x_train_norm_aug,
        x_val_normal=x_val_norm,
        x_test_normal=x_test_norm,
        x_test_fall=x_test_fall
    )
    print(f"Saved augmented dataset to {output_path}")

if __name__ == "__main__":
    augment_dataset()
