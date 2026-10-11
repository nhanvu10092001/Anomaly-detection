import os
import time
import numpy as np
import torch
from ultralytics import YOLO
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

def optimize_pose_models(
    checkpoints_dir: str = "backend/assets/checkpoints",
    image_size: int = 320
):
    print("=== STAGE 1: NÉN & TỐI ƯU HÓA POSE ESTIMATOR (TEACHER VS STUDENT) ===")
    os.makedirs(checkpoints_dir, exist_ok=True)

    # 1. Tải Teacher model (YOLOv8m-pose: ~52 MB)
    print("\n-> [1/4] Đang khởi tạo Teacher Model (YOLOv8m-pose)...")
    teacher_model = YOLO("yolov8m-pose.pt")
    teacher_size_mb = os.path.getsize("yolov8m-pose.pt") / (1024 * 1024)
    print(f"   Teacher (YOLOv8m-pose) kích thước: {teacher_size_mb:.2f} MB")

    # 2. Tải Student model (YOLOv8n-pose: ~6.5 MB)
    print("\n-> [2/4] Đang khởi tạo Student Model (YOLOv8n-pose)...")
    student_model = YOLO("yolov8n-pose.pt")
    student_size_mb = os.path.getsize("yolov8n-pose.pt") / (1024 * 1024)
    print(f"   Student (YOLOv8n-pose) kích thước: {student_size_mb:.2f} MB")
    print(f"   -> Tỷ lệ thu nhỏ nhờ chọn Student: {teacher_size_mb / student_size_mb:.1f}x nhỏ hơn!")

    # 3. Export Student sang ONNX FP32
    print("\n-> [3/4] Export Student YOLOv8n-pose sang ONNX FP32...")
    onnx_fp32_path = os.path.join(checkpoints_dir, "yolov8n-pose.onnx")
    if not os.path.exists(onnx_fp32_path):
        exported_path = student_model.export(
            format="onnx",
            imgsz=image_size,
            dynamic=False,
            simplify=True,
            opset=14
        )
        if os.path.exists(exported_path) and exported_path != onnx_fp32_path:
            os.rename(exported_path, onnx_fp32_path)
    onnx_fp32_size_mb = os.path.getsize(onnx_fp32_path) / (1024 * 1024)
    print(f"   Đã xuất ONNX FP32: {onnx_fp32_path} ({onnx_fp32_size_mb:.2f} MB)")

    # 4. Lượng tử hóa Post-Training INT8 bằng ONNX Runtime
    print("\n-> [4/4] Lượng tử hóa sang ONNX INT8 (Quantization)...")
    onnx_int8_path = os.path.join(checkpoints_dir, "yolov8n-pose_int8.onnx")
    if not os.path.exists(onnx_int8_path):
        quantize_dynamic(
            model_input=onnx_fp32_path,
            model_output=onnx_int8_path,
            weight_type=QuantType.QInt8
        )
    onnx_int8_size_mb = os.path.getsize(onnx_int8_path) / (1024 * 1024)
    print(f"   Đã xuất ONNX INT8: {onnx_int8_path} ({onnx_int8_size_mb:.2f} MB)")
    print(f"   -> Tỷ lệ nén từ Teacher ({teacher_size_mb:.1f} MB) xuống Student INT8 ({onnx_int8_size_mb:.1f} MB): {teacher_size_mb / onnx_int8_size_mb:.1f}x!")

    # 5. Benchmark tốc độ suy luận trên CPU (10 frames)
    print("\n--- BENCHMARK ĐỘ TRỄ SUY LUẬN STAGE 1 TRÊN CPU ---")
    dummy_frame = np.random.randint(0, 255, (image_size, image_size, 3), dtype=np.uint8)

    # Đo Teacher YOLOv8m
    t0 = time.perf_counter()
    for _ in range(10):
        _ = teacher_model(dummy_frame, verbose=False, device="cpu")
    teacher_lat = (time.perf_counter() - t0) / 10 * 1000

    # Đo Student YOLOv8n
    t0 = time.perf_counter()
    for _ in range(10):
        _ = student_model(dummy_frame, verbose=False, device="cpu")
    student_lat = (time.perf_counter() - t0) / 10 * 1000

    # Đo ONNX INT8 Session
    session_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
    input_name = session_int8.get_inputs()[0].name
    dummy_input = (dummy_frame.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]

    t0 = time.perf_counter()
    for _ in range(10):
        _ = session_int8.run(None, {input_name: dummy_input})
    int8_lat = (time.perf_counter() - t0) / 10 * 1000

    print(f"-> Teacher (YOLOv8m-pose PyTorch): {teacher_lat:.1f} ms | FPS: {1000/teacher_lat:.1f} | Kích thước: {teacher_size_mb:.1f} MB")
    print(f"-> Student (YOLOv8n-pose PyTorch): {student_lat:.1f} ms | FPS: {1000/student_lat:.1f} | Kích thước: {student_size_mb:.1f} MB")
    print(f"-> Student (ONNX INT8 Quantized): {int8_lat:.1f} ms | FPS: {1000/int8_lat:.1f} | Kích thước: {onnx_int8_size_mb:.1f} MB")
    print(f"-> Tốc độ tăng: {teacher_lat / int8_lat:.1f}x nhanh hơn so với Teacher!")

if __name__ == "__main__":
    optimize_pose_models()
