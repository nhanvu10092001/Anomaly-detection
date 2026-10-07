import os
import time
import numpy as np
import cv2
import torch
from ultralytics import YOLO

from backend.app.core.config import settings
from backend.app.core.yaml_config import resolve_asset_path

class PoseDetector:
    """
    Stage 1 Pose Detector:
    Trích xuất 17 keypoints theo chuẩn COCO và vẽ khung xương thời gian thực:
    - Màu xanh lá khi trạng thái bình thường (Normal).
    - Màu đỏ phát sáng khi phát hiện té ngã (Fall Detected).
    """

    # 19 cặp kết nối khớp xương (COCO Skeleton Limbs)
    SKELETON_PAIRS = [
        (0, 1), (0, 2), (1, 3), (2, 4), # Mặt
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Tay
        (5, 11), (6, 12), (11, 12), # Thân
        (11, 13), (13, 15), (12, 14), (14, 16) # Chân
    ]

    def __init__(self, model_path: str | None = None, conf_thresh: float | None = None, device: str | None = None, imgsz: int | None = None):
        self.model_path = resolve_asset_path(model_path or settings.POSE_MODEL_PATH)
        self.is_int8 = "int8" in self.model_path.lower()
        self.conf_thresh = settings.POSE_CONF_THRESH if conf_thresh is None else conf_thresh
        self.device = device or settings.POSE_DEVICE
        self.imgsz = imgsz or settings.POSE_IMGSZ
        self.model = YOLO(self.model_path, task="pose")
        print(f"✓ [PoseDetector]: Đã kích hoạt Model 1: {os.path.basename(self.model_path)} ({'Quantized INT8 ONNX' if self.is_int8 else 'FP32'}) | device={self.device} | imgsz={self.imgsz}")

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, list[int] | None, float]:
        """
        Trích xuất 17 keypoints từ frame ảnh RGB/BGR.
        Trả về: (keypoints_17x2, confidences_17, bbox, latency_ms)
        """
        t0 = time.perf_counter()
        results = self.model(frame, verbose=False, device=self.device, conf=self.conf_thresh, imgsz=self.imgsz)
        latency_ms = (time.perf_counter() - t0) * 1000

        if not results or len(results[0].keypoints) == 0:
            return None, None, None, latency_ms

        # Chọn người có diện tích bounding box lớn nhất (người gần camera nhất)
        boxes = results[0].boxes
        if len(boxes) == 0:
            return None, None, None, latency_ms

        areas = (boxes.xyxy[:, 2] - boxes.xyxy[:, 0]) * (boxes.xyxy[:, 3] - boxes.xyxy[:, 1])
        best_idx = int(torch.argmax(areas).item()) if hasattr(areas, "item") else int(np.argmax(areas))

        kps_data = results[0].keypoints.data[best_idx].cpu().numpy() # Shape: (17, 3) -> x, y, conf
        keypoints = kps_data[:, :2]
        confs = kps_data[:, 2]
        bbox = boxes.xyxy[best_idx].cpu().numpy().astype(int).tolist()

        return keypoints, confs, bbox, latency_ms

    def draw_skeleton(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray | None,
        bbox: list[int] | None,
        is_fall: bool = False
    ) -> np.ndarray:
        """Vẽ khung xương và bounding box lên ảnh."""
        annotated = frame.copy()
        if keypoints is None:
            return annotated

        # Chọn bảng màu: Đỏ cảnh báo nếu Fall, Xanh lá nếu Normal
        line_color = (0, 0, 255) if is_fall else (0, 230, 115)
        joint_color = (0, 255, 255) if is_fall else (255, 200, 0)
        box_color = (0, 0, 255) if is_fall else (0, 200, 100)

        # 1. Vẽ các đoạn xương nối (Limbs)
        for (idx1, idx2) in self.SKELETON_PAIRS:
            pt1 = (int(keypoints[idx1, 0]), int(keypoints[idx1, 1]))
            pt2 = (int(keypoints[idx2, 0]), int(keypoints[idx2, 1]))
            if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                cv2.line(annotated, pt1, pt2, line_color, 3, cv2.LINE_AA)

        # 2. Vẽ các khớp điểm (Joints)
        for idx in range(17):
            pt = (int(keypoints[idx, 0]), int(keypoints[idx, 1]))
            if pt[0] > 0 and pt[1] > 0:
                cv2.circle(annotated, pt, 5, joint_color, -1, cv2.LINE_AA)
                cv2.circle(annotated, pt, 6, (0, 0, 0), 1, cv2.LINE_AA)

        # 3. Vẽ Bounding Box nếu có
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            label = "WARNING: FALL DETECTED" if is_fall else "TARGET: NORMAL"
            bg_color = (0, 0, 220) if is_fall else (0, 160, 80)
            cv2.rectangle(annotated, (x1, max(0, y1 - 25)), (x1 + 220, max(25, y1)), bg_color, -1)
            cv2.putText(annotated, label, (x1 + 6, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        return annotated
