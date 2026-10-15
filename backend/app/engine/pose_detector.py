import os
import time
import numpy as np
import cv2
import torch
from ultralytics import YOLO


# Bảng màu phân biệt các Track ID khi ở trạng thái NORMAL (BGR)
TRACK_PALETTE = [
    (0, 230, 115),   # Xanh lục ngọc (ID 1)
    (255, 190, 0),   # Xanh dương sáng (ID 2)
    (200, 130, 255), # Tím hồng (ID 3)
    (0, 215, 255),   # Vàng cam (ID 4)
    (255, 230, 80),  # Xanh lơ (ID 5)
]


class PoseDetector:
    """
    Stage 1 Pose Detector:
    Trích xuất 17 keypoints theo chuẩn COCO cho ĐA NGƯỜI (Multi-Person) và vẽ khung xương:
    - Hỗ trợ detect_multi() trả về toàn bộ người trong khung hình để đưa vào PersonTracker.
    - Hỗ trợ detect() tương thích ngược (trả về người gần camera nhất).
    - Vẽ khung xương kèm mã định danh từng người (ID #1, ID #2, ...) và trạng thái riêng biệt.
    """

    # 16 cặp kết nối khớp xương (COCO Skeleton Limbs)
    SKELETON_PAIRS = [
        (0, 1), (0, 2), (1, 3), (2, 4),           # Mặt
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Tay
        (5, 11), (6, 12), (11, 12),               # Thân
        (11, 13), (13, 15), (12, 14), (14, 16)    # Chân
    ]

    def __init__(self, model_path: str, conf_thresh: float, device: str, imgsz: int, resolve_asset_path_fn):
        self.model_path = resolve_asset_path_fn(model_path)
        self.is_int8 = "int8" in self.model_path.lower()
        self.conf_thresh = conf_thresh
        self.device = device
        self.imgsz = imgsz
        self.model = YOLO(self.model_path, task="pose")
        print(
            f"✓ [PoseDetector]: Đã kích hoạt Model 1: {os.path.basename(self.model_path)} "
            f"({'Quantized INT8 ONNX' if self.is_int8 else 'FP32'}) | device={self.device} | imgsz={self.imgsz}"
        )

    def detect_multi(self, frame: np.ndarray) -> tuple[list[dict], float]:
        """
        Phát hiện TẤT CẢ người trong frame ảnh RGB/BGR.
        Trả về: (danh_sách_detections, latency_ms)
        Mỗi phần tử trong danh sách là dict:
          {
              "keypoints": np.ndarray (17, 2),
              "confidences": np.ndarray (17,),
              "bbox": [x1, y1, x2, y2],
              "score": float
          }
        """
        t0 = time.perf_counter()
        low_conf = min(float(self.conf_thresh), 0.22)
        results = self.model(
            frame, verbose=False, device=self.device, conf=low_conf, imgsz=self.imgsz
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
            return [], latency_ms

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return [], latency_ms

        kps_all = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)
        xyxy_all = boxes.xyxy.cpu().numpy().astype(int)    # (N, 4)
        conf_boxes = (
            boxes.conf.cpu().numpy()
            if hasattr(boxes, "conf") and boxes.conf is not None
            else None
        )

        detections: list[dict] = []
        num_det = min(len(kps_all), len(xyxy_all))
        for i in range(num_det):
            kps_i = kps_all[i]
            keypoints = kps_i[:, :2].astype(np.float32)
            confs = kps_i[:, 2].astype(np.float32)
            bbox = xyxy_all[i].tolist()
            area = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
            if area < 200:
                continue
            score = float(conf_boxes[i]) if conf_boxes is not None else float(np.mean(confs))
            # Lọc bỏ các box nhiễu trên đồ vật (ghế, cây treo đồ) không có đủ khớp xương cốt lõi
            core_confs = confs[[0, 1, 2, 5, 6, 11, 12]]
            if int(np.sum(confs > 0.22)) < 5 or int(np.sum(core_confs > 0.22)) < 2:
                if float(np.mean(confs)) < 0.25 or score < 0.25:
                    continue
            detections.append({
                "keypoints": keypoints,
                "confidences": confs,
                "bbox": bbox,
                "score": score,
            })

        detections = self._suppress_duplicate_detections(detections)
        return detections, latency_ms

    @staticmethod
    def _suppress_duplicate_detections(detections: list[dict]) -> list[dict]:
        """
        Loại bỏ hiện tượng YOLO sinh 2 bounding box lồng nhau (ví dụ: 1 box nửa thân trên + 1 box toàn thân)
        trên cùng 1 người khi người đó đang cúi gập hoặc nằm ngang trên sàn.
        """
        if len(detections) <= 1:
            return detections

        # Ưu tiên detection có độ tự tin khớp xương + bounding box cao nhất
        sorted_dets = sorted(
            detections,
            key=lambda d: 0.45 * float(d["score"]) + 0.55 * float(np.mean(d["confidences"])),
            reverse=True,
        )
        kept: list[dict] = []
        for cand in sorted_dets:
            cb = cand["bbox"]
            c_area = max(1.0, float(cb[2] - cb[0]) * float(cb[3] - cb[1]))
            c_kps = cand["keypoints"]
            is_dup = False

            for existing in kept:
                eb = existing["bbox"]
                e_area = max(1.0, float(eb[2] - eb[0]) * float(eb[3] - eb[1]))

                ix1, iy1 = max(cb[0], eb[0]), max(cb[1], eb[1])
                ix2, iy2 = min(cb[2], eb[2]), min(cb[3], eb[3])
                inter = max(0.0, float(ix2 - ix1)) * max(0.0, float(iy2 - iy1))
                iou = inter / max(1.0, c_area + e_area - inter)
                io_min = inter / max(1.0, min(c_area, e_area))

                diag = max(
                    float(np.hypot(cb[2] - cb[0], cb[3] - cb[1])),
                    float(np.hypot(eb[2] - eb[0], eb[3] - eb[1])),
                    60.0,
                )
                e_kps = existing["keypoints"]
                valid = (c_kps[:, 0] > 0) & (e_kps[:, 0] > 0)
                if np.any(valid):
                    kdist = float(np.mean(np.linalg.norm(c_kps[valid] - e_kps[valid], axis=1))) / diag
                else:
                    kdist = 1.0

                if iou >= 0.35 or io_min >= 0.45 or kdist < 0.22:
                    # Gộp bounding box bao trọn toàn thân nếu 1 box bị cắt cục bộ nằm trong box kia
                    if io_min >= 0.55 or kdist < 0.18:
                        existing["bbox"] = [
                            min(eb[0], cb[0]),
                            min(eb[1], cb[1]),
                            max(eb[2], cb[2]),
                            max(eb[3], cb[3]),
                        ]
                    is_dup = True
                    break

            if not is_dup:
                kept.append(cand)

        return kept

    def detect(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None, list[int] | None, float]:
        """
        Trích xuất 17 keypoints của người có diện tích bounding box lớn nhất (tương thích ngược).
        Trả về: (keypoints_17x2, confidences_17, bbox, latency_ms)
        """
        detections, latency_ms = self.detect_multi(frame)
        if not detections:
            return None, None, None, latency_ms

        best = max(
            detections,
            key=lambda d: max(0, d["bbox"][2] - d["bbox"][0]) * max(0, d["bbox"][3] - d["bbox"][1]),
        )
        return best["keypoints"], best["confidences"], best["bbox"], latency_ms

    def draw_skeleton(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray | None,
        bbox: list[int] | None,
        is_fall: bool = False,
        track_id: int | None = None,
        anomaly_score: float | None = None,
    ) -> np.ndarray:
        """Vẽ khung xương và bounding box cho 1 người lên ảnh."""
        annotated = frame.copy()
        if keypoints is None:
            return annotated

        return self.draw_tracked_persons(
            annotated,
            [
                {
                    "track_id": track_id if track_id is not None else 1,
                    "keypoints": keypoints,
                    "bbox": bbox,
                    "is_fall": is_fall,
                    "anomaly_score": anomaly_score,
                }
            ],
        )

    def draw_tracked_persons(
        self,
        frame: np.ndarray,
        person_renders: list[dict],
        gate_info: dict | None = None,
    ) -> np.ndarray:
        """
        Vẽ danh sách nhiều người đã được định danh (Multi-Person Tracked Overlay) lên frame.
        Mỗi phần tử trong person_renders chứa:
          - track_id: int
          - keypoints: np.ndarray (17, 2)
          - bbox: [x1, y1, x2, y2] | None
          - is_fall: bool
          - anomaly_score: float | None
          - buffer_len: int | None
        """
        annotated = frame.copy()

        for p in person_renders:
            keypoints = p.get("keypoints")
            if keypoints is None:
                continue
            track_id = int(p.get("track_id", 1))
            bbox = p.get("bbox")
            is_fall = bool(p.get("is_fall", False))
            score = p.get("anomaly_score")
            buf_len = p.get("buffer_len")

            base_color = TRACK_PALETTE[(track_id - 1) % len(TRACK_PALETTE)]
            line_color = (0, 0, 255) if is_fall else base_color
            joint_color = (0, 255, 255) if is_fall else (255, 220, 0)
            box_color = (0, 0, 255) if is_fall else base_color

            # 1. Vẽ các đoạn xương nối (Limbs)
            for (idx1, idx2) in self.SKELETON_PAIRS:
                pt1 = (int(keypoints[idx1, 0]), int(keypoints[idx1, 1]))
                pt2 = (int(keypoints[idx2, 0]), int(keypoints[idx2, 1]))
                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                    cv2.line(annotated, pt1, pt2, line_color, 3, cv2.LINE_AA)

            # 2. Vẽ các khớp điểm (Joints)
            for idx in range(min(17, len(keypoints))):
                pt = (int(keypoints[idx, 0]), int(keypoints[idx, 1]))
                if pt[0] > 0 and pt[1] > 0:
                    cv2.circle(annotated, pt, 5, joint_color, -1, cv2.LINE_AA)
                    cv2.circle(annotated, pt, 6, (0, 0, 0), 1, cv2.LINE_AA)

            # 3. Vẽ Bounding Box kèm nhãn định danh ID #k
            if bbox is not None and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

                status_txt = "FALL DETECTED" if is_fall else "NORMAL"
                label = f"ID #{track_id}: {status_txt}"
                if score is not None:
                    label += f" ({score:.2f})"
                if buf_len is not None and buf_len < 30:
                    label += f" [{buf_len}/30]"

                bg_color = (0, 0, 220) if is_fall else (20, 130, 60)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                top_y = max(th + 10, y1)
                cv2.rectangle(
                    annotated,
                    (x1, top_y - th - 10),
                    (x1 + tw + 12, top_y),
                    bg_color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 6, top_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # 4. Hiển thị trạng thái Stage 0 Gate nếu cần
        if gate_info is not None and not gate_info.get("person_present", True):
            prob = gate_info.get("prob", 0.0)
            banner = f"STAGE 0 GATE: NO PERSON (p={prob:.2f}) - POSE & MODEL 2 SKIPPED"
            cv2.rectangle(annotated, (10, 10), (540, 42), (30, 35, 45), -1)
            cv2.putText(
                annotated,
                banner,
                (18, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (180, 200, 220),
                1,
                cv2.LINE_AA,
            )

        return annotated
