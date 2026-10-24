import os
import time
import numpy as np
import cv2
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
    Stage 1A Pose Detector (Pure ONNX Runtime INT8):
    Trích xuất 17 keypoints theo chuẩn COCO cho đa người (Multi-Person) bằng ONNX Runtime thuần,
    hoàn toàn độc lập, không phụ thuộc vào PyTorch hay Ultralytics.
    """

    SKELETON_PAIRS = [
        (0, 1), (0, 2), (1, 3), (2, 4),           # Mặt
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Tay
        (5, 11), (6, 12), (11, 12),               # Thân
        (11, 13), (13, 15), (12, 14), (14, 16),   # Chân
    ]

    def __init__(
        self,
        model_path: str,
        conf_thresh: float = 0.35,
        device: str = "cpu",
        imgsz: int = 320,
        resolve_asset_path_fn=None,
    ):
        resolved = resolve_asset_path_fn(model_path) if resolve_asset_path_fn else model_path
        if not os.path.exists(resolved):
            # Fallback nếu đường dẫn là file .pt thì trỏ sang bản ONNX INT8 tương ứng
            alt_onnx = resolved.replace(".pt", "_int8.onnx") if resolved.endswith(".pt") else resolved + "_int8.onnx"
            if os.path.exists(alt_onnx):
                resolved = alt_onnx

        self.model_path = resolved
        if not self.model_path.lower().endswith(".onnx"):
            raise ValueError(f"PoseDetector chỉ hỗ trợ ONNX Runtime. Nhận đường dẫn không hợp lệ: {self.model_path}")

        self.is_int8 = "int8" in self.model_path.lower()
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = 0.45
        self.device = device

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name

        # Xác định kích thước đầu vào [1, 3, H, W]
        in_h, in_w = inp.shape[2], inp.shape[3]
        fallback = int(imgsz) if imgsz else 320
        self.input_h = in_h if isinstance(in_h, int) else fallback
        self.input_w = in_w if isinstance(in_w, int) else fallback
        self.imgsz = self.input_w

        print(
            f"✓ [PoseDetector - ONNX Runtime]: Đã kích hoạt Model 1: {os.path.basename(self.model_path)} "
            f"({'Quantized INT8 ONNX' if self.is_int8 else 'FP32 ONNX'}) | CPUExecutionProvider | input={self.input_w}x{self.input_h}"
        )

    def detect_multi(self, frame: np.ndarray) -> tuple[list[dict], float]:
        """
        Phát hiện tất cả người trong frame ảnh BGR.
        Trả về: (danh_sách_detections, latency_ms)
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

        return self._suppress_duplicate_detections(detections), latency_ms

    @staticmethod
    def _suppress_duplicate_detections(detections: list[dict]) -> list[dict]:
        """Khử hiện tượng 2 bounding box lồng nhau trên cùng 1 người khi cúi gập hoặc nằm ngang."""
        if len(detections) <= 1:
            return detections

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
                kdist = (
                    float(np.mean(np.linalg.norm(c_kps[valid] - e_kps[valid], axis=1))) / diag
                    if np.any(valid)
                    else 1.0
                )

                if iou >= 0.35 or io_min >= 0.45 or kdist < 0.22:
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
        """Trích xuất 17 keypoints của người có bounding box lớn nhất."""
        detections, latency_ms = self.detect_multi(frame)
        if not detections:
            return None, None, None, latency_ms

        best = max(
            detections,
            key=lambda d: max(0, d["bbox"][2] - d["bbox"][0]) * max(0, d["bbox"][3] - d["bbox"][1]),
        )
        return best["keypoints"], best["confidences"], best["bbox"], latency_ms

    def draw_tracked_persons(
        self,
        frame: np.ndarray,
        person_renders: list[dict],
        gate_info: dict | None = None,
    ) -> np.ndarray:
        """Vẽ danh sách người đã được định danh (Multi-Person Tracked Overlay) lên frame."""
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

            for (idx1, idx2) in self.SKELETON_PAIRS:
                pt1 = (int(keypoints[idx1, 0]), int(keypoints[idx1, 1]))
                pt2 = (int(keypoints[idx2, 0]), int(keypoints[idx2, 1]))
                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                    cv2.line(annotated, pt1, pt2, line_color, 3, cv2.LINE_AA)

            for idx in range(min(17, len(keypoints))):
                pt = (int(keypoints[idx, 0]), int(keypoints[idx, 1]))
                if pt[0] > 0 and pt[1] > 0:
                    cv2.circle(annotated, pt, 5, joint_color, -1, cv2.LINE_AA)
                    cv2.circle(annotated, pt, 6, (0, 0, 0), 1, cv2.LINE_AA)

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
                cv2.rectangle(annotated, (x1, top_y - th - 10), (x1 + tw + 12, top_y), bg_color, -1)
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
