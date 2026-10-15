"""
Stage 1B: Multi-Person Pose Tracker (ByteTrack 2-Stage Association + Keypoint/Mid-Hip Motion Model)
- Định danh duy nhất từng người trong khung hình (Track ID #1, #2, ..., #N).
- Kết hợp Bounding Box IoU, khoảng cách tâm hông (Mid-Hip) và độ tương đồng 17 Keypoints (OKS-like)
  bằng thuật toán Hungarian (linear_sum_assignment).
- Giữ vững Track ID ngay cả khi người bị ngã làm tỷ lệ khung hình Bounding Box thay đổi đột ngột
  từ dáng đứng (cao hẹp) sang dáng nằm ngang (thấp rộng).
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackedPerson:
    """Thông tin của 1 người đã được định danh (tracked) tại frame hiện tại."""

    track_id: int
    keypoints: np.ndarray      # shape (17, 2) float32
    confidences: np.ndarray    # shape (17,) float32
    bbox: list[int]            # [x1, y1, x2, y2]
    score: float
    hits: int
    age: int


def _compute_mid_hip(keypoints: np.ndarray, confidences: np.ndarray | None, bbox: list[int]) -> np.ndarray:
    """Tính tọa độ tâm hông (mid-hip) hoặc tâm bounding box nếu khớp hông bị khuất."""
    if keypoints is not None and len(keypoints) >= 13:
        lh, rh = keypoints[11, :2], keypoints[12, :2]
        if confidences is not None and len(confidences) >= 13:
            c11, c12 = float(confidences[11]), float(confidences[12])
            if c11 > 0.2 and c12 > 0.2:
                return ((lh + rh) / 2.0).astype(np.float32)
            if c11 > 0.2:
                return lh.astype(np.float32)
            if c12 > 0.2:
                return rh.astype(np.float32)
        elif lh[0] > 0 and rh[0] > 0:
            return ((lh + rh) / 2.0).astype(np.float32)

    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def _bbox_iou(box_a: np.ndarray | list[int], box_b: np.ndarray | list[int]) -> float:
    """Tính IoU giữa 2 bounding boxes [x1, y1, x2, y2]."""
    xa1, ya1, xa2, ya2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    xb1, yb1, xb2, yb2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(1.0, (xa2 - xa1) * (ya2 - ya1))
    area_b = max(1.0, (xb2 - xb1) * (yb2 - yb1))
    union_area = area_a + area_b - inter_area
    return float(inter_area / max(1.0, union_area))


def _bbox_diag(box: np.ndarray | list[int]) -> float:
    return float(np.hypot(float(box[2]) - float(box[0]), float(box[3]) - float(box[1])))


class _InternalPoseTrack:
    """Trạng thái nội bộ của một quỹ đạo người (Track) qua thời gian."""

    def __init__(self, track_id: int, det: dict):
        self.track_id = track_id
        self.keypoints = np.array(det["keypoints"][:, :2], dtype=np.float32)
        self.confidences = (
            np.array(det["confidences"], dtype=np.float32)
            if det.get("confidences") is not None
            else np.ones(17, dtype=np.float32)
        )
        self.bbox = np.array(det["bbox"], dtype=np.float32)
        self.score = float(det.get("score", float(np.mean(self.confidences))))
        self.mid_hip = _compute_mid_hip(self.keypoints, self.confidences, self.bbox.tolist())
        self.velocity = np.zeros(2, dtype=np.float32)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

    def predict(self):
        """Dự đoán vị trí ở frame kế tiếp dựa trên vận tốc tâm hông đã làm mượt."""
        self.age += 1
        self.time_since_update += 1
        # Giảm dần vận tốc nếu mất dấu nhiều frame
        damping = 0.7 if self.time_since_update == 1 else 0.4
        shift = self.velocity * damping
        self.mid_hip = self.mid_hip + shift
        self.bbox[0] += shift[0]
        self.bbox[1] += shift[1]
        self.bbox[2] += shift[0]
        self.bbox[3] += shift[1]

    def update(self, det: dict):
        new_kps = np.array(det["keypoints"][:, :2], dtype=np.float32)
        new_confs = (
            np.array(det["confidences"], dtype=np.float32)
            if det.get("confidences") is not None
            else np.ones(17, dtype=np.float32)
        )
        new_bbox = np.array(det["bbox"], dtype=np.float32)
        new_hip = _compute_mid_hip(new_kps, new_confs, new_bbox.tolist())

        # Cập nhật vận tốc EMA
        inst_vel = new_hip - self.mid_hip
        self.velocity = 0.6 * self.velocity + 0.4 * inst_vel

        self.keypoints = new_kps
        self.confidences = new_confs
        self.bbox = new_bbox
        self.mid_hip = new_hip
        self.score = float(det.get("score", float(np.mean(new_confs))))
        self.hits += 1
        self.time_since_update = 0

    def to_tracked_person(self) -> TrackedPerson:
        return TrackedPerson(
            track_id=self.track_id,
            keypoints=self.keypoints.copy(),
            confidences=self.confidences.copy(),
            bbox=[int(round(v)) for v in self.bbox.tolist()],
            score=self.score,
            hits=self.hits,
            age=self.age,
        )


class PersonTracker:
    """
    Bộ theo dõi đa người (Multi-Person Tracker) kết hợp:
    - ByteTrack 2-stage matching (ghép detections độ tự tin cao trước, độ tự tin thấp sau)
    - Ma trận chi phí kết hợp: Bounding Box IoU + Khoảng cách tâm hông (Mid-Hip) + Khoảng cách 17 Keypoints
    """

    def __init__(
        self,
        max_age: int = 15,
        min_hits: int = 1,
        high_thresh: float = 0.35,
        low_thresh: float = 0.15,
        match_cost_thresh: float = 0.78,
    ):
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_cost_thresh = float(match_cost_thresh)

        self._tracks: list[_InternalPoseTrack] = []
        self._next_id: int = 1
        self._frame_count: int = 0

    def reset(self):
        """Xoá toàn bộ các tracks hiện tại (dùng khi chuyển đổi sang video clip mới)."""
        self._tracks.clear()
        self._next_id = 1
        self._frame_count = 0

    def _compute_cost(self, track: _InternalPoseTrack, det: dict) -> float:
        det_bbox = det["bbox"]
        det_kps = det["keypoints"][:, :2]
        det_confs = det.get("confidences")

        iou = _bbox_iou(track.bbox, det_bbox)
        scale = max(_bbox_diag(track.bbox), _bbox_diag(det_bbox), 60.0)

        det_hip = _compute_mid_hip(det_kps, det_confs, det_bbox)
        hip_dist = float(np.linalg.norm(track.mid_hip - det_hip)) / scale

        # Tính khoảng cách trung bình trên các khớp xương nhìn thấy rõ ở cả 2 bên
        valid_mask = (track.keypoints[:, 0] > 0) & (det_kps[:, 0] > 0)
        if det_confs is not None:
            valid_mask = valid_mask & (track.confidences > 0.2) & (det_confs > 0.2)
        if np.any(valid_mask):
            diffs = np.linalg.norm(track.keypoints[valid_mask] - det_kps[valid_mask], axis=1)
            kps_dist = float(np.mean(diffs)) / scale
        else:
            kps_dist = hip_dist

        # Gating cứng: nếu hoàn toàn không chồng lấp và tâm hông cách quá xa -> không cùng 1 người
        max_hip_gate = 0.95 if track.time_since_update <= 1 else 1.25
        if iou < 0.01 and hip_dist > max_hip_gate and kps_dist > max_hip_gate:
            return 1e6

        # Khi ngã nhanh, tỷ lệ khung hình đổi từ dọc sang ngang khiến IoU giảm, nên ưu tiên trọng số Mid-Hip & Keypoints
        cost = 0.30 * (1.0 - iou) + 0.40 * min(1.5, hip_dist) + 0.30 * min(1.5, kps_dist)
        return float(cost)

    def _associate(
        self,
        tracks: list[_InternalPoseTrack],
        dets: list[dict],
        cost_limit: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        cost_matrix = np.zeros((len(tracks), len(dets)), dtype=np.float32)
        for t_idx, trk in enumerate(tracks):
            for d_idx, det in enumerate(dets):
                cost_matrix[t_idx, d_idx] = self._compute_cost(trk, det)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(dets)))

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= cost_limit:
                matches.append((int(r), int(c)))
                unmatched_tracks.discard(int(r))
                unmatched_dets.discard(int(c))

        return matches, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(self, detections: list[dict]) -> list[TrackedPerson]:
        """
        Cập nhật bộ theo dõi với danh sách người phát hiện được ở frame hiện tại.
        Trả về danh sách TrackedPerson đã sắp xếp theo track_id.
        """
        self._frame_count += 1

        # 1. Bước dự đoán vị trí mới cho toàn bộ tracks đang tồn tại
        for trk in self._tracks:
            trk.predict()

        # Phân tách detections thành nhóm độ tự tin cao (High) và thấp (Low) theo chuẩn ByteTrack
        high_dets = []
        low_dets = []
        for det in detections:
            sc = float(det.get("score", float(np.mean(det.get("confidences", [0.5])))))
            det_copy = dict(det)
            det_copy["score"] = sc
            if sc >= self.high_thresh:
                high_dets.append(det_copy)
            elif sc >= self.low_thresh:
                low_dets.append(det_copy)

        # 2. Bước ghép cặp 1: Giữa tất cả active tracks và high-confidence detections
        matches_1, u_trk_1, u_det_high = self._associate(
            self._tracks, high_dets, self.match_cost_thresh
        )
        for t_idx, d_idx in matches_1:
            self._tracks[t_idx].update(high_dets[d_idx])

        # 3. Bước ghép cặp 2: Giữa các tracks chưa được ghép và low-confidence detections
        rem_tracks = [self._tracks[i] for i in u_trk_1]
        matches_2, u_trk_2_local, _ = self._associate(
            rem_tracks, low_dets, self.match_cost_thresh * 0.9
        )
        for local_t_idx, d_idx in matches_2:
            real_t_idx = u_trk_1[local_t_idx]
            self._tracks[real_t_idx].update(low_dets[d_idx])

        # 4. Khởi tạo Track mới cho các high-confidence detections chưa được ghép
        for d_idx in u_det_high:
            new_trk = _InternalPoseTrack(self._next_id, high_dets[d_idx])
            self._next_id += 1
            self._tracks.append(new_trk)

        # 5. Loại bỏ các tracks đã mất dấu quá max_age frames
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]

        # 6. Xuất danh sách các tracks đang hoạt động (cho phép coast tối đa 2 frames với track đã ổn định hits >= 3 khi bị nhòe chuyển động lúc ngã)
        active_outputs: list[TrackedPerson] = []
        for trk in self._tracks:
            is_updated = trk.time_since_update == 0 and (
                trk.hits >= self.min_hits or self._frame_count <= self.min_hits
            )
            is_coasting = (1 <= trk.time_since_update <= 2) and (trk.hits >= 3)
            if is_updated or is_coasting:
                active_outputs.append(trk.to_tracked_person())

        active_outputs.sort(key=lambda x: x.track_id)
        return active_outputs
