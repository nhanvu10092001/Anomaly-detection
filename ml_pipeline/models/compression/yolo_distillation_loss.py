"""Real knowledge-distillation loss for the Stage 1 YOLOv8n-pose student (teacher: ViTPose-Huge).

Teacher keypoints are cached offline and appended to the training labels as 17 extra keypoints per person
(34 total: first 17 = GT, last 17 = teacher with its confidence score in the 3rd column), so Ultralytics
augmentations transform them exactly like GT. The student head stays 17 keypoints.

``PoseKDLoss`` splits the 34 points, computes the stock v8 pose loss on the GT half, and adds two KD terms
on the same TAL-assigned positive anchors:

* ``kd_kpt``: OKS-style ``KeypointLoss`` between student and teacher keypoints, weighted per point by the
  teacher score ``s`` and ignoring points with ``s < score_thresh``.
* ``kd_vis``: BCE-with-logits between the student visibility logit and the raw teacher score ``s``.

Batches with 17 keypoints (validation) or ``KDConfig.weight == 0`` give ``kd_kpt = kd_vis = 0``.
Written against ultralytics 8.4.180 (``v8PoseLoss.loss``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from ultralytics.utils.loss import v8PoseLoss
from ultralytics.utils.ops import xyxy2xywh

__all__ = ["KDConfig", "PoseKDLoss"]


@dataclass
class KDConfig:
    """Knowledge-distillation hyper-parameters."""

    weight: float = 1.0  # global KD multiplier (0 disables KD, used for the E1 baseline)
    score_thresh: float = 0.3  # teacher points with score below this are ignored by kd_kpt
    w_kpt: float = 1.0  # extra weight of kd_kpt (on top of hyp.pose)
    w_vis: float = 1.0  # extra weight of kd_vis (on top of hyp.kobj)


class PoseKDLoss(v8PoseLoss):
    """v8 pose loss + ViTPose KD terms on TAL-assigned positive anchors. Returns 7 loss items."""

    def __init__(self, model: torch.nn.Module, kd: KDConfig):
        super().__init__(model)
        self.kd = kd
        self.loss_names = (*self.loss_names, "kd_kpt", "kd_vis")

    def loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute (box, pose, kobj, cls, dfl, kd_kpt, kd_vis) * batch_size and the detached item dict."""
        nk = self.kpt_shape[0]
        keypoints = batch["keypoints"]
        if keypoints.shape[1] == 2 * nk:
            has_teacher = True
            gt_batch = {**batch, "keypoints": keypoints[:, :nk]}
        elif keypoints.shape[1] == nk:
            has_teacher = False
            gt_batch = batch
        else:
            raise ValueError(f"expected {nk} or {2 * nk} keypoints per instance, got {keypoints.shape[1]}")
        use_kd = has_teacher and self.kd.weight > 0

        pred_kpts = preds["kpts"].permute(0, 2, 1).contiguous()
        loss = torch.zeros(7, device=self.device)  # box, pose, kobj, cls, dfl, kd_kpt, kd_vis
        # TAL assignment runs exactly once; GT and KD terms share the same positive anchors.
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), det_loss, _ = (
            self.get_assigned_targets_and_loss(preds, gt_batch)
        )
        loss[0], loss[3], loss[4] = det_loss[0], det_loss[1], det_loss[2]

        batch_size = pred_kpts.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_kpts.dtype) * self.stride[0]
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # grid units

        if fg_mask.sum():
            # calculate_keypoints_loss divides target_bboxes by stride IN PLACE -> give it a copy so the
            # KD branch below still sees pixel boxes.
            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask,
                target_gt_idx,
                self._batch_keypoints(gt_batch, batch_size, imgsz),
                stride_tensor,
                target_bboxes.clone(),
                pred_kpts,
            )
            if use_kd:
                teacher_batch = {**batch, "keypoints": keypoints[:, nk:]}
                loss[5], loss[6] = self.calculate_kd_loss(
                    fg_mask,
                    target_gt_idx,
                    self._batch_keypoints(teacher_batch, batch_size, imgsz),
                    stride_tensor,
                    target_bboxes,
                    pred_kpts,
                )
        # WARNING: line below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += pred_kpts[..., :0].sum()

        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        loss[5] *= self.hyp.pose * self.kd.w_kpt * self.kd.weight
        loss[6] *= self.hyp.kobj * self.kd.w_vis * self.kd.weight

        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))

    def calculate_kd_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        teacher_kpts: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes_px: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Un-weighted (kd_kpt, kd_vis) on positive anchors.

        Args:
            masks: (B, A) bool positive-anchor mask from TAL.
            target_gt_idx: (B, A) index of the assigned object per anchor.
            teacher_kpts: (B, M, K, 3) teacher keypoints in pixels, 3rd column = teacher score.
            stride_tensor: (A, 1) anchor strides.
            target_bboxes_px: (B, A, 4) assigned boxes, xyxy pixels (NOT yet divided by stride). Not modified.
            pred_kpts: (B, A, K, 3) decoded student keypoints in grid units, 3rd column = visibility logit.
        """
        if not masks.any():
            zero = pred_kpts[..., :0].sum()  # zero that stays in the graph (DDP-safe)
            return zero, zero.clone()

        strides = stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks][:, None, None]  # (n, 1, 1)
        t_kpt = teacher_kpts[masks.nonzero(as_tuple=True)[0], target_gt_idx[masks]].clone()  # (n, K, 3)
        t_kpt[..., :2] /= strides
        area = xyxy2xywh(target_bboxes_px[masks] / strides[:, 0])[:, 2:].prod(1, keepdim=True)  # grid units
        pred_kpt = pred_kpts[masks]

        score = t_kpt[..., 2].clamp(0.0, 1.0)  # clamped once, shared by kd_kpt weights and the kd_vis target
        kpt_weight = score * (score >= self.kd.score_thresh)  # low-confidence teacher points fully masked
        kd_kpt = self.keypoint_loss(pred_kpt, t_kpt, kpt_weight, area)

        if pred_kpt.shape[-1] == 3:
            kd_vis = self.bce_pose(pred_kpt[..., 2], score)  # soft target: teacher score
        else:
            kd_vis = pred_kpt[..., :0].sum()
        return kd_kpt, kd_vis
