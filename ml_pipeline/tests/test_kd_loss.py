"""Tests for PoseKDLoss: real ViTPose -> YOLOv8n-pose KD on TAL-assigned anchors."""

import copy

import pytest
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils.loss import v8PoseLoss

from ml_pipeline.models.compression.yolo_distillation_loss import KDConfig, PoseKDLoss

KEYS = ["box_loss", "pose_loss", "kobj_loss", "cls_loss", "dfl_loss", "kd_kpt", "kd_vis"]


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = PoseModel("yolov8n-pose.yaml", nc=1, data_kpt_shape=(17, 3), verbose=False)
    m.args = get_cfg()
    m.train()
    return m


@pytest.fixture
def batch34():
    """2 images 320x320, 3 instances (2 in image 0, 1 in image 1), 34 kpts = 17 GT + 17 teacher."""
    g = torch.Generator().manual_seed(0)
    n = 3
    xy = torch.tensor([[0.3, 0.35], [0.7, 0.6], [0.5, 0.5]])
    wh = torch.tensor([[0.35, 0.5], [0.3, 0.45], [0.5, 0.7]])
    bboxes = torch.cat([xy, wh], 1)  # normalized xywh
    # GT keypoints: uniformly inside each box, visible (v=2)
    off = torch.rand(n, 17, 2, generator=g) - 0.5
    gt_xy = xy[:, None] + off * wh[:, None]
    gt = torch.cat([gt_xy, torch.full((n, 17, 1), 2.0)], -1)
    # Teacher keypoints: GT + small noise, score in [0.5, 1)
    t_xy = (gt_xy + 0.02 * torch.randn(n, 17, 2, generator=g)).clamp(0, 1)
    t_s = 0.5 + 0.5 * torch.rand(n, 17, 1, generator=g)
    teacher = torch.cat([t_xy, t_s], -1)
    return {
        "img": torch.rand(2, 3, 320, 320, generator=g),
        "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
        "cls": torch.zeros(n, 1),
        "bboxes": bboxes,
        "keypoints": torch.cat([gt, teacher], 1),
    }


def test_keys_and_shape(model, batch34):
    loss, items = PoseKDLoss(model, KDConfig())(model(batch34["img"]), batch34)
    assert list(items) == KEYS
    assert loss.shape == (7,) and items["kd_kpt"] > 0 and items["kd_vis"] > 0


def test_weight_zero_equals_v8poseloss(model, batch34):
    preds = model(batch34["img"])
    kd_loss, kd_items = PoseKDLoss(model, KDConfig(weight=0.0))(preds, batch34)
    gt_batch = {**batch34, "keypoints": batch34["keypoints"][:, :17]}
    ref_loss, _ = v8PoseLoss(model)(preds, gt_batch)
    torch.testing.assert_close(kd_loss[:5], ref_loss)
    assert kd_items["kd_kpt"] == 0 and kd_items["kd_vis"] == 0


def test_gt_terms_unaffected_by_kd(model, batch34):
    """GT terms with KD on must equal v8PoseLoss: KD must not reuse the in-place stride-divided boxes."""
    preds = model(batch34["img"])
    kd_loss, _ = PoseKDLoss(model, KDConfig())(preds, batch34)
    gt_batch = {**batch34, "keypoints": batch34["keypoints"][:, :17]}
    ref_loss, _ = v8PoseLoss(model)(preds, gt_batch)
    torch.testing.assert_close(kd_loss[:5], ref_loss)


def test_kd_branch_receives_pixel_boxes(model, batch34):
    """calculate_keypoints_loss divides target_bboxes by stride in place; the KD branch must still get the
    un-divided pixel boxes, i.e. each positive anchor's box equals one GT box in pixels."""
    crit = PoseKDLoss(model, KDConfig())
    seen = {}
    orig = crit.calculate_kd_loss

    def spy(masks, target_gt_idx, teacher_kpts, stride_tensor, target_bboxes_px, pred_kpts):
        seen["masks"], seen["boxes"] = masks.clone(), target_bboxes_px.clone()
        return orig(masks, target_gt_idx, teacher_kpts, stride_tensor, target_bboxes_px, pred_kpts)

    crit.calculate_kd_loss = spy
    crit(model(batch34["img"]), batch34)
    b = batch34["bboxes"]
    gt_xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) * 320
    pos = seen["boxes"][seen["masks"]]  # (n, 4)
    assert len(pos) > 0
    dist = (pos[:, None] - gt_xyxy[None]).abs().amax(-1).amin(-1)  # distance to closest GT box
    assert dist.max() < 1e-3


def test_val_batch17_gives_zero_kd(model, batch34):
    b17 = {**batch34, "keypoints": batch34["keypoints"][:, :17]}
    loss, items = PoseKDLoss(model, KDConfig())(model(b17["img"]), b17)
    assert list(items) == KEYS and loss.shape == (7,)
    assert items["kd_kpt"] == 0 and items["kd_vis"] == 0


def test_kd_kpt_zero_when_pred_matches_teacher(model):
    crit = PoseKDLoss(model, KDConfig())
    stride = 8.0
    a = 4
    masks = torch.tensor([[True, False, True, False]])
    target_gt_idx = torch.zeros(1, a, dtype=torch.long)
    stride_tensor = torch.full((a, 1), stride)
    teacher = torch.zeros(1, 1, 17, 3)
    teacher[..., 0] = torch.linspace(10, 60, 17)
    teacher[..., 1] = torch.linspace(5, 55, 17)
    teacher[..., 2] = 0.9  # >= tau
    boxes_px = torch.tensor([0.0, 0.0, 64.0, 64.0]).expand(1, a, 4).clone()
    pred = torch.randn(1, a, 17, 3)
    pred[0, masks[0], :, :2] = teacher[0, 0, :, :2] / stride

    kd_kpt, kd_vis = crit.calculate_kd_loss(masks, target_gt_idx, teacher, stride_tensor, boxes_px, pred)
    assert float(kd_kpt) == pytest.approx(0.0, abs=1e-6)
    assert torch.isfinite(kd_vis)

    # Non-vacuous: shifting predictions away from the teacher gives a positive loss.
    pred[0, masks[0], :, 0] += 2.0
    kd_kpt2, _ = crit.calculate_kd_loss(masks, target_gt_idx, teacher, stride_tensor, boxes_px, pred)
    assert kd_kpt2 > 1e-3
    # Boxes passed in must not be mutated.
    assert torch.equal(boxes_px, torch.tensor([0.0, 0.0, 64.0, 64.0]).expand(1, a, 4))


def test_low_score_teacher_points_ignored(model, batch34):
    b = copy.deepcopy(batch34)
    b["keypoints"][:, 17:, 2] = 0.1  # < tau = 0.3
    _, items = PoseKDLoss(model, KDConfig())(model(b["img"]), b)
    assert items["kd_kpt"] == 0
    # kd_vis is deliberately NOT masked by tau: low scores are a soft "not visible" target.
    assert items["kd_vis"] > 0


def test_zero_foreground_is_safe(model, batch34):
    """No instances -> no positive anchors: KD terms are zero, loss finite, backward works."""
    empty = {
        "img": batch34["img"],
        "batch_idx": torch.zeros(0),
        "cls": torch.zeros(0, 1),
        "bboxes": torch.zeros(0, 4),
        "keypoints": torch.zeros(0, 34, 3),
    }
    loss, items = PoseKDLoss(model, KDConfig())(model(empty["img"]), empty)
    assert list(items) == KEYS
    assert items["kd_kpt"] == 0 and items["kd_vis"] == 0
    assert torch.isfinite(loss).all()
    loss.sum().backward()


def test_gradient_flows_only_to_student(model, batch34):
    loss, _ = PoseKDLoss(model, KDConfig())(model(batch34["img"]), batch34)
    loss.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert not batch34["keypoints"].requires_grad  # teacher labels are constants


def test_kd_kpt_mixed_strides_matches_hand_computed_oks(model):
    """Each positive anchor uses its OWN stride for teacher coords and box area (grid units)."""
    crit = PoseKDLoss(model, KDConfig())
    strides = torch.tensor([8.0, 16.0, 8.0, 32.0])
    a = len(strides)
    masks = torch.ones(1, a, dtype=torch.bool)
    target_gt_idx = torch.zeros(1, a, dtype=torch.long)
    stride_tensor = strides[:, None]
    teacher = torch.zeros(1, 1, 17, 3)
    teacher[..., 0] = torch.linspace(10, 60, 17)
    teacher[..., 1] = torch.linspace(5, 55, 17)
    teacher[..., 2] = torch.linspace(0.4, 1.0, 17)  # all >= tau, distinct weights
    boxes_px = torch.tensor([0.0, 0.0, 64.0, 64.0]).expand(1, a, 4).clone()
    pred = torch.zeros(1, a, 17, 3)
    pred[0, :, :, :2] = teacher[0, 0, :, :2] / strides[:, None, None]

    kd_kpt, _ = crit.calculate_kd_loss(masks, target_gt_idx, teacher, stride_tensor, boxes_px, pred)
    assert float(kd_kpt) == pytest.approx(0.0, abs=1e-6)

    shift = 1.0  # grid units, on every anchor
    pred[0, :, :, 0] += shift
    kd_kpt2, _ = crit.calculate_kd_loss(masks, target_gt_idx, teacher, stride_tensor, boxes_px, pred)

    sigmas = crit.keypoint_loss.sigmas.cpu()
    score = teacher[0, 0, :, 2]
    per_anchor = []
    for s in strides:
        area = (64.0 / s) ** 2  # grid-unit box area for this anchor's stride
        e = shift**2 / ((2 * sigmas) ** 2 * (area + 1e-9) * 2)
        factor = 17 / (17 + 1e-9)
        per_anchor.append(factor * (1 - torch.exp(-e)) * score)
    expected = torch.stack(per_anchor).mean()
    assert float(kd_kpt2) == pytest.approx(float(expected), rel=1e-5)
    # Sanity: a single-stride computation (all stride 8) would differ, so the test is stride-sensitive.
    e8 = shift**2 / ((2 * sigmas) ** 2 * ((64.0 / 8) ** 2 + 1e-9) * 2)
    assert float(kd_kpt2) != pytest.approx(float(((1 - torch.exp(-e8)) * score).mean()), rel=1e-3)


def test_out_of_range_teacher_score_is_clamped_for_both_terms(model):
    """Scores > 1 are clamped once: kd_kpt weights and the kd_vis target both see 1.0."""
    crit = PoseKDLoss(model, KDConfig())
    a = 2
    masks = torch.ones(1, a, dtype=torch.bool)
    target_gt_idx = torch.zeros(1, a, dtype=torch.long)
    stride_tensor = torch.full((a, 1), 8.0)
    boxes_px = torch.tensor([0.0, 0.0, 64.0, 64.0]).expand(1, a, 4).clone()
    teacher = torch.zeros(1, 1, 17, 3)
    teacher[..., 0] = torch.linspace(10, 60, 17)
    teacher[..., 1] = torch.linspace(5, 55, 17)
    pred = torch.randn(1, a, 17, 3, generator=torch.Generator().manual_seed(0))
    t_hi, t_one = teacher.clone(), teacher.clone()
    t_hi[..., 2], t_one[..., 2] = 1.5, 1.0
    hi = crit.calculate_kd_loss(masks, target_gt_idx, t_hi, stride_tensor, boxes_px, pred)
    one = crit.calculate_kd_loss(masks, target_gt_idx, t_one, stride_tensor, boxes_px, pred)
    torch.testing.assert_close(hi[0], one[0])
    torch.testing.assert_close(hi[1], one[1])
