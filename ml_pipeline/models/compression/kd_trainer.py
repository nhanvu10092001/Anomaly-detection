"""PoseTrainer that feeds cached ViTPose teacher keypoints to ``PoseKDLoss`` (ultralytics 8.4.180).

Training label files carry 34 keypoints per person (17 GT, then 17 teacher with its score in column 3), so
Ultralytics augmentations (flip, mosaic, affine) transform teacher points exactly like GT. Only the *train*
dataset is built with ``kpt_shape = data["kd_kpt_shape"]`` (34) and a doubled ``flip_idx``; ``self.data`` keeps
``kpt_shape = [17, 3]`` so the model head, validation set and saved checkpoints stay plain 17-keypoint
``PoseModel``s.

Usage::

    YOLO("yolov8n-pose.pt").train(trainer=functools.partial(PoseKDTrainer, kd=KDConfig()), data=..., ...)
"""

from __future__ import annotations

from typing import Any

from ultralytics.data import build_yolo_dataset
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import unwrap_model

from ml_pipeline.models.compression.yolo_distillation_loss import KDConfig, PoseKDLoss

__all__ = ["PoseKDTrainer", "kd_flip_idx"]


def kd_flip_idx(flip_idx: list[int]) -> list[int]:
    """Horizontal-flip permutation for 34 keypoints: GT half as given, teacher half offset by 17."""
    return list(flip_idx) + [17 + i for i in flip_idx]


class PoseKDTrainer(PoseTrainer):
    """YOLO pose trainer with 34-keypoint train labels and the ViTPose KD criterion."""

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks: dict | None = None,
        kd: KDConfig | None = None,
    ):
        self.kd = kd if kd is not None else KDConfig()
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build the YOLO dataset; the train split reads 34 keypoints (GT + teacher) when ``kd_kpt_shape`` is set."""
        data = self.data
        if mode == "train" and "kd_kpt_shape" in data:
            data = {**data, "kpt_shape": list(data["kd_kpt_shape"]), "flip_idx": kd_flip_idx(data["flip_idx"])}
        model = unwrap_model(self.model)
        # self.model is still the cfg string before setup_model() (e.g. when building a dataset standalone)
        gs = max(int(model.stride.max()), 32) if hasattr(model, "stride") else 32
        return build_yolo_dataset(self.args, img_path, batch, data, mode=mode, rect=mode == "val", stride=gs)

    def _setup_train(self):
        """Run the stock setup, then attach ``PoseKDLoss`` to the model and its EMA.

        At the end of ``BaseTrainer._setup_train`` (8.4.180) the model is on its device with ``args`` set, and
        ``self.ema`` exists (also re-created there on resume); no batch or validation has run yet. Without this, the
        EMA (a deepcopy taken while ``criterion`` is None) would lazily build a plain 5-key ``v8PoseLoss`` during
        validation. ``save_model`` strips ``criterion`` from its snapshot, so checkpoints stay plain ``PoseModel``.
        """
        super()._setup_train()
        model = unwrap_model(self.model)
        model.criterion = PoseKDLoss(model, self.kd)
        if self.ema is not None:
            self.ema.ema.criterion = PoseKDLoss(self.ema.ema, self.kd)

    def plot_training_samples(self, batch: dict[str, Any], ni: int) -> None:
        """Plot training samples with the GT keypoints only (the teacher half is not drawn)."""
        nk = self.data["kpt_shape"][0]
        if "keypoints" in batch and batch["keypoints"].shape[1] > nk:
            batch = {**batch, "keypoints": batch["keypoints"][:, :nk]}
        super().plot_training_samples(batch, ni)
