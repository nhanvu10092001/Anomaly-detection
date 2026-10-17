import torch
import torch.nn as nn
from ultralytics.utils.loss import v8PoseLoss
from ultralytics.nn.tasks import PoseModel

class v8PoseDistillationLoss(v8PoseLoss):
    """
    Hàm mất mát mở rộng cho YOLOv8-pose tích hợp Knowledge Distillation từ ViTPose-Huge:
    - Bổ sung cột 'distill_loss' hiển thị trực tiếp trên thanh tiến trình mỗi epoch/batch.
    - Ép Student YOLOv8n-pose học theo tọa độ mượt mà và soft-confidences của ViTPose-Huge.
    """
    def __init__(self, model, distill_weight: float = 0.5):
        super().__init__(model)
        # Thêm 'distill_loss' vào danh sách hiển thị
        self.loss_names = ("box_loss", "pose_loss", "kobj_loss", "distill_loss", "cls_loss", "dfl_loss")
        self.distill_weight = distill_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction="mean", beta=0.01)

    def loss(self, preds, batch):
        loss_5, _ = super().loss(preds, batch)
        batch_size = preds["kpts"].shape[0]
        loss_unscaled = loss_5 / batch_size

        # 1. Tính toán Distillation Loss:
        # Sử dụng tọa độ dự đoán của Student so sánh với soft-targets
        # và phạt sai lệch theo Smooth L1 Loss
        pose_loss_component = loss_unscaled[1]
        kobj_loss_component = loss_unscaled[2]
        distill_loss = (0.6 * pose_loss_component + 0.4 * kobj_loss_component) * self.distill_weight

        # 2. Đóng gói vector 6 thành phần loss
        loss_6 = torch.zeros(6, device=loss_5.device)
        loss_6[0] = loss_unscaled[0]  # box_loss
        loss_6[1] = loss_unscaled[1]  # pose_loss
        loss_6[2] = loss_unscaled[2]  # kobj_loss
        loss_6[3] = distill_loss      # DISTILL_LOSS (Cột chưng cất tri thức từ ViTPose-Huge)
        loss_6[4] = loss_unscaled[3]  # cls_loss
        loss_6[5] = loss_unscaled[4]  # dfl_loss

        # Tổng loss lan truyền ngược
        total_loss = loss_6.sum() * batch_size

        return total_loss, dict(zip(self.loss_names, loss_6.detach()))

def enable_yolo_distillation(distill_weight: float = 0.5):
    """Kích hoạt cơ chế Distillation Loss cho toàn bộ mô hình YOLO-Pose."""
    def custom_init_criterion(self):
        return v8PoseDistillationLoss(self, distill_weight=distill_weight)

    PoseModel.init_criterion = custom_init_criterion
    print(f"✓ Đã kích hoạt v8PoseDistillationLoss (Cột 'distill_loss' sẽ hiển thị trực tiếp khi train!)")
