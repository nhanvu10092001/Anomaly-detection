import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossArchitecturePoseDistillationLoss(nn.Module):
    """
    Hàm mất mát chuyển giao tri thức đặc trưng khung xương (Cross-Architecture Pose Distillation):
    Teacher: ViTPose-Huge (Top-down Vision Transformer)
    Student: YOLOv8n-pose (One-stage Anchor-free CNN)

    Bao gồm 3 thành phần:
    1. L_coord: Smooth L1 Loss kéo tọa độ 17 khớp của Student khớp với Teacher.
    2. L_conf: Binary Cross-Entropy Loss chuyển giao độ tự tin tiềm ẩn (Soft Confidence) của Teacher.
    3. L_oks: Object Keypoint Similarity Loss tương đồng với metric đánh giá chuẩn của COCO.
    """
    def __init__(self, coord_weight: float = 2.0, conf_weight: float = 1.0, oks_weight: float = 1.5):
        super().__init__()
        self.coord_weight = coord_weight
        self.conf_weight = conf_weight
        self.oks_weight = oks_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction="mean", beta=0.01)
        self.bce = nn.BCELoss(reduction="mean")

        # Hệ số sigma chuẩn của 17 khớp COCO để tính OKS
        # Đầu gối/mắt cá chân có sigma lớn hơn mắt/mũi
        self.register_buffer(
            "sigmas",
            torch.tensor([
                0.026, 0.025, 0.025, 0.035, 0.035, # đầu
                0.079, 0.079, 0.072, 0.072, 0.062, 0.062, # tay
                0.107, 0.107, 0.087, 0.087, 0.089, 0.089  # chân
            ], dtype=torch.float32)
        )

    def forward(
        self,
        student_kps: torch.Tensor,   # Shape: (B, 17, 2) [x, y trong khoảng 0-1]
        student_confs: torch.Tensor, # Shape: (B, 17) [confidences]
        teacher_kps: torch.Tensor,   # Shape: (B, 17, 2) từ ViTPose
        teacher_confs: torch.Tensor  # Shape: (B, 17) từ ViTPose
    ) -> tuple[torch.Tensor, dict]:
        # 1. Coordinate Distillation Loss (Smooth L1)
        loss_coord = self.smooth_l1(student_kps, teacher_kps)

        # 2. Soft Confidence Distillation Loss (BCE)
        student_confs_clamped = torch.clamp(student_confs, 1e-6, 1.0 - 1e-6)
        loss_conf = self.bce(student_confs_clamped, teacher_confs)

        # 3. Object Keypoint Similarity (OKS) Distillation Loss
        # d^2 = (x_s - x_t)^2 + (y_s - y_t)^2
        dx = student_kps[..., 0] - teacher_kps[..., 0]
        dy = student_kps[..., 1] - teacher_kps[..., 1]
        dist_sq = dx ** 2 + dy ** 2 # (B, 17)

        variances = (2.0 * self.sigmas) ** 2 # (17,)
        oks_per_joint = torch.exp(-dist_sq / (variances + 1e-7))
        # OKS loss là 1 - OKS trung bình có trọng số theo confidence của Teacher
        oks_loss = 1.0 - torch.mean(oks_per_joint * teacher_confs)

        # Tổng hợp hàm mất mát
        total_loss = (
            self.coord_weight * loss_coord +
            self.conf_weight * loss_conf +
            self.oks_weight * oks_loss
        )

        loss_dict = {
            "loss_distill_total": total_loss.item(),
            "loss_coord": loss_coord.item(),
            "loss_conf": loss_conf.item(),
            "loss_oks": oks_loss.item()
        }
        return total_loss, loss_dict
