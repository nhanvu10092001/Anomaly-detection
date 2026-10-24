"""
Kiến trúc Stage 2 (Thay thế theo bài báo IEEE TII 2023 / arXiv:2503.07008):
SDFA — Structure Aware Discriminative Feature Aggregation for Efficient Human Fall Detection in Video
Tác giả gốc: Sania Zahan, Ghulam Mubashar Hassan, Ajmal Mian (IEEE Transactions on Industrial Informatics)

Thiết kế tương thích 100% với Edge AIoT Pipeline (17 khớp xương chuẩn COCO 2D, cửa sổ trượt T = 30 frames @ 10 Hz):
  1. Early Joint-Motion Stream Fusion (Section III-B):
     - Tách chuỗi đầu vào (B, 30, 34) thành nhánh Tọa độ khớp X_joint (B, 2, 30, 17)
       và nhánh Động học X_motion (B, 4, 30, 17) gồm Vận tốc (dX) + Gia tốc (d2X).
     - Đưa từng nhánh qua Conv1x1 + BatchNorm và cộng gộp (Scalar Addition):
       F(X) = ReLU(Conv1x1(BN(X_joint)) + Conv1x1(BN(X_motion))).
  2. Spatial Graph Convolutional Network — 2 lớp SGCN (Section III-C, Eq. 1 & 2):
     - Xây dựng ma trận kề giải phẫu học 17x17 chuẩn COCO (A_norm) kết hợp ma trận trọng số học được M_l (17x17)
       ở từng lớp để nắm bắt tương quan động giữa các khớp xương xa nhau.
     - Nhánh tắt (Residual Connection) sử dụng Spatial Max-Pooling qua 17 khớp để làm nổi bật khớp chuyển động mạnh nhất.
  3. Separable Temporal Convolutional Network — 2 lớp Sep-TCN (Section III-D):
     - Lớp Sep-TCN 1: Depthwise Temporal Conv (kernel 3, stride 1) + Pointwise Conv (1x1) + Temporal Max-Pool Residual.
     - Lớp Sep-TCN 2: Depthwise Temporal Conv (kernel 5, stride 2) + Pointwise Conv (1x1) + Temporal Max-Pool Residual.
  4. Randomized Spatio-Temporal Masking (Section III-E):
     - Khi huấn luyện (training=True), ngẫu nhiên che (mask) các khung hình và khớp xương rời rạc sau mỗi khối tích chập
       nhằm chống học vẹt (overfitting) vào tư thế nằm tĩnh. Khi suy luận ONNX (eval), tầng này tự động tắt.
  5. Global Average Pooling & Classification Head:
     - Gom đặc trưng toàn cục (Global Average Pooling) và phân loại xác suất té ngã p(fall) trong [0, 1].
"""

import numpy as np
import torch
import torch.nn as nn


def build_coco17_normalized_adjacency() -> np.ndarray:
    """
    Khởi tạo ma trận kề chuẩn hóa bậc D^(-1/2) * (A + I) * D^(-1/2) kích thước (17, 17)
    theo cấu trúc giải phẫu 17 khớp xương người chuẩn COCO của YOLOv8-Pose.
    """
    num_joints = 17
    edges = [
        # Đầu - Mặt
        (0, 1), (0, 2), (1, 3), (2, 4),
        # Thân trên - Cột sống - Hông
        (0, 5), (0, 6), (5, 6), (5, 11), (6, 12), (11, 12),
        # Hai tay
        (5, 7), (7, 9), (6, 8), (8, 10),
        # Hai chân
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]
    a = np.eye(num_joints, dtype=np.float32)
    for i, j in edges:
        a[i, j] = 1.0
        a[j, i] = 1.0

    deg = np.sum(a, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-6)))
    a_norm = d_inv_sqrt @ a @ d_inv_sqrt
    return a_norm.astype(np.float32)


class SpatioTemporalMasking(nn.Module):
    """
    Randomized Spatio-Temporal Masking (Section III-E của SDFA):
    Che ngẫu nhiên các frame thời gian và các khớp không gian rời rạc trong lúc train
    để buộc mô hình học quy luật động học tổng quát thay vì overfit vào tọa độ tĩnh.
    """

    def __init__(self, frame_drop_prob: float = 0.10, joint_drop_prob: float = 0.10):
        super().__init__()
        self.frame_drop_prob = frame_drop_prob
        self.joint_drop_prob = joint_drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        if x.ndim == 4:
            # x: (B, C, T, V)
            b, _, t, v = x.shape
            if self.frame_drop_prob > 0.0:
                keep_t = 1.0 - self.frame_drop_prob
                mask_t = (torch.rand((b, 1, t, 1), device=x.device, dtype=x.dtype) < keep_t).to(x.dtype) / keep_t
                x = x * mask_t
            if self.joint_drop_prob > 0.0:
                keep_v = 1.0 - self.joint_drop_prob
                mask_v = (torch.rand((b, 1, 1, v), device=x.device, dtype=x.dtype) < keep_v).to(x.dtype) / keep_v
                x = x * mask_v
        elif x.ndim == 3 and self.frame_drop_prob > 0.0:
            # x: (B, C, T)
            b, _, t = x.shape
            keep_t = 1.0 - self.frame_drop_prob
            mask_t = (torch.rand((b, 1, t), device=x.device, dtype=x.dtype) < keep_t).to(x.dtype) / keep_t
            x = x * mask_t
        return x


class EarlyJointMotionFusion(nn.Module):
    """
    Early Joint-Motion Stream Fusion (Section III-B của SDFA):
      F(X) = ReLU(Conv1x1(BN(X_joint)) + Conv1x1(BN(X_motion)))
    Sử dụng Conv1d(kernel_size=1) + BatchNorm1d để tự động fuse trọng số khi xuất ONNX INT8.
    """

    def __init__(self, joint_ch: int = 2, motion_ch: int = 4, embed_ch: int = 32):
        super().__init__()
        self.embed_ch = embed_ch
        self.stream_joint = nn.Sequential(
            nn.BatchNorm1d(joint_ch),
            nn.Conv1d(joint_ch, embed_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(embed_ch),
        )
        self.stream_motion = nn.Sequential(
            nn.BatchNorm1d(motion_ch),
            nn.Conv1d(motion_ch, embed_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(embed_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_joint: torch.Tensor, x_motion: torch.Tensor) -> torch.Tensor:
        # x_joint: (B, 2, T, V), x_motion: (B, 4, T, V)
        b, _, t, v = x_joint.shape
        j_flat = x_joint.reshape(b, 2, t * v)
        m_flat = x_motion.reshape(b, 4, t * v)
        fused = self.act(self.stream_joint(j_flat) + self.stream_motion(m_flat))
        return fused.reshape(b, self.embed_ch, t, v)


class SGCNBlock(nn.Module):
    """
    Spatial Graph Convolutional Network Block (Section III-C, Eq. 1 & 2 của SDFA):
      f_out = W_l(X * (A * M_l)^T)
    Kèm nhánh Residual dùng Spatial Max-Pooling qua 17 khớp xương.
    """

    def __init__(self, in_ch: int, out_ch: int, a_norm: np.ndarray, drop_prob: float = 0.08):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.register_buffer("a_norm", torch.tensor(a_norm, dtype=torch.float32))
        self.learnable_m = nn.Parameter(torch.ones_like(self.a_norm))

        self.conv_w = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.res_proj = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)
        self.masking = SpatioTemporalMasking(drop_prob, drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T, V=17)
        b, c_in, t, v = x.shape
        a_eff = self.a_norm * self.learnable_m                    # (17, 17)

        # Lan truyền đồ thị không gian trên 17 khớp: (B, C_in, T, V) x (V, V) -> (B, C_in, T, V)
        x_g = torch.matmul(x, a_eff.t())
        f_out = self.conv_w(x_g.reshape(b, c_in, t * v)).reshape(b, self.out_ch, t, v)

        # Residual connection kèm Spatial Max-Pooling qua 17 khớp xương (Section III-C)
        res = self.res_proj(x.reshape(b, c_in, t * v)).reshape(b, self.out_ch, t, v)
        spatial_max = torch.max(res, dim=3, keepdim=True)[0]      # (B, C_out, T, 1)

        out = self.act(f_out + res + 0.25 * spatial_max)
        return self.masking(out)


class SepTCNBlock(nn.Module):
    """
    Separable Temporal Convolutional Network Block (Section III-D của SDFA):
      - Depthwise Conv1d (kernel K, stride S, groups=C_in) + Pointwise Conv1d (1x1)
      - Nhánh Residual sử dụng Temporal Max-Pooling để tập trung vào các frame chuyển tiếp quan trọng.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, drop_prob: float = 0.08):
        super().__init__()
        pad = kernel_size // 2
        self.dw_pw = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.res_proj = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.temp_max_pool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=pad)
        self.act = nn.ReLU(inplace=True)
        self.masking = SpatioTemporalMasking(drop_prob, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        h = self.dw_pw(x)
        res = self.temp_max_pool(self.res_proj(x))
        out = self.act(h + res)
        return self.masking(out)


class SDFAFallClassifier(nn.Module):
    """
    Mô hình SDFA hoàn chỉnh cho Stage 2 (Temporal Skeleton Fall Detection):
      Input:  (B, 30, 34) — 30 khung hình x 17 khớp COCO 2D đã chuẩn hóa giải phẫu
      Output: (B, 1) — Logit của nhãn Fall (1)
    """

    def __init__(self, seq_len: int = 30, num_joints: int = 17):
        super().__init__()
        self.seq_len = seq_len
        self.num_joints = num_joints
        a_norm = build_coco17_normalized_adjacency()

        # 1. Early Joint-Motion Stream Fusion (B, 32, 30, 17)
        self.fusion = EarlyJointMotionFusion(joint_ch=2, motion_ch=4, embed_ch=32)

        # 2. Hai lớp Spatial Graph Convolutional Network (SGCN) + Spatial Max-Pool Residual
        self.sgcn1 = SGCNBlock(32, 48, a_norm, drop_prob=0.08)
        self.sgcn2 = SGCNBlock(48, 64, a_norm, drop_prob=0.08)

        # 3. Hai lớp Separable Temporal Convolutional Network (Sep-TCN) + Temporal Max-Pool Residual
        #    Gộp đặc trưng không gian 17 khớp (Mean + Max -> 128 kênh) trước khi qua 2 lớp Sep-TCN:
        #    Sep-TCN 1: kernel 3x1, stride 1 (T: 30 -> 30)
        #    Sep-TCN 2: kernel 5x1, stride 2 (T: 30 -> 15)
        self.sep_tcn1 = SepTCNBlock(128, 128, kernel_size=3, stride=1, drop_prob=0.08)
        self.sep_tcn2 = SepTCNBlock(128, 128, kernel_size=5, stride=2, drop_prob=0.10)

        # 4. Global Average Pooling & Classification Head (Section III-F)
        self.dropout = nn.Dropout(0.30)
        self.fc1 = nn.Linear(128, 64)
        self.act_head = nn.ReLU(inplace=True)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 30, 34) -> (B, 30, 17, 2)
        b = x.shape[0]
        x_j = x.reshape(b, self.seq_len, self.num_joints, 2)

        # Tính nhánh Motion (Vận tốc dX và Gia tốc d2X)
        zero_pad = x_j[:, :1, :, :] * 0.0
        vel = torch.cat([zero_pad, x_j[:, 1:, :, :] - x_j[:, :-1, :, :]], dim=1)
        acc = torch.cat([zero_pad, vel[:, 1:, :, :] - vel[:, :-1, :, :]], dim=1)
        x_m = torch.cat([vel * 3.0, acc * 3.0], dim=-1)           # (B, 30, 17, 4)

        x_joint = x_j.permute(0, 3, 1, 2)                         # (B, 2, 30, 17)
        x_motion = x_m.permute(0, 3, 1, 2)                        # (B, 4, 30, 17)

        # Stage A: Early Joint-Motion Fusion + 2-Layer SGCN
        h = self.fusion(x_joint, x_motion)                        # (B, 32, 30, 17)
        h = self.sgcn1(h)                                         # (B, 48, 30, 17)
        h = self.sgcn2(h)                                         # (B, 64, 30, 17)

        # Spatial Feature Aggregation across V=17 joints (Mean + Spatial Max) -> (B, 128, 30)
        h_mean = torch.mean(h, dim=3)
        h_max = torch.max(h, dim=3)[0]
        h_temp = torch.cat([h_mean, h_max], dim=1)                # (B, 128, 30)

        # Stage B: 2-Layer Separable TCN (3x1 stride 1 -> 5x1 stride 2)
        h_temp = self.sep_tcn1(h_temp)                            # (B, 128, 30)
        h_temp = self.sep_tcn2(h_temp)                            # (B, 128, 15)

        # Stage C: Global Average Pooling (Section III-F) & Classifier
        gap = torch.mean(h_temp, dim=-1)                          # (B, 128)
        out = self.dropout(self.act_head(self.fc1(gap)))
        return self.fc_out(out)


class SDFAONNXWrapper(nn.Module):
    """Bọc tầng Sigmoid để ONNX Runtime trả về trực tiếp xác suất ngã p(fall) trong [0, 1]."""

    def __init__(self, model: SDFAFallClassifier):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))
