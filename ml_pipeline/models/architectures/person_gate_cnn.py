"""
Kiến trúc Stage 0: Micro Depthwise-Separable 2D-CNN (PersonPresenceCNN)
- Mục đích: Phân loại nhị phân siêu nhẹ (Có người = 1 vs Phòng trống/Không có người = 0)
- Input: Tensor RGB chuẩn hóa [0, 1] kích thước (B, 3, 128, 128)
- Output: Logit (B, 1) khi huấn luyện hoặc Xác suất Sigmoid (B, 1) khi xuất ONNX Runtime.
"""

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """Khối tích chập tách chiều sâu (Depthwise + Pointwise) giúp giảm 8-9 lần FLOPs."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.ReLU(inplace=True)

        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.depthwise(x)))
        x = self.act2(self.bn2(self.pointwise(x)))
        return x


class PersonPresenceCNN(nn.Module):
    """
    Mạng Micro-CNN phân loại sự hiện diện của người trong khung hình camera (Stage 0 Gate).
    Input: (B, 3, 128, 128) -> Output: (B, 1) logit.
    """

    def __init__(self, num_classes: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 128 -> 64
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableConv(16, 32, stride=2),   # 64 -> 32
            DepthwiseSeparableConv(32, 64, stride=2),   # 32 -> 16
            DepthwiseSeparableConv(64, 96, stride=2),   # 16 -> 8
            DepthwiseSeparableConv(96, 128, stride=2),  # 8 -> 4
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class PersonGateONNXWrapper(nn.Module):
    """Bọc thêm tầng Sigmoid để ONNX Runtime trả về trực tiếp xác suất p(person) trong [0, 1]."""

    def __init__(self, model: PersonPresenceCNN):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))
