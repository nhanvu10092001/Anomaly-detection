import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbed(nn.Module):
    """Chia ảnh người (Crop) thành các patches kích thước patch_size x patch_size."""
    def __init__(self, img_size=(256, 192), patch_size=16, in_chans=3, embed_dim=1280):
        super().__init__()
        self.img_size = img_size
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)

class Attention(nn.Module):
    """Multi-Head Self Attention cho Vision Transformer."""
    def __init__(self, dim=1280, num_heads=16, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Sử dụng scaled_dot_product_attention tối ưu trên H100 FlashAttention
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)

class TransformerBlock(nn.Module):
    def __init__(self, dim=1280, num_heads=16, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class ViTPoseHuge(nn.Module):
    """
    ViTPose-Huge (Teacher Model):
    - Backbone: ViT-Huge (32 Transformer Blocks, dim=1280, 16 heads) ~ 650M Parameters
    - Input: Crop ảnh người (B, 3, 256, 192)
    - Head: Deconvolutional Layers -> 17 Keypoint Heatmaps kích thước (B, 17, 64, 48)
    """
    def __init__(
        self,
        img_size=(256, 192),
        patch_size=16,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        num_keypoints=17
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=embed_dim, num_heads=num_heads)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Deconvolutional Head để tái tạo Heatmap 64x48 từ features 16x12
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_keypoints, kernel_size=1)
        )
        self.grid_size = self.patch_embed.grid_size

    def forward(self, x):
        # x: (B, 3, 256, 192)
        h = self.patch_embed(x) + self.pos_embed
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)

        # Reshape sang 2D feature map: (B, embed_dim, 16, 12)
        B = h.shape[0]
        h = h.transpose(1, 2).reshape(B, -1, self.grid_size[0], self.grid_size[1])

        # Heatmaps: (B, 17, 64, 48)
        heatmaps = self.deconv(h)
        return heatmaps

    @torch.no_grad()
    def decode_keypoints(self, heatmaps: torch.Tensor):
        """Giải mã tọa độ keypoints (x, y, conf) từ ma trận Heatmaps (B, 17, H, W)."""
        B, K, H, W = heatmaps.shape
        flat = heatmaps.view(B, K, -1)
        confs, max_indices = torch.max(flat, dim=-1)

        y = (max_indices // W).float() / H
        x = (max_indices % W).float() / W

        keypoints = torch.stack([x, y, torch.sigmoid(confs)], dim=-1) # (B, 17, 3)
        return keypoints
