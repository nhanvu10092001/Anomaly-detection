import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialSelfAttention(nn.Module):
    """Spatial Self-Attention: Học mối quan hệ không gian giữa 17 khớp xương trong cùng 1 frame."""
    def __init__(self, dim: int = 128, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B * T, V=17, C=dim)
        BT, V, C = x.shape
        qkv = self.qkv(x).reshape(BT, V, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(BT, V, C)
        out = self.proj(out)
        return out, attn

class TemporalSelfAttention(nn.Module):
    """Temporal Self-Attention: Học động học và gia tốc chuyển động qua 30 frames thời gian."""
    def __init__(self, dim: int = 128, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B * V, T=30, C=dim)
        BV, T, C = x.shape
        qkv = self.qkv(x).reshape(BV, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(BV, T, C)
        out = self.proj(out)
        return out, attn

class STTransformerBlock(nn.Module):
    """Khối Spatio-Temporal Transformer kết hợp cả không gian và thời gian."""
    def __init__(self, dim: int = 128, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.norm_s1 = nn.LayerNorm(dim)
        self.spatial_attn = SpatialSelfAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm_s2 = nn.LayerNorm(dim)
        self.spatial_mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

        self.norm_t1 = nn.LayerNorm(dim)
        self.temporal_attn = TemporalSelfAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm_t2 = nn.LayerNorm(dim)
        self.temporal_mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, B: int, T: int, V: int):
        # 1. Spatial Attention across 17 joints
        # x: (B, T, V, C) -> (B * T, V, C)
        x_s = x.reshape(B * T, V, -1)
        s_out, s_attn = self.spatial_attn(self.norm_s1(x_s))
        x_s = x_s + s_out
        x_s = x_s + self.spatial_mlp(self.norm_s2(x_s))

        # 2. Temporal Attention across T frames
        # Reshape sang (B, T, V, C) -> permute sang (B, V, T, C) -> (B * V, T, C)
        x_t = x_s.reshape(B, T, V, -1).permute(0, 2, 1, 3).reshape(B * V, T, -1)
        t_out, t_attn = self.temporal_attn(self.norm_t1(x_t))
        x_t = x_t + t_out
        x_t = x_t + self.temporal_mlp(self.norm_t2(x_t))

        # Trả lại shape ban đầu (B, T, V, C)
        out = x_t.reshape(B, V, T, -1).permute(0, 2, 1, 3)
        return out, s_attn, t_attn

class STTransformerAutoEncoder(nn.Module):
    """
    SOTA Spatial-Temporal Transformer AutoEncoder (Teacher Model 2):
    - Học cấu trúc giải phẫu sinh học qua 17 khớp (Spatial)
    - Học vận tốc và gia tốc cơ thể qua 30 frames (Temporal)
    - Trích xuất biểu diễn tiềm ẩn (Latent Feature) toàn diện để Distill sang Student.
    """
    def __init__(
        self,
        seq_len: int = 30,
        num_joints: int = 17,
        in_channels: int = 2,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 8,
        latent_dim: int = 128
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_joints = num_joints
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim

        # Nhúng tọa độ (x, y) sang embed_dim
        self.joint_embed = nn.Linear(in_channels, embed_dim)

        # Học Positional Embeddings cho cả không gian (17 khớp) và thời gian (30 frames)
        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, 1, num_joints, embed_dim))
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, seq_len, 1, embed_dim))

        # Encoder Blocks
        self.blocks = nn.ModuleList([
            STTransformerBlock(dim=embed_dim, num_heads=num_heads)
            for _ in range(depth)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # Latent Bottleneck
        self.to_latent = nn.Linear(seq_len * num_joints * embed_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, seq_len * num_joints * embed_dim)

        # Decoder Reconstruction Head
        self.decoder_norm = nn.LayerNorm(embed_dim)
        self.reconstruction_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, in_channels)
        )

        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)

    def encode(self, x):
        # x: (B, 30, 34) -> biến đổi sang (B, T=30, V=17, C=2)
        B = x.shape[0]
        x_reshaped = x.view(B, self.seq_len, self.num_joints, 2)

        h = self.joint_embed(x_reshaped)
        h = h + self.spatial_pos_embed + self.temporal_pos_embed

        for block in self.blocks:
            h, _, _ = block(h, B, self.seq_len, self.num_joints)

        h = self.encoder_norm(h)
        flat = h.reshape(B, -1)
        z = self.to_latent(flat)
        return z

    def decode(self, z):
        B = z.shape[0]
        h = self.from_latent(z).reshape(B, self.seq_len, self.num_joints, self.embed_dim)
        h = self.decoder_norm(h)
        recon_2d = self.reconstruction_head(h) # (B, 30, 17, 2)
        reconstructed = recon_2d.reshape(B, self.seq_len, -1) # (B, 30, 34)
        return reconstructed

    def forward(self, x):
        z = self.encode(x)
        reconstructed = self.decode(z)
        return reconstructed, z
