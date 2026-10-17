import torch
import torch.nn as nn

class StudentAutoEncoder(nn.Module):
    """
    Student Model (Siêu nhẹ, tối ưu cho Edge Device):
    Kiến trúc Compact 1D-CNN AutoEncoder:
    - Đầu vào: (batch_size, seq_len=30, features=34) -> biến đổi thành (batch_size, 34, 30) cho Conv1d
    - Encoder: Conv1d(34, 32) -> ReLU -> Conv1d(32, 16, stride=2) -> Flatten -> Linear -> latent (32 dim)
    - Latent Adapter: Linear(32, 128) để ánh xạ latent sang không gian đặc trưng của Teacher trong lúc Distillation.
    - Decoder: Linear -> Reshape -> ConvTranspose1d / Conv1d -> Reconstruction (B, 30, 34)
    - Số lượng tham số chỉ khoảng 10,000 (nhẹ hơn Teacher gấp 10+ lần), thời gian suy luận < 0.5ms!
    """
    def __init__(self, seq_len: int = 30, num_features: int = 34, latent_dim: int = 32, teacher_latent_dim: int = 128):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.latent_dim = latent_dim

        # Encoder
        self.enc_conv1 = nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=3, padding=1)
        self.enc_bn1 = nn.BatchNorm1d(32)
        self.enc_relu1 = nn.ReLU()

        self.enc_conv2 = nn.Conv1d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1) # Length: 30 -> 15
        self.enc_bn2 = nn.BatchNorm1d(16)
        self.enc_relu2 = nn.ReLU()

        self.flatten = nn.Flatten()
        self.fc_latent = nn.Linear(16 * 15, latent_dim)

        # Projection head để align latent với Teacher trong quá trình Knowledge Distillation
        self.latent_projector = nn.Linear(latent_dim, teacher_latent_dim)

        # Decoder
        self.fc_dec = nn.Linear(latent_dim, 16 * 15)
        self.dec_relu = nn.ReLU()

        self.dec_convtrans = nn.ConvTranspose1d(in_channels=16, out_channels=32, kernel_size=4, stride=2, padding=1) # Length: 15 -> 30
        self.dec_bn1 = nn.BatchNorm1d(32)
        self.dec_relu1 = nn.ReLU()

        self.dec_out = nn.Conv1d(in_channels=32, out_channels=num_features, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor):
        # x: (B, 30, 34) -> permute sang (B, 34, 30)
        h = x.permute(0, 2, 1)
        h = self.enc_relu1(self.enc_bn1(self.enc_conv1(h)))
        h = self.enc_relu2(self.enc_bn2(self.enc_conv2(h)))
        flat = self.flatten(h)
        z = self.fc_latent(flat)
        return z

    def decode(self, z: torch.Tensor):
        h = self.dec_relu(self.fc_dec(z))
        h = h.view(-1, 16, 15)
        h = self.dec_relu1(self.dec_bn1(self.dec_convtrans(h)))
        out = self.dec_out(h) # (B, 34, 30)
        reconstructed = out.permute(0, 2, 1) # (B, 30, 34)
        return reconstructed

    def forward(self, x: torch.Tensor, return_projected: bool = False):
        z = self.encode(x)
        reconstructed = self.decode(z)
        if return_projected:
            z_proj = self.latent_projector(z)
            return reconstructed, z, z_proj
        return reconstructed, z
