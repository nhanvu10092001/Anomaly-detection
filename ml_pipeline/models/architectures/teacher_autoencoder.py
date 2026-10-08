import torch
import torch.nn as nn

class TeacherAutoEncoder(nn.Module):
    """
    Teacher Model (Bự & Chính xác cao):
    Kiến trúc Deep Bidirectional GRU AutoEncoder:
    - Input: Tensor chuỗi khung xương (batch_size, seq_len=30, features=34)
    - Encoder: Bi-GRU 2 lớp (hidden_size=64 -> 128 chiều hai chiều) + Linear chiếu xuống latent_dim=128
    - Decoder: GRU 2 lớp + MLP reconstruction head
    - Output: (reconstructed, latent_vector) phục vụ cả suy luận và Knowledge Distillation.
    """
    def __init__(self, seq_len: int = 30, num_features: int = 34, hidden_dim: int = 64, latent_dim: int = 128):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        self.fc_latent = nn.Linear(hidden_dim * 2, latent_dim)

        # Decoder
        self.fc_dec_init = nn.Linear(latent_dim, hidden_dim * 2)
        self.decoder_gru = nn.GRU(
            input_size=latent_dim,
            hidden_size=hidden_dim * 2,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        self.reconstruction_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_features)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 34)
        _, h_n = self.encoder_gru(x)
        # Ghép 2 chiều cuối cùng của lớp trên cùng: (B, hidden_dim * 2)
        h_last = torch.cat((h_n[-2], h_n[-1]), dim=-1)
        z = self.fc_latent(h_last)  # (B, latent_dim)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # Lặp vector z qua toàn bộ T thời điểm: (B, T, latent_dim)
        z_expanded = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        h0 = self.fc_dec_init(z).unsqueeze(0).repeat(2, 1, 1) # (2, B, hidden*2)
        out, _ = self.decoder_gru(z_expanded, h0)
        reconstructed = self.reconstruction_head(out) # (B, T, 34)
        return reconstructed

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        reconstructed = self.decode(z)
        return reconstructed, z
