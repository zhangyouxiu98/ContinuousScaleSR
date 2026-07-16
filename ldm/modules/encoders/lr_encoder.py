"""
LR encoders for super-resolution conditioning.

Classes:
    LRConvEncoder        – Fixed stride-2 encoder for 2x SR (legacy).
    AdaptiveLREncoder    – Adaptive encoder for continuous-scale SR.
                           Any input size → fixed 128×128 output.
    FourierScaleEmbedding – Fourier features + MLP for scale conditioning.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
#  Basic building block
# ===========================================================================

class ConvResBlock(nn.Module):
    """Simple 2D residual block without timestep conditioning.

    Conv → GroupNorm → SiLU → Conv → GroupNorm → +skip → SiLU
    """
    def __init__(self, channels, out_channels=None, dropout=0.0):
        super().__init__()
        out_channels = out_channels or channels
        self.in_conv = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, out_channels, kernel_size=3, padding=1),
        )
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.skip = (
            nn.Conv2d(channels, out_channels, kernel_size=1)
            if channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        h = self.in_conv(x)
        h = self.out_conv(h)
        return F.silu(h + self.skip(x))


# ===========================================================================
#  Legacy: fixed stride-2 encoder for 2× SR
# ===========================================================================

class LRConvEncoder(nn.Module):
    """Fixed stride-2 encoder: LR(3, 256, 256) → features(3, 128, 128).

    Used by config_sr_finetune_2x_paired.yaml.
    ~3.2k parameters.
    """
    def __init__(self, in_channels=3, out_channels=3, mid_channels=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.encoder(x)

    def encode(self, x):
        """Compatibility with LatentDiffusion.get_learned_conditioning."""
        return self.forward(x)


# ===========================================================================
#  Phase 1: Adaptive LR Encoder for continuous-scale SR
# ===========================================================================

class AdaptiveLREncoder(nn.Module):
    """Encoder supporting arbitrary LR sizes → fixed 128×128 feature map.

    Architecture:
        Conv(3→32) → ResBlock(32→64) → ResBlock(64→32)
        → AdaptiveAvgPool2d(128) → Conv(32→3)

    Input:  (B, 3, H, W)   where H=W ∈ [128, 256] depending on scale S.
    Output: (B, 3, 128, 128)

    ~35k parameters.
    """
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.res1 = ConvResBlock(32, 64)
        self.res2 = ConvResBlock(64, 32)
        self.pool = nn.AdaptiveAvgPool2d(128)
        self.head = nn.Sequential(
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        h = self.stem(x)          # (B, 32, H, W)
        h = self.res1(h)          # (B, 64, H, W)
        h = self.res2(h)          # (B, 32, H, W)
        h = self.pool(h)          # (B, 32, 128, 128)
        h = self.head(h)          # (B, 3, 128, 128)
        return h

    def encode(self, x):
        """Compatibility with LatentDiffusion.get_learned_conditioning."""
        return self.forward(x)


# ===========================================================================
#  Phase 3: Fourier Scale Embedding
# ===========================================================================

class FourierScaleEmbedding(nn.Module):
    """Map a continuous scale value to a 128×128 spatial feature map.

    S (scalar) → Fourier encoding → MLP → expand → (1, 128, 128)

    Uses the same Fourier feature pattern as NeRF / diffusion timestep embeddings.
    """

    def __init__(self, num_frequencies=8, embed_dim=128):
        super().__init__()
        self.num_frequencies = num_frequencies
        in_dim = 2 * num_frequencies  # sin + cos per frequency
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, embed_dim),
        )

    def forward(self, scale):
        """
        Args:
            scale: (B,) or scalar tensor of scale values, e.g. [2.5, 3.1, ...]
        Returns:
            (B, 1, 128, 128) scale feature maps
        """
        if scale.dim() == 0:
            scale = scale.unsqueeze(0)
        scale = scale.float()

        # Fourier encoding: sin/cos at log-spaced frequencies
        freqs = math.pi * (2.0 ** torch.arange(self.num_frequencies, device=scale.device))
        freqs = freqs.float()
        # (B, 1) * (F,) → (B, F)
        angles = scale.unsqueeze(-1) * freqs.unsqueeze(0)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, 2F)

        # MLP
        emb = self.mlp(fourier)  # (B, embed_dim)

        # Expand to spatial map
        out = emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 128, 128)  # (B, embed_dim, 128, 128)

        # Mean over embed_dim and add as single channel (1, 128, 128)
        # Or keep as full embed_dim — design choice: for now, project to 1 channel
        out = out.mean(dim=1, keepdim=True)  # (B, 1, 128, 128)
        return out