"""Physics-bottlenecked two-channel aleatoric visibility head and visibility-precision cross-attention bias."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .photometric import PhotometricCueBank


class IsolatedAleatoricHead(nn.Module):
    """Early-appearance two-channel aleatoric head structurally isolated from top-down semantics.

    Consumes only Swin Stage-1 features C2 (bottlenecked 128 -> 32 ch) and parameter-free multi-scale
    photometric visibility cues (10 ch) so semantic novelty cannot leak into visibility predictions.

    Outputs:
        z_inv: (B, 1, H/4, W/4) in [-s_max, s_max], physical invalid-visibility log-odds.
        s_feat: (B, 1, H/4, W/4) in [-s_max, s_max], continuous feature-noise log-variance.
        p_vis: (B, 1, H/4, W/4) in (0, 1), calibrated invalid-visibility probability sigmoid(z_inv - b_vis).
    """

    def __init__(
        self,
        c2_dim: int = 128,
        bottleneck_dim: int = 32,
        hidden_dim: int = 64,
        s_max: float = 6.0,
        use_photometric: bool = True,
    ):
        super().__init__()
        self.s_max = float(s_max)
        self.use_photometric = bool(use_photometric)
        self.photometric = PhotometricCueBank(scales=(7, 15))
        self.c2_bottleneck = nn.Sequential(
            nn.Conv2d(c2_dim, bottleneck_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, bottleneck_dim),
            nn.SiLU(inplace=True),
        )
        in_ch = bottleneck_dim + 10
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1, bias=True),
        )
        self.b_vis = nn.Parameter(torch.tensor(2.5))

    def forward(self, c2: torch.Tensor, img_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h4, w4 = c2.shape[-2:]
        if self.use_photometric:
            phot_coords = self.photometric(img_01, (h4, w4))
        else:
            phot_coords = c2.new_zeros((c2.shape[0], 10, h4, w4), dtype=torch.float32)
        c2_low = self.c2_bottleneck(c2.float())
        raw = self.head(torch.cat([c2_low, phot_coords], dim=1))
        bounded = self.s_max * torch.tanh(raw / self.s_max)
        z_inv = bounded[:, 0:1]
        s_feat = bounded[:, 1:2]
        p_vis = torch.sigmoid(z_inv - self.b_vis)
        return z_inv, s_feat, p_vis


class VisibilityPrecisionCrossAttnBias(nn.Module):
    """Non-positive log-precision cross-attention bias: -softplus(eta_l) * softplus(sg(s_feat) - s_0).

    Uses 10 scalar parameters (9 per-layer log-weights + 1 shared knee threshold s_0) and applies
    a strict stop-gradient to s_feat so decoder semantic gradients cannot leak into the aleatoric head.
    """

    def __init__(self, num_layers: int = 9, init_eta: float = -4.0, init_s0: float = 0.0):
        super().__init__()
        self.eta_vis = nn.Parameter(torch.full((num_layers,), float(init_eta)))
        self.s0 = nn.Parameter(torch.tensor(float(init_s0)))

    def layer_bias(self, layer_idx: int, s_feat: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        """Return (B, 1, 1, H_l * W_l) non-positive additive cross-attention bias."""
        sf = F.interpolate(s_feat.detach().float(), size=target_hw, mode="bilinear", align_corners=False)
        alpha = F.softplus(self.eta_vis[layer_idx])
        bias = -alpha * F.softplus(sf - self.s0)
        return bias.flatten(2).unsqueeze(1)
