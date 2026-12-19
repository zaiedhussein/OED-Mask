"""Parameter-free multi-scale photometric visibility cues and normalized 2D coordinates."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhotometricCueBank(nn.Module):
    """Extracts 8-channel multi-scale photometric moments (7x7, 15x15) plus 2 normalized coordinate maps.

    Output channels at stride-4 spatial resolution (zero learnable parameters):
        [mu_L_7, std_L_7, dark_7, grad_7, mu_L_15, std_L_15, dark_15, grad_15, u, v] -> (B, 10, H/4, W/4).
    """

    def __init__(self, scales: tuple[int, ...] = (7, 15)):
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3), persistent=False)
        self.register_buffer(
            "luma_w",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    @torch.no_grad()
    def forward(self, img_01: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        """Compute photometric visibility moments and normalized coordinates.

        Args:
            img_01: Raw RGB image tensor in [0, 1] with shape (B, 3, H, W).
            target_hw: Target spatial resolution (H/4, W/4).

        Returns:
            Float32 tensor of shape (B, 10, H/4, W/4).
        """
        x = img_01.float().clamp(0.0, 1.0)
        batch_size = x.shape[0]
        luma = (x * self.luma_w.to(x.device)).sum(dim=1, keepdim=True)
        min_rgb = x.min(dim=1, keepdim=True).values
        gx = F.conv2d(luma, self.sobel_x.to(x.device), padding=1)
        gy = F.conv2d(luma, self.sobel_y.to(x.device), padding=1)
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        feats = []
        for k in self.scales:
            pad = k // 2
            mu = F.avg_pool2d(luma, kernel_size=k, stride=1, padding=pad)
            mu2 = F.avg_pool2d(luma * luma, kernel_size=k, stride=1, padding=pad)
            std = torch.sqrt((mu2 - mu * mu).clamp(min=1e-8))
            dark = -F.max_pool2d(-min_rgb, kernel_size=k, stride=1, padding=pad)
            g_avg = F.avg_pool2d(grad_mag, kernel_size=k, stride=1, padding=pad)
            feats.extend([mu, std, dark, g_avg])

        phot = torch.cat(feats, dim=1)
        phot = F.interpolate(phot, size=target_hw, mode="bilinear", align_corners=False)

        h4, w4 = target_hw
        yy = torch.linspace(0.0, 1.0, h4, device=x.device, dtype=torch.float32).view(1, 1, h4, 1).expand(batch_size, 1, h4, w4)
        xx = torch.linspace(0.0, 1.0, w4, device=x.device, dtype=torch.float32).view(1, 1, 1, w4).expand(batch_size, 1, h4, w4)
        return torch.cat([phot, xx, yy], dim=1)
