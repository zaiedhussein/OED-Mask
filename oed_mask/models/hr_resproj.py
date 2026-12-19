"""Compact zero-initialized stride-2 high-resolution residual mask projection (30,832 parameters)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CompactHRResProj(nn.Module):
    """32-channel stride-2 high-resolution mask refinement applied at the final decoder layer.

    Zero-initialized residual projection g_hr ensures exact parity with the pretrained Mask2Former
    mask decoder at initialization.
    """

    def __init__(self, f4_dim: int = 256, hr_dim: int = 32, query_dim: int = 256):
        super().__init__()
        self.hr_stem = nn.Sequential(
            nn.Conv2d(3, hr_dim // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, hr_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(hr_dim // 2, hr_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, hr_dim),
            nn.SiLU(inplace=True),
        )
        self.w_down = nn.Conv2d(f4_dim, hr_dim, kernel_size=1, bias=False)
        self.ref_conv = nn.Sequential(
            nn.Conv2d(hr_dim, hr_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hr_dim),
            nn.SiLU(inplace=True),
        )
        self.g_hr = nn.Linear(query_dim, hr_dim, bias=True)
        nn.init.zeros_(self.g_hr.weight)
        nn.init.zeros_(self.g_hr.bias)

    def extract_hr_features(self, img_norm: torch.Tensor, f_mask_s4: torch.Tensor) -> torch.Tensor:
        """Compute stride-2 high-resolution mask features F_mask^{1/2}: (B, 32, H/2, W/2)."""
        stem = self.hr_stem(img_norm)
        f4_up = F.interpolate(self.w_down(f_mask_s4), size=stem.shape[-2:], mode="bilinear", align_corners=False)
        return self.ref_conv(stem + f4_up)

    def refine_masks(self, mask_logits_s4: torch.Tensor, query_embeds: torch.Tensor, f_mask_s2: torch.Tensor) -> torch.Tensor:
        """Compute Up2x(M^{1/4}) + <g_hr(q), F_mask^{1/2}> -> (B, N, H/2, W/2)."""
        m_up = F.interpolate(mask_logits_s4, size=f_mask_s2.shape[-2:], mode="bilinear", align_corners=False)
        q_hr = self.g_hr(query_embeds)
        res = torch.einsum("bnc,bchw->bnhw", q_hr, f_mask_s2)
        return m_up + res
