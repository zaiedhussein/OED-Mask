"""Dual-Knee Visibility-Confidence Transport (DK-VCT) and differentiable AUIoU surrogate loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TAU_GRID: tuple[float, ...] = tuple(j / 16.0 for j in range(16))
BETA_ANNEAL: float = 20.0
DELTA_END: float = 0.02


class DKVCTCalibrator(nn.Module):
    """Dual-Knee Visibility-Confidence Transport (24 learnable scalar parameters for 19 classes).

    Produces:
        c_vis: Visibility-only confidence calibrated from detached z_inv using a convex quadratic knee.
        c_full: Full pointwise-nested confidence satisfying 0 <= c_full(x) <= c_vis(x) <= 1 everywhere,
            combining detached c_vis with a class-IoU-guided power-sigmoid semantic gate.
    """

    def __init__(self, num_classes: int = 19):
        super().__init__()
        self.num_classes = int(num_classes)
        self.a0_vis = nn.Parameter(torch.full((self.num_classes,), 1.4))
        self.a1_vis = nn.Parameter(torch.tensor(0.8))
        self.a2_quad = nn.Parameter(torch.tensor(-1.2))
        self.z_knee = nn.Parameter(torch.tensor(0.1))
        self.gamma_val = nn.Parameter(torch.tensor(3.0))
        self.tau_shift = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _ste_clip01(sig: torch.Tensor) -> torch.Tensor:
        raw = (1.0 + 2.0 * DELTA_END) * sig - DELTA_END
        return raw.clamp(0.0, 1.0) + (raw - raw.detach()) * ((raw > 0.0) & (raw < 1.0)).float()

    def forward(
        self,
        z_inv: torch.Tensor,
        p_max: torch.Tensor,
        y_hat: torch.Tensor,
        ema_iou: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zi = z_inv.detach().float().squeeze(1) if z_inv.ndim == 4 else z_inv.detach().float()
        pm = p_max.detach().float().squeeze(1) if p_max.ndim == 4 else p_max.detach().float()
        yh = y_hat.detach().long().clamp(0, self.a0_vis.numel() - 1)

        zk = F.softplus(zi - self.z_knee)
        z_vis = self.a0_vis[yh] - F.softplus(self.a1_vis) * zi - 0.20 * F.softplus(self.a2_quad) * (zk * zk)
        c_vis = self._ste_clip01(torch.sigmoid(z_vis))

        iou_hat = ema_iou.detach().float().clamp(0.05, 0.95)[yh]
        cut = (iou_hat / (1.0 + iou_hat) + 0.15 * torch.tanh(self.tau_shift)).clamp(0.05, 0.85)
        g_pow = (pm.clamp(1e-4, 1.0) ** F.softplus(self.gamma_val)) * torch.sigmoid(6.0 * (pm - cut))
        c_full = torch.minimum(c_vis.detach(), c_vis.detach() * g_pow.clamp(0.0, 1.0))
        return c_vis, c_full


def compute_auiou_surrogates(
    c_vis: torch.Tensor,
    c_full: torch.Tensor,
    y_hat: torch.Tensor,
    y_gt: torch.Tensor,
    m_gt: torch.Tensor,
    ema_n: torch.Tensor,
    ema_d: torch.Tensor,
    taus: tuple[float, ...] = TAU_GRID,
    beta: float = BETA_ANNEAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable joint-EMA AUIoU surrogate losses for c_vis and c_full over the 16-point tau grid."""
    num_classes = ema_n.numel()
    valid_lbl = (y_gt >= 0) & (y_gt < num_classes)
    gt_oh = F.one_hot(y_gt.long().clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float() * valid_lbl.unsqueeze(1).float()
    pr_oh = F.one_hot(y_hat.detach().long().clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float() * valid_lbl.unsqueeze(1).float()
    inv_f = (1.0 - m_gt.float().clamp(0.0, 1.0)).unsqueeze(1)

    fp_b = (1.0 - gt_oh) * pr_oh
    n_b = gt_oh.sum((0, 2, 3))
    d_b = n_b + fp_b.sum((0, 2, 3))
    alpha = torch.clamp(d_b / (ema_d.detach().float() + 1e-6), min=1.0)
    base_n = alpha * ema_n.detach().float()
    base_d = alpha * ema_d.detach().float()
    base_iou = (base_n + 1.0) / (base_d + 1.0)
    num_coef = (inv_f - pr_oh) * gt_oh

    loss_vis = c_vis.new_tensor(0.0)
    loss_full = c_full.new_tensor(0.0)
    w_t = 1.0 / float(len(taus))
    for tau in taus:
        hv = torch.sigmoid(beta * (tau - c_vis.float())).unsqueeze(1)
        hf = torch.sigmoid(beta * (tau - c_full.float())).unsqueeze(1)
        uiou_v = (base_n + (num_coef * hv).sum((0, 2, 3)) + 1.0) / (base_d - (fp_b * inv_f * hv).sum((0, 2, 3)) + 1.0)
        uiou_f = (base_n + (num_coef * hf).sum((0, 2, 3)) + 1.0) / (base_d - (fp_b * inv_f * hf).sum((0, 2, 3)) + 1.0)
        loss_vis = loss_vis - w_t * (uiou_v - base_iou).mean()
        loss_full = loss_full - w_t * (uiou_f - base_iou).mean()
    return loss_vis, loss_full
