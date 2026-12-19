"""Scale-invariant Product-Measure Diagonal Unbalanced Optimal Transport, stride-4 heteroscedastic NLL, and retention KD."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CITYSCAPES_STUFF_IDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


class ProductMeasureDiagGUOTLoss(nn.Module):
    """Unbalanced OT feature alignment, stride-4 heteroscedastic variance calibration, and frozen-teacher retention."""

    def __init__(
        self,
        num_classes: int = 19,
        sem_dim: int = 64,
        eps_ot: float = 0.05,
        rho: float = 0.50,
        lambda_geo: float = 1.5,
        sinkhorn_iters: int = 12,
        tau_distill: float = 2.0,
        ema_decay: float = 0.98,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.sem_dim = int(sem_dim)
        self.eps_ot = float(eps_ot)
        self.rho = float(rho)
        self.tau_uot = self.rho / (self.rho + self.eps_ot)
        self.lambda_geo = float(lambda_geo)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.tau_distill = float(tau_distill)
        self.ema_decay = float(ema_decay)

    @torch.no_grad()
    def solve_product_uot(
        self,
        f_tea_adv: torch.Tensor,
        f_tea_ref: torch.Tensor,
        s_adv: torch.Tensor,
        s_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve 12-step FP32 log-domain Sinkhorn UOT returning row-stochastic plan T_bar and weights gamma."""
        _, _, hs, ws = f_tea_adv.shape
        n_tok = hs * ws
        device = f_tea_adv.device
        fa = F.normalize(f_tea_adv.float().flatten(2).transpose(1, 2), dim=-1, eps=1e-6)
        fr = F.normalize(f_tea_ref.float().flatten(2).transpose(1, 2), dim=-1, eps=1e-6)

        yy = torch.linspace(0.0, 1.0, hs, device=device, dtype=torch.float32)
        xx = torch.linspace(0.0, 1.0, ws, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        geo_c = torch.cdist(coords, coords, p=2.0).pow(2).unsqueeze(0)
        cos_c = (1.0 - torch.bmm(fa, fr.transpose(1, 2))).clamp(0.0, 2.0)
        cost = cos_c + self.lambda_geo * geo_c

        eps_a = 1e-4 / float(n_tok)
        sa = s_adv.float().flatten(1).clamp(0.0, 1.0)
        sr = s_ref.float().flatten(1).clamp(0.0, 1.0)
        a = (sa + eps_a) / (sa.sum(dim=1, keepdim=True) + eps_a * n_tok)
        b = (sr + eps_a) / (sr.sum(dim=1, keepdim=True) + eps_a * n_tok)
        log_a = torch.log(a)
        log_b = torch.log(b)

        neg_c_eps = -cost / self.eps_ot
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)
        for _ in range(self.sinkhorn_iters):
            u = -self.tau_uot * torch.logsumexp(log_b.unsqueeze(1) + neg_c_eps + v.unsqueeze(1), dim=2)
            v = -self.tau_uot * torch.logsumexp(log_a.unsqueeze(2) + neg_c_eps + u.unsqueeze(2), dim=1)

        logits_row = log_b.unsqueeze(1) + neg_c_eps + v.unsqueeze(1)
        t_bar = F.softmax(logits_row, dim=2)
        r_i = torch.exp(torch.logsumexp(logits_row, dim=2) + u).clamp(0.0, 1.0)
        gamma = (sa * r_i).clamp(0.0, 1.0)
        return t_bar, gamma

    def guot_pair_loss(
        self,
        z_stu_adv: torch.Tensor,
        z_ref_target: torch.Tensor,
        f_tea_adv: torch.Tensor,
        f_tea_ref: torch.Tensor,
        s_adv: torch.Tensor,
        s_ref: torch.Tensor,
        s_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Heteroscedastic Gaussian NLL aligning adverse student features to UOT-transported clear targets."""
        _, _, hs, ws = z_stu_adv.shape
        t_bar, gamma = self.solve_product_uot(f_tea_adv, f_tea_ref, s_adv, s_ref)
        za = z_stu_adv.float().flatten(2).transpose(1, 2)
        zr = z_ref_target.detach().float().flatten(2).transpose(1, 2)
        z_trans = torch.bmm(t_bar, zr)
        sf_s = F.adaptive_avg_pool2d(s_feat.float(), (hs, ws)).flatten(1)
        mse = ((za - z_trans) ** 2).mean(dim=-1)
        nll = 0.5 * torch.exp(-sf_s) * mse + 0.5 * sf_s
        return (gamma * nll).sum() / (gamma.sum() + 1.0)

    def stride4_het_nll(
        self,
        z_sem: torch.Tensor,
        y_gt_s4: torch.Tensor,
        s_feat: torch.Tensor,
        mu_k: torch.Tensor,
        var_k: torch.Tensor,
        v_ch: torch.Tensor,
        s0: torch.Tensor,
        log_tau_sig: torch.Tensor,
    ) -> torch.Tensor:
        """Stride-4 heteroscedastic Gaussian NLL training s_feat with detached semantic features."""
        valid = (y_gt_s4 >= 0) & (y_gt_s4 < self.num_classes)
        if not valid.any():
            return z_sem.new_tensor(0.0)
        zf = z_sem.detach().float().permute(0, 2, 3, 1)[valid]
        yv = y_gt_s4.long()[valid]
        sf = s_feat.float().squeeze(1)[valid]
        s_plus = F.softplus(sf - s0.detach())
        sig2 = F.softplus(log_tau_sig.detach()) * torch.expm1(s_plus.clamp(0.0, 6.0))
        mu_v = mu_k.detach().float()[yv]
        vk_v = var_k.detach().float().clamp(min=1e-4)[yv]
        vc = v_ch.detach().float().unsqueeze(0)
        v_tot = vk_v + sig2.unsqueeze(1) * vc
        return 0.5 * (((zf - mu_v) ** 2) / v_tot + torch.log(v_tot)).mean()

    def retention_loss(
        self,
        stu_sem_logits: torch.Tensor,
        tea_sem_logits: torch.Tensor,
        stu_feat: torch.Tensor,
        tea_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Clear-weather frozen-teacher semantic KL and feature cosine retention loss."""
        temp = self.tau_distill
        log_p_s = F.log_softmax(stu_sem_logits.float() / temp, dim=1)
        p_t = F.softmax(tea_sem_logits.detach().float() / temp, dim=1)
        kl = (temp * temp) * F.kl_div(log_p_s, p_t, reduction="batchmean") / float(
            stu_sem_logits.shape[-2] * stu_sem_logits.shape[-1]
        )
        cos = 1.0 - F.cosine_similarity(stu_feat.float(), tea_feat.detach().float(), dim=1).mean()
        return kl + 0.5 * cos
