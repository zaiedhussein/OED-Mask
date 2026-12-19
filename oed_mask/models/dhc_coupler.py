"""Two-Basis Decorrelated Heteroscedastic Couplers (2B-DHC for OED-Mask and 2B-DHC-MM for OED-Mask-MM)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_E: float = 1e-4
EPS_V: float = 1e-4


class TwoBasisDHCCoupler(nn.Module):
    """Subexponential Two-Basis Decorrelated Heteroscedastic Epistemic Coupler (10 learnable scalars).

    Inflates diagonal class-prototype variance subexponentially via s_plus^p (p in (1, 2)), applies
    two-basis photometric decorrelation over (s_feat, s_plus), and fuses standardized query energy and
    heteroscedastic distance via visibility-gated log-sum-exp pooling.
    """

    def __init__(self, num_classes: int = 19):
        super().__init__()
        self.num_classes = int(num_classes)
        self.s0 = nn.Parameter(torch.tensor(0.0))
        self.log_tau_sig = nn.Parameter(torch.tensor(-1.0))
        self.p_exp = nn.Parameter(torch.tensor(0.0))
        self.lam_ld = nn.Parameter(torch.tensor(0.0))
        self.beta_comp = nn.Parameter(torch.tensor(0.0))
        self.beta_het = nn.Parameter(torch.tensor(0.0))
        self.beta_het_pos = nn.Parameter(torch.tensor(0.0))
        self.w0 = nn.Parameter(torch.tensor(0.0))
        self.kappa_d = nn.Parameter(torch.tensor(0.5))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def _compute_het_and_query(
        self,
        z_sem: torch.Tensor,
        cls_logits: torch.Tensor,
        mask_logits_s2: torch.Tensor,
        sf: torch.Tensor,
        s_plus: torch.Tensor,
        mu_k: torch.Tensor,
        var_k: torch.Tensor,
        v_ch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, dim, h4, w4 = z_sem.shape
        zf = z_sem.float()
        pwr = 1.0 + torch.sigmoid(self.p_exp)
        sig2 = F.softplus(self.log_tau_sig) * (s_plus.clamp(1e-4, 6.0) ** pwr)
        vc = v_ch.detach().float().view(1, dim, 1, 1)
        mu_d = mu_k.detach().float()
        vk_d = var_k.detach().float().clamp(min=1e-4)

        with torch.no_grad():
            best_nll = torch.full((batch_size, h4, w4), float("inf"), device=zf.device, dtype=torch.float32)
            k_star = torch.zeros((batch_size, h4, w4), device=zf.device, dtype=torch.long)
            for k in range(self.num_classes):
                v_k = vk_d[k].view(1, dim, 1, 1) + sig2 * vc
                dk = zf - mu_d[k].view(1, dim, 1, 1)
                nll_k = (dk * dk / v_k).sum(dim=1) + torch.log(v_k).sum(dim=1)
                better = nll_k < best_nll
                best_nll = torch.where(better, nll_k, best_nll)
                k_star = torch.where(better, torch.full_like(k_star, k), k_star)

        mu_sel = mu_d[k_star].permute(0, 3, 1, 2)
        vk_sel = vk_d[k_star].permute(0, 3, 1, 2)
        v_tot = vk_sel + sig2 * vc
        log_ratio = torch.log(v_tot / vk_sel).mean(dim=1, keepdim=True)
        l_het = (
            torch.log(((zf - mu_sel) ** 2 / v_tot).sum(dim=1, keepdim=True) / float(dim) + EPS_V)
            + 0.25 * torch.tanh(self.lam_ld) * log_ratio
        )

        cl_d = cls_logits.detach().float()
        rel_l = cl_d[..., : self.num_classes] - cl_d[..., self.num_classes : self.num_classes + 1]
        e_rel = torch.exp(6.0 * torch.tanh(rel_l / 6.0))
        pi_id = (1.0 - F.softmax(cl_d, dim=-1)[..., self.num_classes]).clamp(0.0, 1.0)
        m_s4 = F.interpolate(torch.sigmoid(mask_logits_s2.detach().float()), size=(h4, w4), mode="bilinear", align_corners=False)
        e_tot = torch.einsum("bqhw,bq,bq->bhw", m_s4 * m_s4, pi_id * pi_id, e_rel.sum(dim=-1)).unsqueeze(1)
        e_qry_raw = math.log(float(self.num_classes)) - torch.log(e_tot + EPS_E)
        return l_het, e_qry_raw

    def forward(
        self,
        z_sem: torch.Tensor,
        cls_logits: torch.Tensor,
        mask_logits_s2: torch.Tensor,
        s_feat: torch.Tensor,
        mu_k: torch.Tensor,
        var_k: torch.Tensor,
        v_ch: torch.Tensor,
        ema_stats: dict[str, float],
        id_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sf = s_feat.detach().float().unsqueeze(1) if s_feat.ndim == 3 else s_feat.detach().float()
        s_plus = F.softplus(sf - self.s0)
        l_het, e_qry_raw = self._compute_het_and_query(z_sem, cls_logits, mask_logits_s2, sf, s_plus, mu_k, var_k, v_ch)
        e_qry = e_qry_raw - F.softplus(self.beta_comp) * s_plus

        z_het = (l_het - float(ema_stats["het_mean"])) / (float(ema_stats["het_std"]) + 1e-4)
        decorr = self.beta_het * sf + self.beta_het_pos * s_plus
        z_het_o = z_het - decorr
        z_qry = (e_qry - float(ema_stats["qry_mean"])) / (float(ema_stats["qry_std"]) + 1e-4)

        alpha = (torch.sigmoid(self.w0) * torch.exp(-F.softplus(self.kappa_d) * s_plus.clamp(0.0, 6.0))).clamp(0.05, 0.95)
        tau = (0.35 + F.softplus(self.log_temp)).clamp(0.35, 3.0)
        a_q = (z_qry / tau + torch.log(alpha)).clamp(-20.0, 20.0)
        a_h = (z_het_o / tau + torch.log(1.0 - alpha)).clamp(-20.0, 20.0)
        e_epis = tau * torch.logaddexp(a_q, a_h)

        loss_orth = e_epis.new_tensor(0.0)
        if id_mask is not None and id_mask.any():
            m_b = id_mask.bool().unsqueeze(1) if id_mask.ndim == 3 else id_mask.bool()
            a_hd = ((z_het.detach() - decorr) / tau + torch.log(1.0 - alpha)).clamp(-20.0, 20.0)
            e_orth = tau * torch.logaddexp(a_q, a_hd)
            e_c = e_orth[m_b] - e_orth[m_b].mean()
            s_c = sf[m_b] - sf[m_b].mean()
            cov = (e_c * s_c).mean()
            loss_orth = (cov * cov) / ((e_c.var(unbiased=False) + EPS_V) * (s_c.var(unbiased=False) + EPS_V))

        return e_epis, l_het, e_qry, loss_orth


class MichaelisMentenDHCCoupler(TwoBasisDHCCoupler):
    """Glare-saturated Michaelis-Menten Epistemic Coupler (11 learnable scalars; OED-Mask-MM).

    Replaces unbounded linear degradation compensation with a bounded Michaelis-Menten saturation
    curve s_mm = s_plus / (1 + s_plus / k_m) and smoothly interpolates unit-L2 clear fusion with
    log-sum-exp adverse fusion.
    """

    def __init__(self, num_classes: int = 19):
        nn.Module.__init__(self)
        self.num_classes = int(num_classes)
        self.s0 = nn.Parameter(torch.tensor(0.0))
        self.log_tau_sig = nn.Parameter(torch.tensor(-1.0))
        self.p_exp = nn.Parameter(torch.tensor(0.0))
        self.lam_ld = nn.Parameter(torch.tensor(0.0))
        self.beta_comp = nn.Parameter(torch.tensor(0.0))
        self.beta_het = nn.Parameter(torch.tensor(0.0))
        self.beta_het_pos = nn.Parameter(torch.tensor(0.0))
        self.w_clear = nn.Parameter(torch.tensor(1.8))
        self.kappa_d = nn.Parameter(torch.tensor(0.4))
        self.mm_k = nn.Parameter(torch.tensor(0.5))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        z_sem: torch.Tensor,
        cls_logits: torch.Tensor,
        mask_logits_s2: torch.Tensor,
        s_feat: torch.Tensor,
        mu_k: torch.Tensor,
        var_k: torch.Tensor,
        v_ch: torch.Tensor,
        ema_stats: dict[str, float],
        id_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sf = s_feat.detach().float().unsqueeze(1) if s_feat.ndim == 3 else s_feat.detach().float()
        s_plus = F.softplus(sf - self.s0)
        l_het, e_qry_raw = self._compute_het_and_query(z_sem, cls_logits, mask_logits_s2, sf, s_plus, mu_k, var_k, v_ch)

        km = F.softplus(self.mm_k) + 0.25
        s_mm = s_plus / (1.0 + s_plus / km)
        e_qry = e_qry_raw - F.softplus(self.beta_comp) * s_mm

        z_het = (l_het - float(ema_stats["het_mean"])) / (float(ema_stats["het_std"]) + 1e-4)
        decorr = self.beta_het * sf + self.beta_het_pos * s_mm
        z_het_o = z_het - decorr
        z_qry = (e_qry - float(ema_stats["qry_mean"])) / (float(ema_stats["qry_std"]) + 1e-4)

        alpha = (torch.sigmoid(self.w_clear) / (1.0 + F.softplus(self.kappa_d) * s_plus.clamp(0.0, 6.0))).clamp(0.15, 0.95)
        tau = (0.35 + F.softplus(self.log_temp)).clamp(0.35, 3.0)
        e_lin = alpha * z_qry + torch.sqrt((1.0 - alpha * alpha).clamp(min=1e-4)) * z_het_o
        a_q = (z_qry / tau + torch.log(alpha)).clamp(-20.0, 20.0)
        a_h = (z_het_o / tau + torch.log(1.0 - alpha)).clamp(-20.0, 20.0)
        e_lse = tau * torch.logaddexp(a_q, a_h)

        g_mix = (s_plus / (1.0 + s_plus)).clamp(0.0, 1.0)
        e_epis = (1.0 - g_mix) * e_lin + g_mix * e_lse

        loss_orth = e_epis.new_tensor(0.0)
        if id_mask is not None and id_mask.any():
            m_b = id_mask.bool().unsqueeze(1) if id_mask.ndim == 3 else id_mask.bool()
            e_lin_d = alpha * z_qry + torch.sqrt((1.0 - alpha * alpha).clamp(min=1e-4)) * (z_het.detach() - decorr)
            a_hd = ((z_het.detach() - decorr) / tau + torch.log(1.0 - alpha)).clamp(-20.0, 20.0)
            e_orth = (1.0 - g_mix) * e_lin_d + g_mix * (tau * torch.logaddexp(a_q, a_hd))
            e_c = e_orth[m_b] - e_orth[m_b].mean()
            s_c = sf[m_b] - sf[m_b].mean()
            cov = (e_c * s_c).mean()
            loss_orth = (cov * cov) / ((e_c.var(unbiased=False) + EPS_V) * (s_c.var(unbiased=False) + EPS_V))

        return e_epis, l_het, e_qry, loss_orth
