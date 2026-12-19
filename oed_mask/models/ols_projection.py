"""Closed-form training-only OLS orthogonal projection for strictly outlier-free deployment (OED-Mask OE-Free OLS)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class OLSOrthogonalProjector(nn.Module):
    """Fits closed-form OLS residuals of e_qry and l_het against the 4-term photometric basis on P1 ID pixels.

    Basis: psi(s) = [1, s_feat, s_plus, tanh(s_feat / 2.5)]^T.
    Output: E_OE-Free^perp(x) = r_tilde_qry(x) + het_weight * r_tilde_het(x),
    where r_tilde denotes median-and-MAD standardization locked on P1 training data.
    """

    def __init__(self, het_weight: float = 0.15, ridge: float = 1e-4):
        super().__init__()
        self.het_weight = float(het_weight)
        self.ridge = float(ridge)
        self.register_buffer("beta_qry", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("beta_het", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("med_qry", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("mad_qry", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("med_het", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("mad_het", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("s0", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False))

    @staticmethod
    def _basis_np(s_feat: np.ndarray, s0: float) -> np.ndarray:
        s = s_feat.astype(np.float64)
        s_plus = np.log1p(np.exp(np.clip(s - s0, -20.0, 20.0)))
        return np.stack([np.ones_like(s), s, s_plus, np.tanh(s / 2.5)], axis=-1)

    def _basis_torch(self, s_feat: torch.Tensor) -> torch.Tensor:
        sf = s_feat.detach().float()
        s_plus = F.softplus(sf - self.s0)
        return torch.stack([torch.ones_like(sf), sf, s_plus, torch.tanh(sf / 2.5)], dim=-1)

    @torch.no_grad()
    def fit_from_arrays(
        self,
        e_qry_id: np.ndarray,
        l_het_id: np.ndarray,
        s_feat_id: np.ndarray,
        s0: float = 0.0,
    ) -> dict[str, list[float] | float]:
        """Fit closed-form ridge-stabilized OLS coefficients strictly on P1 ID pixel arrays."""
        psi = self._basis_np(s_feat_id.reshape(-1), float(s0))
        yq = e_qry_id.reshape(-1).astype(np.float64)
        yh = l_het_id.reshape(-1).astype(np.float64)

        gram = psi.T @ psi + self.ridge * np.eye(4, dtype=np.float64)
        bq = np.linalg.solve(gram, psi.T @ yq)
        bh = np.linalg.solve(gram, psi.T @ yh)

        rq = yq - psi @ bq
        rh = yh - psi @ bh

        mq = float(np.median(rq))
        mad_q = max(1e-4, float(np.median(np.abs(rq - mq))) * 1.4826)
        mh = float(np.median(rh))
        mad_h = max(1e-4, float(np.median(np.abs(rh - mh))) * 1.4826)

        self.beta_qry.copy_(torch.from_numpy(bq.astype(np.float32)))
        self.beta_het.copy_(torch.from_numpy(bh.astype(np.float32)))
        self.med_qry.fill_(mq)
        self.mad_qry.fill_(mad_q)
        self.med_het.fill_(mh)
        self.mad_het.fill_(mad_h)
        self.s0.fill_(float(s0))
        self.fitted.fill_(True)

        return {
            "beta_qry": [round(float(v), 6) for v in bq],
            "beta_het": [round(float(v), 6) for v in bh],
            "med_qry": mq,
            "mad_qry": mad_q,
            "med_het": mh,
            "mad_het": mad_h,
            "s0": float(s0),
            "het_weight": self.het_weight,
        }

    def forward(self, e_qry: torch.Tensor, l_het: torch.Tensor, s_feat: torch.Tensor) -> torch.Tensor:
        """Project raw query energy and heteroscedastic distance orthogonally onto s_feat basis."""
        if not bool(self.fitted.item()):
            raise RuntimeError("OLSOrthogonalProjector must be fitted on P1 ID pixels before inference.")
        psi = self._basis_torch(s_feat)
        pred_q = torch.einsum("...k,k->...", psi, self.beta_qry.to(psi.device))
        pred_h = torch.einsum("...k,k->...", psi, self.beta_het.to(psi.device))
        r_q = (e_qry.float() - pred_q - self.med_qry.to(psi.device)) / self.mad_qry.to(psi.device)
        r_h = (l_het.float() - pred_h - self.med_het.to(psi.device)) / self.mad_het.to(psi.device)
        return r_q + self.het_weight * r_h
