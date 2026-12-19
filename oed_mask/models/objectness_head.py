"""OLN class-agnostic objectness queries (training-only) and depthwise-separable center-surround micro-hazard refiner."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OLNObjectnessHead(nn.Module):
    """Training-only class-agnostic Mask-IoU localization head for N_u=20 objectness queries (43,265 params).

    Trained with Mask-IoU regression on matched positive instances and selective negative suppression
    on pure stuff and duplicate known-thing masks, then pruned at deployment.
    """

    def __init__(self, num_obj_queries: int = 20, hidden_dim: int = 256):
        super().__init__()
        self.num_obj_queries = int(num_obj_queries)
        self.hidden_dim = int(hidden_dim)
        self.query_embed = nn.Embedding(self.num_obj_queries, hidden_dim)
        self.query_feat = nn.Embedding(self.num_obj_queries, hidden_dim)
        self.iou_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    def predict_loc_quality(self, q_obj_out: torch.Tensor) -> torch.Tensor:
        """Predict localization quality scores in (0, 1) with shape (B, N_u)."""
        if self.num_obj_queries == 0 or q_obj_out.shape[1] == 0:
            return q_obj_out.new_empty((q_obj_out.shape[0], 0))
        return torch.sigmoid(self.iou_mlp(q_obj_out).squeeze(-1))


class MicroHazardCenterSurroundHead(nn.Module):
    """Depthwise-separable stride-2 center-surround refiner (2,914 active inference + 99 training-only params).

    Processes detached stride-2 mask features, upsampled epistemic energy, and closed-world mask coverage
    through narrow (d=1) minus wide (d=3) depthwise convolutions. In outlier-free mode (track_b_oe=False),
    the anomaly residual branch is bypassed so anom_logit equals the upsampled epistemic score.
    """

    def __init__(self, hr_dim: int = 32):
        super().__init__()
        in_ch = hr_dim + 2
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, hr_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, hr_dim),
        )
        self.dw_local = nn.Conv2d(hr_dim, hr_dim, kernel_size=3, padding=1, groups=hr_dim, bias=False)
        self.dw_wide = nn.Conv2d(hr_dim, hr_dim, kernel_size=3, padding=3, dilation=3, groups=hr_dim, bias=False)
        self.cs_lambda = nn.Parameter(torch.tensor(0.0))
        self.cs_norm = nn.GroupNorm(8, hr_dim)
        self.pw_fuse = nn.Sequential(
            nn.Conv2d(hr_dim, hr_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, hr_dim),
            nn.SiLU(inplace=True),
        )
        self.geom_head: nn.Conv2d | None = nn.Conv2d(hr_dim, 3, kernel_size=1, bias=True)
        self.anom_res_head = nn.Conv2d(hr_dim, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.anom_res_head.weight)
        nn.init.zeros_(self.anom_res_head.bias)

    def prune_for_deployment(self) -> int:
        """Remove the 99-parameter training-only center/offset geometric head for deployment."""
        if self.geom_head is None:
            return 0
        removed = sum(p.numel() for p in self.geom_head.parameters())
        self.geom_head = None
        return removed

    def forward(
        self,
        f_mask_s2: torch.Tensor,
        e_epis_s4: torch.Tensor,
        id_cov_s2: torch.Tensor,
        track_b_oe: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        h2, w2 = f_mask_s2.shape[-2:]
        e_up = F.interpolate(e_epis_s4.float(), size=(h2, w2), mode="bilinear", align_corners=False)
        x = torch.cat([f_mask_s2.detach().float(), e_up, id_cov_s2.detach().float()], dim=1)
        h0 = self.in_proj(x)
        h = F.silu(self.cs_norm(self.dw_local(h0) - F.softplus(self.cs_lambda) * self.dw_wide(h0)))
        h = self.pw_fuse(h)

        center_prob: torch.Tensor | None = None
        offset_xy: torch.Tensor | None = None
        if self.geom_head is not None:
            geom = self.geom_head(h)
            center_prob = torch.sigmoid(geom[:, 0:1])
            offset_xy = geom[:, 1:3]

        if track_b_oe:
            anom_logit = e_up + self.anom_res_head(h)
        else:
            anom_logit = e_up
        return anom_logit, center_prob, offset_xy
