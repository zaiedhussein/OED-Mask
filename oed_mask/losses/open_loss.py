"""OLN class-agnostic objectness localization loss and Track-B outlier exposure margin hinge loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.rc_iop import max_iop


class OpenLocalizationAndOELoss(nn.Module):
    """Mask-IoU localization regression with pure-stuff and duplicate-thing IoP suppression plus OE margin hinge."""

    def __init__(self, lambda_iou: float = 2.0, lambda_neg: float = 0.5, m_ood: float = 2.5):
        super().__init__()
        self.lambda_iou = float(lambda_iou)
        self.lambda_neg = float(lambda_neg)
        self.m_ood = float(m_ood)

    @staticmethod
    def _mask_bce_dice(pred_logits: torch.Tensor, target_bin: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred_logits.float(), target_bin.float())
        p = torch.sigmoid(pred_logits.float())
        inter = (p * target_bin.float()).sum(dim=(-2, -1))
        denom = p.sum(dim=(-2, -1)) + target_bin.float().sum(dim=(-2, -1)) + 1.0
        dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
        return bce + dice

    def oln_objectness_loss(
        self,
        q_loc: torch.Tensor,
        masks_obj_logits: torch.Tensor,
        gt_pos_masks_list: list[torch.Tensor],
        gt_stuff_mask: torch.Tensor,
        gt_thing_masks_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute class-agnostic OLN Mask-IoU loss with selective stuff and known-thing IoP suppression."""
        batch_size, n_u, _, _ = masks_obj_logits.shape
        if n_u == 0:
            return q_loc.new_tensor(0.0)
        m_probs = torch.sigmoid(masks_obj_logits.float())
        total = q_loc.new_tensor(0.0)
        for b in range(batch_size):
            gt_pos = gt_pos_masks_list[b].float()
            matched_r: set[int] = set()
            if gt_pos.numel() > 0 and gt_pos.shape[0] > 0:
                p_flat = m_probs[b].flatten(1)
                g_flat = gt_pos.flatten(1)
                inter = torch.mm(p_flat, g_flat.t())
                union = p_flat.sum(1, keepdim=True) + g_flat.sum(1, keepdim=True).t() - inter + 1.0
                iou_mat = inter / union
                used_g: set[int] = set()
                pos_loss = q_loc.new_tensor(0.0)
                n_m = 0
                num_g = gt_pos.shape[0]
                for idx in torch.argsort(iou_mat.reshape(-1), descending=True).tolist():
                    r, g = idx // num_g, idx % num_g
                    if r in matched_r or g in used_g:
                        continue
                    matched_r.add(r)
                    used_g.add(g)
                    m_loss = self._mask_bce_dice(masks_obj_logits[b, r], gt_pos[g])
                    iou_gt = iou_mat[r, g].detach().clamp(0.0, 1.0)
                    iou_loss = F.smooth_l1_loss(q_loc[b, r].float(), iou_gt)
                    pos_loss = pos_loss + m_loss + self.lambda_iou * iou_loss
                    n_m += 1
                    if n_m >= min(n_u, num_g):
                        break
                total = total + pos_loss / float(max(1, n_m))

            unmatched = [r for r in range(n_u) if r not in matched_r]
            if unmatched:
                u_masks = m_probs[b, unmatched]
                stuff_m = gt_stuff_mask[b].float().unsqueeze(0)
                stuff_iop = max_iop(u_masks, stuff_m)
                th_m = (
                    gt_thing_masks_list[b].float()
                    if gt_thing_masks_list[b].numel() > 0
                    else u_masks.new_empty((0, u_masks.shape[-2], u_masks.shape[-1]))
                )
                dup_iop = max_iop(u_masks, th_m)
                neg_sel = (stuff_iop > 0.80) | (dup_iop > 0.50)
                if neg_sel.any():
                    u_q = q_loc[b, unmatched][neg_sel]
                    total = total + self.lambda_neg * (u_q * u_q).mean()
        return total / float(batch_size)

    def oe_margin_loss(self, e_epis_s4: torch.Tensor, oe_mask_s4: torch.Tensor) -> torch.Tensor:
        """Squared hinge margin pushing epistemic anomaly scores above m_ood on pasted outlier pixels."""
        om = oe_mask_s4.bool()
        if om.ndim == 3:
            om = om.unsqueeze(1)
        if not om.any():
            return e_epis_s4.new_tensor(0.0)
        return (F.relu(self.m_ood - e_epis_s4.float()[om]) ** 2).mean()
