"""Ring-Contrast Asymmetric-IoP (RC-IoP) small-hazard instance decoder and micro-hazard loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F

MAX_INSTANCES: int = 25
INV_AREA_SCALE: float = 8.0
SUPPRESS_GAMMA: float = 1.5
Z_LEVELS: tuple[float, ...] = (1.6, 2.5, 3.5)
RING_KERNEL: int = 7
RING_BONUS: float = 0.25
NMS_IOU: float = 0.45


def compute_micro_hazard_loss(
    anom_logit: torch.Tensor,
    center_prob: torch.Tensor,
    offset_xy: torch.Tensor,
    gt_anom: torch.Tensor,
    gt_center: torch.Tensor,
    gt_offset: torch.Tensor,
    inv_area_w: torch.Tensor,
    track_b_oe: bool = False,
    inv_area_scale: float = INV_AREA_SCALE,
) -> torch.Tensor:
    """Inverse-area-weighted focal + Dice + geometric center/offset loss for small road hazards."""
    gt_m = (gt_anom > 0.5).float()
    w_sz = 1.0 + inv_area_w.float().clamp(0.0, inv_area_scale) * gt_m
    c_loss = (F.mse_loss(center_prob.float(), gt_center.float(), reduction="none") * w_sz).mean()
    off_loss = (
        F.smooth_l1_loss(offset_xy.float(), gt_offset.float(), reduction="none") * gt_m * w_sz
    ).sum() / (gt_m.sum() + 1.0)
    if not track_b_oe:
        return 2.0 * c_loss + 0.25 * off_loss

    p = torch.sigmoid(anom_logit.float()).clamp(1e-5, 1.0 - 1e-5)
    bce = F.binary_cross_entropy_with_logits(anom_logit.float(), gt_m, reduction="none")
    pt = torch.where(gt_m > 0.5, p, 1.0 - p)
    focal = (((1.0 - pt) ** 2.0) * bce * w_sz).mean()
    dice = (
        1.0
        - (2.0 * (p * gt_m * w_sz).sum((1, 2, 3)) + 1.0)
        / (((p + gt_m) * w_sz).sum((1, 2, 3)) + 1.0)
    ).mean()
    return focal + 0.5 * dice + 2.0 * c_loss + 0.25 * off_loss


def max_iop(prop_masks: torch.Tensor, thing_masks: torch.Tensor) -> torch.Tensor:
    """Compute maximum Asymmetric Intersection-over-Proposal (IoP) against known thing masks."""
    if thing_masks.numel() == 0 or thing_masks.shape[0] == 0:
        return prop_masks.new_zeros((prop_masks.shape[0],))
    inter = torch.mm(prop_masks.flatten(1), thing_masks.flatten(1).t())
    return (inter / (prop_masks.flatten(1).sum(dim=1, keepdim=True) + 1.0)).max(dim=1).values.clamp(0.0, 1.0)


def _extract_z_ring_candidates(
    bw: torch.Tensor,
    z_map: torch.Tensor,
    min_area: int = 6,
    ring_kernel: int = RING_KERNEL,
    ring_bonus: float = RING_BONUS,
) -> list[tuple[float, torch.Tensor]]:
    h_full, w_full = bw.shape
    if int(bw.sum().item()) < min_area:
        return []
    bw_d = F.max_pool2d(bw.float()[None, None], 2, 2)[0, 0] > 0.5 if (h_full >= 128 and w_full >= 128) else bw
    h, w = bw_d.shape
    ids = torch.arange(1, h * w + 1, device=bw.device, dtype=torch.float32).view(1, 1, h, w) * bw_d.float()[None, None]
    for _ in range(28):
        nxt = F.max_pool2d(ids, 3, 1, 1) * bw_d.float()[None, None]
        if torch.equal(nxt, ids):
            break
        ids = nxt
    flat = ids[0, 0].long()
    uniq, cnts = torch.unique(flat[bw_d], return_counts=True)
    pad = ring_kernel // 2
    candidates: list[tuple[float, torch.Tensor]] = []
    for idx in torch.argsort(cnts, descending=True)[:16].tolist():
        cm_d = flat == uniq[idx]
        bm = (F.interpolate(cm_d.float()[None, None], size=(h_full, w_full), mode="nearest")[0, 0] > 0.5) & bw if (h != h_full) else cm_d
        area = int(bm.sum().item())
        if min_area <= area <= (h_full * w_full) // 3:
            dil = F.max_pool2d(bm.float()[None, None], ring_kernel, 1, pad)[0, 0] > 0.5
            ring = dil & (~bm)
            z_in = z_map[bm]
            ring_gap = float((z_in.mean() - z_map[ring].mean()).clamp(0.0, 4.0).item()) if ring.any() else 0.0
            base_s = float((0.65 * torch.quantile(z_in, 0.75) + 0.35 * z_in.mean()).item())
            score = base_s + ring_bonus * ring_gap
            candidates.append((score, bm))
    return candidates


@torch.no_grad()
def decode_rciop_instances(
    anom_logit: torch.Tensor,
    m_id_thing_probs: list[torch.Tensor] | None = None,
    z_levels: tuple[float, ...] = Z_LEVELS,
    ring_kernel: int = RING_KERNEL,
    ring_bonus: float = RING_BONUS,
    suppress_gamma: float = SUPPRESS_GAMMA,
    nms_iou: float = NMS_IOU,
    max_instances: int = MAX_INSTANCES,
    min_area: int = 6,
) -> list[dict[str, list]]:
    """Affine-invariant Z-level-set Ring-Contrast Asymmetric-IoP (RC-IoP) instance decoder.

    Args:
        anom_logit: Anomaly logit map of shape (B, 1, H, W).
        m_id_thing_probs: Optional per-image list of known closed-world thing probability masks (K_b, H, W).
        z_levels: Standardized Z-score thresholds for multi-level connected-component extraction.
        ring_kernel: Odd morphological dilation kernel size defining the local boundary contrast ring.
        ring_bonus: Additive weight on local ring prominence.
        suppress_gamma: Exponent on (1 - max_iop) known-thing duplicate suppression.
        nms_iou: Mask-IoU threshold for greedy non-maximum suppression.
        max_instances: Maximum decoded hazard instances per image.
        min_area: Minimum connected-component area at stride-2 resolution.

    Returns:
        Per-image list of dicts with keys 'masks' (list of bool tensors) and 'scores' (list of floats).
    """
    batch_size, _, h_full, w_full = anom_logit.shape
    results: list[dict[str, list]] = []
    for b in range(batch_size):
        al = anom_logit[b, 0].float()
        z_map = (al - al.mean()) / (al.std() + 1e-5)
        if m_id_thing_probs is not None and m_id_thing_probs[b].numel() > 0:
            m_th = m_id_thing_probs[b].float()
        else:
            m_th = al.new_empty((0, h_full, w_full))

        candidates: list[tuple[float, torch.Tensor]] = []
        for zt in z_levels:
            for raw_sc, bm in _extract_z_ring_candidates(
                z_map > zt,
                z_map,
                min_area=min_area,
                ring_kernel=ring_kernel,
                ring_bonus=ring_bonus,
            ):
                iop_k = float(max_iop(bm.float().unsqueeze(0), m_th)[0].item())
                score = raw_sc * ((1.0 - iop_k) ** suppress_gamma)
                if score > 0.5:
                    candidates.append((score, bm))

        candidates.sort(key=lambda x: x[0], reverse=True)
        masks: list[torch.Tensor] = []
        scores: list[float] = []
        for score, bm in candidates:
            if any(float((bm & prev).sum().item()) / float((bm | prev).sum().item() + 1.0) > nms_iou for prev in masks):
                continue
            masks.append(bm)
            scores.append(score)
            if len(masks) >= max_instances:
                break
        results.append({"masks": masks, "scores": scores})
    return results
