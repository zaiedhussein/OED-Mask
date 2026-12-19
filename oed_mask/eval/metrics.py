"""Uncertainty-aware segmentation (UIoU/AUIoU), exact 3-way Shapley attribution, calibration, OOD/OoDIS, and inference."""

from __future__ import annotations

import math
import numpy as np
from scipy import ndimage, stats
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_uiou_auiou(
    pred_cls: np.ndarray,
    conf_map: np.ndarray,
    gt_cls: np.ndarray,
    gt_invalid: np.ndarray,
    num_classes: int = 19,
    taus: tuple[float, ...] = tuple(j / 16.0 for j in range(16)),
) -> dict[str, float]:
    """Compute official UIoU and AUIoU using strict '<' abstention over the 16-point confidence grid."""
    valid_lbl = (gt_cls >= 0) & (gt_cls < num_classes)
    y = gt_cls[valid_lbl].astype(np.int64)
    yh = pred_cls[valid_lbl].astype(np.int64)
    conf = conf_map[valid_lbl].astype(np.float64)
    inv = gt_invalid[valid_lbl] > 0.5

    g_c = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = g_c > 0
    tp0 = np.bincount(y[yh == y], minlength=num_classes).astype(np.float64)
    fp0 = np.bincount(yh[yh != y], minlength=num_classes).astype(np.float64)
    miou = float((tp0[present] / (g_c[present] + fp0[present])).mean()) * 100.0

    muiou_list = []
    for tau in taus:
        abst = conf < tau
        keep = ~abst
        tp = np.bincount(y[keep & (yh == y)], minlength=num_classes).astype(np.float64)
        ti = np.bincount(y[abst & inv], minlength=num_classes).astype(np.float64)
        fp = np.bincount(yh[keep & (yh != y)], minlength=num_classes).astype(np.float64)
        uiou_c = (tp[present] + ti[present]) / (g_c[present] + fp[present])
        muiou_list.append(float(uiou_c.mean()) * 100.0)

    auiou = float(np.mean(muiou_list))
    return {"mIoU": miou, "AUIoU": auiou, "Delta_AUIoU": auiou - miou}


def exact_3way_shapley_auiou(
    pred_cls: np.ndarray,
    conf_map: np.ndarray,
    gt_cls: np.ndarray,
    gt_invalid: np.ndarray,
    num_classes: int = 19,
    taus: tuple[float, ...] = tuple(j / 16.0 for j in range(16)),
) -> dict[str, float]:
    """Exact 3-way Shapley decomposition of Delta-AUIoU over {G_inv, G_err, G_ok} with zero residual."""
    inv = gt_invalid > 0.5
    val_err = (~inv) & (pred_cls != gt_cls)
    val_ok = (~inv) & (pred_cls == gt_cls)
    groups = {"inv": inv, "err": val_err, "ok": val_ok}

    def v_coalition(mask_set: tuple[str, ...]) -> float:
        c_mod = np.ones_like(conf_map, dtype=np.float64)
        for g in mask_set:
            c_mod[groups[g]] = conf_map[groups[g]]
        return compute_uiou_auiou(pred_cls, c_mod, gt_cls, gt_invalid, num_classes, taus)["Delta_AUIoU"]

    vals = {}
    names = ("inv", "err", "ok")
    for mask_bits in range(8):
        subset = tuple(names[i] for i in range(3) if (mask_bits >> i) & 1)
        vals[subset] = v_coalition(subset)

    shap = {}
    for player in names:
        phi = 0.0
        others = [n for n in names if n != player]
        for b in range(4):
            s = tuple(others[j] for j in range(2) if (b >> j) & 1)
            w = math.factorial(len(s)) * math.factorial(3 - len(s) - 1) / 6.0
            s_with = tuple(n for n in names if n in s or n == player)
            phi += w * (vals[s_with] - vals[s])
        shap[player] = float(phi)

    total = vals[names]
    gross_pos = max(1e-9, shap["inv"] + max(0.0, shap["err"]))
    return {
        "Delta_AUIoU": float(total),
        "phi_inv": shap["inv"],
        "phi_err": shap["err"],
        "phi_ok": shap["ok"],
        "residual": float(total - (shap["inv"] + shap["err"] + shap["ok"])),
        "gross_inv_share": float(shap["inv"] / gross_pos),
    }


def compute_proper_calibration(probs: np.ndarray, targets_bin: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """Compute ECE-15, Brier score, NLL, and threshold-free AuPRC / AUROC."""
    p = np.clip(probs.reshape(-1).astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = (targets_bin.reshape(-1) > 0.5).astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        sel = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if np.any(sel):
            ece += (float(sel.sum()) / n) * abs(float(y[sel].mean()) - float(p[sel].mean()))
    auprc = float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    auroc = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return {"ECE15": ece, "Brier": brier, "NLL": nll, "AuPRC": auprc, "AUROC": auroc}


def compute_pixel_ood_metrics(
    scores: np.ndarray,
    ood_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute pixel-level OOD AP, AUROC, FPR@95%TPR, and TPR@5%FPR."""
    if valid_mask is not None:
        s = scores[valid_mask].astype(np.float64)
        y = (ood_mask[valid_mask] > 0.5).astype(np.int64)
    else:
        s = scores.reshape(-1).astype(np.float64)
        y = (ood_mask.reshape(-1) > 0.5).astype(np.int64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"AP": float("nan"), "AUROC": float("nan"), "FPR95": float("nan"), "TPR_at_5FPR": float("nan")}
    ap = float(average_precision_score(y, s)) * 100.0
    auroc = float(roc_auc_score(y, s)) * 100.0
    thr95 = float(np.quantile(pos, 0.05))
    fpr95 = float((neg >= thr95).mean()) * 100.0
    thr_neg5 = float(np.quantile(neg, 0.95))
    tpr5 = float((pos >= thr_neg5).mean()) * 100.0
    return {"AP": ap, "AUROC": auroc, "FPR95": fpr95, "TPR_at_5FPR": tpr5}


def compute_pixel_metrics_from_pairs(score_list, ood_list, valid_list, subsample_stride: int = 1) -> dict[str, float]:
    """Compute corpus-pooled pixel OOD AP, AUROC, and FPR95 across a list of image score maps."""
    s_all, y_all = [], []
    for s, o, v in zip(score_list, ood_list, valid_list):
        if subsample_stride > 1:
            s = s[::subsample_stride, ::subsample_stride]
            o = o[::subsample_stride, ::subsample_stride]
            v = v[::subsample_stride, ::subsample_stride]
        if not np.any(v):
            continue
        s_all.append(s[v].astype(np.float32))
        y_all.append(o[v].astype(np.uint8))
    if not s_all:
        return {"Pix_AP": float("nan"), "Pix_AUROC": float("nan"), "FPR95": float("nan")}
    sf = np.concatenate(s_all)
    yf = np.concatenate(y_all)
    pos, neg = sf[yf == 1], sf[yf == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"Pix_AP": float("nan"), "Pix_AUROC": float("nan"), "FPR95": float("nan")}
    ap = float(average_precision_score(yf, sf)) * 100.0
    auroc = float(roc_auc_score(yf, sf)) * 100.0
    thr95 = float(np.quantile(pos, 0.05))
    fpr95 = float((neg >= thr95).mean()) * 100.0
    return {"Pix_AP": round(ap, 3), "Pix_AUROC": round(auroc, 3), "FPR95": round(fpr95, 3)}


def cluster_hist_ap_bootstrap(scores_list, oods_list, valids_list, cluster_ids, n_bins=2048, n_boot=5000, seed=2027):
    """Vectorized Cluster-BCa 95% CI on pooled pixel AP using 2048-bin cluster histograms."""
    uniq_c = sorted(set(cluster_ids))
    num_g = len(uniq_c)
    lo, hi = float("inf"), float("-inf")
    for s, v in zip(scores_list, valids_list):
        sv = s[::2, ::2][v[::2, ::2]]
        if sv.size:
            lo = min(lo, float(sv.min()))
            hi = max(hi, float(sv.max()))
    edges = np.linspace(lo - 1e-5, hi + 1e-5, n_bins + 1)
    c_pos, c_neg = {}, {}
    pos_mat = np.zeros((num_g, n_bins), dtype=np.float64)
    neg_mat = np.zeros((num_g, n_bins), dtype=np.float64)
    for gi, c in enumerate(uniq_c):
        ph = np.zeros(n_bins, dtype=np.float64)
        nh = np.zeros(n_bins, dtype=np.float64)
        for s, o, v, ci in zip(scores_list, oods_list, valids_list, cluster_ids):
            if ci != c:
                continue
            s2, o2, v2 = s[::2, ::2], o[::2, ::2], v[::2, ::2]
            sv = s2[v2].astype(np.float32)
            ov = o2[v2]
            ph += np.histogram(sv[ov], bins=edges)[0]
            nh += np.histogram(sv[~ov], bins=edges)[0]
        c_pos[c] = ph[::-1]
        c_neg[c] = nh[::-1]
        pos_mat[gi] = ph[::-1]
        neg_mat[gi] = nh[::-1]

    def ap_vec(tp_m, fp_m):
        tot = np.maximum(tp_m.sum(axis=-1, keepdims=True), 1.0)
        tp_c = np.cumsum(tp_m, axis=-1)
        fp_c = np.cumsum(fp_m, axis=-1)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
        return np.sum(prec * (tp_m / tot), axis=-1) * 100.0

    theta_hat = float(ap_vec(pos_mat.sum(axis=0, keepdims=True), neg_mat.sum(axis=0, keepdims=True))[0])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, num_g, size=(n_boot, num_g))
    w_mat = np.zeros((n_boot, num_g), dtype=np.float64)
    np.add.at(w_mat, (np.arange(n_boot)[:, None], draws), 1.0)
    boot = np.empty(n_boot, dtype=np.float64)
    for s0 in range(0, n_boot, 500):
        s1 = min(n_boot, s0 + 500)
        boot[s0:s1] = ap_vec(w_mat[s0:s1] @ pos_mat, w_mat[s0:s1] @ neg_mat)

    tot_p = pos_mat.sum(axis=0, keepdims=True)
    tot_n = neg_mat.sum(axis=0, keepdims=True)
    jack = ap_vec(tot_p - pos_mat, tot_n - neg_mat)
    diff = jack.mean() - jack
    a_hat = float(np.sum(diff ** 3)) / (6.0 * (float(np.sum(diff ** 2)) ** 1.5 + 1e-12))
    if num_g < 12 or abs(a_hat) > 0.25:
        lo_ci, hi_ci = np.quantile(boot, [0.025, 0.975])
        method = "percentile_fallback_small_G"
    else:
        prop = float(np.clip(np.mean(boot < theta_hat), 1e-5, 1.0 - 1e-5))
        z0 = float(stats.norm.ppf(prop))
        a1 = float(stats.norm.cdf(z0 + (z0 - 1.959964) / (1.0 - a_hat * (z0 - 1.959964))))
        a2 = float(stats.norm.cdf(z0 + (z0 + 1.959964) / (1.0 - a_hat * (z0 + 1.959964))))
        lo_ci, hi_ci = np.quantile(boot, [np.clip(a1, 0.0, 1.0), np.clip(a2, 0.0, 1.0)])
        method = "stratified_cluster_bca"
    ci = {"point": theta_hat, "ci_lo": float(lo_ci), "ci_hi": float(hi_ci), "se": float(boot.std(ddof=1)), "a_hat": a_hat, "method": method}
    return ci, c_pos, c_neg


def _bbox_of_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys = np.any(mask, axis=1)
    if not np.any(ys):
        return None
    xs = np.any(mask, axis=0)
    return (int(np.argmax(ys)), int(len(ys) - np.argmax(ys[::-1])), int(np.argmax(xs)), int(len(xs) - np.argmax(xs[::-1])))


def score_map_to_cc_instances(score_map: np.ndarray, thresholds=(1.5, 2.5, 3.5), min_area=16, max_inst=25, nms_iou=0.50, z_norm=True):
    """Multi-threshold connected-component instance extraction with bounding-box accelerated NMS."""
    height, width = score_map.shape
    stride = 2 if (height * width >= 1_000_000) else 1
    s = score_map[::stride, ::stride].astype(np.float32)
    min_a = max(4, min_area // (stride * stride))
    if z_norm:
        s = (s - float(s.mean())) / (float(s.std()) + 1e-6)
    cand = []
    for thr in thresholds:
        bw = s > thr
        if not np.any(bw):
            continue
        lbl, nc = ndimage.label(bw)
        if nc == 0:
            continue
        counts = np.bincount(lbl.ravel())
        slices = ndimage.find_objects(lbl)
        valid_cids = [cid for cid in range(1, nc + 1) if counts[cid] >= min_a]
        if len(valid_cids) > 50:
            valid_cids.sort(key=lambda c: counts[c], reverse=True)
            valid_cids = valid_cids[:50]
        for cid in valid_cids:
            slc = slices[cid - 1]
            if slc is None:
                continue
            sub_m = lbl[slc] == cid
            vals = s[slc][sub_m]
            sc = float(0.65 * np.quantile(vals, 0.75) + 0.35 * vals.mean())
            cand.append((sc, (slc[0].start, slc[0].stop, slc[1].start, slc[1].stop), sub_m, int(counts[cid])))
    cand.sort(key=lambda x: x[0], reverse=True)
    kept_bbox, kept_sub, kept_area, kept_s = [], [], [], []
    for sc, bb, sub_m, area in cand[: max_inst * 4]:
        y0, y1, x0, x1 = bb
        dup = False
        for pb, psub, parea in zip(kept_bbox, kept_sub, kept_area):
            py0, py1, px0, px1 = pb
            iy0, iy1 = max(y0, py0), min(y1, py1)
            ix0, ix1 = max(x0, px0), min(x1, px1)
            if iy1 > iy0 and ix1 > ix0:
                inter = int((sub_m[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] & psub[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]).sum())
                if inter > 0 and inter / float(area + parea - inter) > nms_iou:
                    dup = True
                    break
        if not dup:
            kept_bbox.append(bb)
            kept_sub.append(sub_m)
            kept_area.append(area)
            kept_s.append(sc)
            if len(kept_bbox) >= max_inst:
                break
    kept_m = []
    for (y0, y1, x0, x1), sub_m in zip(kept_bbox, kept_sub):
        m = np.zeros((height, width), dtype=bool)
        if stride == 1:
            m[y0:y1, x0:x1] = sub_m
        else:
            up = np.repeat(np.repeat(sub_m, stride, axis=0), stride, axis=1)
            ey, ex = min(height, y1 * stride), min(width, x1 * stride)
            m[y0 * stride : ey, x0 * stride : ex] = up[: ey - y0 * stride, : ex - x0 * stride]
        kept_m.append(m)
    return kept_m, kept_s


def _precompute_oodis_matches(pred_masks_per_img, pred_scores_per_img, gt_instances_per_img, valid_mask_per_img):
    n_imgs = len(gt_instances_per_img)
    gt_areas_all = []
    preds_info = []
    for img_idx in range(n_imgs):
        vm = valid_mask_per_img[img_idx]
        gts = gt_instances_per_img[img_idx]
        gt_bbs = [_bbox_of_mask(g) for g in gts]
        gt_areas = [int(g.sum()) for g in gts]
        gt_areas_all.append(gt_areas)
        for pm, sc in zip(pred_masks_per_img[img_idx], pred_scores_per_img[img_idx]):
            pbb = _bbox_of_mask(pm)
            if pbb is None:
                continue
            py0, py1, px0, px1 = pbb
            p_sub = pm[py0:py1, px0:px1]
            p_area_full = int(p_sub.sum())
            if p_area_full == 0:
                continue
            v_sub = vm[py0:py1, px0:px1]
            p_eff_sub = p_sub & v_sub
            p_eff_area = int(p_eff_sub.sum())
            ign_frac = (p_area_full - p_eff_area) / float(p_area_full)
            ious = []
            for g, gbb, ga in zip(gts, gt_bbs, gt_areas):
                if gbb is None:
                    ious.append(0.0)
                    continue
                gy0, gy1, gx0, gx1 = gbb
                iy0, iy1 = max(py0, gy0), min(py1, gy1)
                ix0, ix1 = max(px0, gx0), min(px1, gx1)
                if iy1 <= iy0 or ix1 <= ix0:
                    ious.append(0.0)
                else:
                    inter = int((p_eff_sub[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0] & g[iy0:iy1, ix0:ix1]).sum())
                    ious.append(0.0 if inter == 0 else inter / float(max(1, p_eff_area + ga - inter)))
            preds_info.append((float(sc), img_idx, ious, ign_frac, p_eff_area))
    preds_info.sort(key=lambda x: x[0], reverse=True)
    return preds_info, gt_areas_all


def _ap_from_precomputed(preds_info, gt_areas_all, area_range=None, iou_thresholds=tuple(round(0.50 + 0.05 * i, 2) for i in range(10))):
    n_imgs = len(gt_areas_all)
    gt_valid_flags = []
    total_gt = 0
    for areas in gt_areas_all:
        flags = [(True if area_range is None else (area_range[0] <= a < area_range[1])) for a in areas]
        gt_valid_flags.append(flags)
        total_gt += sum(flags)
    if total_gt == 0:
        return {"Inst_AP": float("nan"), "Inst_AP50": float("nan"), "n_gt": 0}
    aps, ap50 = [], 0.0
    for thr in iou_thresholds:
        matched = [[False] * len(gt_areas_all[i]) for i in range(n_imgs)]
        tps, fps = [], []
        for _, img_idx, ious, ign_frac, p_eff_area in preds_info:
            best_iou, best_g = -1.0, -1
            for g_idx, iou_v in enumerate(ious):
                if not matched[img_idx][g_idx] and iou_v >= thr and iou_v > best_iou:
                    best_iou, best_g = iou_v, g_idx
            if best_g >= 0:
                matched[img_idx][best_g] = True
                if gt_valid_flags[img_idx][best_g]:
                    tps.append(1.0)
                    fps.append(0.0)
            else:
                if ign_frac > 0.50:
                    continue
                if area_range is not None and not (area_range[0] <= p_eff_area < area_range[1]):
                    continue
                tps.append(0.0)
                fps.append(1.0)
        if not tps:
            ap_t = 0.0
        else:
            tp_c, fp_c = np.cumsum(tps), np.cumsum(fps)
            rec = tp_c / float(total_gt)
            prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
            mrec = np.concatenate(([0.0], rec, [1.0]))
            mpre = np.concatenate(([0.0], prec, [0.0]))
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            inds = np.clip(np.searchsorted(mrec, np.linspace(0.0, 1.0, 101), side="left"), 0, len(mpre) - 1)
            ap_t = float(np.mean(mpre[inds])) * 100.0
        aps.append(ap_t)
        if abs(thr - 0.50) < 1e-6:
            ap50 = ap_t
    return {"Inst_AP": round(float(np.mean(aps)), 3), "Inst_AP50": round(float(ap50), 3), "n_gt": int(total_gt)}


def compute_oodis_instance_ap(pred_masks_per_img, pred_scores_per_img, gt_instances_per_img, valid_mask_per_img, area_range=None):
    """Compute COCO-style IoU 0.50:0.95 instance AP with OoDIS ignore-region handling."""
    pi, ga = _precompute_oodis_matches(pred_masks_per_img, pred_scores_per_img, gt_instances_per_img, valid_mask_per_img)
    return _ap_from_precomputed(pi, ga, area_range=area_range)


def evaluate_scale_stratified_instances(pred_masks_per_img, pred_scores_per_img, gt_instances_per_img, valid_mask_per_img):
    """Compute overall and scale-stratified OoDIS instance AP (<1k, 10-300, 1k-10k, >10k px)."""
    pi, ga = _precompute_oodis_matches(pred_masks_per_img, pred_scores_per_img, gt_instances_per_img, valid_mask_per_img)
    res_all = _ap_from_precomputed(pi, ga, None)
    out = {"Inst_AP": res_all["Inst_AP"], "Inst_AP50": res_all["Inst_AP50"], "n_gt": res_all["n_gt"]}
    for name, rng in [("AP_lt1k", (10, 1000)), ("AP_10_300", (10, 301)), ("AP_1k_10k", (1000, 10000)), ("AP_gt10k", (10000, 10_000_000))]:
        out[name] = _ap_from_precomputed(pi, ga, rng)["Inst_AP"]
    return out


def stratified_cluster_bca_ci(cluster_ids, cluster_strata, metric_fn, n_boot=10_000, alpha=0.05, seed=2027) -> dict[str, float]:
    """Condition-stratified Cluster-BCa 95% confidence interval with small-cluster percentile fallback."""
    rng = np.random.default_rng(seed)
    theta_hat = float(metric_fn(cluster_ids))
    num_g = len(cluster_ids)
    strata_map: dict[str, list[str]] = {}
    for cid, st in zip(cluster_ids, cluster_strata):
        strata_map.setdefault(st, []).append(cid)

    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        drawn = []
        for cids in strata_map.values():
            idx = rng.integers(0, len(cids), size=len(cids))
            drawn.extend(cids[i] for i in idx)
        boot[b] = float(metric_fn(drawn))

    jack = np.empty(num_g, dtype=np.float64)
    for i in range(num_g):
        sub = [c for j, c in enumerate(cluster_ids) if j != i]
        jack[i] = float(metric_fn(sub))
    diff = float(jack.mean()) - jack
    a_hat = float(np.sum(diff ** 3)) / (6.0 * (float(np.sum(diff ** 2)) ** 1.5 + 1e-12))

    if num_g < 12 or abs(a_hat) > 0.25:
        lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
        method = "percentile_fallback_small_G"
    else:
        prop = float(np.clip(np.mean(boot < theta_hat), 1e-5, 1.0 - 1e-5))
        z0 = float(stats.norm.ppf(prop))
        z_lo = stats.norm.ppf(alpha / 2.0)
        z_hi = stats.norm.ppf(1.0 - alpha / 2.0)
        a1 = float(stats.norm.cdf(z0 + (z0 + z_lo) / (1.0 - a_hat * (z0 + z_lo))))
        a2 = float(stats.norm.cdf(z0 + (z0 + z_hi) / (1.0 - a_hat * (z0 + z_hi))))
        lo, hi = np.quantile(boot, [np.clip(a1, 0.0, 1.0), np.clip(a2, 0.0, 1.0)])
        method = "stratified_cluster_bca"
    return {"point": theta_hat, "ci_lo": float(lo), "ci_hi": float(hi), "se": float(boot.std(ddof=1)), "a_hat": a_hat, "method": method}


def cluster_whole_prediction_swap_test(cluster_ids, eval_pair_fn, n_perm=10_000, seed=2027) -> dict[str, float]:
    """Two-sided cluster-level whole-prediction sign-flip permutation test with jackknife Wilcoxon cross-check."""
    rng = np.random.default_rng(seed)
    num_g = len(cluster_ids)
    delta_obs = float(eval_pair_fn(cluster_ids, [0] * num_g))
    ge_count = 0
    for _ in range(n_perm):
        flips = rng.integers(0, 2, size=num_g).tolist()
        if abs(float(eval_pair_fn(cluster_ids, flips))) >= abs(delta_obs) - 1e-12:
            ge_count += 1
    p_swap = float((1 + ge_count) / (n_perm + 1))

    pseudo = np.empty(num_g, dtype=np.float64)
    for i in range(num_g):
        sub_c = [c for j, c in enumerate(cluster_ids) if j != i]
        pseudo[i] = num_g * delta_obs - (num_g - 1) * float(eval_pair_fn(sub_c, [0] * (num_g - 1)))
    w_stat, p_wilc = stats.wilcoxon(pseudo) if np.any(pseudo != 0) else (0.0, 1.0)
    dz = float(pseudo.mean() / (pseudo.std(ddof=1) + 1e-12))
    return {"delta_obs": delta_obs, "p_swap": p_swap, "p_wilcoxon_jack": float(p_wilc), "W_jack": float(w_stat), "d_z": dz}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def summarize_multi_seed(values: list[float], support: tuple[float, float] | None = None) -> dict[str, float]:
    """Compute exact multi-seed mean, sample SD, and Student-t 95% CI intersected with optional physical support."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half = t_crit * sd / math.sqrt(max(1, n))
    lo, hi = mean - half, mean + half
    if support is not None:
        lo = max(support[0], lo)
        hi = min(support[1], hi)
    return {"mean": mean, "sd": sd, "ci_lo": lo, "ci_hi": hi}
