"""Unified sealed read-only evaluation script for OED-Mask / OED-Mask-MM across all benchmarks."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import Mask2FormerForUniversalSegmentation

from oed_mask.data import (
    CS_THING_IDS,
    SEALED_TEST_ROUTES,
    collect_disjoint_laf_frames,
    load_dark_zurich_val,
    load_foggy_driving_val,
    load_oodis_gt_masks,
    load_oodis_samples,
    synthesize_adverse,
    synthesize_compound,
)
from oed_mask.eval import (
    cluster_hist_ap_bootstrap,
    compute_nonlinear_dependence,
    compute_pixel_metrics_from_pairs,
    compute_proper_calibration,
    compute_uiou_auiou,
    evaluate_scale_stratified_instances,
    exact_3way_shapley_auiou,
)
from oed_mask.checkpoint import load_model_from_checkpoint
from oed_mask.models import OEDMask, decode_rciop_instances


@torch.no_grad()
def eval_laf_adverse(
    model: OEDMask,
    teacher: torch.nn.Module,
    laf_root: str,
    device: torch.device,
    max_frames: int = 160,
    severity: float = 0.72,
    threshold_scale: float = 1.0,
    compound_mode: str | None = None,
) -> dict[str, Any]:
    """Evaluate calibration, Shapley attribution, nonlinear independence, and adverse OOD on sealed LAF routes."""
    items = collect_disjoint_laf_frames(laf_root, "test", tuple(sorted(SEALED_TEST_ROUTES)))
    step = max(1, len(items) // max_frames)
    sub = items[::step][:max_frames]
    conds = ("fog", "night", "rain", "snow")
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    pred_all, gt_all, inv_all, cvis_all, cfull_all, pvis_all = [], [], [], [], [], []
    e_id_vals, s_id_vals, vis_loss_vals = [], [], []
    ood_scores, ood_bins, ood_valids = [], [], []

    for idx, it in enumerate(sub):
        im = np.array(Image.open(it["image_path"]).convert("RGB").resize((1024, 512), Image.BILINEAR), dtype=np.float32) / 255.0
        lbl = np.array(Image.open(it["label_path"]).resize((1024, 512), Image.NEAREST), dtype=np.int32)
        if compound_mode is not None:
            offset = 0 if compound_mode == "night_fog_glare" else 5000
            img_adv, vis_gt, gt_inv = synthesize_compound(im, compound_mode, seed=95000 + idx * 97 + offset, severity=severity, threshold_scale=threshold_scale)
        else:
            cond = conds[idx % 4]
            img_adv, vis_gt, gt_inv = synthesize_adverse(im, cond, seed=90000 + idx * 97, severity=severity, threshold_scale=threshold_scale)

        x_clr = (torch.from_numpy(im.transpose(2, 0, 1)).unsqueeze(0).to(device) - mean_t) / std_t
        x_adv01 = torch.from_numpy(img_adv.transpose(2, 0, 1)).unsqueeze(0).to(device)
        x_adv = (x_adv01 - mean_t) / std_t

        t_out = teacher(pixel_values=x_clr)
        y_gt_s4 = torch.einsum(
            "bqc,bqhw->bchw",
            F.softmax(t_out.class_queries_logits.float(), dim=-1)[..., :19],
            torch.sigmoid(t_out.masks_queries_logits.float()),
        ).argmax(dim=1)[0].cpu().numpy()
        out = model(x_adv, img_01=x_adv01)

        h4, w4 = y_gt_s4.shape
        gt_inv_s4 = F.interpolate(torch.from_numpy(gt_inv)[None, None].float(), size=(h4, w4), mode="nearest")[0, 0].numpy() > 0.5
        vis_s4 = F.interpolate(torch.from_numpy(vis_gt)[None, None].float(), size=(h4, w4), mode="bilinear", align_corners=False)[0, 0].numpy()
        lbl_s4 = F.interpolate(torch.from_numpy(lbl)[None, None].float(), size=(h4, w4), mode="nearest")[0, 0].numpy().astype(np.int32)
        id_mask = lbl_s4 < 2

        pred_all.append(out["y_hat_s4"][0].cpu().numpy())
        gt_all.append(np.where(id_mask, y_gt_s4, 255))
        inv_all.append(gt_inv_s4)
        cvis_all.append(out["c_vis_s4"][0].float().cpu().numpy())
        cfull_all.append(out["c_full_s4"][0].float().cpu().numpy())
        pvis_all.append(out["p_vis"][0, 0].float().cpu().numpy())

        e_id_vals.append(out["e_epis_s4"][0, 0].float().cpu().numpy()[id_mask][::4])
        s_id_vals.append(out["s_feat"][0, 0].float().cpu().numpy()[id_mask][::4])
        vis_loss_vals.append((1.0 - vis_s4)[id_mask][::4])

        an_s4 = F.interpolate(out["anom_logit_s2"].float(), size=(h4, w4), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        ood_b = lbl_s4 >= 2
        ood_scores.append(an_s4)
        ood_bins.append(ood_b)
        ood_valids.append((lbl_s4 == 1) | ood_b)

    pred_cat, gt_cat, inv_cat = np.stack(pred_all), np.stack(gt_all), np.stack(inv_all)
    cfull_cat, pvis_cat = np.stack(cfull_all), np.stack(pvis_all)
    valid_id = (gt_cat >= 0) & (gt_cat < 19)

    e_vec = np.concatenate(e_id_vals)
    s_vec = np.concatenate(s_id_vals)
    v_vec = np.concatenate(vis_loss_vals)

    return {
        "n_frames": len(sub),
        "auiou_cfull": compute_uiou_auiou(pred_cat, cfull_cat, gt_cat, inv_cat),
        "shapley_cfull": exact_3way_shapley_auiou(pred_cat, cfull_cat, gt_cat, inv_cat),
        "invalid_calibration": compute_proper_calibration(pvis_cat[valid_id], inv_cat[valid_id]),
        "adverse_ood": compute_pixel_metrics_from_pairs(ood_scores, ood_bins, ood_valids, subsample_stride=1),
        "dependence_internal": compute_nonlinear_dependence(e_vec, s_vec, device=device),
        "dependence_physical": compute_nonlinear_dependence(e_vec, v_vec, device=device),
    }


@torch.no_grad()
def eval_oodis(model: OEDMask, oodis_root: str, device: torch.device, dec_cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate pixel AP/AUROC/FPR95 and RC-IoP scale-stratified instance AP on sealed OoDIS benchmarks."""
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    splits = load_oodis_samples(oodis_root)
    results = {}

    for ds_key, samples in splits.items():
        if not samples:
            continue
        a_scores, oods, valids, gt_insts, cids = [], [], [], [], []
        rciop_masks, rciop_scores = [], []
        for s in samples:
            im = np.array(Image.open(s.image_path).convert("RGB"))
            h_img, w_img = im.shape[:2]
            x01 = torch.from_numpy(im).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            x = (x01 - mean_t) / std_t
            pad_h, pad_w = (32 - h_img % 32) % 32, (32 - w_img % 32) % 32
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x
            x01_pad = F.pad(x01, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x01
            hp, wp = h_img + pad_h, w_img + pad_w

            out = model(x_pad, img_01=x01_pad)
            an_up = F.interpolate(out["anom_logit_s2"].float(), size=(hp, wp), mode="bilinear", align_corners=False)[0, 0, :h_img, :w_img]
            a_scores.append(an_up.cpu().numpy().astype(np.float16))

            cls_p = F.softmax(out["cls_logits"].float(), dim=-1)[0]
            probs_q, cls_q = cls_p[:, :19].max(dim=-1)
            th_keep = [q for q in range(cls_p.shape[0]) if (probs_q[q] > 0.45 and cls_p[q, 19] < 0.45 and int(cls_q[q].item()) in CS_THING_IDS)]
            m_th = [torch.sigmoid(out["masks_id_s2"][0, th_keep].float())] if th_keep else [out["masks_id_s2"].new_empty((0, *out["masks_id_s2"].shape[-2:]))]

            al_f = out["anom_logit_s2"].float()
            med = al_f.median()
            mad = (al_f - med).abs().median().clamp(min=0.15) * 1.4826
            dec = decode_rciop_instances(
                (al_f - med) / mad - 2.2,
                m_th,
                z_levels=tuple(dec_cfg.get("z_levels", (1.6, 2.5, 3.5))),
                ring_kernel=int(dec_cfg.get("ring_kernel", 7)),
                ring_bonus=float(dec_cfg.get("ring_bonus", 0.25)),
                suppress_gamma=float(dec_cfg.get("suppress_gamma", 1.5)),
                nms_iou=float(dec_cfg.get("nms_iou", 0.45)),
                max_instances=int(dec_cfg.get("max_instances", 25)),
            )[0]
            inst_ms, inst_ss = [], []
            for bm_s2, sc in zip(dec["masks"], dec["scores"]):
                bm_full = (F.interpolate(bm_s2.float()[None, None], size=(hp, wp), mode="nearest")[0, 0, :h_img, :w_img] > 0.5).cpu().numpy()
                if int(bm_full.sum()) >= 10:
                    inst_ms.append(bm_full)
                    inst_ss.append(float(sc))
            rciop_masks.append(inst_ms)
            rciop_scores.append(inst_ss)

            ood_b, val_m, g_ins = load_oodis_gt_masks(s)
            oods.append(ood_b)
            valids.append(val_m)
            gt_insts.append(g_ins)
            cids.append(s.cluster_id)

        px_a = compute_pixel_metrics_from_pairs(a_scores, oods, valids, subsample_stride=4 if ds_key == "fs_laf_val" else 2)
        inst_res = evaluate_scale_stratified_instances(rciop_masks, rciop_scores, gt_insts, valids)
        entry: dict[str, Any] = {"anom_pix": px_a, "rciop_instances": inst_res}
        if ds_key == "fs_laf_val":
            ci_a, _, _ = cluster_hist_ap_bootstrap(a_scores, oods, valids, cids, n_bins=2048, n_boot=5000, seed=2027)
            entry["anom_pix"]["ClusterBCa95"] = [round(ci_a["ci_lo"], 2), round(ci_a["ci_hi"], 2)]
        results[ds_key] = entry
    return results


@torch.no_grad()
def eval_real_eth_weather(
    model: OEDMask,
    device: torch.device,
    dark_zurich_root: str | None = None,
    foggy_driving_root: str | None = None,
) -> dict[str, Any]:
    """Zero-shot evaluation on Real ETH Dark Zurich (N=50) and Real ETH Foggy Driving (N=101)."""
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out_res: dict[str, Any] = {}

    if dark_zurich_root:
        items = load_dark_zurich_val(dark_zurich_root)
        preds, gts, invs, cfulls, pviss, es, ss = [], [], [], [], [], [], []
        for it in items:
            im = np.array(Image.open(it["image_path"]).convert("RGB").resize((1024, 512), Image.BILINEAR), dtype=np.float32) / 255.0
            lbl = np.array(Image.open(it["label_path"]).resize((256, 128), Image.NEAREST), dtype=np.int32)
            inv = np.array(Image.open(it["inv_path"]).resize((256, 128), Image.NEAREST), dtype=np.uint8) > 0
            x01 = torch.from_numpy(im.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out = model((x01 - mean_t) / std_t, img_01=x01)
            preds.append(out["y_hat_s4"][0].cpu().numpy())
            gts.append(lbl)
            invs.append(inv)
            cfulls.append(out["c_full_s4"][0].float().cpu().numpy())
            pviss.append(out["p_vis"][0, 0].float().cpu().numpy())
            vm = (lbl >= 0) & (lbl < 19)
            es.append(out["e_epis_s4"][0, 0].float().cpu().numpy()[vm][::4])
            ss.append(out["s_feat"][0, 0].float().cpu().numpy()[vm][::4])
        gt_cat = np.stack(gts)
        vm_all = (gt_cat >= 0) & (gt_cat < 19)
        out_res["dark_zurich_50"] = {
            "auiou": compute_uiou_auiou(np.stack(preds), np.stack(cfulls), gt_cat, np.stack(invs)),
            "calibration": compute_proper_calibration(np.stack(pviss)[vm_all], np.stack(invs)[vm_all]),
            "dependence_internal": compute_nonlinear_dependence(np.concatenate(es), np.concatenate(ss), device=device),
        }

    if foggy_driving_root:
        items = load_foggy_driving_val(foggy_driving_root)
        preds, gts = [], []
        for it in items:
            im = np.array(Image.open(it["image_path"]).convert("RGB").resize((1024, 512), Image.BILINEAR), dtype=np.float32) / 255.0
            lbl = np.array(Image.open(it["label_path"]).resize((256, 128), Image.NEAREST), dtype=np.int32)
            x01 = torch.from_numpy(im.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out = model((x01 - mean_t) / std_t, img_01=x01)
            preds.append(out["y_hat_s4"][0].cpu().numpy())
            gts.append(lbl)
        gt_cat = np.stack(gts)
        out_res["foggy_driving_101"] = compute_uiou_auiou(
            np.stack(preds),
            np.ones_like(gt_cat, dtype=np.float32),
            gt_cat,
            np.zeros_like(gt_cat, dtype=np.uint8),
        )
    return out_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained OED-Mask checkpoint across sealed benchmarks.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (.pt).")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    parser.add_argument("--laf-root", type=str, default=None, help="Lost & Found root for sealed LAF-Adverse evaluation.")
    parser.add_argument("--oodis-root", type=str, default=None, help="OoDIS root containing fs_lost_found_instance & roadanomaly21_roadobstacle21.")
    parser.add_argument("--dark-zurich-root", type=str, default=None, help="Optional ETH Dark Zurich root.")
    parser.add_argument("--foggy-driving-root", type=str, default=None, help="Optional ETH Foggy Driving root.")
    parser.add_argument("--max-frames", type=int, default=160, help="Frame budget on sealed LAF-Adverse (160 or 400).")
    parser.add_argument("--severity", type=float, default=0.72, help="Weather severity (e.g., 0.30, 0.50, 0.72, 0.90).")
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="Physical visibility threshold scale (e.g., 0.75, 1.0, 1.25).")
    parser.add_argument("--compound", action="store_true", help="Also evaluate zero-shot Night+Fog+Glare and Night+Rain+Glare.")
    parser.add_argument("--output-json", type=str, required=True, help="Destination JSON file for evaluation metrics.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(args.checkpoint, device, config_override=args.config)
    report: dict[str, Any] = {"checkpoint": args.checkpoint, "param_summary": model.count_parameters()}

    if args.laf_root:
        teacher = Mask2FormerForUniversalSegmentation.from_pretrained(cfg["model"]["backbone"]).to(device).eval()
        report["laf_adverse"] = eval_laf_adverse(
            model,
            teacher,
            args.laf_root,
            device,
            max_frames=args.max_frames,
            severity=args.severity,
            threshold_scale=args.threshold_scale,
        )
        if args.compound:
            report["compound_night_fog_glare"] = eval_laf_adverse(
                model, teacher, args.laf_root, device, max_frames=40, severity=0.65, compound_mode="night_fog_glare"
            )
            report["compound_night_rain_glare"] = eval_laf_adverse(
                model, teacher, args.laf_root, device, max_frames=40, severity=0.65, compound_mode="night_rain_glare"
            )
        del teacher

    if args.oodis_root:
        report["oodis"] = eval_oodis(model, args.oodis_root, device, cfg.get("decoder", {}))

    if args.dark_zurich_root or args.foggy_driving_root:
        report["real_eth_weather"] = eval_real_eth_weather(
            model, device, dark_zurich_root=args.dark_zurich_root, foggy_driving_root=args.foggy_driving_root
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Saved sealed evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
