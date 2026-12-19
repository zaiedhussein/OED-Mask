"""End-to-end training script for OED-Mask, OED-Mask-MM, and Track-A (OE-Free) models."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Mask2FormerForUniversalSegmentation
import yaml

from oed_mask.data import (
    COCOOutlierBank,
    CS_THING_IDS,
    OEDAdverseRoadDataset,
    P1_TRAIN_ROUTES,
    P2_VAL_ROUTES,
    collect_disjoint_laf_frames,
    verify_zero_route_leakage,
)
from oed_mask.losses import OpenLocalizationAndOELoss, ProductMeasureDiagGUOTLoss
from oed_mask.models import OEDMask, compute_auiou_surrogates, compute_micro_hazard_loss


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def extract_teacher_targets(
    teacher: nn.Module,
    pixel_clear: torch.Tensor,
    h4: int,
    w4: int,
    h2: int,
    w2: int,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Run frozen Cityscapes Mask2Former teacher on clear frames for semantic retention and thing supervision."""
    use_amp = pixel_clear.device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        bo = teacher.model.pixel_level_module.encoder(pixel_clear)
        po = teacher.model.pixel_level_module.decoder(bo.feature_maps)
        td = teacher.model.transformer_module(list(po.multi_scale_features), po.mask_features)
        h_ln = teacher.model.transformer_module.decoder.layernorm(td.last_hidden_state)
        cls_l = teacher.class_predictor(h_ln).float()
        msk_embs = teacher.model.transformer_module.decoder.mask_predictor.mask_embedder(h_ln)
        msk_l = torch.einsum("bqc,bchw->bqhw", msk_embs, po.mask_features).float()

    cls_p = F.softmax(cls_l, dim=-1)
    msk_p = torch.sigmoid(msk_l)
    sem_raw = torch.einsum("bqc,bqhw->bchw", cls_p[..., :19], msk_p)
    sem_prob = sem_raw / (sem_raw.sum(dim=1, keepdim=True) + 1e-6)
    y_teacher_s4 = sem_prob.argmax(dim=1)

    batch_size = pixel_clear.shape[0]
    thing_masks_s2: list[torch.Tensor] = []
    stuff_mask_s2 = torch.zeros((batch_size, h2, w2), device=pixel_clear.device, dtype=torch.bool)
    y_s2 = F.interpolate(y_teacher_s4.unsqueeze(1).float(), size=(h2, w2), mode="nearest").squeeze(1).long()
    for b in range(batch_size):
        stuff_mask_s2[b] = y_s2[b] < 11
        probs_b, cls_b = cls_p[b, :, :19].max(dim=-1)
        noobj_b = cls_p[b, :, 19]
        keep = (probs_b > 0.45) & (noobj_b < 0.45)
        t_list = []
        for q in torch.nonzero(keep, as_tuple=False).squeeze(-1).tolist():
            if int(cls_b[q].item()) in CS_THING_IDS:
                mq = F.interpolate(msk_p[b, q : q + 1].unsqueeze(0), size=(h2, w2), mode="bilinear", align_corners=False)[0, 0]
                if float((mq > 0.5).sum().item()) >= 24:
                    t_list.append((mq > 0.5).float())
        if t_list:
            thing_masks_s2.append(torch.stack(t_list, dim=0))
        else:
            thing_masks_s2.append(torch.empty((0, h2, w2), device=pixel_clear.device))

    return {
        "y_s4": y_teacher_s4,
        "sem_prob_s4": sem_prob,
        "f_mask_s4": po.mask_features.detach(),
        "p_1_16": po.multi_scale_features[1].detach(),
        "cls_logits": cls_l.detach(),
        "thing_masks_s2": thing_masks_s2,
        "stuff_mask_s2": stuff_mask_s2,
    }


def compute_training_loss(
    model: OEDMask,
    out: dict[str, Any],
    t_out: dict[str, Any],
    batch: dict[str, torch.Tensor],
    guot: ProductMeasureDiagGUOTLoss,
    open_loss: OpenLocalizationAndOELoss,
    loss_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified multi-pillar OED-Mask training objective."""
    device = out["cls_logits"].device
    batch_size, _, h4, w4 = out["sem_probs_s4"].shape
    h2, w2 = out["masks_id_s2"].shape[-2:]

    gt_inv_s4 = F.interpolate(batch["gt_invalid"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1)
    vis_gt_s4 = F.interpolate(batch["vis_gt"].unsqueeze(1).float().to(device), size=(h4, w4), mode="bilinear", align_corners=False)
    valid_s4 = F.interpolate(batch["train_valid"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1) > 0.5
    oe_s4 = F.interpolate(batch["oe_mask"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1) > 0.5
    oe_s2 = F.interpolate(batch["oe_mask"].unsqueeze(1).float().to(device), size=(h2, w2), mode="nearest")
    id_valid_s4 = valid_s4 & (~oe_s4)

    y_t = t_out["y_s4"]

    # 1. Closed-world semantic distillation + retention KD + auxiliary P_sem cross-entropy
    log_sem_s = torch.log(out["sem_probs_s4"].clamp(min=1e-6))
    t_prob = t_out["sem_prob_s4"].clamp(min=1e-6)
    kl_map = (t_prob * (torch.log(t_prob) - log_sem_s)).sum(dim=1)
    vis_w = (0.25 + 0.75 * vis_gt_s4.squeeze(1)) * id_valid_s4.float()
    loss_seg = (kl_map * vis_w).sum() / (vis_w.sum() + 1.0)
    loss_ret = guot.retention_loss(
        log_sem_s,
        torch.log(t_prob),
        out["f_mask_s4"],
        t_out["f_mask_s4"],
    ) + 0.30 * F.smooth_l1_loss(out["cls_logits"].float(), t_out["cls_logits"].float())

    y_ce = torch.where(id_valid_s4, y_t, torch.full_like(y_t, 255))
    loss_psem = F.cross_entropy(out["sem_aux_logits"].float(), y_ce, ignore_index=255)

    # 2. Pillar 1: isolated visibility BCE + stride-4 het NLL + GUOT + DK-VCT AUIoU surrogate
    z_inv_cal = out["z_inv"].float().squeeze(1) - model.h_alea.b_vis.float()
    loss_zinv = (
        F.binary_cross_entropy_with_logits(z_inv_cal[id_valid_s4], gt_inv_s4[id_valid_s4])
        if id_valid_s4.any()
        else z_inv_cal.new_tensor(0.0)
    )
    loss_het = (
        guot.stride4_het_nll(
            out["z_sem"],
            y_ce,
            out["s_feat"],
            model.mu_k,
            model.var_k,
            model.v_ch,
            model.dhc_coupler.s0,
            model.dhc_coupler.log_tau_sig,
        )
        if bool(model.proto_initialized.item())
        else z_inv_cal.new_tensor(0.0)
    )

    if loss_cfg.get("use_guot", True):
        hs, ws = out["p_1_16"].shape[-2:]
        s_adv_16 = F.adaptive_avg_pool2d(out["sem_probs_s4"][:, :11].sum(dim=1, keepdim=True), (hs, ws))
        s_ref_16 = F.adaptive_avg_pool2d(t_out["sem_prob_s4"][:, :11].sum(dim=1, keepdim=True), (hs, ws))
        loss_uot = guot.guot_pair_loss(
            out["p_1_16"],
            t_out["p_1_16"],
            out["p_1_16"].detach(),
            t_out["p_1_16"],
            s_adv_16,
            s_ref_16,
            out["s_feat"],
        )
    else:
        loss_uot = z_inv_cal.new_tensor(0.0)

    if loss_cfg.get("use_auiou_surrogate", True):
        l_au_vis, l_au_full = compute_auiou_surrogates(
            out["c_vis_s4"],
            out["c_full_s4"],
            out["y_hat_s4"],
            y_ce,
            1.0 - gt_inv_s4,
            model.ema_n,
            model.ema_d,
        )
    else:
        l_au_vis = z_inv_cal.new_tensor(0.0)
        l_au_full = z_inv_cal.new_tensor(0.0)

    vis_tgt = (1.0 - gt_inv_s4)[id_valid_s4]
    loss_cvis_cal = (
        F.mse_loss(out["c_vis_s4"].float()[id_valid_s4], vis_tgt)
        if id_valid_s4.any()
        else z_inv_cal.new_tensor(0.0)
    )
    loss_p1 = 0.25 * loss_uot + 0.5 * (l_au_vis + l_au_full) + 1.5 * loss_cvis_cal

    # 3. Pillar 2: squared-correlation orthogonality loss
    loss_orth = out["loss_orth"].float()

    # 4. Pillar 3: training-only OLN objectness + micro-hazard center/offset/anomaly loss
    if model.oln_head is not None and out["masks_obj_s2"].shape[1] > 0:
        gt_pos_list = []
        for b in range(batch_size):
            pos_b = [t_out["thing_masks_s2"][b]]
            if model.track_b_oe and float(oe_s2[b].sum().item()) >= 16:
                pos_b.append(oe_s2[b])
            non_empty = [t for t in pos_b if t.shape[0] > 0]
            gt_pos_list.append(torch.cat(non_empty, dim=0) if non_empty else torch.empty((0, h2, w2), device=device))
        loss_oln = open_loss.oln_objectness_loss(
            out["q_loc"],
            out["masks_obj_s2"],
            gt_pos_list,
            t_out["stuff_mask_s2"],
            t_out["thing_masks_s2"],
        )
    else:
        loss_oln = z_inv_cal.new_tensor(0.0)

    if model.track_b_oe:
        loss_oe = open_loss.oe_margin_loss(out["e_epis_s4"], oe_s4)
        gt_c_s2 = F.interpolate(batch["oe_center"].unsqueeze(1).float().to(device), size=(h2, w2), mode="bilinear", align_corners=False)
        gt_o_s2 = (F.interpolate(batch["oe_offset"].float().to(device), size=(h2, w2), mode="bilinear", align_corners=False) * 0.5).clamp(-16.0, 16.0)
        gt_w_s2 = F.interpolate(batch["oe_inv_area"].unsqueeze(1).float().to(device), size=(h2, w2), mode="nearest")
        loss_m4 = compute_micro_hazard_loss(
            out["anom_logit_s2"] - 2.0,
            out["center_prob_s2"],
            out["offset_xy_s2"],
            oe_s2,
            gt_c_s2,
            gt_o_s2,
            gt_w_s2,
            track_b_oe=True,
        )
    else:
        loss_oe = z_inv_cal.new_tensor(0.0)
        gt_th_union = torch.zeros((batch_size, 1, h2, w2), device=device)
        gt_th_ctr = torch.zeros((batch_size, 1, h2, w2), device=device)
        gt_th_off = torch.zeros((batch_size, 2, h2, w2), device=device)
        gt_th_w = torch.zeros((batch_size, 1, h2, w2), device=device)
        yy = torch.arange(h2, device=device, dtype=torch.float32).view(h2, 1).expand(h2, w2)
        xx = torch.arange(w2, device=device, dtype=torch.float32).view(1, w2).expand(h2, w2)
        for b in range(batch_size):
            for tm in t_out["thing_masks_s2"][b]:
                sel = tm > 0.5
                area = float(sel.sum().item())
                if area < 16:
                    continue
                cy, cx = float(yy[sel].mean().item()), float(xx[sel].mean().item())
                sig = max(3.0, math.sqrt(area) * 0.25)
                gauss = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig * sig))
                gt_th_ctr[b, 0] = torch.maximum(gt_th_ctr[b, 0], gauss)
                gt_th_union[b, 0, sel] = 1.0
                gt_th_off[b, 0, sel] = cy - yy[sel]
                gt_th_off[b, 1, sel] = cx - xx[sel]
                gt_th_w[b, 0, sel] = min(8.0, 1000.0 / max(16.0, area))
        loss_m4 = compute_micro_hazard_loss(
            out["anom_logit_s2"],
            out["center_prob_s2"],
            out["offset_xy_s2"],
            gt_th_union,
            gt_th_ctr,
            gt_th_off,
            gt_th_w,
            track_b_oe=False,
        )

    total = (
        loss_cfg.get("w_seg", 1.5) * loss_seg
        + loss_cfg.get("w_ret", 0.5) * loss_ret
        + loss_cfg.get("w_psem", 0.4) * loss_psem
        + loss_cfg.get("w_zinv", 1.0) * loss_zinv
        + loss_cfg.get("w_het", 0.25) * loss_het
        + loss_cfg.get("w_p1", 0.6) * loss_p1
        + loss_cfg.get("w_orth", 0.5) * loss_orth
        + loss_cfg.get("w_oln", 0.5) * loss_oln
        + loss_cfg.get("w_oe", 0.6) * loss_oe
        + loss_cfg.get("w_m4", 1.2) * loss_m4
    )
    logs = {
        "total": float(total.item()),
        "seg": float(loss_seg.item()),
        "ret": float(loss_ret.item()),
        "psem": float(loss_psem.item()),
        "zinv": float(loss_zinv.item()),
        "het": float(loss_het.item()),
        "p1": float(loss_p1.item()),
        "orth": float(loss_orth.item()),
        "oln": float(loss_oln.item()),
        "oe": float(loss_oe.item()),
        "m4": float(loss_m4.item()),
    }
    return total, logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OED-Mask / OED-Mask-MM under strict route-disjoint P1 split.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--laf-root", type=str, required=True, help="Root directory of Lost & Found dataset.")
    parser.add_argument("--coco-root", type=str, default=None, help="Root directory of COCO 2017 (required for Track B).")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save checkpoint and training logs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count from config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from config.")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable Swin encoder gradient checkpointing.")
    parser.add_argument("--num-workers", type=int, default=2, help="PyTorch DataLoader worker count.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    loss_cfg = cfg["losses"]
    epochs = int(args.epochs or train_cfg["epochs"])
    batch_size = int(args.batch_size or train_cfg["batch_size"])
    max_steps = int(train_cfg["max_steps_per_epoch"])
    img_hw = tuple(int(v) for v in train_cfg["image_size"])

    os.makedirs(args.output_dir, exist_ok=True)
    set_all_seeds(args.seed)
    verify_zero_route_leakage()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(device)
    use_bf16 = device.type == "cuda" and amp_dtype == torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    p1_items = collect_disjoint_laf_frames(args.laf_root, "train", P1_TRAIN_ROUTES)
    p2_items = collect_disjoint_laf_frames(args.laf_root, "train", P2_VAL_ROUTES)
    if not p1_items:
        raise FileNotFoundError(f"No P1 training frames found under {args.laf_root}")
    print(f"Verified route-disjoint split: P1={len(p1_items)} frames (4 routes), P2={len(p2_items)} frames (2 routes)")

    track_b = bool(model_cfg["track_b_oe"])
    coco_bank = None
    if track_b:
        if not args.coco_root:
            raise ValueError("--coco-root is required when model.track_b_oe is true.")
        coco_bank = COCOOutlierBank(args.coco_root, max_objects=800, seed=args.seed)

    train_ds = OEDAdverseRoadDataset(
        p1_items,
        size_hw=img_hw,
        track_b_oe=track_b,
        coco_bank=coco_bank,
        adverse_prob=float(train_cfg["adverse_prob"]),
        oe_prob=float(train_cfg["oe_prob"]),
        deterministic=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    base = Mask2FormerForUniversalSegmentation.from_pretrained(model_cfg["backbone"]).to(device)
    if (args.grad_ckpt or train_cfg.get("grad_checkpointing", False)) and hasattr(
        base.model.pixel_level_module.encoder, "gradient_checkpointing_enable"
    ):
        base.model.pixel_level_module.encoder.gradient_checkpointing_enable()

    teacher = copy.deepcopy(base).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = OEDMask(
        base,
        num_classes=int(model_cfg["num_classes"]),
        sem_dim=int(model_cfg["sem_dim"]),
        num_obj_queries=int(model_cfg["num_obj_queries"]),
        track_b_oe=track_b,
        coupler_type=str(model_cfg["coupler_type"]),
        use_vis_ca=bool(model_cfg["use_vis_ca"]),
        use_photometric=bool(model_cfg["use_photometric"]),
        use_hr_resproj=bool(model_cfg["use_hr_resproj"]),
    ).to(device)

    param_summary = model.count_parameters()
    print(f"Parameter audit: {json.dumps(param_summary)}")

    guot = ProductMeasureDiagGUOTLoss(
        num_classes=int(model_cfg["num_classes"]),
        sem_dim=int(model_cfg["sem_dim"]),
        eps_ot=float(loss_cfg["eps_ot"]),
        rho=float(loss_cfg["rho_ot"]),
        sinkhorn_iters=int(loss_cfg["sinkhorn_iters"]),
    ).to(device)
    open_loss = OpenLocalizationAndOELoss(
        lambda_iou=float(loss_cfg["lambda_iou"]),
        lambda_neg=float(loss_cfg["lambda_neg"]),
        m_ood=float(loss_cfg["m_ood"]),
    ).to(device)

    base_params = list(model.base.parameters())
    base_ids = {id(p) for p in base_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in base_ids]
    optimizer = torch.optim.AdamW([
        {"params": [p for p in base_params if p.requires_grad], "lr": float(train_cfg["lr_backbone"]), "weight_decay": float(train_cfg["weight_decay"])},
        {"params": head_params, "lr": float(train_cfg["lr_heads"]), "weight_decay": float(train_cfg["weight_decay"])},
    ])
    total_steps = epochs * min(len(train_loader), max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    history = []
    t0_all = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_logs: dict[str, list[float]] = {}
        for step_idx, batch in enumerate(train_loader):
            if step_idx >= max_steps:
                break
            pixel_clear = batch["pixel_clear"].to(device, non_blocking=True)
            pixel_adv = batch["pixel_adv"].to(device, non_blocking=True)
            img_adv_01 = batch["img_adv_01"].to(device, non_blocking=True)

            h4, w4 = pixel_adv.shape[-2] // 4, pixel_adv.shape[-1] // 4
            h2, w2 = pixel_adv.shape[-2] // 2, pixel_adv.shape[-1] // 2
            t_out = extract_teacher_targets(teacher, pixel_clear, h4, w4, h2, w2, amp_dtype)

            valid_s4 = F.interpolate(batch["train_valid"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1) > 0.5
            oe_s4 = F.interpolate(batch["oe_mask"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1) > 0.5
            id_valid_s4 = valid_s4 & (~oe_s4)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(pixel_adv, img_01=img_adv_01, id_mask_s4=id_valid_s4, return_aux=False)
                loss, logs = compute_training_loss(model, out, t_out, batch, guot, open_loss, loss_cfg)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            y_ema = torch.where(id_valid_s4, t_out["y_s4"], torch.full_like(t_out["y_s4"], 255))
            model.update_ema_prototypes(
                out["z_sem"],
                y_ema,
                out["s_feat"],
                out["l_het_s4"],
                out["e_qry_s4"],
                decay=float(train_cfg["ema_decay"]),
            )
            with torch.no_grad():
                vis_ok = id_valid_s4 & (
                    F.interpolate(batch["gt_invalid"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1) < 0.5
                )
                if vis_ok.any():
                    yh = out["y_hat_s4"][vis_ok]
                    yt = t_out["y_s4"][vis_ok]
                    for k in range(int(model_cfg["num_classes"])):
                        tp = float(((yh == k) & (yt == k)).sum().item())
                        uni = float(((yh == k) | (yt == k)).sum().item())
                        if uni >= 16:
                            model.ema_n[k].mul_(0.96).add_(tp, alpha=0.04)
                            model.ema_d[k].mul_(0.96).add_(uni, alpha=0.04)
                    model.ema_iou.copy_((model.ema_n / (model.ema_d + 1e-4)).clamp(0.05, 0.99))

            for k, v in logs.items():
                ep_logs.setdefault(k, []).append(v)

        ep_summary = {k: round(float(np.mean(vs)), 4) for k, vs in ep_logs.items()}
        ep_summary["epoch"] = epoch
        ep_summary["elapsed_s"] = round(time.perf_counter() - ep_t0, 1)
        history.append(ep_summary)
        print(f"[Epoch {epoch}/{epochs} | {ep_summary['elapsed_s']}s] " + " ".join(f"{k}={v:.3f}" for k, v in ep_summary.items() if k not in ("epoch", "elapsed_s")))

    ckpt_path = os.path.join(args.output_dir, f"checkpoint_seed{args.seed}.pt")
    torch.save({
        "config": cfg,
        "seed": args.seed,
        "param_summary": param_summary,
        "state_dict": {k: v.cpu().to(torch.bfloat16) if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()},
        "history": history,
    }, ckpt_path)

    meta_path = os.path.join(args.output_dir, f"train_summary_seed{args.seed}.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump({
            "seed": args.seed,
            "elapsed_s": round(time.perf_counter() - t0_all, 1),
            "param_summary": param_summary,
            "history": history,
        }, fh, indent=2)
    print(f"Training complete. Checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
