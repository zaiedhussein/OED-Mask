"""Fit closed-form P1 training-only OLS orthogonal projection for strictly outlier-free Track A checkpoints."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from oed_mask.checkpoint import load_model_from_checkpoint
from oed_mask.data import OEDAdverseRoadDataset, P1_TRAIN_ROUTES, collect_disjoint_laf_frames, verify_zero_route_leakage


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Fit closed-form P1 OLS orthogonal projection on a Track-A checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Input Track-A (OE-Free) checkpoint (.pt).")
    parser.add_argument("--laf-root", type=str, required=True, help="Lost & Found dataset root.")
    parser.add_argument("--output-checkpoint", type=str, required=True, help="Output checkpoint with fitted OLS buffers.")
    parser.add_argument("--max-batches", type=int, default=80, help="Number of P1 training batches to fit OLS.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for feature collection.")
    args = parser.parse_args()

    verify_zero_route_leakage()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(args.checkpoint, device)

    p1_items = collect_disjoint_laf_frames(args.laf_root, "train", P1_TRAIN_ROUTES)
    ds = OEDAdverseRoadDataset(p1_items, size_hw=(512, 1024), track_b_oe=False, adverse_prob=0.80, oe_prob=0.0, deterministic=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    eq_list, lh_list, sf_list = [], [], []
    for step_idx, batch in enumerate(loader):
        if step_idx >= args.max_batches:
            break
        x_adv = batch["pixel_adv"].to(device)
        x_adv01 = batch["img_adv_01"].to(device)
        out = model(x_adv, img_01=x_adv01)
        h4, w4 = out["s_feat"].shape[-2:]
        valid_s4 = F.interpolate(batch["train_valid"].unsqueeze(1).float().to(device), size=(h4, w4), mode="nearest").squeeze(1) > 0.5
        eq_list.append(out["e_qry_s4"].squeeze(1)[valid_s4].cpu().numpy()[::4])
        lh_list.append(out["l_het_s4"].squeeze(1)[valid_s4].cpu().numpy()[::4])
        sf_list.append(out["s_feat"].squeeze(1)[valid_s4].cpu().numpy()[::4])

    fit_stats = model.ols_projector.fit_from_arrays(
        np.concatenate(eq_list),
        np.concatenate(lh_list),
        np.concatenate(sf_list),
        s0=float(model.dhc_coupler.s0.item()),
    )
    model.use_ols_projection = True

    os.makedirs(os.path.dirname(os.path.abspath(args.output_checkpoint)), exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt["state_dict"] = {k: v.cpu().to(torch.bfloat16) if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    ckpt["ols_fit_stats"] = fit_stats
    torch.save(ckpt, args.output_checkpoint)
    print(f"Fitted P1 OLS orthogonal projection: {json.dumps(fit_stats, indent=2)}")
    print(f"Saved calibrated Track-A checkpoint -> {args.output_checkpoint}")


if __name__ == "__main__":
    main()
