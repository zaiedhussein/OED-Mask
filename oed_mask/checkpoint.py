"""Checkpoint loading utilities for OED-Mask and OED-Mask-MM."""

from __future__ import annotations

from typing import Any

import torch
from transformers import Mask2FormerForUniversalSegmentation
import yaml

from .models import OEDMask


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    config_override: str | None = None,
) -> tuple[OEDMask, dict[str, Any]]:
    """Instantiate OEDMask from a saved checkpoint (supports both training and deployment-pruned checkpoints)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if config_override:
        with open(config_override, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    else:
        cfg = ckpt["config"]
    mcfg = cfg["model"]
    base = Mask2FormerForUniversalSegmentation.from_pretrained(mcfg["backbone"]).to(device)
    model = OEDMask(
        base,
        num_classes=int(mcfg["num_classes"]),
        sem_dim=int(mcfg["sem_dim"]),
        num_obj_queries=int(mcfg["num_obj_queries"]),
        track_b_oe=bool(mcfg["track_b_oe"]),
        coupler_type=str(mcfg["coupler_type"]),
        use_vis_ca=bool(mcfg["use_vis_ca"]),
        use_photometric=bool(mcfg["use_photometric"]),
        use_hr_resproj=bool(mcfg["use_hr_resproj"]),
    ).to(device)
    if ckpt.get("deployment_pruned", False):
        model.prune_for_deployment()
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd, strict=False)
    if bool(model.ols_projector.fitted.item()):
        model.use_ols_projection = True
    model.eval()
    return model, cfg
