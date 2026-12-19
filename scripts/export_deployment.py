"""Export a deployment-ready OED-Mask checkpoint by pruning all 44,599 training-only parameters."""

from __future__ import annotations

import argparse
import json
import os

import torch

from oed_mask.checkpoint import load_model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Prune training-only heads (Q_obj, W_cls_sem, micro geom_head) for deployment.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Trained OED-Mask checkpoint (.pt).")
    parser.add_argument("--output-checkpoint", type=str, required=True, help="Pruned deployment checkpoint (.pt).")
    args = parser.parse_args()

    device = torch.device("cpu")
    model, cfg = load_model_from_checkpoint(args.checkpoint, device)
    before = model.count_parameters()
    pruned = model.prune_for_deployment()
    after = model.count_parameters()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_checkpoint)), exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt["config"] = cfg
    ckpt["deployment_pruned"] = True
    ckpt["pruned_summary"] = pruned
    ckpt["param_summary"] = after
    ckpt["state_dict"] = {k: v.cpu().to(torch.bfloat16) if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, args.output_checkpoint)

    print("Before pruning:", json.dumps(before, indent=2))
    print("Pruned:", json.dumps(pruned, indent=2))
    print("After pruning:", json.dumps(after, indent=2))
    print(f"Exported deployment checkpoint -> {args.output_checkpoint}")


if __name__ == "__main__":
    main()
