"""Datasets for route-disjoint training, harmonized COCO outlier pasting, OoDIS, and real ETH Zurich weather benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import math
import os
import random
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.utils.data import Dataset

from .splits import CITYSCAPES_OVERLAP_COCO_CAT_IDS, IMAGENET_MEAN, IMAGENET_STD
from .weather_physics import synthesize_adverse


@dataclass
class OODSample:
    sample_id: str
    cluster_id: str
    dataset: str
    image_path: str
    gt_path: str
    is_fs_laf: bool = False


class COCOOutlierBank:
    """Memory-efficient bank of non-Cityscapes COCO val2017 cutouts for Track-B harmonized outlier exposure."""

    def __init__(self, coco_root: str, max_objects: int = 800, seed: int = 2027):
        from pycocotools.coco import COCO

        ann_fp = os.path.join(coco_root, "annotations", "instances_val2017.json")
        self.img_dir = os.path.join(coco_root, "val2017")
        self.coco = COCO(ann_fp)
        rng = random.Random(seed)
        all_anns = []
        for ann in self.coco.anns.values():
            if ann.get("iscrowd", 0) != 0:
                continue
            if ann["category_id"] in CITYSCAPES_OVERLAP_COCO_CAT_IDS:
                continue
            area = float(ann.get("area", 0.0))
            if 600.0 <= area <= 60000.0:
                all_anns.append(ann)
        rng.shuffle(all_anns)
        self.anns = all_anns[:max_objects]
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def sample_cutout(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        idx = int(rng.integers(0, len(self.anns)))
        if idx in self._cache:
            return self._cache[idx]
        ann = self.anns[idx]
        im_info = self.coco.loadImgs(ann["image_id"])[0]
        im = np.array(Image.open(os.path.join(self.img_dir, im_info["file_name"])).convert("RGB"))
        mask = self.coco.annToMask(ann).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return np.zeros((16, 16, 3), dtype=np.float32), np.zeros((16, 16), dtype=np.uint8)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop_rgb = im[y0:y1, x0:x1].astype(np.float32) / 255.0
        crop_m = mask[y0:y1, x0:x1]
        if len(self._cache) < 400:
            self._cache[idx] = (crop_rgb, crop_m)
        return crop_rgb, crop_m


def paste_harmonized_coco_objects(
    img_clear_01: np.ndarray,
    road_mask: np.ndarray,
    coco_bank: COCOOutlierBank,
    rng: np.random.Generator,
    max_objs: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Paste 1-3 luminance-harmonized, alpha-feathered non-Cityscapes COCO objects onto the road surface."""
    height, width, _ = img_clear_01.shape
    out = img_clear_01.copy()
    oe_union = np.zeros((height, width), dtype=np.uint8)
    oe_instances: list[np.ndarray] = []

    ry, rx = np.nonzero(road_mask)
    if ry.size < 200:
        ry_lo, ry_hi = int(height * 0.55), int(height * 0.92)
        rx_lo, rx_hi = int(width * 0.15), int(width * 0.85)
    else:
        ry_lo, ry_hi = int(np.quantile(ry, 0.10)), int(np.quantile(ry, 0.92))
        rx_lo, rx_hi = int(np.quantile(rx, 0.10)), int(np.quantile(rx, 0.90))

    n_obj = int(rng.integers(1, max_objs + 1))
    for _ in range(n_obj):
        crop_rgb, crop_m = coco_bank.sample_cutout(rng)
        ch, cw = crop_m.shape
        if ch < 4 or cw < 4:
            continue
        target_h = int(np.exp(rng.uniform(np.log(16.0), np.log(92.0))))
        scale = target_h / float(ch)
        nh = max(10, min(height // 3, int(round(ch * scale))))
        nw = max(10, min(width // 3, int(round(cw * scale))))
        rgb_rs = np.array(Image.fromarray((crop_rgb * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)).astype(np.float32) / 255.0
        m_rs = (np.array(Image.fromarray(crop_m * 255).resize((nw, nh), Image.NEAREST)) > 127).astype(np.uint8)
        if int(m_rs.sum()) < 24:
            continue

        cy = int(rng.integers(max(nh // 2, ry_lo), max(nh // 2 + 1, min(height - nh // 2, ry_hi))))
        cx = int(rng.integers(max(nw // 2, rx_lo), max(nw // 2 + 1, min(width - nw // 2, rx_hi))))
        y0, x0 = max(0, cy - nh // 2), max(0, cx - nw // 2)
        y1, x1 = min(height, y0 + nh), min(width, x0 + nw)
        rgb_rs = rgb_rs[: y1 - y0, : x1 - x0]
        m_rs = m_rs[: y1 - y0, : x1 - x0]

        bg_patch = out[y0:y1, x0:x1]
        bg_mean = bg_patch.mean(axis=(0, 1), keepdims=True)
        fg_mean = rgb_rs[m_rs > 0].mean(axis=0, keepdims=True)[None, :, :]
        gain = np.clip((0.65 * bg_mean + 0.35 * fg_mean) / (fg_mean + 1e-4), 0.55, 1.55)
        rgb_harm = np.clip(rgb_rs * gain, 0.0, 1.0)

        alpha = ndimage.gaussian_filter(m_rs.astype(np.float32), sigma=0.75) * m_rs.astype(np.float32)
        alpha = np.clip(alpha * 1.15, 0.0, 1.0)[..., None]
        out[y0:y1, x0:x1] = alpha * rgb_harm + (1.0 - alpha) * bg_patch

        inst_full = np.zeros((height, width), dtype=np.uint8)
        inst_full[y0:y1, x0:x1] = m_rs
        oe_union |= inst_full
        oe_instances.append(inst_full)

    return out, oe_union, oe_instances


class OEDAdverseRoadDataset(Dataset):
    """Route-disjoint paired clear/adverse road dataset masking out all native Lost & Found obstacle pixels."""

    def __init__(
        self,
        items: list[dict[str, str]],
        size_hw: tuple[int, int] = (512, 1024),
        track_b_oe: bool = True,
        coco_bank: COCOOutlierBank | None = None,
        adverse_prob: float = 0.80,
        oe_prob: float = 0.60,
        deterministic: bool = False,
        base_seed: int = 2027,
    ):
        self.items = items
        self.height, self.width = int(size_hw[0]), int(size_hw[1])
        self.track_b_oe = bool(track_b_oe)
        self.coco_bank = coco_bank
        self.adverse_prob = float(adverse_prob)
        self.oe_prob = float(oe_prob)
        self.deterministic = bool(deterministic)
        self.base_seed = int(base_seed)
        self.conditions = ("fog", "night", "rain", "snow")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        it = self.items[idx]
        seed = (self.base_seed + idx * 7919) if self.deterministic else int(np.random.randint(0, 2**31 - 1))
        rng = np.random.default_rng(seed)

        im_pil = Image.open(it["image_path"]).convert("RGB").resize((self.width, self.height), Image.BILINEAR)
        lbl_pil = Image.open(it["label_path"]).resize((self.width, self.height), Image.NEAREST)
        img_clear = np.array(im_pil, dtype=np.float32) / 255.0
        laf_lbl = np.array(lbl_pil, dtype=np.int32)

        if not self.deterministic and rng.random() < 0.5:
            img_clear = img_clear[:, ::-1].copy()
            laf_lbl = laf_lbl[:, ::-1].copy()

        # Mask out all native Lost & Found obstacle pixels (labelIds >= 2) during training
        laf_obst_mask = laf_lbl >= 2
        road_mask = (laf_lbl == 1) & (~laf_obst_mask)
        train_valid_mask = (~laf_obst_mask).astype(np.uint8)

        oe_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        oe_center = np.zeros((self.height, self.width), dtype=np.float32)
        oe_offset = np.zeros((2, self.height, self.width), dtype=np.float32)
        oe_inv_area = np.zeros((self.height, self.width), dtype=np.float32)
        img_scene = img_clear

        if self.track_b_oe and self.coco_bank is not None and (rng.random() < self.oe_prob):
            img_scene, oe_mask, oe_insts = paste_harmonized_coco_objects(img_clear, road_mask, self.coco_bank, rng, max_objs=3)
            yy, xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
            for im_inst in oe_insts:
                ys, xs = np.nonzero(im_inst)
                if ys.size < 16:
                    continue
                cy, cx = float(ys.mean()), float(xs.mean())
                area = float(ys.size)
                sig = max(4.0, math.sqrt(area) * 0.25)
                gauss = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig * sig))
                oe_center = np.maximum(oe_center, gauss)
                sel = im_inst > 0
                oe_offset[0, sel] = cy - yy[sel]
                oe_offset[1, sel] = cx - xx[sel]
                oe_inv_area[sel] = min(8.0, 2000.0 / max(25.0, area))

        if self.deterministic:
            cond = self.conditions[idx % 4]
        else:
            cond = self.conditions[int(rng.integers(0, 4))] if rng.random() < self.adverse_prob else "clear"

        img_adv, vis_gt, gt_invalid = synthesize_adverse(img_scene, cond, seed=seed + 1337)

        def to_norm_tensor(im01: np.ndarray) -> torch.Tensor:
            chw = im01.transpose(2, 0, 1)
            return torch.from_numpy((chw - IMAGENET_MEAN) / IMAGENET_STD)

        return {
            "sample_id": it["sample_id"],
            "condition": cond,
            "pixel_clear": to_norm_tensor(img_clear),
            "pixel_adv": to_norm_tensor(img_adv),
            "img_adv_01": torch.from_numpy(img_adv.transpose(2, 0, 1)),
            "vis_gt": torch.from_numpy(vis_gt),
            "gt_invalid": torch.from_numpy(gt_invalid),
            "train_valid": torch.from_numpy(train_valid_mask),
            "oe_mask": torch.from_numpy(oe_mask),
            "oe_center": torch.from_numpy(oe_center),
            "oe_offset": torch.from_numpy(oe_offset),
            "oe_inv_area": torch.from_numpy(oe_inv_area),
        }


def load_oodis_samples(data_root: str) -> dict[str, list[OODSample]]:
    """Load sealed Fishyscapes Lost & Found (100), RoadObstacle21 (30), and RoadAnomaly21 (10) validation splits."""
    out: dict[str, list[OODSample]] = {"fs_laf_val": [], "ro21_val": [], "ra21_val": []}
    fs_root = os.path.join(data_root, "fs_lost_found_instance", "gtCoarse")
    laf_rgb_root = os.path.join(data_root, "lost_and_found", "leftImg8bit")
    if os.path.isdir(fs_root):
        for gt_fp in sorted(glob.glob(os.path.join(fs_root, "*", "*", "*_instanceIds.png"))):
            rel = os.path.relpath(gt_fp, fs_root)
            rgb_fp = os.path.join(laf_rgb_root, rel.replace("_gtCoarse_instanceIds.png", "_leftImg8bit.png"))
            stem = os.path.basename(gt_fp).replace("_gtCoarse_instanceIds.png", "")
            cluster_id = "_".join(stem.split("_")[:-1])
            out["fs_laf_val"].append(OODSample(stem, cluster_id, "fs_laf_val", rgb_fp, gt_fp, is_fs_laf=True))

    for key, ds_name in [("ro21_val", "RoadObstacle21"), ("ra21_val", "RoadAnomaly21")]:
        ds_dir = os.path.join(data_root, "roadanomaly21_roadobstacle21", ds_name)
        im_dir = os.path.join(ds_dir, "images")
        lb_dir = os.path.join(ds_dir, "labels_masks")
        if os.path.isdir(im_dir) and os.path.isdir(lb_dir):
            im_map = {os.path.splitext(f)[0]: os.path.join(im_dir, f) for f in os.listdir(im_dir)}
            for lf in sorted(f for f in os.listdir(lb_dir) if f.endswith("_labels_semantic.png")):
                stem = lf.replace("_labels_semantic.png", "")
                if stem in im_map:
                    out[key].append(OODSample(stem, stem, key, im_map[stem], os.path.join(lb_dir, lf), is_fs_laf=False))
    return out


def load_oodis_gt_masks(sample: OODSample) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load binary OOD mask, valid evaluation mask, and instance masks (area >= 10 px)."""
    arr = np.array(Image.open(sample.gt_path))
    if sample.is_fs_laf:
        ood_bin = arr >= 26000
        valid_mask = (arr == 7) | ood_bin
        gt_instances = []
        for uid in np.unique(arr):
            if uid >= 26000:
                m = arr == uid
                if int(m.sum()) >= 10:
                    gt_instances.append(m)
    else:
        ood_bin = arr == 1
        valid_mask = (arr == 0) | (arr == 1)
        lbl, nc = ndimage.label(ood_bin)
        gt_instances = []
        slices = ndimage.find_objects(lbl)
        for cid in range(1, nc + 1):
            slc = slices[cid - 1]
            if slc is None:
                continue
            sub = lbl[slc] == cid
            if int(sub.sum()) >= 10:
                m = np.zeros_like(ood_bin)
                m[slc] = sub
                gt_instances.append(m)
    return ood_bin, valid_mask, gt_instances


def load_dark_zurich_val(dz_root: str) -> list[dict[str, str]]:
    """Collect Real ETH Dark Zurich validation frames (N=50) with semantic labels and invalid-region masks."""
    rgb_dir = os.path.join(dz_root, "rgb_anon", "val", "night", "GOPR0356")
    gt_dir = os.path.join(dz_root, "gt", "val", "night", "GOPR0356")
    items = []
    for fp in sorted(glob.glob(os.path.join(rgb_dir, "*_rgb_anon.png"))):
        bn = os.path.basename(fp)
        lbl_fp = os.path.join(gt_dir, bn.replace("_rgb_anon.png", "_gt_labelTrainIds.png"))
        inv_fp = os.path.join(gt_dir, bn.replace("_rgb_anon.png", "_gt_invIds.png"))
        if os.path.exists(lbl_fp) and os.path.exists(inv_fp):
            items.append({"sample_id": bn.replace("_rgb_anon.png", ""), "image_path": fp, "label_path": lbl_fp, "inv_path": inv_fp})
    return items


def load_foggy_driving_val(fd_root: str) -> list[dict[str, str]]:
    """Collect Real ETH Foggy Driving frames (N=101) with Cityscapes trainId labels."""
    items = []
    for fp in sorted(glob.glob(os.path.join(fd_root, "leftImg8bit", "**", "*_leftImg8bit.png"), recursive=True)):
        rel = os.path.relpath(fp, os.path.join(fd_root, "leftImg8bit"))
        lbl_fp = os.path.join(fd_root, "gtFine", rel.replace("_leftImg8bit.png", "_gtFine_labelTrainIds.png"))
        if os.path.exists(lbl_fp):
            items.append({"sample_id": os.path.basename(fp).replace("_leftImg8bit.png", ""), "image_path": fp, "label_path": lbl_fp})
    return items
