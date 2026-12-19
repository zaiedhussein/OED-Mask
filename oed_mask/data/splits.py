"""Geographically route-disjoint Lost & Found splits and Cityscapes/COCO taxonomy separation."""

from __future__ import annotations

import glob
import os
import numpy as np

# Geographically disjoint street partitions (zero spatial or sequence overlap)
P1_TRAIN_ROUTES: tuple[str, ...] = (
    "03_Hanns_Klemm_Str_19",
    "06_Galgenbergstr_40",
    "11_Parkplatz_Flugfeld",
    "12_Umberto_Nobile_Str",
)
P2_VAL_ROUTES: tuple[str, ...] = (
    "10_Schlossberg_9",
    "14_Otto_Lilienthal_Str_24",
)
SEALED_TEST_ROUTES: frozenset[str] = frozenset({
    "02_Hanns_Klemm_Str_44",
    "05_Schafgasse_1",
    "07_Festplatz_Flugfeld",
    "15_Rechbergstr_Deckenpfronn",
})
SEALED_FS_LAF_ROUTES: frozenset[str] = frozenset({
    "01_Hanns_Klemm_Str_45",
    "04_Maurener_Weg_8",
    "13_Elly_Beinhorn_Str",
})

# Cityscapes-19 thing class indices
CS_THING_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 15, 16, 17, 18})

# COCO 2017 categories overlapping Cityscapes-19 (excluded from Track-B outlier pasting)
CITYSCAPES_OVERLAP_COCO_CAT_IDS: frozenset[int] = frozenset({
    1,   # person
    2,   # bicycle
    3,   # car
    4,   # motorcycle
    6,   # bus
    7,   # train
    8,   # truck
    10,  # traffic light
    13,  # stop sign
})

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def verify_zero_route_leakage() -> None:
    """Assert strict pairwise disjointness across P1, P2, sealed LAF-Adverse, and sealed FS-L&F routes."""
    partitions = {
        "P1_train": set(P1_TRAIN_ROUTES),
        "P2_val": set(P2_VAL_ROUTES),
        "P3a_laf_adverse": set(SEALED_TEST_ROUTES),
        "P3b_fs_laf": set(SEALED_FS_LAF_ROUTES),
    }
    names = list(partitions)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = partitions[names[i]] & partitions[names[j]]
            if overlap:
                raise AssertionError(f"Route leakage between {names[i]} and {names[j]}: {sorted(overlap)}")


def collect_disjoint_laf_frames(
    laf_root: str,
    split: str,
    allowed_routes: tuple[str, ...],
) -> list[dict[str, str]]:
    """Collect Lost & Found frames strictly within allowed_routes while enforcing route-firewall invariants."""
    verify_zero_route_leakage()
    for route in allowed_routes:
        if route in SEALED_FS_LAF_ROUTES:
            raise ValueError(f"Route {route!r} belongs to sealed Fishyscapes Lost & Found validation.")
        if split == "train" and route in SEALED_TEST_ROUTES:
            raise ValueError(f"Route {route!r} belongs to sealed test routes and cannot be used for training.")

    items: list[dict[str, str]] = []
    for route in sorted(allowed_routes):
        img_dir = os.path.join(laf_root, "leftImg8bit", split, route)
        gt_dir = os.path.join(laf_root, "gtCoarse", split, route)
        for fp in sorted(glob.glob(os.path.join(img_dir, "*_leftImg8bit.png"))):
            stem = os.path.basename(fp).replace("_leftImg8bit.png", "")
            lbl_fp = os.path.join(gt_dir, stem + "_gtCoarse_labelIds.png")
            ins_fp = os.path.join(gt_dir, stem + "_gtCoarse_instanceIds.png")
            if os.path.exists(lbl_fp) and os.path.exists(ins_fp):
                seq_cluster = "_".join(stem.split("_")[:-1])
                items.append({
                    "sample_id": stem,
                    "route": route,
                    "cluster_id": seq_cluster,
                    "image_path": fp,
                    "label_path": lbl_fp,
                    "instance_path": ins_fp,
                })
    return items
