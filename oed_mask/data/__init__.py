"""Route-disjoint datasets, physical weather synthesis, and zero-leakage split utilities."""

from .splits import (
    CITYSCAPES_OVERLAP_COCO_CAT_IDS,
    CS_THING_IDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    P1_TRAIN_ROUTES,
    P2_VAL_ROUTES,
    SEALED_FS_LAF_ROUTES,
    SEALED_TEST_ROUTES,
    collect_disjoint_laf_frames,
    verify_zero_route_leakage,
)
from .weather_physics import (
    apply_fog,
    apply_night,
    apply_rain,
    apply_snow,
    synthesize_adverse,
    synthesize_compound,
)
from .datasets import (
    COCOOutlierBank,
    OEDAdverseRoadDataset,
    OODSample,
    load_dark_zurich_val,
    load_foggy_driving_val,
    load_oodis_gt_masks,
    load_oodis_samples,
    paste_harmonized_coco_objects,
)

__all__ = [
    "CITYSCAPES_OVERLAP_COCO_CAT_IDS",
    "CS_THING_IDS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "P1_TRAIN_ROUTES",
    "P2_VAL_ROUTES",
    "SEALED_FS_LAF_ROUTES",
    "SEALED_TEST_ROUTES",
    "collect_disjoint_laf_frames",
    "verify_zero_route_leakage",
    "apply_fog",
    "apply_night",
    "apply_rain",
    "apply_snow",
    "synthesize_adverse",
    "synthesize_compound",
    "COCOOutlierBank",
    "OEDAdverseRoadDataset",
    "OODSample",
    "load_dark_zurich_val",
    "load_foggy_driving_val",
    "load_oodis_gt_masks",
    "load_oodis_samples",
    "paste_harmonized_coco_objects",
]
