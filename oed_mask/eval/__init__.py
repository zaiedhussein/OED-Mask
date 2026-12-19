"""Evaluation metrics, statistical inference, and nonlinear epistemic-aleatoric dependence diagnostics."""

from .metrics import (
    cluster_hist_ap_bootstrap,
    cluster_whole_prediction_swap_test,
    compute_oodis_instance_ap,
    compute_pixel_metrics_from_pairs,
    compute_pixel_ood_metrics,
    compute_proper_calibration,
    compute_uiou_auiou,
    evaluate_scale_stratified_instances,
    exact_3way_shapley_auiou,
    holm_bonferroni,
    score_map_to_cc_instances,
    stratified_cluster_bca_ci,
    summarize_multi_seed,
)
from .nonlinear_dependence import compute_nonlinear_dependence

__all__ = [
    "cluster_hist_ap_bootstrap",
    "cluster_whole_prediction_swap_test",
    "compute_oodis_instance_ap",
    "compute_pixel_metrics_from_pairs",
    "compute_pixel_ood_metrics",
    "compute_proper_calibration",
    "compute_uiou_auiou",
    "evaluate_scale_stratified_instances",
    "exact_3way_shapley_auiou",
    "holm_bonferroni",
    "score_map_to_cc_instances",
    "stratified_cluster_bca_ci",
    "summarize_multi_seed",
    "compute_nonlinear_dependence",
]
