"""Self-contained CPU verification suite for OED-Mask architecture, invariants, physics, and metrics."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from oed_mask.data import (
    P1_TRAIN_ROUTES,
    SEALED_FS_LAF_ROUTES,
    SEALED_TEST_ROUTES,
    collect_disjoint_laf_frames,
    synthesize_adverse,
    synthesize_compound,
    verify_zero_route_leakage,
)
from oed_mask.eval import (
    compute_nonlinear_dependence,
    compute_proper_calibration,
    compute_uiou_auiou,
    exact_3way_shapley_auiou,
    holm_bonferroni,
    summarize_multi_seed,
)
from oed_mask.losses import OpenLocalizationAndOELoss, ProductMeasureDiagGUOTLoss
from oed_mask.models import (
    OEDMask,
    OLSOrthogonalProjector,
    compute_auiou_surrogates,
    compute_micro_hazard_loss,
    decode_rciop_instances,
    max_iop,
)


# ---------------------------------------------------------------------------
# Lightweight Mock HuggingFace Mask2Former Interface (exact tensor contract)
# ---------------------------------------------------------------------------
class _MockCrossAttn(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=False)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        return self.mha(query, key, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)


class _MockSelfAttn(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=False)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, output_attentions=False):
        q = hidden_states if position_embeddings is None else hidden_states + position_embeddings
        out, _ = self.mha(q, q, hidden_states, attn_mask=attention_mask, need_weights=False)
        return out, None


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.pre_norm = False
        self.dropout = 0.0
        self.activation_dropout = 0.0
        self.cross_attn = _MockCrossAttn(hidden_dim, num_heads)
        self.cross_attn_layer_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = _MockSelfAttn(hidden_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.activation_fn = F.relu
        self.final_layer_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos


class _MockMaskPredictor(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.mask_embedder = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, hidden_states, mask_features, attn_mask_target_size):
        # hidden_states: (N, B, D), mask_features: (B, D, H4, W4)
        q_emb = self.mask_embedder(hidden_states.transpose(0, 1))
        masks_s4 = torch.einsum("bqc,bchw->bqhw", q_emb, mask_features)
        attn = F.interpolate(masks_s4, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        attn_bool = (attn.sigmoid().flatten(2) < 0.5).unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        attn_bool = attn_bool.reshape(masks_s4.shape[0] * self.num_heads, masks_s4.shape[1], -1)
        return masks_s4, attn_bool


class _MockMask2Former(nn.Module):
    """Minimal CPU stand-in preserving Mask2Former-Swin-B channel & 9-layer decoder contracts."""

    def __init__(self, hidden_dim: int = 256, c2_dim: int = 128, num_queries: int = 100, num_classes: int = 19, num_layers: int = 9):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_dim=hidden_dim,
            decoder_layers=num_layers + 1,
            backbone_config=SimpleNamespace(embed_dim=c2_dim),
        )
        self.class_predictor = nn.Linear(hidden_dim, num_classes + 1)

        class _Enc(nn.Module):
            def __init__(self):
                super().__init__()
                self.c2 = nn.Conv2d(3, c2_dim, kernel_size=4, stride=4)

            def forward(self, x):
                f4 = self.c2(x)
                f8 = F.avg_pool2d(f4, 2, 2)
                f16 = F.avg_pool2d(f8, 2, 2)
                f32 = F.avg_pool2d(f16, 2, 2)
                return SimpleNamespace(feature_maps=[f4, f8, f16, f32])

        class _PDec(nn.Module):
            def __init__(self):
                super().__init__()
                self.p4 = nn.Conv2d(c2_dim, hidden_dim, kernel_size=1)

            def forward(self, fmaps):
                mf = self.p4(fmaps[0])
                p8 = F.avg_pool2d(mf, 2, 2)
                p16 = F.avg_pool2d(p8, 2, 2)
                p32 = F.avg_pool2d(p16, 2, 2)
                return SimpleNamespace(mask_features=mf, multi_scale_features=[p32, p16, p8])

        class _TDec(nn.Module):
            def __init__(self):
                super().__init__()
                self.layernorm = nn.LayerNorm(hidden_dim)
                self.mask_predictor = _MockMaskPredictor(hidden_dim, num_heads=8)
                self.layers = nn.ModuleList([_MockDecoderLayer(hidden_dim, num_heads=8) for _ in range(num_layers)])

        class _TMod(nn.Module):
            def __init__(self):
                super().__init__()
                self.queries_embedder = nn.Embedding(num_queries, hidden_dim)
                self.queries_features = nn.Embedding(num_queries, hidden_dim)
                self.level_embed = nn.Embedding(3, hidden_dim)
                self.input_projections = nn.ModuleList([nn.Identity() for _ in range(3)])
                self.decoder = _TDec()

            @staticmethod
            def position_embedder(feat_shape, device, dtype, mask=None):
                b, d, h, w = feat_shape
                return torch.zeros((b, d, h, w), device=device, dtype=dtype)

        self.model = nn.Module()
        self.model.pixel_level_module = nn.Module()
        self.model.pixel_level_module.encoder = _Enc()
        self.model.pixel_level_module.decoder = _PDec()
        self.model.transformer_module = _TMod()


# ---------------------------------------------------------------------------
# 1. Exact Parameter Counts & Deployment Pruning Parity
# ---------------------------------------------------------------------------
def test_exact_parameter_counts_oed_mask_and_mm():
    torch.manual_seed(0)
    base = _MockMask2Former(num_layers=9)
    model = OEDMask(base, num_classes=19, sem_dim=64, num_obj_queries=20, track_b_oe=True, coupler_type="2b_dhc")
    counts = model.count_parameters()

    assert counts["aleatoric_tier_params"] == 65_637
    assert counts["epistemic_active_params"] == 17_035
    assert counts["hr_resproj_params"] == 30_832
    assert counts["micro_active_params"] == 2_914
    assert counts["active_inference_added"] == 116_418

    assert counts["training_only_oln"] == 43_265
    assert counts["training_only_w_cls_sem"] == 1_235
    assert counts["training_only_micro_geom"] == 99
    assert counts["training_only_total"] == 44_599

    model_mm = OEDMask(_MockMask2Former(num_layers=9), num_classes=19, sem_dim=64, num_obj_queries=20, track_b_oe=True, coupler_type="mm")
    counts_mm = model_mm.count_parameters()
    assert counts_mm["epistemic_active_params"] == 17_036
    assert counts_mm["active_inference_added"] == 116_419
    assert counts_mm["training_only_total"] == 44_599


def test_deployment_pruning_bit_exact_id_outputs():
    torch.manual_seed(42)
    base = _MockMask2Former(num_layers=3)
    model = OEDMask(base, num_classes=19, sem_dim=64, num_obj_queries=20, track_b_oe=True, coupler_type="2b_dhc")
    model.eval()

    x = torch.randn(1, 3, 64, 64)
    x01 = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        out_before = model(x, img_01=x01)

    pruned = model.prune_for_deployment()
    assert pruned["total_removed"] == 44_599
    after_counts = model.count_parameters()
    assert after_counts["training_only_total"] == 0

    with torch.no_grad():
        out_after = model(x, img_01=x01)

    assert out_after["center_prob_s2"] is None
    assert out_after["offset_xy_s2"] is None
    assert out_after["q_loc"].shape == (1, 0)

    # Asymmetric SA blocks Q_obj -> Q_ID, so all deployment outputs match before/after pruning
    for key in ("cls_logits", "masks_id_s4", "masks_id_s2", "c_vis_s4", "c_full_s4", "e_epis_s4", "anom_logit_s2"):
        diff = (out_before[key] - out_after[key]).abs().max().item()
        assert diff < 1e-5, f"Pruning mismatch on {key}: max_abs_diff={diff}"


# ---------------------------------------------------------------------------
# 2. Structural Stop-Gradient Isolation & Step-0 Parity
# ---------------------------------------------------------------------------
def test_stop_gradient_isolation_and_zero_init_parity():
    torch.manual_seed(7)
    base = _MockMask2Former(num_layers=3)
    model = OEDMask(base, num_classes=19, sem_dim=64, num_obj_queries=20, track_b_oe=True)
    model.train()

    x = torch.randn(1, 3, 64, 64)
    x01 = torch.rand(1, 3, 64, 64)
    out = model(x, img_01=x01)

    # Step-0 parity: zero-init HR-ResProj matches pure bilinear upsampling of masks_id_s4
    m_up = F.interpolate(out["masks_id_s4"], size=out["masks_id_s2"].shape[-2:], mode="bilinear", align_corners=False)
    assert torch.allclose(out["masks_id_s2"], m_up, atol=1e-6)

    # Step-0 parity: zero-init anom_res_head matches upsampled e_epis_s4
    e_up = F.interpolate(out["e_epis_s4"].float(), size=out["anom_logit_s2"].shape[-2:], mode="bilinear", align_corners=False)
    assert torch.allclose(out["anom_logit_s2"], e_up, atol=1e-6)

    # Structural stop-gradient barrier: semantic/epistemic/confidence losses MUST NOT backprop into h_alea
    model.zero_grad(set_to_none=True)
    downstream_loss = (
        out["cls_logits"].pow(2).mean()
        + out["masks_id_s2"].pow(2).mean()
        + out["c_vis_s4"].pow(2).mean()
        + out["c_full_s4"].pow(2).mean()
        + out["e_epis_s4"].pow(2).mean()
        + out["anom_logit_s2"].pow(2).mean()
    )
    downstream_loss.backward()
    for name, param in model.h_alea.named_parameters():
        assert param.grad is None or float(param.grad.abs().max().item()) == 0.0, (
            f"Gradient leaked into isolated h_alea parameter {name}!"
        )

    # Track A bypass contract: even with nonzero anom_res_head weights, track_b_oe=False returns exact e_up
    model.track_b_oe = False
    with torch.no_grad():
        model.micro_head.anom_res_head.weight.fill_(1.0)
        model.micro_head.anom_res_head.bias.fill_(2.0)
        out_a = model(x, img_01=x01)
    e_up_a = F.interpolate(out_a["e_epis_s4"].float(), size=out_a["anom_logit_s2"].shape[-2:], mode="bilinear", align_corners=False)
    assert torch.allclose(out_a["anom_logit_s2"], e_up_a, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Propositions 1-3, OLS Orthogonal Projection, and Losses
# ---------------------------------------------------------------------------
def test_propositions_dkvct_dhc_ols_rciop():
    torch.manual_seed(13)
    base = _MockMask2Former(num_layers=2)
    model = OEDMask(base, num_classes=19, sem_dim=64, num_obj_queries=4, track_b_oe=True, coupler_type="mm")

    # Prop 1: pointwise nested confidence 0 <= c_full <= c_vis <= 1 & monotone non-increasing in z_inv
    z_grid = torch.linspace(-5.0, 5.0, 50).view(1, 1, 1, 50)
    p_max = torch.full((1, 1, 50), 0.75)
    y_hat = torch.zeros((1, 1, 50), dtype=torch.long)
    c_vis, c_full = model.dk_vct(z_grid, p_max, y_hat, model.ema_iou)
    assert (c_full >= 0.0).all() and (c_vis <= 1.0).all()
    assert (c_full <= c_vis + 1e-6).all()
    diffs = c_vis[0, 0, 1:] - c_vis[0, 0, :-1]
    assert (diffs <= 1e-6).all(), "DK-VCT c_vis must be monotonically non-increasing in z_inv."

    # Differentiable AUIoU surrogate returns finite scalar losses with gradients to DK-VCT
    y_gt = torch.zeros((1, 1, 50), dtype=torch.long)
    m_gt = (z_grid[0, 0] < 0.0).float().unsqueeze(0)
    lv, lf = compute_auiou_surrogates(c_vis, c_full, y_hat, y_gt, m_gt, model.ema_n, model.ema_d)
    assert torch.isfinite(lv) and torch.isfinite(lf)

    # Prop 2 (OLS Orthogonal Projection): empirical R^2 with s_feat vanishes after P1 fit
    rng = np.random.default_rng(123)
    s_np = rng.normal(0.0, 1.5, size=20_000).astype(np.float32)
    eq_np = (2.0 + 0.8 * s_np - 0.5 * np.tanh(s_np / 2.5) + rng.normal(0.0, 0.3, size=s_np.shape)).astype(np.float32)
    lh_np = (-1.0 + 1.2 * np.log1p(np.exp(s_np)) + rng.normal(0.0, 0.4, size=s_np.shape)).astype(np.float32)
    proj = OLSOrthogonalProjector(het_weight=0.15)
    proj.fit_from_arrays(eq_np, lh_np, s_np, s0=0.0)
    e_perp = proj(torch.from_numpy(eq_np), torch.from_numpy(lh_np), torch.from_numpy(s_np)).numpy()
    r2 = float(np.corrcoef(e_perp, s_np)[0, 1] ** 2)
    assert r2 < 1e-5, f"OLS projection failed to remove linear photometric correlation: R^2={r2}"

    # Prop 3 (RC-IoP): affine invariance + known-thing IoP suppression
    anom = torch.randn(1, 1, 48, 64) * 0.2
    anom[0, 0, 20:26, 30:36] = 4.5  # Small bright hazard
    res1 = decode_rciop_instances(anom, m_id_thing_probs=None)[0]
    res2 = decode_rciop_instances(3.7 * anom - 11.2, m_id_thing_probs=None)[0]
    assert len(res1["masks"]) >= 1
    assert len(res1["masks"]) == len(res2["masks"])
    assert torch.equal(res1["masks"][0], res2["masks"][0])
    assert res2["scores"][0] == pytest.approx(res1["scores"][0], rel=1e-4)

    # Full OED-Mask-MM forward pass with fitted OLS projection enabled
    x = torch.randn(1, 3, 64, 64)
    x01 = torch.rand(1, 3, 64, 64)
    model.eval()
    with torch.no_grad():
        out_mm = model(x, img_01=x01)
        assert torch.isfinite(out_mm["e_epis_s4"]).all()
        assert torch.isfinite(out_mm["anom_logit_s2"]).all()
        model.ols_projector.fit_from_arrays(eq_np, lh_np, s_np, s0=0.0)
        model.use_ols_projection = True
        out_ols = model(x, img_01=x01)
        assert torch.isfinite(out_ols["e_epis_s4"]).all()

    # Known thing mask covering the hazard suppresses its score via (1 - max_iop)^1.5
    known_thing = torch.zeros((1, 48, 64))
    known_thing[0, 18:28, 28:38] = 1.0
    res_sup = decode_rciop_instances(anom, m_id_thing_probs=[known_thing])[0]
    assert len(res_sup["scores"]) == 0 or res_sup["scores"][0] < 0.1 * res1["scores"][0]

    # Micro hazard loss finite in both Track A and Track B
    gt_a = torch.zeros((1, 1, 48, 64))
    gt_a[0, 0, 20:26, 30:36] = 1.0
    c_p = torch.sigmoid(torch.randn(1, 1, 48, 64))
    o_xy = torch.randn(1, 2, 48, 64)
    l_a = compute_micro_hazard_loss(anom, c_p, o_xy, gt_a, gt_a, torch.zeros_like(o_xy), gt_a * 4.0, track_b_oe=False)
    l_b = compute_micro_hazard_loss(anom, c_p, o_xy, gt_a, gt_a, torch.zeros_like(o_xy), gt_a * 4.0, track_b_oe=True)
    assert torch.isfinite(l_a) and torch.isfinite(l_b)


def test_guot_and_open_losses():
    torch.manual_seed(99)
    guot = ProductMeasureDiagGUOTLoss(num_classes=19, sem_dim=64, sinkhorn_iters=12)
    f_adv = torch.randn(1, 32, 8, 12, requires_grad=True)
    f_ref = torch.randn(1, 32, 8, 12)
    s_adv = torch.rand(1, 1, 8, 12)
    s_ref = torch.rand(1, 1, 8, 12)
    s_feat = torch.randn(1, 1, 16, 24, requires_grad=True)

    t_bar, gamma = guot.solve_product_uot(f_adv.detach(), f_ref, s_adv, s_ref)
    assert torch.allclose(t_bar.sum(dim=-1), torch.ones_like(gamma), atol=1e-5)
    assert (gamma >= 0.0).all() and (gamma <= 1.0).all()

    loss_pair = guot.guot_pair_loss(f_adv, f_ref, f_adv.detach(), f_ref, s_adv, s_ref, s_feat)
    assert torch.isfinite(loss_pair)
    loss_pair.backward()
    assert f_adv.grad is not None and s_feat.grad is not None

    open_l = OpenLocalizationAndOELoss()
    q_loc = torch.sigmoid(torch.randn(1, 4, requires_grad=True))
    m_obj = torch.randn(1, 4, 16, 16, requires_grad=True)
    gt_pos = [torch.zeros(1, 16, 16)]
    gt_pos[0][0, 4:10, 4:10] = 1.0
    stuff = torch.ones(1, 16, 16, dtype=torch.bool)
    stuff[0, 4:10, 4:10] = False
    loss_oln = open_l.oln_objectness_loss(q_loc, m_obj, gt_pos, stuff, gt_pos)
    loss_oe = open_l.oe_margin_loss(torch.randn(1, 1, 16, 16), gt_pos[0] > 0.5)
    assert torch.isfinite(loss_oln) and torch.isfinite(loss_oe)


# ---------------------------------------------------------------------------
# 4. Route Firewall, Weather Physics, Shapley Zero-Residual & Nonlinear Tests
# ---------------------------------------------------------------------------
def test_route_firewall_and_weather_physics():
    verify_zero_route_leakage()
    with pytest.raises(ValueError):
        collect_disjoint_laf_frames("/nonexistent", "train", (next(iter(SEALED_FS_LAF_ROUTES)),))
    with pytest.raises(ValueError):
        collect_disjoint_laf_frames("/nonexistent", "train", (next(iter(SEALED_TEST_ROUTES)),))
    assert len(P1_TRAIN_ROUTES) == 4

    img = np.full((64, 128, 3), 0.5, dtype=np.float32)
    for cond in ("clear", "fog", "night", "rain", "snow"):
        out1, vis1, inv1 = synthesize_adverse(img, cond, seed=42, severity=0.72)
        out2, vis2, inv2 = synthesize_adverse(img, cond, seed=42, severity=0.72)
        assert np.array_equal(out1, out2) and np.array_equal(vis1, vis2) and np.array_equal(inv1, inv2)
        assert 0.0 <= float(out1.min()) and float(out1.max()) <= 1.0
        assert 0.0 <= float(vis1.min()) and float(vis1.max()) <= 1.0
        assert set(np.unique(inv1).tolist()).issubset({0, 1})

    # Threshold sensitivity monotonicity: higher threshold_scale marks >= as many pixels invalid
    _, _, inv_lo = synthesize_adverse(img, "fog", seed=7, severity=0.72, threshold_scale=0.75)
    _, _, inv_hi = synthesize_adverse(img, "fog", seed=7, severity=0.72, threshold_scale=1.25)
    assert int(inv_hi.sum()) >= int(inv_lo.sum())

    for mode in ("night_fog_glare", "night_rain_glare"):
        out_c, vis_c, inv_c = synthesize_compound(img, mode, seed=101, severity=0.65)
        assert out_c.shape == img.shape and vis_c.shape == (64, 128) and inv_c.shape == (64, 128)


def test_exact_shapley_and_nonlinear_dependence_and_stats():
    rng = np.random.default_rng(2027)
    gt = rng.integers(0, 5, size=(4, 32, 32))
    pred = gt.copy()
    err_mask = rng.random(gt.shape) < 0.25
    pred[err_mask] = (pred[err_mask] + 1) % 5
    inv = (rng.random(gt.shape) < 0.20).astype(np.uint8)
    conf = np.clip(0.85 - 0.65 * inv - 0.20 * err_mask + rng.normal(0.0, 0.05, size=gt.shape), 0.0, 1.0)

    au = compute_uiou_auiou(pred, conf, gt, inv, num_classes=5)
    sh = exact_3way_shapley_auiou(pred, conf, gt, inv, num_classes=5)
    assert abs(sh["residual"]) < 1e-12
    assert abs(sh["Delta_AUIoU"] - au["Delta_AUIoU"]) < 1e-12
    assert sh["phi_inv"] > 0.0

    cal = compute_proper_calibration(1.0 - conf, inv)
    assert 0.0 <= cal["ECE15"] <= 1.0 and 0.0 <= cal["Brier"] <= 1.0 and cal["NLL"] >= 0.0

    # Nonlinear dependence detects quadratic coupling where Pearson R^2 is near zero
    x_ind = rng.normal(0.0, 1.0, size=6000)
    y_ind = rng.normal(0.0, 1.0, size=6000)
    dep_ind = compute_nonlinear_dependence(x_ind, y_ind, max_n=1024, seed=42, device="cpu")
    assert dep_ind["pearson_r2"] < 0.02 and dep_ind["dcor"] < 0.08 and dep_ind["nmi"] < 0.03

    y_quad = x_ind ** 2 + rng.normal(0.0, 0.1, size=6000)
    dep_quad = compute_nonlinear_dependence(x_ind, y_quad, max_n=1024, seed=42, device="cpu")
    assert dep_quad["pearson_r2"] < 0.02
    assert dep_quad["dcor"] > 0.40 and dep_quad["nhsic"] > 0.35 and dep_quad["nmi"] > 0.40

    adj = holm_bonferroni([0.001, 0.02, 0.04])
    assert pytest.approx(adj, abs=1e-9) == [0.003, 0.04, 0.04]

    summ = summarize_multi_seed([45.0, 46.0, 47.0], support=(0.0, 100.0))
    assert pytest.approx(summ["mean"], abs=1e-9) == 46.0
    assert pytest.approx(summ["sd"], abs=1e-9) == 1.0
    assert summ["ci_lo"] >= 0.0 and summ["ci_hi"] <= 100.0
