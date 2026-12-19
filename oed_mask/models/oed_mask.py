"""Unified OED-Mask and OED-Mask-MM architecture wrapping Mask2Former-Swin-B."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aleatoric_head import IsolatedAleatoricHead, VisibilityPrecisionCrossAttnBias
from .dhc_coupler import MichaelisMentenDHCCoupler, TwoBasisDHCCoupler
from .dk_vct import DKVCTCalibrator
from .hr_resproj import CompactHRResProj
from .objectness_head import MicroHazardCenterSurroundHead, OLNObjectnessHead
from .ols_projection import OLSOrthogonalProjector


class OEDMask(nn.Module):
    """Orthogonal Epistemic-Aleatoric Mask Transformer (OED-Mask / OED-Mask-MM).

    Adds +116,418 active inference parameters (+0.1089% over Swin-B Mask2Former; +116,419 for OED-Mask-MM)
    plus 44,599 training-only parameters (Q_obj, W_cls_sem, and micro geometric head) pruned at deployment.
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int = 19,
        sem_dim: int = 64,
        num_obj_queries: int = 20,
        track_b_oe: bool = True,
        coupler_type: str = "2b_dhc",
        use_vis_ca: bool = True,
        use_photometric: bool = True,
        use_hr_resproj: bool = True,
    ):
        super().__init__()
        self.base = base_model
        self.num_classes = int(num_classes)
        self.sem_dim = int(sem_dim)
        self.num_obj_queries = int(num_obj_queries)
        self.track_b_oe = bool(track_b_oe)
        self.coupler_type = str(coupler_type)
        self.use_vis_ca = bool(use_vis_ca)
        self.use_hr_resproj = bool(use_hr_resproj)

        cfg = base_model.config
        hidden_dim = int(getattr(cfg, "hidden_dim", 256))
        num_dec_layers = int(getattr(cfg, "decoder_layers", 10)) - 1
        c2_dim = (
            int(cfg.backbone_config.embed_dim)
            if hasattr(cfg, "backbone_config") and hasattr(cfg.backbone_config, "embed_dim")
            else 128
        )

        # Aleatoric visibility tier: 65,637 params (65,603 h_alea + 10 vis_ca + 24 DK-VCT)
        self.h_alea = IsolatedAleatoricHead(
            c2_dim=c2_dim,
            bottleneck_dim=32,
            hidden_dim=64,
            s_max=6.0,
            use_photometric=use_photometric,
        )
        self.vis_ca = VisibilityPrecisionCrossAttnBias(num_layers=num_dec_layers, init_eta=-4.0, init_s0=0.0)
        self.dk_vct = DKVCTCalibrator(num_classes=self.num_classes)

        # Epistemic semantic tier: 17,035 active params (17,036 for MM) + 1,235 training-only w_cls_sem
        self.query_pre_ln = nn.LayerNorm(hidden_dim)
        self.pre_ln_gate = nn.Parameter(torch.zeros(1))
        self.p_sem = nn.Sequential(
            nn.Conv2d(hidden_dim, sem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, sem_dim),
        )
        self.w_cls_sem: nn.Conv2d | None = nn.Conv2d(sem_dim, self.num_classes, kernel_size=1, bias=True)
        if self.coupler_type == "mm":
            self.dhc_coupler: TwoBasisDHCCoupler = MichaelisMentenDHCCoupler(num_classes=self.num_classes)
        elif self.coupler_type == "2b_dhc":
            self.dhc_coupler = TwoBasisDHCCoupler(num_classes=self.num_classes)
        else:
            raise ValueError(f"Unsupported coupler_type={coupler_type!r}; choose '2b_dhc' or 'mm'.")

        # High-resolution refinement & open-world localization:
        # HR-ResProj (30,832 active) + OLN Q_obj (43,265 train-only) + MicroHead (2,914 active + 99 train-only)
        self.hr_resproj = CompactHRResProj(f4_dim=hidden_dim, hr_dim=32, query_dim=hidden_dim)
        if not self.use_hr_resproj:
            for p in self.hr_resproj.g_hr.parameters():
                p.requires_grad_(False)
                p.data.zero_()
        self.oln_head: OLNObjectnessHead | None = (
            OLNObjectnessHead(num_obj_queries=self.num_obj_queries, hidden_dim=hidden_dim)
            if self.num_obj_queries > 0
            else None
        )
        self.micro_head = MicroHazardCenterSurroundHead(hr_dim=32)

        # Optional closed-form Track-A OLS orthogonal projector (zero trainable params)
        self.ols_projector = OLSOrthogonalProjector(het_weight=0.15)
        self.use_ols_projection = False

        # Deterministic EMA prototype and standardization buffers (zero trainable params)
        self.register_buffer("mu_k", torch.zeros(self.num_classes, sem_dim))
        self.register_buffer("var_k", torch.ones(self.num_classes, sem_dim))
        self.register_buffer("v_ch", torch.ones(sem_dim))
        self.register_buffer("ema_n", torch.full((self.num_classes,), 100.0))
        self.register_buffer("ema_d", torch.full((self.num_classes,), 200.0))
        self.register_buffer("ema_iou", torch.full((self.num_classes,), 0.50))
        self.register_buffer("het_mean", torch.tensor(0.0))
        self.register_buffer("het_std", torch.tensor(1.0))
        self.register_buffer("qry_mean", torch.tensor(0.0))
        self.register_buffer("qry_std", torch.tensor(1.0))
        self.register_buffer("proto_initialized", torch.tensor(False))

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def prune_for_deployment(self) -> dict[str, int]:
        """Remove all 44,599 training-only parameters (Q_obj, W_cls_sem, micro geom_head) without changing ID outputs."""
        removed_oln = sum(p.numel() for p in self.oln_head.parameters()) if self.oln_head is not None else 0
        removed_wcls = sum(p.numel() for p in self.w_cls_sem.parameters()) if self.w_cls_sem is not None else 0
        removed_geom = self.micro_head.prune_for_deployment()
        self.oln_head = None
        self.w_cls_sem = None
        self.num_obj_queries = 0
        return {
            "removed_oln_head": removed_oln,
            "removed_w_cls_sem": removed_wcls,
            "removed_micro_geom_head": removed_geom,
            "total_removed": removed_oln + removed_wcls + removed_geom,
        }

    def count_parameters(self) -> dict[str, int | float]:
        """Return exact auditable parameter counts broken down into active inference vs training-only modules."""
        def nparams(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters())

        base_p = nparams(self.base)
        aleatoric_p = nparams(self.h_alea) + nparams(self.vis_ca) + nparams(self.dk_vct)
        epistemic_active_p = nparams(self.query_pre_ln) + self.pre_ln_gate.numel() + nparams(self.p_sem) + nparams(self.dhc_coupler)
        hr_resproj_p = nparams(self.hr_resproj)
        geom_p = nparams(self.micro_head.geom_head)
        micro_active_p = nparams(self.micro_head) - geom_p

        oln_train_p = nparams(self.oln_head)
        w_cls_train_p = nparams(self.w_cls_sem)
        train_only_p = oln_train_p + w_cls_train_p + geom_p
        active_infer_p = aleatoric_p + epistemic_active_p + hr_resproj_p + micro_active_p

        return {
            "base_params": base_p,
            "aleatoric_tier_params": aleatoric_p,
            "epistemic_active_params": epistemic_active_p,
            "hr_resproj_params": hr_resproj_p,
            "micro_active_params": micro_active_p,
            "active_inference_added": active_infer_p,
            "active_inference_pct": round(100.0 * active_infer_p / max(1, base_p), 4),
            "training_only_oln": oln_train_p,
            "training_only_w_cls_sem": w_cls_train_p,
            "training_only_micro_geom": geom_p,
            "training_only_total": train_only_p,
            "total_added_params": active_infer_p + train_only_p,
        }

    def _apply_query_pre_ln(self, h_id: torch.Tensor) -> torch.Tensor:
        return h_id + self.pre_ln_gate.to(h_id.dtype) * (self.query_pre_ln(h_id) - h_id)

    def _run_unified_transformer_decoder(
        self,
        multi_scale_features: list[torch.Tensor],
        mask_features: torch.Tensor,
        s_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Run Mask2Former's 9-layer decoder with asymmetric SA (Q_ID isolated from Q_obj) and Vis-CA bias."""
        tm = self.base.model.transformer_module
        tdec = tm.decoder
        batch_size = mask_features.shape[0]
        device = mask_features.device

        num_feature_levels = len(multi_scale_features)
        src_list, pos_list, hw_list = [], [], []
        for i in range(num_feature_levels):
            feat = multi_scale_features[i]
            hw_list.append(feat.shape[-2:])
            try:
                pos = tm.position_embedder(feat.shape, feat.device, feat.dtype, None)
            except TypeError:
                pos = tm.position_embedder(feat)
            pos = pos.flatten(2).permute(2, 0, 1)
            proj_feat = tm.input_projections[i](feat) if hasattr(tm, "input_projections") else feat
            src = (proj_feat.flatten(2) + tm.level_embed.weight[i][None, :, None]).permute(2, 0, 1)
            src_list.append(src)
            pos_list.append(pos)

        q_id_pos = tm.queries_embedder.weight.unsqueeze(1).repeat(1, batch_size, 1)
        q_id_feat = tm.queries_features.weight.unsqueeze(1).repeat(1, batch_size, 1)
        n_q = q_id_feat.shape[0]

        if self.oln_head is not None and self.oln_head.num_obj_queries > 0:
            q_obj_pos = self.oln_head.query_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)
            q_obj_feat = self.oln_head.query_feat.weight.unsqueeze(1).repeat(1, batch_size, 1)
            n_u = q_obj_feat.shape[0]
            query_pos = torch.cat([q_id_pos, q_obj_pos], dim=0)
            hidden = torch.cat([q_id_feat, q_obj_feat], dim=0)
        else:
            n_u = 0
            query_pos = q_id_pos
            hidden = q_id_feat

        n_all = n_q + n_u
        asym_sa_mask = torch.zeros((n_all, n_all), device=device, dtype=torch.bool)
        if n_u > 0:
            asym_sa_mask[:n_q, n_q:] = True

        aux_masks_s4: list[torch.Tensor] = []
        aux_cls: list[torch.Tensor] = []

        inter_h = tdec.layernorm(hidden)
        masks_s4, attn_mask_bool = tdec.mask_predictor(inter_h, mask_features, hw_list[0])
        if len(tdec.layers) > 0:
            aux_masks_s4.append(masks_s4)
            aux_cls.append(self.base.class_predictor(self._apply_query_pre_ln(inter_h[:n_q].transpose(0, 1))))

        for idx, layer in enumerate(tdec.layers):
            lvl = idx % num_feature_levels
            h_l, w_l = hw_list[lvl]
            num_heads = layer.cross_attn.num_heads

            where = (attn_mask_bool.sum(-1) != attn_mask_bool.shape[-1]).to(attn_mask_bool.dtype)
            attn_mask_clean = attn_mask_bool * where.unsqueeze(-1)

            q_dtype = hidden.dtype
            cross_bias = torch.zeros((batch_size, num_heads, n_all, h_l * w_l), device=device, dtype=q_dtype)
            if self.use_vis_ca:
                vis_bias = self.vis_ca.layer_bias(idx, s_feat, (h_l, w_l)).to(q_dtype)
                cross_bias = cross_bias + vis_bias
            cross_bias_3d = cross_bias.reshape(batch_size * num_heads, n_all, h_l * w_l)
            cross_bias_3d = cross_bias_3d.masked_fill(attn_mask_clean, float("-inf"))

            sa_bias = torch.zeros((batch_size * num_heads, n_all, n_all), device=device, dtype=q_dtype)
            if n_u > 0:
                sa_bias = sa_bias.masked_fill(asym_sa_mask.unsqueeze(0), float("-inf"))

            if getattr(layer, "pre_norm", False):
                residual = hidden
                h_ca = layer.cross_attn_layer_norm(hidden)
                ca_out, _ = layer.cross_attn(
                    query=layer.with_pos_embed(h_ca, query_pos),
                    key=layer.with_pos_embed(src_list[lvl], pos_list[lvl]),
                    value=src_list[lvl],
                    attn_mask=cross_bias_3d,
                    key_padding_mask=None,
                )
                hidden = residual + F.dropout(ca_out, p=layer.dropout, training=self.training)

                residual = hidden
                h_sa = layer.self_attn_layer_norm(hidden)
                sa_out, _ = layer.self_attn(
                    hidden_states=h_sa,
                    position_embeddings=query_pos,
                    attention_mask=sa_bias,
                    output_attentions=False,
                )
                hidden = residual + F.dropout(sa_out, p=layer.dropout, training=self.training)

                residual = hidden
                h_ff = layer.final_layer_norm(hidden)
                h_ff = layer.activation_fn(layer.fc1(h_ff))
                h_ff = F.dropout(h_ff, p=layer.activation_dropout, training=self.training)
                h_ff = layer.fc2(h_ff)
                hidden = residual + F.dropout(h_ff, p=layer.dropout, training=self.training)
            else:
                residual = hidden
                ca_out, _ = layer.cross_attn(
                    query=layer.with_pos_embed(hidden, query_pos),
                    key=layer.with_pos_embed(src_list[lvl], pos_list[lvl]),
                    value=src_list[lvl],
                    attn_mask=cross_bias_3d,
                    key_padding_mask=None,
                )
                hidden = layer.cross_attn_layer_norm(residual + F.dropout(ca_out, p=layer.dropout, training=self.training))

                residual = hidden
                sa_out, _ = layer.self_attn(
                    hidden_states=hidden,
                    position_embeddings=query_pos,
                    attention_mask=sa_bias,
                    output_attentions=False,
                )
                hidden = layer.self_attn_layer_norm(residual + F.dropout(sa_out, p=layer.dropout, training=self.training))

                residual = hidden
                h_ff = layer.activation_fn(layer.fc1(hidden))
                h_ff = F.dropout(h_ff, p=layer.activation_dropout, training=self.training)
                h_ff = layer.fc2(h_ff)
                hidden = layer.final_layer_norm(residual + F.dropout(h_ff, p=layer.dropout, training=self.training))

            inter_h = tdec.layernorm(hidden)
            next_hw = hw_list[(idx + 1) % num_feature_levels]
            masks_s4, attn_mask_bool = tdec.mask_predictor(inter_h, mask_features, next_hw)
            if idx < len(tdec.layers) - 1:
                aux_masks_s4.append(masks_s4)
                aux_cls.append(self.base.class_predictor(self._apply_query_pre_ln(inter_h[:n_q].transpose(0, 1))))

        h_norm_bqd = inter_h.transpose(0, 1).contiguous()
        cls_logits = self.base.class_predictor(self._apply_query_pre_ln(h_norm_bqd[:, :n_q]))
        return h_norm_bqd, cls_logits, masks_s4, aux_cls, aux_masks_s4

    @torch.no_grad()
    def update_ema_prototypes(
        self,
        z_sem: torch.Tensor,
        y_gt_s4: torch.Tensor,
        s_feat: torch.Tensor,
        l_het: torch.Tensor,
        e_qry: torch.Tensor,
        decay: float = 0.96,
    ) -> None:
        """Update class prototypes (mu_k, var_k), unit-mean channel anisotropy v_ch, and score stats."""
        _, dim, _, _ = z_sem.shape
        valid = (y_gt_s4 >= 0) & (y_gt_s4 < self.num_classes)
        if not valid.any():
            return
        zf = z_sem.detach().float().permute(0, 2, 3, 1)[valid]
        yv = y_gt_s4.long()[valid]
        sf = s_feat.detach().float().squeeze(1)[valid]

        init_flag = not bool(self.proto_initialized.item())
        for k in range(self.num_classes):
            mk = yv == k
            if int(mk.sum().item()) < 8:
                continue
            zk = zf[mk]
            m_b = zk.mean(dim=0)
            v_b = zk.var(dim=0, unbiased=False).clamp(min=1e-4)
            if init_flag:
                self.mu_k[k].copy_(m_b)
                self.var_k[k].copy_(v_b)
            else:
                self.mu_k[k].mul_(decay).add_(m_b, alpha=1.0 - decay)
                self.var_k[k].mul_(decay).add_(v_b, alpha=1.0 - decay)

        s_plus = F.softplus(sf - self.dhc_coupler.s0.detach())
        sig2 = F.softplus(self.dhc_coupler.log_tau_sig.detach()) * torch.expm1(s_plus.clamp(0.0, 6.0))
        hi = sig2 > 0.05
        if int(hi.sum().item()) >= 32:
            resid2 = (zf[hi] - self.mu_k[yv[hi]]) ** 2
            excess = (resid2 - self.var_k[yv[hi]]).clamp(min=0.0)
            raw_v = (excess.sum(dim=0) / (sig2[hi].sum() + 1e-4)).clamp(0.05, 20.0)
            norm_v = raw_v * (float(dim) / (raw_v.sum() + 1e-6))
            if init_flag:
                self.v_ch.copy_(norm_v)
            else:
                self.v_ch.mul_(decay).add_(norm_v, alpha=1.0 - decay)
                self.v_ch.mul_(float(dim) / (self.v_ch.sum() + 1e-6))

        lh_v = l_het.detach().float().squeeze(1)[valid]
        eq_v = e_qry.detach().float().squeeze(1)[valid]
        for buf_m, buf_s, vals in [(self.het_mean, self.het_std, lh_v), (self.qry_mean, self.qry_std, eq_v)]:
            bm = vals.mean()
            bs = vals.std(unbiased=False).clamp(min=1e-3)
            if init_flag:
                buf_m.copy_(bm)
                buf_s.copy_(bs)
            else:
                buf_m.mul_(decay).add_(bm, alpha=1.0 - decay)
                buf_s.mul_(decay).add_(bs, alpha=1.0 - decay)

        if init_flag:
            self.proto_initialized.fill_(True)

    def forward(
        self,
        pixel_values: torch.Tensor,
        img_01: torch.Tensor | None = None,
        id_mask_s4: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """Single-image forward pass requiring zero clear-weather reference frames at inference."""
        if img_01 is None:
            img_01 = (
                pixel_values.float() * self.img_std.to(pixel_values.device)
                + self.img_mean.to(pixel_values.device)
            ).clamp(0.0, 1.0)

        backbone_out = self.base.model.pixel_level_module.encoder(pixel_values)
        c2 = backbone_out.feature_maps[0]
        pdec_out = self.base.model.pixel_level_module.decoder(backbone_out.feature_maps)
        mask_features = pdec_out.mask_features
        multi_scale = list(pdec_out.multi_scale_features)

        # Aleatoric visibility tier (structurally isolated from semantic decoder features)
        z_inv, s_feat, p_vis = self.h_alea(c2, img_01)

        # Unified transformer decoder with asymmetric self-attention and visibility-weighted cross-attention
        h_norm, cls_logits, masks_s4, aux_cls, aux_masks_s4 = self._run_unified_transformer_decoder(
            multi_scale, mask_features, s_feat
        )
        n_q = cls_logits.shape[1]

        # Stride-2 zero-initialized high-resolution mask refinement
        f_mask_s2 = self.hr_resproj.extract_hr_features(pixel_values, mask_features)
        masks_s2 = self.hr_resproj.refine_masks(masks_s4, h_norm, f_mask_s2)
        masks_id_s2 = masks_s2[:, :n_q]
        masks_obj_s2 = masks_s2[:, n_q:]

        # Closed-world semantic probability aggregation
        cls_probs = F.softmax(cls_logits.float(), dim=-1)[..., : self.num_classes]
        mask_probs_s4 = torch.sigmoid(masks_s4[:, :n_q].float())
        sem_probs_s4 = torch.einsum("bqc,bqhw->bchw", cls_probs, mask_probs_s4)
        sem_probs_norm = sem_probs_s4 / (sem_probs_s4.sum(dim=1, keepdim=True) + 1e-6)
        p_max_s4, y_hat_s4 = sem_probs_norm.max(dim=1)

        # Dual-Knee Visibility-Confidence Transport (c_vis and pointwise-nested c_full <= c_vis)
        c_vis_s4, c_full_s4 = self.dk_vct(z_inv, p_max_s4, y_hat_s4, self.ema_iou)

        # Supervised semantic projection and heteroscedastic epistemic coupling
        z_sem = self.p_sem(mask_features.float())
        sem_aux_logits = self.w_cls_sem(z_sem) if (self.training and self.w_cls_sem is not None) else None
        ema_stats = {
            "het_mean": self.het_mean.item(),
            "het_std": self.het_std.item(),
            "qry_mean": self.qry_mean.item(),
            "qry_std": self.qry_std.item(),
        }
        e_epis_s4, l_het_s4, e_qry_s4, loss_orth = self.dhc_coupler(
            z_sem,
            cls_logits,
            masks_id_s2,
            s_feat,
            self.mu_k,
            self.var_k,
            self.v_ch,
            ema_stats,
            id_mask=id_mask_s4,
        )
        if self.use_ols_projection and bool(self.ols_projector.fitted.item()):
            e_epis_s4 = self.ols_projector(e_qry_s4, l_het_s4, s_feat)

        # Training-only OLN quality and active center-surround micro-hazard refiner
        q_loc = (
            self.oln_head.predict_loc_quality(h_norm[:, n_q:])
            if self.oln_head is not None
            else h_norm.new_empty((h_norm.shape[0], 0))
        )
        id_cov_s2 = torch.sigmoid(masks_id_s2.float()).max(dim=1, keepdim=True).values
        anom_logit_s2, center_prob_s2, offset_xy_s2 = self.micro_head(
            f_mask_s2, e_epis_s4, id_cov_s2, track_b_oe=self.track_b_oe
        )

        out: dict[str, torch.Tensor | list[torch.Tensor] | None] = {
            "cls_logits": cls_logits,
            "masks_id_s2": masks_id_s2,
            "masks_obj_s2": masks_obj_s2,
            "masks_id_s4": masks_s4[:, :n_q],
            "sem_probs_s4": sem_probs_norm,
            "p_max_s4": p_max_s4,
            "y_hat_s4": y_hat_s4,
            "z_inv": z_inv,
            "s_feat": s_feat,
            "p_vis": p_vis,
            "c_vis_s4": c_vis_s4,
            "c_full_s4": c_full_s4,
            "z_sem": z_sem,
            "e_epis_s4": e_epis_s4,
            "l_het_s4": l_het_s4,
            "e_qry_s4": e_qry_s4,
            "loss_orth": loss_orth,
            "q_loc": q_loc,
            "anom_logit_s2": anom_logit_s2,
            "center_prob_s2": center_prob_s2,
            "offset_xy_s2": offset_xy_s2,
            "f_mask_s4": mask_features,
            "f_mask_s2": f_mask_s2,
            "p_1_16": multi_scale[1],
            "q_obj_embeds": h_norm[:, n_q:],
        }
        if sem_aux_logits is not None:
            out["sem_aux_logits"] = sem_aux_logits
        if return_aux:
            out["aux_cls"] = aux_cls
            out["aux_masks_s4"] = aux_masks_s4
        return out
