"""CM-SMAD-Rev6.2 end-to-end model definition (CMSMADRev6).

Two-stage Counterfactual-Inspired Mechanism Consistency Learning with
Directional-Dependency-Guided Semantic Retrieval.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .components import (
    BottleneckMechanismPredictor,
    DirectedGraphForecastModule,
    DirectionalSemanticRetrieval,
    DynamicDependencyGraph,
    HighPrecisionSharedDecoder,
    MechanismInterventionGating,
    MultiScaleDualSynchronyModule,
    MultiScalePatchTemporalEncoder,
    ReliabilityFusionNet,
    WholeWindowPrototypeBank,
    ZeroDiagCrossVarManifoldEncoder,
)


class CMSMADRev6(nn.Module):
    """Multi-Scale Decoupled Causal-Graph + Counterfactual Consistency CM-SMAD-Rev6."""

    def __init__(
        self,
        n_vars: int,
        seq_len: int = 96,
        d_model: int = 96,
        d_ff: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        k_proto: int = 16,
        k_graph_proto: int = 16,
        sparsity_threshold: float = 0.10,
        soft_tau: float = 0.05,
        variable_semantics: Optional[Tensor] = None,
        d_llm: int = 768,
        mask_horizon: int = 16,
        score_tail_len: int = 16,
        struct_rank: Optional[int] = None,
        graph_metric: str = "frobenius",
        graph_norm: str = "global_soft",
        graph_mode: str = "directional",
        semantic_mode: str = "gpt2",
        cf_sem_mode: str = "proto",
        use_gates: bool = True,
        gate_r_min: float = 0.75,
        w_proto_score: float = 0.25,
        stat_mean: Optional[Tensor] = None,
        stat_std: Optional[Tensor] = None,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.seq_len = seq_len
        self.d_model = d_model
        self.mask_horizon = mask_horizon
        self.score_tail_len = min(score_tail_len, seq_len)
        self.semantic_mode = semantic_mode
        self.cf_sem_mode = cf_sem_mode
        self.graph_mode = graph_mode
        self.w_proto_score = w_proto_score
        self.use_semantic = (semantic_mode == "gpt2") and (variable_semantics is not None)

        self.length_to_feature = nn.Linear(seq_len, d_model)
        self.var_embed = nn.Parameter(torch.randn(1, n_vars, d_model) * (d_model ** -0.5))

        self.temporal_encoder = MultiScalePatchTemporalEncoder(
            n_vars, seq_len, mask_horizon, d_model=d_model, dropout=dropout
        )
        self.structural_encoder = ZeroDiagCrossVarManifoldEncoder(
            n_vars, seq_len, d_model=d_model, n_heads=n_heads, dropout=dropout,
            struct_rank=struct_rank, recent_len=score_tail_len,
        )
        self.dual_sync = MultiScaleDualSynchronyModule(
            n_vars, seq_len=seq_len, d_ds=64, dropout=dropout
        )
        self.graph_forecaster = DirectedGraphForecastModule(
            n_vars, seq_len=seq_len, horizon=mask_horizon, dropout=dropout
        )

        self.predictor = BottleneckMechanismPredictor(n_vars, d_model, hidden_dim=64, dropout=dropout)
        self.causal = DynamicDependencyGraph(
            n_vars,
            k_proto=k_graph_proto,
            sparsity_threshold=sparsity_threshold,
            soft_tau=soft_tau,
            graph_metric=graph_metric,
            graph_norm=graph_norm,
        )
        self.semantic_projection = nn.Linear(d_llm, d_model)
        self.proxy_encoder = nn.Sequential(
            nn.Linear(5, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
        )
        self.semantic_retrieval = DirectionalSemanticRetrieval(
            d_model, n_heads=min(4, n_heads), dropout=dropout, graph_mode=graph_mode
        )
        self.prototypes = WholeWindowPrototypeBank(n_vars, d_model, k_proto=k_proto)
        self.intervention = MechanismInterventionGating(d_model, r_min=gate_r_min, use_gates=use_gates)
        self.decoder = HighPrecisionSharedDecoder(d_model, seq_len, d_ff=d_ff, dropout=dropout)
        self.reliability = ReliabilityFusionNet(d_model, dropout=dropout)
        self.proxy_head_t = nn.Linear(d_model, 5)
        self.proxy_head_s = nn.Linear(d_model, 5)

        if stat_mean is None:
            stat_mean = torch.zeros(n_vars, 5)
        if stat_std is None:
            stat_std = torch.ones(n_vars, 5)
        self.register_buffer("stat_mean", stat_mean.float())
        self.register_buffer("stat_std", stat_std.float().clamp_min(1e-6))

        if variable_semantics is not None:
            self.register_buffer("semantic_table", variable_semantics.detach().float(), persistent=False)
        else:
            self.register_buffer("semantic_table", torch.empty(0, d_llm), persistent=False)

        self.register_buffer("desc_med", torch.zeros(n_vars, 4, 3))
        self.register_buffer("desc_scale", torch.ones(n_vars, 4, 3))
        self.register_buffer("pdist_med", torch.zeros(n_vars))
        self.register_buffer("pdist_scale", torch.ones(n_vars))
        self.register_buffer("var_weight", torch.ones(n_vars))
        self.register_buffer("calibrated", torch.tensor(False))

    def _mask_tail(self, x: Tensor, h: int) -> Tensor:
        if h <= 0 or h >= x.shape[1]:
            return x
        prefix = x[:, :-h, :]
        pad = prefix[:, -1:, :].expand(-1, h, -1)
        return torch.cat([prefix, pad], dim=1)

    @staticmethod
    def raw_statistics(x: Tensor) -> Tensor:
        L = x.shape[1]
        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)
        vrange = x.amax(dim=1) - x.amin(dim=1)
        t = torch.arange(L, device=x.device, dtype=x.dtype)
        t = t - t.mean()
        denom = t.square().sum().clamp_min(1.0)
        trend = ((x - mean[:, None]) * t[None, :, None]).sum(dim=1) / denom
        variation = (x[:, 1:] - x[:, :-1]).std(dim=1, unbiased=False)
        return torch.stack([mean, std, vrange, trend, variation], dim=-1)

    def normalized_statistics(self, x: Tensor) -> Tensor:
        return (self.raw_statistics(x) - self.stat_mean[None]) / self.stat_std[None]

    @staticmethod
    def semantic_codes(norm_stats: Tensor) -> Tensor:
        five = torch.bucketize(
            norm_stats[..., [0, 1, 2, 4]].contiguous(),
            torch.tensor([-1.5, -0.5, 0.5, 1.5], device=norm_stats.device, dtype=norm_stats.dtype),
        )
        trend = torch.bucketize(
            norm_stats[..., 3].contiguous(),
            torch.tensor([-0.3, 0.3], device=norm_stats.device, dtype=norm_stats.dtype),
        )
        return ((((five[..., 0] * 5 + five[..., 1]) * 5 + five[..., 2]) * 3 + trend) * 5 + five[..., 3]).long()

    def _semantic_anchors(self, norm_stats: Tensor) -> Tensor:
        if self.semantic_mode == "none":
            return torch.zeros(
                norm_stats.shape[0], norm_stats.shape[1], self.d_model,
                device=norm_stats.device, dtype=self.semantic_projection.weight.dtype,
            )
        if self.semantic_mode == "mlp_stats" or not self.use_semantic or self.semantic_table.numel() == 0:
            return self.proxy_encoder(norm_stats)
        codes = self.semantic_codes(norm_stats)
        if self.semantic_table.ndim == 3:
            var_idx = torch.arange(self.n_vars, device=codes.device)
            emb = self.semantic_table[var_idx[None, :], codes]
        else:
            emb = F.embedding(codes, self.semantic_table)
        return self.semantic_projection(emb.to(self.semantic_projection.weight.dtype))

    def encode(self, x: Tensor, compute_preds: bool = True):
        x_past = self._mask_tail(x, self.mask_horizon)
        h0_past = self.length_to_feature(x_past.transpose(1, 2)) + self.var_embed
        z_t, pred_p1, pred_p2, pred_spec_full, pred_spec_tail = self.temporal_encoder(
            x_past, h0_past, compute_preds=compute_preds
        )

        early_h = min(self.seq_len - 8, self.mask_horizon * 2)
        with torch.no_grad():
            x_early = self._mask_tail(x, early_h)
            h0_early = self.length_to_feature(x_early.transpose(1, 2)) + self.var_embed
            z_t_early, _, _, _, _ = self.temporal_encoder(x_early, h0_early, compute_preds=False)

        h0_full = self.length_to_feature(x.transpose(1, 2)) + self.var_embed
        act_mask = (self.var_weight > 0).to(x.dtype)[None, None, :]
        x_act = x * act_mask
        z_s = self.structural_encoder(x_act, h0_full, h0_past)
        ds_kl, ds_rec, _ = self.dual_sync(x_act)
        return x_past, z_t, z_s, z_t_early, ds_kl, ds_rec, pred_p1, pred_p2, pred_spec_full, pred_spec_tail

    def _residual_descriptors(self, target: Tensor, preds: Tuple[Tensor, Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        T = self.score_tail_len
        tgt = target[:, -T:, :] if T > 0 and T < target.shape[1] else target
        mses, descs = [], []
        for p in preds:
            pr = p[:, -T:, :] if T > 0 and T < p.shape[1] else p
            err = tgt - pr
            mse = err.square().mean(dim=1)
            rmse = (mse + 1e-8).sqrt()
            rmean = err.mean(dim=1)
            rstd = err.std(dim=1, unbiased=False)
            mses.append(mse)
            descs.append(torch.stack([rmse, rmean, rstd], dim=-1))
        return torch.stack(mses, dim=-1), torch.stack(descs, dim=2)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        x = x.float()
        (
            x_past, z_t, z_s, z_t_early, ds_kl, ds_rec,
            pred_p1, pred_p2, pred_spec_full, pred_spec_tail
        ) = self.encode(x, compute_preds=True)
        stats = self.normalized_statistics(x_past)

        graph = self.causal.extract(z_t_early, self.predictor, update_ref=self.training)
        if self.graph_mode == "symmetric":
            graph = 0.5 * (graph + graph.transpose(-1, -2))
        elif self.graph_mode == "correlation":
            xc = x_past - x_past.mean(dim=1, keepdim=True)
            xn = xc / xc.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-5)
            corr = torch.einsum("bti,btj->bij", xn, xn).abs() / float(x_past.shape[1])
            off = 1.0 - torch.eye(self.n_vars, device=x.device, dtype=corr.dtype)
            graph = (corr * off[None]).clamp(0.0, 1.0)
        elif self.graph_mode == "random":
            off = 1.0 - torch.eye(self.n_vars, device=x.device, dtype=graph.dtype)
            graph = torch.rand_like(graph) * off[None]
        elif self.graph_mode == "identity":
            graph = torch.eye(self.n_vars, device=x.device, dtype=graph.dtype).unsqueeze(0).expand_as(graph)
        elif self.graph_mode == "zero":
            graph = torch.zeros_like(graph)
        matched_graph, graph_dev, var_graph_dev = self.causal.match(graph)

        # Direct directional-graph trend-seasonal forecasting branch (explicitly driven by C_t!)
        pred_gc, pred_self, a_prior = self.graph_forecaster(
            x_past, graph.detach(), sym_graph=(self.graph_mode in ("symmetric", "correlation", "identity", "zero"))
        )

        if self.semantic_mode == "none":
            z_m_fact = torch.zeros_like(z_t)
            z_m_sem = torch.zeros_like(z_t)
        else:
            anchors_fact = self._semantic_anchors(stats)
            z_m_fact, z_m_sem, _ = self.semantic_retrieval(z_t, anchors_fact, graph, x_for_corr=x_past)

        matched_t, _, dist_t, idx_t = self.prototypes.retrieve_temporal(z_t)
        matched_s, _, dist_s, idx_s = self.prototypes.retrieve_structural(z_s)
        z_t_bar, z_s_bar, gate_t, gate_s = self.intervention(z_t, matched_t, z_s, matched_s)

        if self.semantic_mode == "none" or self.cf_sem_mode == "none":
            z_m_cf = torch.zeros_like(z_t)
        elif self.cf_sem_mode == "proto":
            stats_proto = self.proxy_head_t(matched_t)
            anchors_proto = self._semantic_anchors(stats_proto)
            _, z_m_cf, _ = self.semantic_retrieval(matched_t, anchors_proto, matched_graph)
        elif self.cf_sem_mode == "sem_only":
            z_m_cf = z_m_sem
        else:
            z_m_cf = z_m_fact

        x_rec = self.decoder(z_t, z_s, z_m_fact)
        x_cf_t = self.decoder(z_t_bar, z_s, z_m_cf)
        x_cf_s = self.decoder(z_t, z_s_bar, z_m_cf)
        x_cf_ts = self.decoder(z_t_bar, z_s_bar, z_m_cf)

        raw_mse, descs = self._residual_descriptors(x, (x_rec, x_cf_t, x_cf_s, x_cf_ts))
        # Unified normal mechanism prototype distance: temporal + structural + directional graph!
        proto_raw = 0.45 * dist_t + 0.45 * dist_s + 0.10 * var_graph_dev

        T = self.score_tail_len
        tgt = x[:, -T:, :]
        vw = self.var_weight[None, :]

        err_p1_var = (tgt - pred_p1).square().mean(dim=1)
        err_p2_var = (tgt - pred_p2).square().mean(dim=1)
        err_patch_var = 0.55 * err_p1_var + 0.45 * err_p2_var
        err_spec_var = (tgt - pred_spec_tail).square().mean(dim=1)
        err_gc_var = 0.85 * (tgt - pred_gc).square().mean(dim=1) + 0.15 * (pred_gc - pred_self).square().mean(dim=1)
        err_sync_var = ds_kl[:, -T:].mean(dim=1, keepdim=True) + 0.5 * (tgt - ds_rec[:, -T:, :]).square().mean(dim=1)

        s_patch = (err_patch_var * vw).mean(dim=-1)
        s_spec = (err_spec_var * vw).mean(dim=-1)
        s_gc = (err_gc_var * vw).mean(dim=-1)
        s_sync = (err_sync_var * vw).mean(dim=-1)

        u_t = torch.cat([z_t, z_s, z_m_fact], dim=-1)
        score_var_raw, reliability = self.reliability(raw_mse, u_t)

        if self.calibrated:
            z_d = (descs - self.desc_med[None]) / self.desc_scale[None]
            ts_log = (
                0.55 * torch.log1p(F.softplus(z_d[..., 0]))
                + 0.25 * torch.log1p(z_d[..., 1].abs())
                + 0.20 * torch.log1p(z_d[..., 2].abs())
            )
            score_var_cf_log, _ = self.reliability(ts_log, u_t)
            pdist_cal = torch.log1p(F.relu(proto_raw - self.pdist_med[None]) / self.pdist_scale[None])
        else:
            ts_log = raw_mse
            score_var_cf_log = score_var_raw
            pdist_cal = proto_raw

        return {
            "x_rec": x_rec, "x_cf_t": x_cf_t, "x_cf_s": x_cf_s, "x_cf_ts": x_cf_ts,
            "pred_p1": pred_p1, "pred_p2": pred_p2,
            "pred_spec_full": pred_spec_full, "pred_spec_tail": pred_spec_tail,
            "pred_gc": pred_gc, "pred_self": pred_self, "a_prior": a_prior,
            "z_t": z_t, "z_t_early": z_t_early, "z_s": z_s, "z_m_fact": z_m_fact, "z_m_cf": z_m_cf,
            "matched_t": matched_t, "matched_s": matched_s,
            "dist_t": dist_t, "dist_s": dist_s, "proto_raw": proto_raw,
            "ds_kl": ds_kl, "ds_rec": ds_rec,
            "graph": graph, "graph_dev": graph_dev, "var_graph_dev": var_graph_dev,
            "stats": stats, "raw_mse": raw_mse, "descs": descs, "ts_log": ts_log, "reliability": reliability,
            "err_patch_var": err_patch_var, "err_spec_var": err_spec_var,
            "err_gc_var": err_gc_var, "err_sync_var": err_sync_var,
            "s_patch": s_patch, "s_spec": s_spec, "s_gc": s_gc, "s_sync": s_sync,
            "score_var_cf_log": score_var_cf_log, "pdist_cal": pdist_cal,
        }

    @torch.no_grad()
    def init_prototypes_kmeans_gpu(self, normal_batches, device: torch.device, seed: int = 2027, max_samples: int = 4096, n_restarts: int = 5):
        self.eval()
        zt_list, zs_list, ze_list, g_list = [], [], [], []
        total = 0
        raw_vals = []
        for batch in normal_batches:
            x = batch.to(device=device, dtype=torch.float32)
            _, z_t, z_s, z_early, _, _, _, _, _, _ = self.encode(x, compute_preds=False)
            raw = self.causal.raw_sensitivity(z_early, self.predictor).float()
            if self.n_vars > 1:
                mask = ~torch.eye(self.n_vars, device=device, dtype=torch.bool)
                raw_vals.append(raw[:, mask].reshape(-1))
            zt_list.append(z_t)
            zs_list.append(z_s)
            ze_list.append(z_early)
            total += len(x)
            if total >= max_samples:
                break
        if raw_vals and self.causal.graph_norm == "global_soft":
            all_r = torch.cat(raw_vals, dim=0)
            if len(all_r) > 200000:
                idx = torch.linspace(0, len(all_r) - 1, 200000, device=device).long()
                all_r = all_r[idx]
            self.causal.ref_scale.copy_(torch.quantile(all_r, 0.95).clamp_min(1e-5))
            self.causal.ref_inited.fill_(True)

        zt_all = torch.cat(zt_list, dim=0)[:max_samples]
        zs_all = torch.cat(zs_list, dim=0)[:max_samples]
        ze_all = torch.cat(ze_list, dim=0)[:max_samples]
        for i in range(0, len(ze_all), 256):
            g_list.append(self.causal.extract(ze_all[i : i + 256], self.predictor, update_ref=False))
        g_all = torch.cat(g_list, dim=0)

        def _kmeans_best_of(X: Tensor, k: int, iters: int = 15) -> Tensor:
            M, D = X.shape
            k_eff = min(k, M)
            best_c, best_inertia = None, float("inf")
            for r in range(n_restarts):
                rng = torch.Generator(device=X.device).manual_seed(seed + r * 997)
                centers = torch.empty(k, D, dtype=X.dtype, device=X.device)
                centers[0] = X[int(torch.randint(0, M, (1,), generator=rng, device=X.device).item())]
                min_d2 = (X - centers[0]).square().sum(dim=-1)
                for c in range(1, k_eff):
                    probs = min_d2 + 1e-12
                    probs = probs / probs.sum()
                    centers[c] = X[int(torch.multinomial(probs, 1, generator=rng).item())]
                    min_d2 = torch.minimum(min_d2, (X - centers[c]).square().sum(dim=-1))
                for c in range(k_eff, k):
                    centers[c] = centers[c % k_eff]
                for _ in range(iters):
                    assign = torch.cdist(X, centers).argmin(dim=-1)
                    for c in range(k):
                        m = assign == c
                        if m.any():
                            centers[c] = X[m].mean(dim=0)
                inertia = float(torch.cdist(X, centers).min(dim=-1).values.square().mean().item())
                if inertia < best_inertia:
                    best_inertia = inertia
                    best_c = centers.clone()
            return best_c

        M, N, d = zt_all.shape
        self.prototypes.temporal.copy_(_kmeans_best_of(zt_all.reshape(M, N * d), self.prototypes.k_proto).reshape(self.prototypes.k_proto, N, d))
        self.prototypes.structural.copy_(_kmeans_best_of(zs_all.reshape(M, N * d), self.prototypes.k_proto).reshape(self.prototypes.k_proto, N, d))
        self.causal.prototypes.copy_(_kmeans_best_of(g_all.reshape(M, N * N), self.causal.k_proto).reshape(self.causal.k_proto, N, N))

    @torch.no_grad()
    def fit_normal_calibration(self, val_batches, device: torch.device, var_weight: Optional[Tensor] = None):
        self.eval()
        self.calibrated.fill_(False)
        val_list = [b.to(device=device, dtype=torch.float32) for b in val_batches]
        if self.causal.graph_norm == "global_soft" and self.n_vars > 1:
            mask = ~torch.eye(self.n_vars, device=device, dtype=torch.bool)
            r_vals = []
            for x in val_list:
                _, _, _, z_early, _, _, _, _, _, _ = self.encode(x, compute_preds=False)
                raw = self.causal.raw_sensitivity(z_early, self.predictor).float()
                r_vals.append(raw[:, mask].reshape(-1))
            all_r = torch.cat(r_vals, dim=0)
            if len(all_r) > 200000:
                idx = torch.linspace(0, len(all_r) - 1, 200000, device=device).long()
                all_r = all_r[idx]
            self.causal.ref_scale.copy_(torch.quantile(all_r, 0.95).clamp_min(1e-5))
            self.causal.ref_inited.fill_(True)

        d_all, pd_all = [], []
        for x in val_list:
            o = self.forward(x)
            d_all.append(o["descs"].cpu())
            pd_all.append(o["proto_raw"].cpu())
        D = torch.cat(d_all, dim=0)
        PD = torch.cat(pd_all, dim=0)

        med = torch.median(D, dim=0).values
        q95 = torch.quantile((D - med[None]).abs(), 0.95, dim=0)
        floor = torch.maximum(0.10 * torch.median(q95, dim=0, keepdim=True).values, torch.full_like(q95, 0.02))
        self.desc_med.copy_(med.to(device))
        self.desc_scale.copy_(torch.maximum(q95, floor).to(device))

        pm = torch.median(PD, dim=0).values
        ps = torch.maximum(torch.quantile((PD - pm[None]).abs(), 0.95, dim=0), torch.full_like(pm, 0.02))
        self.pdist_med.copy_(pm.to(device))
        self.pdist_scale.copy_(ps.to(device))

        if var_weight is not None:
            self.var_weight.copy_(var_weight.to(device))
        self.calibrated.fill_(True)

    def compute_loss(self, x: Tensor, weights: Optional[Dict[str, float]] = None) -> Tuple[Tensor, Dict[str, float]]:
        w = {
            "proto": 0.20,
            "dis": 0.01,
            "cf": 0.30,
            "proxy": 0.08,
            "pred": 0.05,
            "causal": 0.02,
            "rel": 0.02,
            "div": 0.05,
        }
        if weights:
            w.update(weights)

        out = self.forward(x)
        T = self.score_tail_len
        tgt = x[:, -T:, :]
        vw = self.var_weight[None, None, :]

        # 1) Full-strength isolated supervision for all orthogonal mechanism branches
        l_patch = 0.55 * F.mse_loss(out["pred_p1"], tgt) + 0.45 * F.mse_loss(out["pred_p2"], tgt)
        l_spec = F.mse_loss(out["pred_spec_full"], x)
        l_gc = (
            F.mse_loss(out["pred_gc"], tgt)
            + 0.3 * F.mse_loss(out["pred_self"], tgt)
            + 0.01 * out["a_prior"].abs().mean()
        )
        # Active-channel weighted dual-scale synchrony (identical to full MSE on SMD/PSM/SWaT, clean on MSL/SMAP!)
        l_sync = out["ds_kl"].mean() + 0.5 * ((out["ds_rec"] - x).square() * vw).mean()

        # 2) Shared CM-SMAD mechanism decoder reconstruction + counterfactual consistency
        l_rec = 0.15 * F.mse_loss(out["x_rec"], x) + 0.85 * F.mse_loss(out["x_rec"][:, -T:], tgt)
        l_cf = (
            0.15 * (F.mse_loss(out["x_cf_t"], x) + F.mse_loss(out["x_cf_s"], x) + F.mse_loss(out["x_cf_ts"], x)) / 3.0
            + 0.85 * (
                F.mse_loss(out["x_cf_t"][:, -T:], tgt)
                + F.mse_loss(out["x_cf_s"][:, -T:], tgt)
                + F.mse_loss(out["x_cf_ts"][:, -T:], tgt)
            ) / 3.0
        )

        # 3) Prototype, disentanglement, proxy, temporal-precedence predictor, graph prototype, reliability
        l_proto = (
            F.mse_loss(out["z_t"].detach(), out["matched_t"])
            + 0.35 * F.mse_loss(out["z_t"], out["matched_t"].detach())
            + F.mse_loss(out["z_s"].detach(), out["matched_s"])
            + 0.35 * F.mse_loss(out["z_s"], out["matched_s"].detach())
        )
        l_div = self.prototypes.diversity_loss()
        zt_n = F.normalize(out["z_t"].flatten(1), dim=1)
        zs_n = F.normalize(out["z_s"].flatten(1), dim=1)
        l_dis = (zt_n * zs_n).sum(dim=1).square().mean()

        l_proxy = F.mse_loss(self.proxy_head_t(out["z_t"]), out["stats"]) + F.mse_loss(
            self.proxy_head_s(out["z_s"]), out["stats"]
        )
        l_pred = F.mse_loss(self.predictor(out["z_t_early"].detach()), out["z_t"].detach())
        l_causal = self.causal.prototype_loss(out["graph"])

        res_det = out["raw_mse"].detach()
        branch_med = res_det.median(dim=0, keepdim=True).values.clamp_min(1e-5)
        rel_ratio = res_det / branch_med
        rel_target = F.softmax(-torch.log(rel_ratio + 1e-4), dim=-1)
        l_rel = F.kl_div((out["reliability"] + 1e-8).log(), rel_target, reduction="batchmean") / self.n_vars

        total = (
            l_rec + l_patch + l_spec + l_gc + l_sync
            + w["proto"] * l_proto
            + w["dis"] * l_dis
            + w["cf"] * l_cf
            + w["proxy"] * l_proxy
            + w["pred"] * l_pred
            + w["causal"] * l_causal
            + w["rel"] * l_rel
            + w["div"] * l_div
        )
        return total, {
            "total": float(total.detach()),
            "rec": float(l_rec.detach()),
            "patch": float(l_patch.detach()),
            "gc": float(l_gc.detach()),
            "sync": float(l_sync.detach()),
        }

CMSMAD = CMSMADRev6
