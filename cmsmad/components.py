"""Core architectural modules of CM-SMAD-Rev6.2.

Contains all neural building blocks for:
  - Stage 1: Multi-View Mechanism Encoding (MultiScalePatchTemporalEncoder,
    CausalSpectralBlock, ZeroDiagCrossVarManifoldEncoder, MultiScaleDualSynchronyModule),
    Temporally Ordered Bottleneck Predictor (BottleneckMechanismPredictor),
    Dynamic Directional Dependency Graph (DynamicDependencyGraph),
    Directed-Graph Trend-Seasonal Forecaster (DirectedGraphForecastModule), and
    Direction-Preserving Semantic Retrieval (DirectionalSemanticRetrieval).
  - Stage 2: Whole-Window Normal Prototype Bank (WholeWindowPrototypeBank),
    Bounded Soft Prototype-Replacement Gating (MechanismInterventionGating),
    High-Precision Shared Residual Decoder (HighPrecisionSharedDecoder), and
    Variable-Specific Reliability Fusion Network (ReliabilityFusionNet).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MovingAvg1D(nn.Module):
    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = (kernel_size - 1) // 2

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        # x: [B*N, 1, L]
        front = x[:, :, :1].repeat(1, 1, self.pad)
        end = x[:, :, -1:].repeat(1, 1, self.pad)
        trend = F.avg_pool1d(torch.cat([front, x, end], dim=-1), self.kernel_size, stride=1)
        return x - trend, trend


class HighPrecisionSharedDecoder(nn.Module):
    """Residual LayerNorm shared decoder D_omega([Z_t; Z_s; Z_m]) -> X_hat (Eq. 13).

    Uses a dedicated residual refinement block so factual & counterfactual reconstructions
    achieve crisp, low-noise normal fidelity across all 96 steps and especially the tail h steps.
    """

    def __init__(self, d_model: int, seq_len: int, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(d_model * 3, d_ff)
        self.block1 = nn.Sequential(
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
        )
        self.out_norm = nn.LayerNorm(d_ff)
        self.out_proj = nn.Linear(d_ff, seq_len)

    def forward(self, z_t: Tensor, z_s: Tensor, z_m: Tensor) -> Tensor:
        h = self.in_proj(torch.cat([z_t, z_s, z_m], dim=-1))
        h = h + self.block1(h)
        return self.out_proj(self.out_norm(h)).transpose(1, 2)


class CausalSpectralBlock(nn.Module):
    """Complex Fourier frequency-enhanced spectral block strictly on masked-tail prefix (zero leakage)."""

    def __init__(self, n_vars: int, seq_len: int = 96, horizon: int = 16, d_spec: int = 64, modes: int = 16, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.modes = min(modes, seq_len // 2 + 1)
        self.in_proj = nn.Linear(n_vars, d_spec)
        self.decomp = MovingAvg1D(25)
        self.w_real = nn.Parameter(torch.randn(self.modes, d_spec, d_spec) * (d_spec ** -0.5))
        self.w_imag = nn.Parameter(torch.randn(self.modes, d_spec, d_spec) * (d_spec ** -0.5))
        self.ffn = nn.Sequential(
            nn.Linear(d_spec, d_spec * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_spec * 2, d_spec),
        )
        self.out_proj = nn.Linear(d_spec, n_vars)

    def forward(self, x_past: Tensor) -> Tuple[Tensor, Tensor]:
        # x_past already has its trailing `horizon` steps masked via constant boundary padding!
        h = self.in_proj(x_past)  # [B, L, d_spec]
        B, L, D = h.shape
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = torch.fft.rfft(h.float(), dim=1)
            out_f = torch.zeros_like(hf)
            m = self.modes
            wr, wi = self.w_real.float(), self.w_imag.float()
            xr, xi = hf[:, :m, :].real.float(), hf[:, :m, :].imag.float()
            yr = torch.einsum("bmd,mdk->bmk", xr, wr) - torch.einsum("bmd,mdk->bmk", xi, wi)
            yi = torch.einsum("bmd,mdk->bmk", xr, wi) + torch.einsum("bmd,mdk->bmk", xi, wr)
            out_f[:, :m, :] = torch.complex(yr.float(), yi.float())
            h_freq = torch.fft.irfft(out_f, n=L, dim=1).to(h.dtype)
        # Channel-wise moving average decomposition over [B, L, D]
        ht = (h + h_freq).transpose(1, 2).reshape(B * D, 1, L)
        s_flat, _ = self.decomp(ht)
        s = s_flat.reshape(B, D, L).transpose(1, 2)
        pred_full = self.out_proj(s + self.ffn(s))  # [B, L, N]
        return pred_full, pred_full[:, -self.horizon :, :]


class DirectedGraphForecastModule(nn.Module):
    """Lipschitz-stable directed causal-graph trend-seasonal forecaster driven by CM-SMAD's C_t.

    Combines channel-independent trend-seasonal linear decomposition (self-dynamics) with
    directed parent-to-child causal transfer weighted by (dynamic Jacobian graph C_t + sparse
    learned structural prior). Purely linear in time (zero nonlinear drift blowup on SWaT,
    zero boundary-anchoring inversion on stuck valves), while routing C_t directionality
    directly into the primary anomaly detection score!
    """

    def __init__(self, n_vars: int, seq_len: int = 96, horizon: int = 16, dropout: float = 0.1):
        super().__init__()
        self.n_vars = n_vars
        self.in_len = seq_len - horizon
        self.horizon = horizon
        self.decomp = MovingAvg1D(25)
        # Self trend-seasonal linear dynamics
        self.self_seas = nn.Linear(self.in_len, horizon)
        self.self_trend = nn.Linear(self.in_len, horizon)
        # Parent-to-child directed causal transfer linear dynamics
        self.parent_seas = nn.Linear(self.in_len, horizon)
        self.parent_trend = nn.Linear(self.in_len, horizon)
        # Sparse learnable directed structural prior A_prior (zero diagonal)
        rank = min(16, max(4, n_vars))
        self.e_src = nn.Parameter(torch.randn(n_vars, rank) * 0.2)
        self.e_tgt = nn.Parameter(torch.randn(n_vars, rank) * 0.2)
        self.causal_scale = nn.Parameter(torch.tensor(0.35))
        self.register_buffer("off_diag", 1.0 - torch.eye(n_vars) if n_vars > 1 else torch.zeros(1, 1))

    def prior_adj(self) -> Tensor:
        raw = torch.sigmoid(self.e_tgt @ self.e_src.T) * self.off_diag
        return raw / (raw.sum(dim=1, keepdim=True) + 1.0)

    def forward(self, x_past: Tensor, dynamic_graph: Tensor, sym_graph: bool = False) -> Tuple[Tensor, Tensor, Tensor]:
        B, _, N = x_past.shape
        past = x_past[:, : self.in_len, :]  # [B, in_len, N]
        xp = past.transpose(1, 2).reshape(B * N, 1, self.in_len)
        seas, trend = self.decomp(xp)
        s_self = seas.squeeze(1)   # [B*N, in_len]
        t_self = trend.squeeze(1)  # [B*N, in_len]

        pred_self = (self.self_seas(s_self) + self.self_trend(t_self)).view(B, N, self.horizon).transpose(1, 2)

        a_prior = self.prior_adj()
        if sym_graph:
            a_prior = 0.5 * (a_prior + a_prior.T)
        g_dyn = dynamic_graph * self.off_diag[None]
        g_dyn = g_dyn / (g_dyn.sum(dim=-1, keepdim=True) + 1.0)
        a_eff = 0.50 * a_prior[None] + 0.50 * g_dyn  # [B, N, N]

        s_mat = s_self.view(B, N, self.in_len)
        t_mat = t_self.view(B, N, self.in_len)
        s_par = torch.einsum("bij,bjl->bil", a_eff, s_mat).reshape(B * N, self.in_len)
        t_par = torch.einsum("bij,bjl->bil", a_eff, t_mat).reshape(B * N, self.in_len)
        delta_causal = (self.parent_seas(s_par) + self.parent_trend(t_par)).view(B, N, self.horizon).transpose(1, 2)

        gate = torch.sigmoid(self.causal_scale)
        pred_gc = pred_self + gate * delta_causal
        return pred_gc, pred_self, a_prior


class ZeroDiagCrossVarManifoldEncoder(nn.Module):
    """Zero-diagonal cross-variable attention + low-rank tail manifold encoder (z_s)."""

    def __init__(
        self,
        n_vars: int,
        seq_len: int,
        d_model: int = 96,
        n_heads: int = 8,
        dropout: float = 0.1,
        struct_rank: Optional[int] = None,
        recent_len: int = 16,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.recent_len = min(recent_len, seq_len)
        rank = struct_rank if struct_rank is not None else max(8, min(20, max(8, n_vars // 2)))
        self.rank = rank

        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_to_rank = nn.Sequential(nn.Linear(d_model, max(4, rank // 2)), nn.GELU())
        attn_flat_dim = n_vars * max(4, rank // 2)

        self.tail_mix = nn.Parameter(torch.randn(n_vars, n_vars) * (1.0 / math.sqrt(max(1, n_vars))))
        self.register_buffer("off_diag", 1.0 - torch.eye(n_vars) if n_vars > 1 else torch.ones(1, 1))
        self.manifold_enc = nn.Sequential(
            nn.Linear(n_vars * self.recent_len + attn_flat_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, rank),
            nn.GELU(),
        )
        self.manifold_dec = nn.Sequential(
            nn.Linear(rank, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, n_vars * d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_full: Tensor, h_full: Tensor, q_safe: Tensor) -> Tensor:
        B, L, N = x_full.shape
        attn_mask = torch.eye(N, device=h_full.device, dtype=torch.bool) if N > 1 else None
        z_att, _ = self.cross_attn(q_safe, h_full, h_full, attn_mask=attn_mask)
        att_comp = self.attn_to_rank(z_att).reshape(B, -1)

        x_tail = x_full[:, -self.recent_len :, :]
        w_off = self.tail_mix * self.off_diag
        x_cross = torch.einsum("btj,ij->bti", x_tail, w_off).reshape(B, -1)
        latent = self.manifold_enc(torch.cat([x_cross, att_comp], dim=-1))
        z_s = self.manifold_dec(latent).view(B, N, self.d_model)
        return self.norm(z_s)


class BottleneckMechanismPredictor(nn.Module):
    """3-layer ReLU bottleneck MLP P_psi: Nd -> H -> H -> Nd for temporal-precedence prediction."""

    def __init__(self, n_vars: int, d_model: int, hidden_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        in_dim = n_vars * d_model
        hid = hidden_dim if hidden_dim is not None else d_model
        self.hid = hid
        self.fc1 = nn.Linear(in_dim, hid)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hid, hid)
        self.drop2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(hid, in_dim)

    def forward(self, z_early: Tensor) -> Tensor:
        B, N, d = z_early.shape
        h = self.drop1(F.relu(self.fc1(z_early.reshape(B, N * d))))
        h = self.drop2(F.relu(self.fc2(h)))
        return self.fc3(h).reshape(B, N, d)

    @torch.no_grad()
    def exact_jacobian_frobenius(self, z_early: Tensor, chunk_b: int = 32) -> Tensor:
        """Exact closed-form Frobenius Jacobian norm S_{b,i,j} = ||d z_hat_i / d z_j^early||_F.

        Uses tr((W3_i^T W3_i) M_b (W1_j W1_j^T) M_b^T) where M_b = diag(m2_b) W2 diag(m1_b).
        Eliminates output-magnitude mixing (R2-D-Q2) and is ~50x faster than autograd.
        """
        B, N, d = z_early.shape
        H = self.hid
        x = z_early.detach().float().reshape(B, N * d)
        w1, b1 = self.fc1.weight.float(), self.fc1.bias.float()
        w2, b2 = self.fc2.weight.float(), self.fc2.bias.float()
        w3 = self.fc3.weight.float()

        a1 = F.linear(x, w1, b1)
        m1 = (a1 > 0).float()  # [B, H]
        a2 = F.linear(a1 * m1, w2, b2)
        m2 = (a2 > 0).float()  # [B, H]

        # Precompute static per-variable Gram matrices (independent of batch element)
        w3_v = w3.reshape(N, d, H)
        G_flat = torch.einsum("idh,idk->ihk", w3_v, w3_v).reshape(N, H * H)  # [N, H*H]
        w1_v = w1.reshape(H, N, d)
        C = torch.einsum("hjd,kjd->jhk", w1_v, w1_v)  # [N, H, H]

        out_chunks = []
        for s in range(0, B, chunk_b):
            e = min(B, s + chunk_b)
            bc = e - s
            M = m2[s:e, :, None] * w2[None, :, :] * m1[s:e, None, :]  # [bc, H, H]
            MC = torch.einsum("bhk,jkl->bjhl", M, C)  # [bc, N, H, H]
            K = torch.einsum("bjhl,bml->bjhm", MC, M)  # [bc, N, H, H]
            S2 = torch.matmul(K.reshape(bc * N, H * H), G_flat.T).reshape(bc, N, N).transpose(1, 2)
            out_chunks.append(S2.clamp_min(1e-12).sqrt())
        return torch.cat(out_chunks, dim=0).to(z_early.dtype)

    @torch.no_grad()
    def exact_energy_gradient(self, z_early: Tensor) -> Tensor:
        """Legacy energy-gradient sensitivity |d (0.5 ||z_hat_i||^2) / d z_j|_mean (control for R2-D-Q2)."""
        B, N, d = z_early.shape
        x = z_early.detach().float().reshape(B, N * d)
        w1, b1 = self.fc1.weight.float(), self.fc1.bias.float()
        w2, b2 = self.fc2.weight.float(), self.fc2.bias.float()
        w3, b3 = self.fc3.weight.float(), self.fc3.bias.float()

        a1 = F.linear(x, w1, b1)
        m1 = (a1 > 0).float()
        a2 = F.linear(a1 * m1, w2, b2)
        m2 = (a2 > 0).float()
        out = F.linear(a2 * m2, w3, b3).reshape(B, N, d)

        w3_view = w3.reshape(N, d, -1)
        g_h2 = torch.einsum("bnd,ndh->bnh", out, w3_view)
        g_h1 = torch.matmul(g_h2 * m2[:, None, :], w2)
        g_a1 = g_h1 * m1[:, None, :]
        w1_view = w1.reshape(-1, N, d)
        rows = []
        for s in range(0, N, 16):
            e = min(N, s + 16)
            grad_chunk = torch.einsum("bth,hjd->btjd", g_a1[:, s:e, :], w1_view)
            rows.append(grad_chunk.abs().mean(dim=-1))
        return torch.cat(rows, dim=1).to(z_early.dtype)


class DynamicDependencyGraph(nn.Module):
    """Jacobian-derived directional dependency graph with global normal scaling & soft thresholding."""

    def __init__(
        self,
        n_vars: int,
        k_proto: int = 16,
        sparsity_threshold: float = 0.10,
        soft_tau: float = 0.05,
        graph_metric: str = "frobenius",  # "frobenius" | "energy"
        graph_norm: str = "global_soft",  # "global_soft" | "window_minmax"
    ):
        super().__init__()
        self.n_vars = n_vars
        self.k_proto = k_proto
        self.sparsity_threshold = sparsity_threshold
        self.soft_tau = soft_tau
        self.graph_metric = graph_metric
        self.graph_norm = graph_norm
        self.prototypes = nn.Parameter(torch.rand(k_proto, n_vars, n_vars) * 0.2)
        self.register_buffer("ref_scale", torch.tensor(1.0))
        self.register_buffer("ref_inited", torch.tensor(False))

    def raw_sensitivity(self, z_early: Tensor, predictor: BottleneckMechanismPredictor) -> Tensor:
        if self.graph_metric == "energy":
            raw = predictor.exact_energy_gradient(z_early)
        else:
            raw = predictor.exact_jacobian_frobenius(z_early)
        off_diag = 1.0 - torch.eye(self.n_vars, device=z_early.device, dtype=raw.dtype)[None]
        return raw * off_diag

    def extract(self, z_early: Tensor, predictor: BottleneckMechanismPredictor, update_ref: bool = False) -> Tensor:
        N = self.n_vars
        off_diag = 1.0 - torch.eye(N, device=z_early.device, dtype=torch.float32)[None]
        raw = self.raw_sensitivity(z_early, predictor).float()

        if self.graph_norm == "window_minmax":
            flat = raw.flatten(1)
            lo = flat.min(dim=1).values[:, None, None]
            hi = flat.max(dim=1).values[:, None, None]
            graph = ((raw - lo) / (hi - lo).clamp_min(1e-8)) * off_diag
            graph = torch.where(graph >= self.sparsity_threshold, graph, torch.zeros_like(graph))
            return graph.to(z_early.dtype)

        # Global normal-scale normalization (R2-D-Q3): preserves global weakening/absence of responses
        if update_ref and N > 1:
            mask = ~torch.eye(N, device=z_early.device, dtype=torch.bool)
            vals = raw[:, mask].reshape(-1)
            q95 = torch.quantile(vals, 0.95).clamp_min(1e-5)
            if not bool(self.ref_inited.item()):
                self.ref_scale.copy_(q95)
                self.ref_inited.fill_(True)
            else:
                self.ref_scale.mul_(0.95).add_(0.05 * q95)

        scale = self.ref_scale.clamp_min(1e-5)
        normed = (raw / scale) * off_diag
        # Smooth upper saturation keeps [0, 1] nearly linear while bounding extreme OOD spikes
        normed = 2.5 * torch.tanh(normed / 2.5)
        soft_gate = torch.sigmoid((normed - self.sparsity_threshold) / max(self.soft_tau, 1e-4))
        graph = normed * soft_gate * off_diag
        return graph.to(z_early.dtype)

    def match(self, graph: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        dist = torch.linalg.vector_norm(graph[:, None] - self.prototypes[None], dim=(-2, -1))
        idx = dist.argmin(dim=1)
        matched = self.prototypes[idx]
        dev = (graph - matched).abs()
        off_diag = 1.0 - torch.eye(self.n_vars, device=graph.device, dtype=graph.dtype)[None]
        dev = dev * off_diag
        var_dev = (dev.sum(dim=1) + dev.sum(dim=2)) / max(1, 2 * (self.n_vars - 1))
        return matched, dev, var_dev

    def prototype_loss(self, graph: Tensor) -> Tensor:
        dist = torch.linalg.vector_norm(graph.detach()[:, None] - self.prototypes[None], dim=(-2, -1))
        return (-torch.logsumexp(-dist, dim=1)).mean()


class DirectionalSemanticRetrieval(nn.Module):
    """Direction-preserving dependency-guided semantic retrieval (Sec 3.4, revised Eq. 8-10).

    Preserves asymmetry via separate incoming & outgoing projections:
        G_t^c = W_in(C_hat_t Z_t) + W_out(C_hat_t^T Z_t)
    Supports R2-D-Q5 controls: directional, symmetric, random, zero, identity, correlation.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        graph_mode: str = "directional",
    ):
        super().__init__()
        self.d_model = d_model
        self.graph_mode = graph_mode
        self.proj_in = nn.Linear(d_model, d_model, bias=False)
        self.proj_out = nn.Linear(d_model, d_model, bias=False)
        self.ctx_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_model)
        self.sem_norm = nn.LayerNorm(d_model)

    def _build_context(self, z_t: Tensor, graph: Tensor, x_for_corr: Optional[Tensor] = None) -> Tensor:
        B, N, d = z_t.shape
        mode = self.graph_mode
        if mode == "zero":
            return torch.zeros_like(z_t)
        if mode == "identity":
            return self.ctx_norm(0.5 * (self.proj_in(z_t) + self.proj_out(z_t)))

        g = graph
        if mode == "correlation" and x_for_corr is not None:
            # Undirected absolute Pearson correlation graph (w/ CG baseline)
            xc = x_for_corr - x_for_corr.mean(dim=1, keepdim=True)
            std = xc.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
            xn = xc / std
            corr = torch.bmm(xn.transpose(1, 2), xn) / max(1, x_for_corr.shape[1])
            off = 1.0 - torch.eye(N, device=z_t.device, dtype=z_t.dtype)[None]
            g = corr.abs() * off
        elif mode == "random":
            off = 1.0 - torch.eye(N, device=z_t.device, dtype=z_t.dtype)[None]
            rnd = torch.rand_like(g) * off
            g_norm = g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            r_norm = rnd.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            g = rnd * (g_norm / r_norm)
        elif mode == "symmetric":
            g = 0.5 * (g + g.transpose(1, 2))

        # Normalize rows/cols smoothly by degree + 1 so scale stays invariant across N
        deg_in = g.sum(dim=-1, keepdim=True) + 1.0
        deg_out = g.sum(dim=-2, keepdim=True).transpose(1, 2) + 1.0
        agg_in = torch.bmm(g / deg_in, z_t)
        agg_out = torch.bmm(g.transpose(1, 2) / deg_out, z_t)

        if mode in ("symmetric", "correlation"):
            # Symmetric graph -> identical projection for both directions
            ctx = self.proj_in(0.5 * (agg_in + agg_out))
        else:
            # True directional distinction between incoming (causes) and outgoing (effects)
            ctx = self.proj_in(agg_in) + self.proj_out(agg_out)
        return self.ctx_norm(ctx)

    def forward(
        self,
        z_t: Tensor,
        anchors: Tensor,
        graph: Tensor,
        x_for_corr: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        dep_ctx = self._build_context(z_t, graph, x_for_corr=x_for_corr)
        q = z_t + dep_ctx
        a_sem, _ = self.cross_attn(q, anchors, anchors)
        r_sem = self.gate(torch.cat([z_t, dep_ctx], dim=-1))
        injected = r_sem * a_sem
        z_m_fact = self.norm(z_t + injected)
        z_m_sem = self.sem_norm(injected)
        return z_m_fact, z_m_sem, r_sem


class WholeWindowPrototypeBank(nn.Module):
    """Whole-window temporal and structural normal mechanism prototypes (Sec 3.5, Eq. 11)."""

    def __init__(self, n_vars: int, d_model: int, k_proto: int = 64, tau: float = 0.25):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.k_proto = k_proto
        self.tau = tau
        scale = d_model ** -0.5
        self.temporal = nn.Parameter(torch.randn(k_proto, n_vars, d_model) * scale)
        self.structural = nn.Parameter(torch.randn(k_proto, n_vars, d_model) * scale)

    def _retrieve(self, z: Tensor, bank: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        diff2 = (z[:, None] - bank[None]).square().mean(dim=-1)
        dist2 = diff2.mean(dim=-1)
        soft = F.softmax(-dist2 / self.tau, dim=-1)
        idx = dist2.argmin(dim=-1)
        hard = F.one_hot(idx, self.k_proto).to(soft.dtype)
        w = hard + soft - soft.detach()
        matched = torch.einsum("bk,knd->bnd", w, bank)
        var_dist2 = (z - matched.detach()).square().mean(dim=-1)
        return matched, soft, var_dist2, idx

    def retrieve_temporal(self, z_t: Tensor):
        return self._retrieve(z_t, self.temporal)

    def retrieve_structural(self, z_s: Tensor):
        return self._retrieve(z_s, self.structural)

    def diversity_loss(self) -> Tensor:
        loss = self.temporal.new_zeros(())
        for bank in (self.temporal, self.structural):
            flat = F.normalize(bank.flatten(1), dim=-1)
            sim = flat @ flat.T
            mask = ~torch.eye(self.k_proto, device=bank.device, dtype=torch.bool)
            loss = loss + F.relu(sim[mask] - 0.85).square().mean()
        return loss


class MechanismInterventionGating(nn.Module):
    """Explicit bounded soft intervention gates R_t^int, R_s^int in [r_min, 1.0] (R2-D-Q7, R3-Q1).

    Bounding R^int >= r_min ensures prototype-conditioned references cannot degenerate to
    zero-intervention bypasses while allowing dimension-wise soft blending.
    When use_gates=False (ablation), sets R^int = 1 (hard prototype replacement).
    """

    def __init__(self, d_model: int, r_min: float = 0.65, use_gates: bool = True):
        super().__init__()
        self.r_min = r_min
        self.use_gates = use_gates
        self.gate_t = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.Sigmoid())
        self.gate_s = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.Sigmoid())

    def forward(self, z_t: Tensor, z_t_tilde: Tensor, z_s: Tensor, z_s_tilde: Tensor):
        if not self.use_gates:
            r_t = torch.ones_like(z_t)
            r_s = torch.ones_like(z_s)
            return z_t_tilde, z_s_tilde, r_t, r_s
        raw_t = self.gate_t(torch.cat([z_t, z_t_tilde, (z_t - z_t_tilde).abs()], dim=-1))
        raw_s = self.gate_s(torch.cat([z_s, z_s_tilde, (z_s - z_s_tilde).abs()], dim=-1))
        r_t = self.r_min + (1.0 - self.r_min) * raw_t
        r_s = self.r_min + (1.0 - self.r_min) * raw_s
        z_t_bar = r_t * z_t_tilde + (1.0 - r_t) * z_t
        z_s_bar = r_s * z_s_tilde + (1.0 - r_s) * z_s
        return z_t_bar, z_s_bar, r_t, r_s


class ReliabilityFusionNet(nn.Module):
    """Variable-specific reliability-adaptive fusion network (Sec 3.5, Eq. 16)."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 4),
        )

    def forward(self, residuals: Tensor, u_t: Tensor) -> Tuple[Tensor, Tensor]:
        weights = F.softmax(self.net(u_t), dim=-1)
        score_var = (weights * residuals).sum(dim=-1)
        return score_var, weights


class MultiScaleDualSynchronyModule(nn.Module):
    """Multi-scale (patch_size=8 & patch_size=16) dual-view in-patch vs patch-wise synchrony."""

    def __init__(self, n_vars: int, seq_len: int = 96, d_ds: int = 64, dropout: float = 0.1):
        super().__init__()
        self.seq_len = seq_len
        self.scales = (8, 16)
        self.in_proj = nn.Linear(n_vars, d_ds)
        self.attn_in_8 = nn.MultiheadAttention(d_ds, 4, dropout=dropout, batch_first=True)
        self.attn_pa_8 = nn.MultiheadAttention(d_ds, 4, dropout=dropout, batch_first=True)
        self.attn_in_16 = nn.MultiheadAttention(d_ds, 4, dropout=dropout, batch_first=True)
        self.attn_pa_16 = nn.MultiheadAttention(d_ds, 4, dropout=dropout, batch_first=True)
        self.out_proj = nn.Linear(d_ds, n_vars)

    def _run_scale(self, hd: Tensor, patch_size: int, attn_in: nn.Module, attn_pa: nn.Module) -> Tuple[Tensor, Tensor]:
        B, L, D = hd.shape
        P = L // patch_size
        h_in = hd.reshape(B * P, patch_size, D)
        z_in, _ = attn_in(h_in, h_in, h_in)
        z_in = z_in.reshape(B, L, D)

        h_p = hd.reshape(B, P, patch_size, D).mean(dim=2)
        z_p, _ = attn_pa(h_p, h_p, h_p)
        z_p = z_p.unsqueeze(2).expand(-1, -1, patch_size, -1).reshape(B, L, D)

        with torch.autocast(device_type=hd.device.type, enabled=False):
            p_in = F.softmax(z_in.float(), dim=-1).clamp_min(1e-6)
            p_pa = F.softmax(z_p.float(), dim=-1).clamp_min(1e-6)
            kl = 0.5 * (
                (p_in * (p_in.log() - p_pa.log())).sum(dim=-1)
                + (p_pa * (p_pa.log() - p_in.log())).sum(dim=-1)
            )
        return kl, 0.5 * (z_in + z_p)

    def forward(self, x_masked: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        hd = self.in_proj(x_masked)
        kl8, h8 = self._run_scale(hd, 8, self.attn_in_8, self.attn_pa_8)
        kl16, h16 = self._run_scale(hd, 16, self.attn_in_16, self.attn_pa_16)
        ds_kl = 0.60 * kl8 + 0.40 * kl16
        h_sync = 0.60 * h8 + 0.40 * h16
        ds_rec = self.out_proj(h_sync)
        return ds_kl, ds_rec, h_sync


class MultiScalePatchTemporalEncoder(nn.Module):
    """Strictly causal temporal encoder with Dual-Scale Patch Transformer (16 & 24) + Spectral Block."""

    def __init__(
        self,
        n_vars: int,
        seq_len: int = 96,
        mask_horizon: int = 16,
        d_model: int = 96,
        n_modes: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.horizon = mask_horizon
        self.in_len = max(24, seq_len - mask_horizon)
        self.d_model = d_model
        self.n_modes = min(n_modes, self.in_len // 2 + 1)

        self.decomp = MovingAvg1D(25)
        self.lin_seas_z = nn.Linear(self.in_len, d_model // 2)
        self.lin_trend_z = nn.Linear(self.in_len, d_model // 2)

        # Scale 1: Fine overlapping patches (patch_len=16, stride=8 -> 9 patches on in_len=80)
        p_dim = 64
        self.pl1, self.st1 = 16, 8
        self.np1 = (self.in_len - self.pl1) // self.st1 + 1
        self.patch_emb1 = nn.Linear(self.pl1, p_dim)
        self.patch_pos1 = nn.Parameter(torch.randn(1, self.np1, p_dim) * 0.02)
        enc1 = nn.TransformerEncoderLayer(
            d_model=p_dim, nhead=4, dim_feedforward=p_dim * 2,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.patch_enc1 = nn.TransformerEncoder(enc1, num_layers=2)
        self.patch_head1 = nn.Linear(self.np1 * p_dim, mask_horizon)
        self.patch_pool_z = nn.Linear(self.np1 * p_dim, d_model)

        # Scale 2: Coarser overlapping patches (patch_len=24, stride=8 -> 8 patches on in_len=80)
        self.pl2, self.st2 = 24, 8
        self.np2 = (self.in_len - self.pl2) // self.st2 + 1
        self.patch_emb2 = nn.Linear(self.pl2, p_dim)
        self.patch_pos2 = nn.Parameter(torch.randn(1, self.np2, p_dim) * 0.02)
        enc2 = nn.TransformerEncoderLayer(
            d_model=p_dim, nhead=4, dim_feedforward=p_dim * 2,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.patch_enc2 = nn.TransformerEncoder(enc2, num_layers=2)
        self.patch_head2 = nn.Linear(self.np2 * p_dim, mask_horizon)

        # Spectral view & causal Fourier block
        self.fft_proj = nn.Sequential(
            nn.Linear(self.n_modes * 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.spectral = CausalSpectralBlock(n_vars, seq_len, mask_horizon, d_spec=64, modes=n_modes, dropout=dropout)

        in_cat = d_model + d_model + (d_model // 2) + d_model
        self.fuse = nn.Sequential(
            nn.Linear(in_cat, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x_past: Tensor, h0_past: Tensor, compute_preds: bool = True
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        B, L, N = x_past.shape
        xp = x_past[:, : self.in_len, :].transpose(1, 2).reshape(B * N, 1, self.in_len)
        seas, trend = self.decomp(xp)
        raw_flat = xp.squeeze(1)

        f_lin = torch.cat([self.lin_seas_z(seas.squeeze(1)), self.lin_trend_z(trend.squeeze(1))], dim=-1)

        # Scale 1 patches
        p1 = raw_flat.unfold(dimension=1, size=self.pl1, step=self.st1)
        h1 = self.patch_enc1(self.patch_emb1(p1) + self.patch_pos1).reshape(B * N, -1)
        f_patch = F.gelu(self.patch_pool_z(h1.detach()))

        # Low-freq FFT
        spec = torch.fft.rfft(raw_flat.float(), dim=-1)[:, : self.n_modes]
        spec_feat = torch.cat([spec.real, spec.imag], dim=-1).to(xp.dtype) / math.sqrt(self.in_len)
        f_fft = self.fft_proj(spec_feat)

        h_cat = torch.cat([f_lin, f_patch, f_fft, h0_past.reshape(B * N, self.d_model)], dim=-1)
        z_t = self.norm(self.fuse(h_cat).view(B, N, self.d_model))

        if not compute_preds:
            return z_t, None, None, None, None

        pred_p1 = self.patch_head1(h1).view(B, N, self.horizon).transpose(1, 2)
        p2 = raw_flat.unfold(dimension=1, size=self.pl2, step=self.st2)
        h2 = self.patch_enc2(self.patch_emb2(p2) + self.patch_pos2).reshape(B * N, -1)
        pred_p2 = self.patch_head2(h2).view(B, N, self.horizon).transpose(1, 2)
        pred_spec_full, pred_spec_tail = self.spectral(x_past)
        return z_t, pred_p1, pred_p2, pred_spec_full, pred_spec_tail
