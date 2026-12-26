"""Strictly normal-only signal collection, ICC-EB calibration, and self-supervised sensitivity weighting."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data_utils import aggregate_vars
from .model import CMSMADRev6

STREAM_NAMES = ("s_gc", "s_patch", "s_spec", "s_sync", "s_cf_glob")
BALANCED_PRIOR = np.array([0.18, 0.22, 0.18, 0.22, 0.20], dtype=np.float64)


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def collect_rev6_signals(
    model: CMSMADRev6,
    data: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    data_gpu = torch.from_numpy(data).to(device=device, dtype=torch.float32)
    offsets = torch.arange(seq_len, device=device, dtype=torch.long)
    starts_gpu = torch.from_numpy(starts).to(device=device, dtype=torch.long)
    vw = model.var_weight[None, :]

    keys = ["s_gc", "s_patch", "s_spec", "s_sync", "s_cf_glob", "descs", "rel", "pdist"]
    bufs: Dict[str, List[np.ndarray]] = {k: [] for k in keys}

    for i in range(0, len(starts_gpu), batch_size):
        idx = starts_gpu[i : i + batch_size]
        batch = data_gpu[idx[:, None] + offsets[None, :]]
        with _autocast_ctx(device):
            o = model(batch)

        cf_var = o["score_var_cf_log"].float() + model.w_proto_score * o["pdist_cal"].float()
        _, cf_agg = aggregate_vars(cf_var, vw)

        for k in ("s_gc", "s_patch", "s_spec", "s_sync"):
            bufs[k].append(o[k].float().cpu().numpy().astype(np.float64))
        bufs["s_cf_glob"].append(cf_agg.cpu().numpy().astype(np.float64))
        bufs["descs"].append(o["descs"].float().cpu().numpy().astype(np.float32))
        bufs["rel"].append(o["reliability"].float().cpu().numpy().astype(np.float32))
        bufs["pdist"].append(o["pdist_cal"].float().cpu().numpy().astype(np.float32))

    return {k: np.concatenate(v, axis=0) for k, v in bufs.items()}


def robust_med_scale(a: np.ndarray):
    med = float(np.median(a))
    q95 = float(np.quantile(a, 0.95))
    sc = max(q95 - med, float(np.std(a)) * 0.5, 1e-5)
    return med, sc


@torch.no_grad()
def measure_balanced_normal_sensitivity(
    model: CMSMADRev6,
    tr_d: np.ndarray,
    val_starts: np.ndarray,
    vw: np.ndarray,
    seq_len: int,
    device: torch.device,
    seed: int,
    g_stats: Dict[str, tuple],
) -> Dict[str, Dict[str, float]]:
    """Balanced 4-family normal-validation self-supervised sensitivity calibration (ZERO test data)."""
    model.eval()
    rng = np.random.default_rng(seed + 777)
    sub = val_starts[np.linspace(0, len(val_starts) - 1, min(1024, len(val_starts)), dtype=np.int64)]
    data_gpu = torch.from_numpy(tr_d).to(device=device, dtype=torch.float32)
    offsets = torch.arange(seq_len, device=device, dtype=torch.long)
    st_gpu = torch.from_numpy(sub).to(device=device, dtype=torch.long)
    x_clean = data_gpu[st_gpu[:, None] + offsets[None, :]]
    M, L, N = x_clean.shape

    act_idx = np.where(vw > 0)[0]
    if len(act_idx) == 0:
        act_idx = np.arange(N)
    n_act = len(act_idx)
    ch_std = x_clean.std(dim=(0, 1)).clamp_min(0.25)

    x_pert = x_clean.clone()
    q = M // 4
    k_ch = max(1, int(np.ceil(0.15 * n_act)))

    # Family 0: Sustained contextual level offset (48 steps with smooth 16-step ramp)
    ramp_in = torch.linspace(0.0, 1.0, 16, device=device)
    env48 = torch.cat([ramp_in, torch.ones(32, device=device)], dim=0)[:, None]
    for i in range(0, q):
        chs = rng.choice(act_idx, size=k_ch, replace=False)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        x_pert[i, -48:, chs] += sign * 1.5 * env48 * ch_std[chs][None, :]

    # Family 1: Smooth low-frequency contextual wave drift (64 steps)
    wave64 = (1.6 * torch.sin(torch.linspace(0.0, np.pi, 64, device=device)))[:, None]
    for i in range(q, 2 * q):
        chs = rng.choice(act_idx, size=k_ch, replace=False)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        x_pert[i, -64:, chs] += sign * wave64 * ch_std[chs][None, :]

    # Family 2: Cross-variable desynchronization (n_act >= 2) or smooth temporal speed-warp (n_act == 1)
    if n_act >= 2:
        perm_idx = torch.roll(torch.arange(M, device=device), shifts=max(1, M // 3))
        k_swap = max(1, int(np.ceil(0.25 * n_act)))
        for i in range(2 * q, 3 * q):
            chs = rng.choice(act_idx, size=k_swap, replace=False)
            x_pert[i, -16:, chs] = x_clean[perm_idx[i], -16:, chs]
    else:
        ch0 = int(act_idx[0])
        seg = x_clean[2 * q : 3 * q, -64:, ch0 : ch0 + 1].transpose(1, 2)
        warped = F.interpolate(seg[:, :, -48:], size=64, mode="linear", align_corners=True).transpose(1, 2)
        x_pert[2 * q : 3 * q, -64:, ch0 : ch0 + 1] = warped

    # Family 3: Local tail shock (16 steps)
    for i in range(3 * q, M):
        chs = rng.choice(act_idx, size=k_ch, replace=False)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        x_pert[i, -16:, chs] += sign * 1.5 * ch_std[chs]

    vw_t = model.var_weight[None, :]

    def _eval_tensor(X_t):
        out_d = {k: [] for k in STREAM_NAMES}
        for i in range(0, len(X_t), 256):
            batch = X_t[i : i + 256]
            with _autocast_ctx(device):
                o = model(batch)
            cf_var = o["score_var_cf_log"].float() + model.w_proto_score * o["pdist_cal"].float()
            _, cf_agg = aggregate_vars(cf_var, vw_t)
            for k in ("s_gc", "s_patch", "s_spec", "s_sync"):
                out_d[k].append(o[k].float().cpu().numpy().astype(np.float64))
            out_d["s_cf_glob"].append(cf_agg.cpu().numpy().astype(np.float64))
        return {k: np.concatenate(v, axis=0) for k, v in out_d.items()}

    sc_clean = _eval_tensor(x_clean)
    sc_pert = _eval_tensor(x_pert)
    y_syn = np.concatenate([np.zeros(M, dtype=np.int32), np.ones(M, dtype=np.int32)])

    sens = {}
    for k in STREAM_NAMES:
        med, sc = g_stats[k]
        zc = np.maximum(sc_clean[k] - med, 0.0) / sc
        zp = np.maximum(sc_pert[k] - med, 0.0) / sc
        auc_syn = float(roc_auc_score(y_syn, np.concatenate([zc, zp])))
        snr_syn = float(np.median(zp))
        sens[k] = {"auc_syn": round(auc_syn, 4), "snr_syn": round(snr_syn, 4)}
    return sens


def compute_sensitivity_weights(sens: Dict[str, Dict[str, float]], tau: float = 12.0) -> np.ndarray:
    auc_arr = np.array([sens[k]["auc_syn"] for k in STREAM_NAMES], dtype=np.float64)
    logits = tau * (auc_arr - auc_arr.max())
    w_auc = np.exp(logits)
    w_auc /= w_auc.sum()
    return 0.40 * BALANCED_PRIOR + 0.60 * w_auc


def compute_icc_per_stream(entity_cache: list) -> Dict[str, float]:
    """Chronological Half-Split Intraclass Correlation (ICC) strictly on normal training segments."""
    valid = [it for it in entity_cache if not it["short"] and len(it["ef_s"]["s_gc"]) >= 64]
    if len(valid) < 3:
        return {k: 0.0 for k in STREAM_NAMES}

    icc_map = {}
    for k in STREAM_NAMES:
        s_all, v_within = [], []
        for it in valid:
            arr = it["ef_s"][k]
            mid = len(arr) // 2
            _, s_full = robust_med_scale(arr)
            _, s1 = robust_med_scale(arr[:mid])
            _, s2 = robust_med_scale(arr[mid:])
            s_all.append(np.log(s_full + 1e-6))
            v_within.append(0.5 * (np.log(s1 + 1e-6) - np.log(s2 + 1e-6)) ** 2)
        var_bet = float(np.var(s_all, ddof=1))
        var_win = float(np.mean(v_within))
        icc = max(var_bet - var_win, 0.0) / (var_bet + 1e-8)
        icc_map[k] = float(np.clip(icc, 0.0, 1.0))
    return icc_map


def build_icc_eb_streams(
    model: CMSMADRev6,
    entities: list,
    vw: np.ndarray,
    g_stats: Dict[str, tuple],
    cal_sigs: Dict[str, np.ndarray],
    te_sigs: Dict[str, np.ndarray],
    n_labels: int,
    entity_cache: list,
    icc_map: Dict[str, float],
    m0: float = 2048.0,
    icc_power: float = 1.5,
):
    """Upper-floored ICC-EB normal calibration: alpha_{e,k} = (ICC_k^1.5) * n_e / (n_e + m0)."""
    def _std(a: np.ndarray, ms):
        return np.maximum(a - ms[0], 0.0) / ms[1]

    if len(entities) == 1:
        z_cal = {k: _std(cal_sigs[k], g_stats[k]) for k in STREAM_NAMES}
        z_te = {k: _std(te_sigs[k], g_stats[k]) for k in STREAM_NAMES}
        return z_cal, z_te

    g_med = model.desc_med.cpu().numpy()
    g_sc = model.desc_scale.cpu().numpy()
    n_act = max(1, int((vw > 0).sum()))
    k_top = max(1, int(np.ceil(0.10 * n_act)))
    vw_n = vw / vw.sum() * len(vw)

    z_te = {k: np.zeros(n_labels, dtype=np.float64) for k in STREAM_NAMES}
    c_buf = {k: [] for k in STREAM_NAMES}

    def _agg_np(sv):
        w_sv = sv * vw_n[None]
        m = w_sv.mean(axis=-1)
        if n_act <= 2:
            return m
        top = np.partition(w_sv, -k_top, axis=-1)[:, -k_top:].mean(axis=-1)
        return 0.5 * m + 0.5 * top

    for item in entity_cache:
        a_s, a_e = item["a_s"], item["a_e"]
        if item["short"]:
            for k in STREAM_NAMES:
                z_te[k][a_s:a_e] = _std(te_sigs[k][a_s:a_e], g_stats[k])
            continue

        base_a = float(item["n_raw"]) / (float(item["n_raw"]) + m0)
        ef_s = item["ef_s"]
        ec_s = item["ec_s"]

        e_stats = {}
        for k in ("s_gc", "s_patch", "s_spec", "s_sync"):
            a_k = (icc_map[k] ** icc_power) * base_a
            me, se = robust_med_scale(ef_s[k])
            gp = g_stats[k]
            e_stats[k] = (
                max(a_k * me + (1.0 - a_k) * gp[0], gp[0]),
                max(a_k * se + (1.0 - a_k) * gp[1], gp[1]),
            )

        a_cf = (icc_map["s_cf_glob"] ** icc_power) * base_a
        De = ef_s["descs"]
        me_d = np.median(De, axis=0)
        qe_d = np.quantile(np.abs(De - me_d[None]), 0.95, axis=0)
        fl_d = np.maximum(0.10 * np.median(qe_d, axis=0, keepdims=True), 0.02)
        se_d = np.maximum(qe_d, fl_d)
        med_e = np.maximum(a_cf * me_d + (1.0 - a_cf) * g_med, g_med)
        sc_e = np.maximum(a_cf * se_d + (1.0 - a_cf) * g_sc, g_sc)

        def _sc_cf(D_x, R_x, P_x):
            z = (D_x - med_e[None]) / sc_e[None]
            ts = (
                0.55 * np.log1p(np.logaddexp(0.0, z[..., 0]))
                + 0.25 * np.log1p(np.abs(z[..., 1]))
                + 0.20 * np.log1p(np.abs(z[..., 2]))
            )
            return _agg_np((R_x * ts).sum(axis=-1) + model.w_proto_score * P_x)

        cf_ef = _sc_cf(ef_s["descs"], ef_s["rel"], ef_s["pdist"])
        me_c, se_c = robust_med_scale(cf_ef)
        gpc = g_stats["s_cf_glob"]
        e_stats["s_cf_glob"] = (
            max(a_cf * me_c + (1.0 - a_cf) * gpc[0], gpc[0]),
            max(a_cf * se_c + (1.0 - a_cf) * gpc[1], gpc[1]),
        )

        for k in ("s_gc", "s_patch", "s_spec", "s_sync"):
            z_te[k][a_s:a_e] = _std(te_sigs[k][a_s:a_e], e_stats[k])
        cf_te_e = _sc_cf(te_sigs["descs"][a_s:a_e], te_sigs["rel"][a_s:a_e], te_sigs["pdist"][a_s:a_e])
        z_te["s_cf_glob"][a_s:a_e] = _std(cf_te_e, e_stats["s_cf_glob"])

        if ec_s is not None:
            for k in ("s_gc", "s_patch", "s_spec", "s_sync"):
                c_buf[k].append(_std(ec_s[k], e_stats[k]))
            c_buf["s_cf_glob"].append(
                _std(_sc_cf(ec_s["descs"], ec_s["rel"], ec_s["pdist"]), e_stats["s_cf_glob"])
            )

    if c_buf["s_gc"]:
        z_cal = {k: np.concatenate(c_buf[k]) for k in STREAM_NAMES}
    else:
        z_cal = {k: _std(cal_sigs[k], g_stats[k]) for k in STREAM_NAMES}
    return z_cal, z_te


def fuse_calibrated_streams(z_dict: Dict[str, np.ndarray], w_vec: np.ndarray) -> np.ndarray:
    """Square-root variance-stabilized weighted fusion across the 5 calibrated discrepancy streams."""
    return sum(w * np.sqrt(z_dict[k] + 1e-6) for w, k in zip(w_vec, STREAM_NAMES))
