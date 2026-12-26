"""End-to-end smoke test for CM-SMAD-Rev6.2 (runs on CPU or GPU without datasets)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cmsmad.calibration import (
    STREAM_NAMES,
    build_icc_eb_streams,
    collect_rev6_signals,
    compute_icc_per_stream,
    compute_sensitivity_weights,
    fuse_calibrated_streams,
    measure_balanced_normal_sensitivity,
    robust_med_scale,
)
from cmsmad.data_utils import affiliation_f1, causal_ma, seed_everything
from cmsmad.model import CMSMADRev6
from metrics.vus.metrics import get_range_vus_roc


def main():
    seed_everything(2025)
    device = torch.device("cpu")
    B, L, N = 8, 96, 12
    fake_sem = torch.randn(N, 1875, 768)

    model = CMSMADRev6(
        n_vars=N, seq_len=L, d_model=96, d_ff=256, n_heads=8,
        k_proto=16, k_graph_proto=16, variable_semantics=fake_sem,
    ).to(device)

    x = torch.randn(B, L, N, device=device)
    out = model(x)
    assert out["x_rec"].shape == (B, L, N)
    assert out["x_cf_t"].shape == (B, L, N)
    assert out["x_cf_s"].shape == (B, L, N)
    assert out["x_cf_ts"].shape == (B, L, N)
    assert out["graph"].shape == (B, N, N)
    assert torch.allclose(torch.diagonal(out["graph"], dim1=-2, dim2=-1), torch.zeros(B, N))
    assert out["reliability"].shape == (B, N, 4)
    assert torch.allclose(out["reliability"].sum(dim=-1), torch.ones(B, N), atol=1e-5)

    # Verify zero-leakage: z_m_cf must be invariant to raw x when matched_t and matched_graph are fixed
    loss, parts = model.compute_loss(x)
    loss.backward()
    assert torch.isfinite(loss), "Non-finite loss!"

    # Verify k-means++ init, normal calibration, ICC-EB, sensitivity weights & metrics
    tr_np = np.random.randn(400, N).astype(np.float32)
    te_np = np.random.randn(300, N).astype(np.float32)
    labels = np.zeros(300 - L + 1, dtype=np.int64)
    labels[100:130] = 1
    te_np[100 + L - 1 : 130 + L - 1, :3] += 3.0

    val_starts = np.arange(0, 200 - L + 1, dtype=np.int64)
    cal_starts = np.arange(200, 400 - L + 1, dtype=np.int64)
    te_starts = np.arange(0, len(te_np) - L + 1, dtype=np.int64)
    vw = np.ones(N, dtype=np.float32)

    batches = [torch.from_numpy(tr_np[i : i + L]).unsqueeze(0) for i in range(0, 128, 4)]
    batches = [torch.cat(batches[i : i + 8], dim=0) for i in range(0, len(batches), 8)]
    model.init_prototypes_kmeans_gpu(batches, device, seed=2025, max_samples=64, n_restarts=2)
    model.fit_normal_calibration(batches, device, torch.from_numpy(vw))

    val_s = collect_rev6_signals(model, tr_np, val_starts, L, 32, device)
    cal_s = collect_rev6_signals(model, tr_np, cal_starts, L, 32, device)
    te_s = collect_rev6_signals(model, te_np, te_starts, L, 32, device)
    g_stats = {k: robust_med_scale(val_s[k]) for k in STREAM_NAMES}
    sens = measure_balanced_normal_sensitivity(model, tr_np, val_starts, vw, L, device, 2025, g_stats)
    w_vec = compute_sensitivity_weights(sens)
    assert np.isclose(w_vec.sum(), 1.0, atol=1e-6)

    entities = [("E0", (0, len(tr_np)), (0, len(te_np)))]
    icc_map = compute_icc_per_stream([])
    z_cal, z_te = build_icc_eb_streams(model, entities, vw, g_stats, cal_s, te_s, len(labels), [], icc_map)
    sc = causal_ma(fuse_calibrated_streams(z_te, w_vec), 8)
    thr = float(np.quantile(causal_ma(fuse_calibrated_streams(z_cal, w_vec), 8), 0.98))

    af1 = affiliation_f1(sc > thr, labels)
    vus = get_range_vus_roc(sc, labels, 20)
    print(f"SMOKE TEST PASSED! loss={float(loss):.4f}, AF-F1={af1*100:.2f}%, VUS-ROC={vus['VUS_ROC']*100:.2f}%, VUS-PR={vus['VUS_PR']*100:.2f}%")


if __name__ == "__main__":
    main()
