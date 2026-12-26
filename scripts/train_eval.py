"""Strict leak-free 5-seed training, ICC-EB calibration & evaluation for CM-SMAD-Rev6.2.

Reproduces Table 2 (MSL, SMD, SMAP, PSM, SWaT; seeds 2025..2029) under the strictly
leak-free, unadjusted STRICT protocol (zero point adjustment, 98th-percentile normal threshold).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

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
from cmsmad.data_utils import (
    DATASETS,
    causal_ma,
    compute_stat_ref,
    eval_vus_task,
    prepare_dataset,
    seed_everything,
    smooth_entities,
)
from cmsmad.model import CMSMADRev6


def _autocast(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def run_dataset(args: argparse.Namespace, ds: str, sem_table: Optional[torch.Tensor]):
    t0 = time.time()
    seed_everything(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    tr_d, te_d, lb_raw, vw, fit_s, val_s, cal_s, entities = prepare_dataset(
        ds, args.seq_len, per_entity_scale=True,
        data_dir=Path(args.data_dir), boundaries_dir=Path(args.boundaries_dir),
    )
    n_vars = tr_d.shape[1]
    sm, ss = compute_stat_ref(tr_d, fit_s, args.seq_len)

    var_sem = sem_table[:n_vars] if (sem_table is not None and args.semantic_mode == "gpt2") else None
    model = CMSMADRev6(
        n_vars=n_vars,
        seq_len=args.seq_len,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        dropout=args.dropout,
        k_proto=args.k_proto,
        k_graph_proto=args.k_graph_proto,
        variable_semantics=var_sem,
        semantic_mode=args.semantic_mode,
        graph_mode=args.graph_mode,
        cf_sem_mode=args.cf_sem_mode,
        mask_horizon=args.mask_horizon,
        score_tail_len=args.score_tail_len,
        w_proto_score=args.w_proto_score,
        stat_mean=sm,
        stat_std=ss,
    ).to(device)
    model.var_weight.copy_(torch.from_numpy(vw).to(device=device, dtype=torch.float32))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tr_gpu = torch.from_numpy(tr_d).to(device=device, dtype=torch.float32)
    offsets = torch.arange(args.seq_len, device=device, dtype=torch.long)
    rng = np.random.default_rng(args.seed)

    def _gpu_batches(starts_arr: np.ndarray, bs: int, shuffle: bool = False):
        if shuffle:
            starts_arr = starts_arr[rng.permutation(len(starts_arr))]
        st = torch.from_numpy(starts_arr).to(device=device, dtype=torch.long)
        for i in range(0, len(st), bs):
            idx = st[i : i + bs]
            yield tr_gpu[idx[:, None] + offsets[None, :]]

    val_sub = val_s[np.linspace(0, len(val_s) - 1, min(6144, len(val_s)), dtype=np.int64)]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    best_val = float("inf")
    best_state = None
    ema_state = None
    kmeans_done = False

    for epoch in range(1, args.epochs + 1):
        if not kmeans_done and epoch == args.kmeans_epoch:
            init_sub = fit_s[np.linspace(0, len(fit_s) - 1, min(4096, len(fit_s)), dtype=np.int64)]
            model.init_prototypes_kmeans_gpu(
                _gpu_batches(init_sub, 256, shuffle=True), device, seed=args.seed, max_samples=4096, n_restarts=5
            )
            kmeans_done = True

        model.train()
        ep_starts = rng.choice(fit_s, size=min(args.windows_per_epoch, len(fit_s)), replace=False)
        for batch in _gpu_batches(ep_starts, args.batch_size, shuffle=True):
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                loss, _ = model.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if args.ema_decay > 0.0 and epoch >= args.kmeans_epoch + 2:
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k != "semantic_table"}
                else:
                    d = args.ema_decay
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if k == "semantic_table":
                                continue
                            if v.is_floating_point():
                                ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                            else:
                                ema_state[k].copy_(v.detach())
        sched.step()

        if epoch >= args.kmeans_epoch:
            model.eval()
            v_loss, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in _gpu_batches(val_sub, 512, shuffle=False):
                    with _autocast(device):
                        loss, _ = model.compute_loss(batch)
                    v_loss += float(loss.detach())
                    v_cnt += 1
            v_loss /= max(1, v_cnt)
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k != "semantic_table"}

    if ema_state is not None:
        model.load_state_dict(ema_state, strict=False)
        model.eval()
        e_loss, e_cnt = 0.0, 0
        with torch.no_grad():
            for batch in _gpu_batches(val_sub, 512, shuffle=False):
                with _autocast(device):
                    loss, _ = model.compute_loss(batch)
                e_loss += float(loss.detach())
                e_cnt += 1
        e_loss /= max(1, e_cnt)
        if e_loss <= best_val * 1.01:
            best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    model.fit_normal_calibration(_gpu_batches(val_sub, 512, shuffle=False), device, torch.from_numpy(vw))

    val_sigs = collect_rev6_signals(model, tr_d, val_sub, args.seq_len, 512, device)
    cal_sub = cal_s[np.linspace(0, len(cal_s) - 1, min(8192, len(cal_s)), dtype=np.int64)]
    cal_sigs = collect_rev6_signals(model, tr_d, cal_sub, args.seq_len, 512, device)
    te_starts = np.arange(0, len(te_d) - args.seq_len + 1, dtype=np.int64)
    te_sigs = collect_rev6_signals(model, te_d, te_starts, args.seq_len, 512, device)

    labels = lb_raw[args.seq_len - 1 :]
    g_stats = {k: robust_med_scale(val_sigs[k]) for k in STREAM_NAMES}
    sens = measure_balanced_normal_sensitivity(model, tr_d, val_sub, vw, args.seq_len, device, args.seed, g_stats)

    entity_cache = []
    if len(entities) > 1:
        for _, (tr_s, tr_e), (te_s0, te_e0) in entities:
            a_s = max(0, te_s0 - (args.seq_len - 1))
            a_e = max(0, te_e0 - (args.seq_len - 1))
            if a_e <= a_s:
                continue
            if tr_e - tr_s < args.seq_len + 16:
                entity_cache.append({"a_s": a_s, "a_e": a_e, "short": True})
                continue
            es = np.arange(tr_s, tr_e - args.seq_len + 1, dtype=np.int64)
            ef = es[: int(len(es) * 0.85)]
            ec = es[int(len(es) * 0.85) :]
            n_raw = len(ef)
            if len(ef) > 4096:
                ef = ef[np.linspace(0, len(ef) - 1, 4096, dtype=np.int64)]
            ef_s = collect_rev6_signals(model, tr_d, ef, args.seq_len, 512, device)
            ec_s = None
            if len(ec) > 0:
                ec_sub = ec[np.linspace(0, len(ec) - 1, min(256, len(ec)), dtype=np.int64)]
                ec_s = collect_rev6_signals(model, tr_d, ec_sub, args.seq_len, 512, device)
            entity_cache.append({"a_s": a_s, "a_e": a_e, "short": False, "n_raw": n_raw, "ef_s": ef_s, "ec_s": ec_s})

    icc_map = compute_icc_per_stream(entity_cache)
    w_reg12 = compute_sensitivity_weights(sens, tau=12.0)
    z_cal_icc, z_te_icc = build_icc_eb_streams(
        model, entities, vw, g_stats, cal_sigs, te_sigs, len(labels), entity_cache, icc_map, m0=2048.0, icc_power=1.5
    )

    cal_fused = fuse_calibrated_streams(z_cal_icc, w_reg12)
    te_fused = fuse_calibrated_streams(z_te_icc, w_reg12)

    sc = smooth_entities(te_fused.astype(np.float64), entities, args.seq_len, args.smooth_w)
    thr = float(np.quantile(causal_ma(cal_fused.astype(np.float64), min(args.smooth_w, 8)), args.threshold_q))
    print(
        f"[CM-SMAD-Rev6.2 | {ds:4s} | s{args.seed}] ({time.time()-t0:4.1f}s, {n_params/1e3:.0f}k params) "
        f"AUC={roc_auc_score(labels, sc)*100:5.2f} | AP={average_precision_score(labels, sc)*100:5.2f} | "
        f"W=[{', '.join(f'{w:.2f}' for w in w_reg12)}]",
        flush=True,
    )
    return [(ds, "icc_reg12", sc, labels, thr)]


def main():
    p = argparse.ArgumentParser(description="CM-SMAD-Rev6.2 STRICT 5-Seed Training & Evaluation")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--seeds", type=int, nargs="+", default=[2025, 2026, 2027, 2028, 2029])
    p.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    p.add_argument("--boundaries-dir", type=str, default=str(REPO_ROOT / "data" / "boundaries"))
    p.add_argument("--cache-path", type=str, default=str(REPO_ROOT / "cache" / "variable_gpt2.pt"))
    p.add_argument("--save-dir", type=str, default=str(REPO_ROOT / "outputs" / "rev62_5seeds"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--semantic-mode", type=str, default="gpt2", choices=["gpt2", "mlp_stats", "none"])
    p.add_argument("--graph-mode", type=str, default="directional", choices=["directional", "symmetric", "correlation", "random", "identity", "zero"])
    p.add_argument("--cf-sem-mode", type=str, default="proto", choices=["proto", "sem_only", "none", "legacy_leak"])
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--k-proto", type=int, default=16)
    p.add_argument("--k-graph-proto", type=int, default=16)
    p.add_argument("--mask-horizon", type=int, default=16)
    p.add_argument("--score-tail-len", type=int, default=16)
    p.add_argument("--w-proto-score", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.993)
    p.add_argument("--smooth-w", type=int, default=8)
    p.add_argument("--threshold-q", type=float, default=0.98)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--kmeans-epoch", type=int, default=5)
    p.add_argument("--windows-per-epoch", type=int, default=10240)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=8)
    args = p.parse_args()

    sem_table = None
    if args.semantic_mode == "gpt2":
        cpath = Path(args.cache_path)
        if not cpath.is_file():
            raise FileNotFoundError(
                f"GPT-2 semantic cache not found at {cpath}.\n"
                "Please build it once with:\n"
                "  python scripts/build_semantic_cache.py --gpt2 gpt2 --n-vars 55\n"
                "Or run with --semantic-mode mlp_stats for a GPT-2-free control."
            )
        sem_table = torch.load(cpath, map_location="cpu", weights_only=True)["table"]

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []

    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        for seed in args.seeds:
            args.seed = seed
            futures = []
            for ds in args.datasets:
                tasks = run_dataset(args, ds, sem_table)
                for tk in tasks:
                    futures.append((seed, pool.submit(eval_vus_task, tk)))
            for sd, fut in futures:
                ds, name, af1, auc, vroc, vpr, ap = fut.result()
                all_rows.append(
                    dict(seed=sd, dataset=ds, variant=name, af_f1=af1, roc_auc=auc, vus_roc=vroc, vus_pr=vpr, ap=ap)
                )
            (out_dir / "results.json").write_text(json.dumps({"args": vars(args), "rows": all_rows}, indent=2))

    print("\n=== CM-SMAD-Rev6.2 STRICT SUMMARY (Mean ± SD) ===", flush=True)
    for ds in args.datasets:
        rs = [r for r in all_rows if r["dataset"] == ds]
        parts = [
            f"{k}={np.mean([x[k] for x in rs]):5.2f}±{np.std([x[k] for x in rs], ddof=1) if len(rs) > 1 else 0.0:4.2f}"
            for k in ["af_f1", "roc_auc", "vus_roc", "vus_pr", "ap"]
        ]
        print(f"  {ds:4s}: " + " | ".join(parts), flush=True)
    if len(args.datasets) > 1:
        smeans = {k: [] for k in ["af_f1", "roc_auc", "vus_roc", "vus_pr", "ap"]}
        for s in args.seeds:
            rs = [r for r in all_rows if r["seed"] == s]
            if len(rs) == len(args.datasets):
                for k in smeans:
                    smeans[k].append(float(np.mean([x[k] for x in rs])))
        parts = [
            f"{k}={np.mean(v):5.2f}±{np.std(v, ddof=1) if len(v) > 1 else 0.0:4.2f}"
            for k, v in smeans.items()
        ]
        print("  MEAN: " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
