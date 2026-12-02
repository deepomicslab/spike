#!/usr/bin/env python3
"""Train all 5 learned models across all 20 (scaffold, gamma) settings x 3 seeds = 300 runs,
and perform independent-process checkpoint replay verification (max_abs_diff == 0.0).

Strictly reads ONLY from prepared_data/ (never opens counterfactual_vault/).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch
from torch import nn

DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
sys.path.insert(0, str(DRUG_ROOT))
from figures.shared.conditional_residual import ConditionalResidual, canonicalize_torch

EXP_DIR = DRUG_ROOT / "experiments/key_exp1_spatial_niche_benchmark_20261130"
DATA_DIR = EXP_DIR / "prepared_data"
RUNS_DIR = EXP_DIR / "runs"

SEEDS = [41, 42, 43]
LEARNED_METHODS = ["Spike", "No-Graph", "Graph-Free", "No-Edge-Features", "LR-Shuffled"]


class StrictGraphFreeResidual(nn.Module):
    """Exact match to figure5_graph_free_20261111 strict graph-free residual MLP."""

    def __init__(self, n_genes: int, shift: torch.Tensor, width: int = 32):
        super().__init__()
        self.register_buffer("shift", shift.detach().clone())
        self.own = nn.Sequential(nn.Linear(n_genes, width), nn.LayerNorm(width), nn.GELU())
        self.head = nn.Linear(width, n_genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor):
        delta = self.head(self.own(x))
        return canonicalize_torch(x + self.shift + delta), delta


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def transform_edge_attr(ea: np.ndarray, method: str, seed: int, split_code: int) -> torch.Tensor:
    if method == "No-Edge-Features":
        out = np.zeros_like(ea, dtype=np.float32)
        return torch.from_numpy(out)
    if method == "LR-Shuffled":
        out = ea.copy().astype(np.float32)
        rng = np.random.default_rng(900000 + seed * 31 + split_code)
        out[:, 2] = out[rng.permutation(len(out)), 2]
        return torch.from_numpy(out)
    return torch.from_numpy(ea.astype(np.float32))


def load_tag_data(tag: str):
    folder = DATA_DIR / tag
    splits = {}
    for sp in ("train", "validation", "test"):
        with np.load(folder / f"{sp}.source.npz", allow_pickle=False) as zs:
            s = {k: zs[k] for k in zs.files}
        with np.load(folder / f"{sp}.target.npz", allow_pickle=False) as zt:
            t = {k: zt[k] for k in zt.files}
        splits[sp] = (s, t)
    with np.load(folder / "contrasts_and_masks.npz", allow_pickle=False) as zc:
        cm = {k: zc[k] for k in zc.files}
    return splits, cm


def fit_single_tag(tag: str) -> list[dict]:
    torch.set_num_threads(1)
    splits, cm = load_tag_data(tag)
    tr_s, tr_t = splits["train"]
    va_s, va_t = splits["validation"]
    te_s, _ = splits["test"]

    n_genes = tr_s["x"].shape[1]
    n_lr = int(cm["n_lr"])
    mask = torch.from_numpy(cm["outcome_mask"].astype(bool))
    ws_tr = torch.from_numpy(cm["ws_train"].astype(np.float32))
    wt_tr = torch.from_numpy(cm["wt_train"].astype(np.float32))
    ws_va = torch.from_numpy(cm["ws_val"].astype(np.float32))
    wt_va = torch.from_numpy(cm["wt_val"].astype(np.float32))

    x_tr = torch.from_numpy(tr_s["x"].astype(np.float32))
    y_tr = torch.from_numpy(tr_t["x"].astype(np.float32))
    x_va = torch.from_numpy(va_s["x"].astype(np.float32))
    y_va = torch.from_numpy(va_t["x"].astype(np.float32))
    x_te = torch.from_numpy(te_s["x"].astype(np.float32))

    ei_tr = torch.from_numpy(tr_s["edge_index"].astype(np.int64))
    ei_va = torch.from_numpy(va_s["edge_index"].astype(np.int64))
    ei_te = torch.from_numpy(te_s["edge_index"].astype(np.int64))

    shift = y_tr.mean(dim=0) - x_tr.mean(dim=0)
    target_mean_tr = y_tr.mean(dim=0)
    target_contrast_tr = wt_tr @ y_tr[:, mask]
    target_mean_va = y_va.mean(dim=0)
    target_contrast_va = wt_va @ y_va[:, mask]

    results = []
    for method in LEARNED_METHODS:
        for seed in SEEDS:
            run_dir = RUNS_DIR / tag / method / f"seed_{seed}"
            done_file = run_dir / "fit_complete.json"
            if done_file.is_file():
                results.append(json.loads(done_file.read_text()))
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(seed)
            np.random.seed(seed)
            t0 = time.time()

            if method == "Graph-Free":
                model = StrictGraphFreeResidual(n_genes, shift, width=32)
                ea_tr = ea_va = ea_te = None
            else:
                ea_tr = transform_edge_attr(tr_s["edge_attr"], method, seed, split_code=1)
                ea_va = transform_edge_attr(va_s["edge_attr"], method, seed, split_code=2)
                ea_te = transform_edge_attr(te_s["edge_attr"], method, seed, split_code=3)
                use_graph = method != "No-Graph"
                model = ConditionalResidual(n_genes, shift, ea_tr, n_lr, use_graph=use_graph, width=32)

            # Gate 1: Verify exact zero-step equivalence to Mean-shift
            model.eval()
            with torch.no_grad():
                p0 = model(x_va)[0] if method == "Graph-Free" else model(x_va, ei_va, ea_va)[0]
                ms_va = canonicalize_torch(x_va + shift)
                torch.testing.assert_close(p0, ms_va, rtol=0, atol=1e-6)

            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            best_val = float("inf")
            best_step = 0
            history = []

            for step in range(201):
                if step > 0:
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    if method == "Graph-Free":
                        pred, delta = model(x_tr)
                        pop_loss = (pred.mean(dim=0) - target_mean_tr).square().mean()
                        loss = pop_loss + 0.01 * delta.square().mean()
                    else:
                        pred, delta = model(x_tr, ei_tr, ea_tr)
                        pop_loss = (pred.mean(dim=0) - target_mean_tr).square().mean()
                        contrast_loss = ((ws_tr @ pred)[:, mask] - target_contrast_tr).square().mean()
                        loss = pop_loss + contrast_loss + 0.01 * delta.square().mean()
                    assert torch.isfinite(loss), f"Non-finite training loss in {tag} {method} {seed}"
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()

                if step % 10 == 0:
                    model.eval()
                    with torch.no_grad():
                        if method == "Graph-Free":
                            p_va, _ = model(x_va)
                            v_pop = float((p_va.mean(dim=0) - target_mean_va).square().mean())
                            v_con = float("nan")
                            v_obj = v_pop
                        else:
                            p_va, _ = model(x_va, ei_va, ea_va)
                            v_pop = float((p_va.mean(dim=0) - target_mean_va).square().mean())
                            v_con = float(((ws_va @ p_va)[:, mask] - target_contrast_va).square().mean())
                            v_obj = v_pop + v_con
                    history.append({"step": step, "val_objective": v_obj, "val_pop_mse": v_pop, "val_contrast_mse": v_con})
                    if v_obj < best_val - 1e-12:
                        best_val = v_obj
                        best_step = step
                        torch.save(
                            {
                                "state_dict": model.state_dict(),
                                "step": step,
                                "val_objective": v_obj,
                                "n_genes": n_genes,
                                "n_lr": n_lr,
                                "method": method,
                                "seed": seed,
                            },
                            run_dir / "checkpoint.pt",
                        )

            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

            # Load frozen checkpoint and generate test prediction
            ckpt = torch.load(run_dir / "checkpoint.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            with torch.no_grad():
                pred_te = model(x_te)[0].numpy() if method == "Graph-Free" else model(x_te, ei_te, ea_te)[0].numpy()
            assert np.isfinite(pred_te).all()
            np.savez_compressed(run_dir / "test_pred.npz", X=pred_te.astype(np.float32), ids=te_s["ids"], genes=te_s["genes"])

            rec = {
                "tag": tag,
                "method": method,
                "seed": seed,
                "selected_step": int(best_step),
                "best_val_objective": float(best_val),
                "fit_seconds": round(time.time() - t0, 3),
                "checkpoint_sha256": sha256_file(run_dir / "checkpoint.pt"),
                "prediction_sha256": sha256_file(run_dir / "test_pred.npz"),
            }
            done_file.write_text(json.dumps(rec, indent=2) + "\n")
            results.append(rec)
    return results


def replay_single_tag(tag: str) -> dict:
    """Independent checkpoint replay verifying exact bit-for-bit prediction reproducibility."""
    torch.set_num_threads(1)
    splits, _ = load_tag_data(tag)
    tr_s, _ = splits["train"]
    te_s, _ = splits["test"]
    x_te = torch.from_numpy(te_s["x"].astype(np.float32))
    ei_te = torch.from_numpy(te_s["edge_index"].astype(np.int64))

    max_err = 0.0
    checked = 0
    for method in LEARNED_METHODS:
        for seed in SEEDS:
            run_dir = RUNS_DIR / tag / method / f"seed_{seed}"
            meta = json.loads((run_dir / "fit_complete.json").read_text())
            assert sha256_file(run_dir / "checkpoint.pt") == meta["checkpoint_sha256"]
            assert sha256_file(run_dir / "test_pred.npz") == meta["prediction_sha256"]
            ckpt = torch.load(run_dir / "checkpoint.pt", weights_only=True, map_location="cpu")
            n_genes = int(ckpt["n_genes"])
            n_lr = int(ckpt["n_lr"])
            if method == "Graph-Free":
                model = StrictGraphFreeResidual(n_genes, torch.zeros(n_genes), width=32)
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                with torch.no_grad():
                    replayed = model(x_te)[0].numpy()
            else:
                ea_tr = transform_edge_attr(tr_s["edge_attr"], method, seed, split_code=1)
                ea_te = transform_edge_attr(te_s["edge_attr"], method, seed, split_code=3)
                model = ConditionalResidual(n_genes, torch.zeros(n_genes), ea_tr, n_lr, use_graph=(method != "No-Graph"), width=32)
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                with torch.no_grad():
                    replayed = model(x_te, ei_te, ea_te)[0].numpy()
            with np.load(run_dir / "test_pred.npz", allow_pickle=False) as z:
                saved = z["X"]
            err = float(np.max(np.abs(replayed - saved)))
            assert err == 0.0, f"Replay mismatch {err} in {tag} {method} {seed}"
            max_err = max(max_err, err)
            checked += 1
    return {"tag": tag, "checked_runs": checked, "max_abs_replay_error": max_err}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    manifest = json.loads((EXP_DIR / "benchmark_manifest.json").read_text())
    tags = [b["tag"] for b in manifest["benchmarks"]]

    if not args.replay_only:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        all_runs = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(fit_single_tag, tag): tag for tag in tags}
            for fut in as_completed(futs):
                tag = futs[fut]
                rows = fut.result()
                all_runs.extend(rows)
                print(f"FIT COMPLETE: {tag} ({len(rows)} runs)", flush=True)
        assert len(all_runs) == len(tags) * len(LEARNED_METHODS) * len(SEEDS)
        (EXP_DIR / "all_fits_frozen.json").write_text(
            json.dumps({"status": "ALL_300_CHECKPOINTS_FROZEN", "n_runs": len(all_runs), "runs": all_runs}, indent=2) + "\n"
        )

    replay_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(replay_single_tag, tag): tag for tag in tags}
        for fut in as_completed(futs):
            r = fut.result()
            replay_rows.append(r)
            print(f"REPLAY VERIFIED: {r['tag']} runs={r['checked_runs']} max_err={r['max_abs_replay_error']}", flush=True)

    total_checked = sum(r["checked_runs"] for r in replay_rows)
    max_err_all = max(r["max_abs_replay_error"] for r in replay_rows)
    assert total_checked == 300 and max_err_all == 0.0
    (EXP_DIR / "replay_verification.json").write_text(
        json.dumps({"status": "PASS_ZERO_ERROR_REPLAY", "checked_runs": total_checked, "max_abs_error": max_err_all, "details": replay_rows}, indent=2)
        + "\n"
    )
    print(f"ALL {total_checked} RUNS REPLAYED IN INDEPENDENT PROCESSES WITH 0.0 ERROR!", flush=True)


if __name__ == "__main__":
    main()
