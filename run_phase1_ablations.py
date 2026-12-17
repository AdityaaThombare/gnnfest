"""Phase 1a/1b/1c: Incremental & leave-one-out ablations, bootstrap CIs, and no-downsampling comparison."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from src.evaluate import aggregate_seed_metrics, compute_classification_metrics, recall_at_top_k
from src.models import train_and_tune_xgboost


def print_protocol_audit(
    cache_path: Path,
    split_stats: Dict[str, Any],
    seeds: List[int],
    smoke: bool,
) -> None:
    print("============================================================", flush=True)
    print("PROTOCOL AUDIT (run_phase1_ablations.py)", flush=True)
    print(f"  Smoke mode: {smoke}", flush=True)
    print(f"  Cached features: {cache_path}", flush=True)
    print(f"  Seeds: {seeds}", flush=True)
    print("  Split policy: Chronological 60/20/20 (train/val/test), untouched val & test", flush=True)
    print("  Feature selection / HP tuning / F1 threshold: TRAIN + VALIDATION only", flush=True)
    print("  Test split usage: Final metric reporting & bootstrap CI only", flush=True)
    print("  Negative downsampling (20:1): TRAIN split only (with inverse-retention weights)", flush=True)
    print("  Bootstrap: 1,000 resamples on test split (seed=42) for PR-AUC & recall@1%", flush=True)
    for sp in ("train", "val", "test"):
        st = split_stats.get(sp, {})
        print(f"    {sp:5s}: rows={st.get('rows', '?')}, positives={st.get('positives', '?')}", flush=True)
    print("============================================================", flush=True)


def verify_split_guards(data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_arr = data["split"].to_numpy()
    train_mask = split_arr == "train"
    val_mask = split_arr == "val"
    test_mask = split_arr == "test"

    assert train_mask.any() and val_mask.any() and test_mask.any(), "All splits must be non-empty"
    assert not np.any(train_mask & val_mask), "Train and val must be disjoint"
    assert not np.any(train_mask & test_mask), "Train and test must be disjoint"
    assert not np.any(val_mask & test_mask), "Val and test must be disjoint"
    assert np.all(train_mask | val_mask | test_mask), "All rows must belong to train/val/test"

    # Chronological order check via tx_id
    if "tx_id" in data.columns:
        tr_max = int(data.loc[train_mask, "tx_id"].max())
        va_min = int(data.loc[val_mask, "tx_id"].min())
        va_max = int(data.loc[val_mask, "tx_id"].max())
        te_min = int(data.loc[test_mask, "tx_id"].min())
        assert tr_max < va_min and va_max < te_min, "Splits must be strictly chronological"

    return train_mask, val_mask, test_mask


def sample_train_negatives(
    y_train_full: np.ndarray, seed: int, neg_ratio: int = 20
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    npos = int((y_train_full == 1).sum())
    nneg = int((y_train_full == 0).sum())
    neg_keep = min(nneg, neg_ratio * npos)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train_full == 1)
    neg_idx = np.flatnonzero(y_train_full == 0)
    if neg_keep < len(neg_idx):
        sampled_neg = np.sort(rng.choice(neg_idx, size=neg_keep, replace=False))
    else:
        sampled_neg = neg_idx

    selected = np.sort(np.concatenate([pos_idx, sampled_neg]))
    y_sample = y_train_full[selected]
    weight = np.ones(len(selected), dtype=np.float32)
    weight[y_sample == 0] = nneg / max(1, len(sampled_neg))
    assert len(selected) <= len(y_train_full)
    assert int((y_sample == 1).sum()) == npos, "All training positives must be retained"
    return selected, y_sample, weight


def fit_and_eval_variant(
    data: pd.DataFrame,
    cols: List[str],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    y_train_full: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    xcfg: Dict[str, Any],
    seeds: List[int],
    variant_name: str,
    model_tag: str,
    features_label: str,
    downsample_ratio: int | None,
    ckpt_dir: Path,
    prob_dir: Path,
    prob_prefix: str,
) -> List[Dict[str, Any]]:
    ckpt_path = ckpt_dir / f"{prob_prefix}_{variant_name}.csv"
    if ckpt_path.exists():
        print(f"[SKIP] {prob_prefix}:{variant_name} already exists at {ckpt_path}", flush=True)
        return pd.read_csv(ckpt_path).to_dict(orient="records")

    X_train_all = data.loc[train_mask, cols].astype(np.float32, copy=False)
    X_val = data.loc[val_mask, cols].astype(np.float32, copy=False)
    X_test = data.loc[test_mask, cols].astype(np.float32, copy=False)

    npos = int((y_train_full == 1).sum())
    nneg = int(len(y_train_full) - npos)
    topk = [0.001, 0.01]
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        t0 = time.perf_counter()
        if downsample_ratio is not None:
            selected, y_tr, weight = sample_train_negatives(
                y_train_full, seed=seed, neg_ratio=downsample_ratio
            )
            X_tr = X_train_all.iloc[selected]
        else:
            y_tr = y_train_full
            weight = None
            X_tr = X_train_all

        # Protocol guard: train_and_tune_xgboost only ever receives X_tr, y_tr, X_val, y_val
        model, params, threshold = train_and_tune_xgboost(
            X_tr,
            y_tr,
            X_val,
            y_val,
            cfg_xgb=xcfg,
            seed=seed,
            sample_weight=weight,
            full_train_class_counts=(npos, nneg),
        )
        fit_sec = time.perf_counter() - t0
        test_prob = model.predict_proba(X_test)[:, 1]
        test_m = compute_classification_metrics(y_test, test_prob, threshold, top_k_fractions=topk)

        if variant_name in ("M0", "M1", "M2") and prob_prefix == "ds20":
            np.save(prob_dir / f"{variant_name}_seed{seed}_test_prob.npy", test_prob.astype(np.float32))

        rows.append(
            {
                "model": model_tag,
                "variant": variant_name,
                "features": features_label,
                "seed": seed,
                "train_rows": int(len(X_tr)),
                "train_positives": npos,
                "downsample_ratio": f"{downsample_ratio}:1" if downsample_ratio else "none",
                "val_pr_auc": float(params["val_pr_auc"]),
                "fit_seconds": round(fit_sec, 2),
                **test_m,
            }
        )
        print(
            f"  [{prob_prefix}] {variant_name} seed={seed} ({len(cols)} feats): "
            f"val_pr_auc={params['val_pr_auc']:.5f} | test_pr_auc={test_m['pr_auc']:.5f} | "
            f"r@1%={test_m['recall_at_1_0pct']:.4f} | r@0.1%={test_m['recall_at_0_1pct']:.4f} | "
            f"{fit_sec:.1f}s",
            flush=True,
        )
        del model, params, test_prob
        if downsample_ratio is not None:
            del X_tr, weight
        gc.collect()

    del X_train_all, X_val, X_test
    gc.collect()

    pd.DataFrame(rows).to_csv(ckpt_path, index=False)
    return rows


def compute_bootstrap_cis(
    y_test: np.ndarray,
    prob_dir: Path,
    seeds: List[int],
    n_resamples: int = 1000,
    boot_seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(boot_seed)
    n = len(y_test)
    rows: List[Dict[str, Any]] = []

    # Pre-generate resample indices so M0/M1/M2 are evaluated on identical bootstrap draws
    # Stratified by positive/negative class to avoid degenerate zero-positive draws
    pos_idx = np.flatnonzero(y_test == 1)
    neg_idx = np.flatnonzero(y_test == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    for model_name in ("M0", "M1", "M2"):
        probs = []
        for s in seeds:
            p_file = prob_dir / f"{model_name}_seed{s}_test_prob.npy"
            if p_file.exists():
                probs.append(np.load(p_file))
        if not probs:
            continue
        # Ensemble mean probability across the 3 seeds (plus seed 42 individually)
        mean_prob = np.mean(probs, axis=0)
        for label_name, prob_vec in [(f"{model_name}_3seed_mean", mean_prob), (f"{model_name}_seed{seeds[0]}", probs[0])]:
            ap_draws = np.empty(n_resamples, dtype=np.float64)
            r1_draws = np.empty(n_resamples, dtype=np.float64)
            for b in range(n_resamples):
                draw_pos = rng.choice(pos_idx, size=n_pos, replace=True)
                draw_neg = rng.choice(neg_idx, size=n_neg, replace=True)
                idx = np.concatenate([draw_pos, draw_neg])
                yt = y_test[idx]
                yp = prob_vec[idx]
                ap_draws[b] = average_precision_score(yt, yp)
                r1_draws[b] = recall_at_top_k(yt, yp, 0.01)

            rows.append(
                {
                    "model": label_name,
                    "n_resamples": n_resamples,
                    "test_rows": n,
                    "test_positives": n_pos,
                    "pr_auc_point": round(float(average_precision_score(y_test, prob_vec)), 6),
                    "pr_auc_ci95_low": round(float(np.percentile(ap_draws, 2.5)), 6),
                    "pr_auc_ci95_high": round(float(np.percentile(ap_draws, 97.5)), 6),
                    "recall_at_1pct_point": round(float(recall_at_top_k(y_test, prob_vec, 0.01)), 6),
                    "recall_at_1pct_ci95_low": round(float(np.percentile(r1_draws, 2.5)), 6),
                    "recall_at_1pct_ci95_high": round(float(np.percentile(r1_draws, 97.5)), 6),
                }
            )
            print(
                f"  [BOOTSTRAP] {label_name}: PR-AUC={rows[-1]['pr_auc_point']:.4f} "
                f"[{rows[-1]['pr_auc_ci95_low']:.4f}, {rows[-1]['pr_auc_ci95_high']:.4f}] | "
                f"R@1%={rows[-1]['recall_at_1pct_point']:.4f} "
                f"[{rows[-1]['recall_at_1pct_ci95_low']:.4f}, {rows[-1]['recall_at_1pct_ci95_high']:.4f}]",
                flush=True,
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 ablations, CIs, and downsampling comparison")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test on tiny subset")
    parser.add_argument("--budget-hours", type=float, default=3.0, help="Total time budget in hours")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out_dir = Path(cfg.get("output_dir", "results"))
    if args.smoke:
        out_dir = out_dir / "smoke_phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints_phase1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prob_dir = out_dir / "test_probs_phase1"
    prob_dir.mkdir(parents=True, exist_ok=True)

    cache_path = Path(Path("results/feature_cache_path.txt").read_text(encoding="utf-8").strip())
    meta = json.loads(Path("results/feature_cache_metadata.json").read_text(encoding="utf-8"))
    groups: Dict[str, List[str]] = meta["feature_groups"]
    seeds = [int(s) for s in cfg.get("seeds", [42, 123, 2024])]
    xcfg = dict(cfg.get("models", {}).get("xgboost", {}))

    data = pd.read_parquet(cache_path)
    if args.smoke:
        # Take balanced chronological subset from each split so smoke has positives in all 3 splits
        tr_df = data[data["split"] == "train"].iloc[:25000]
        va_df = data[data["split"] == "val"].iloc[:15000]
        te_df = data[data["split"] == "test"].iloc[:15000]
        data = pd.concat([tr_df, va_df, te_df], ignore_index=True)
        xcfg["n_estimators"] = 15
        xcfg["early_stopping_rounds"] = 5
        xcfg["param_grid"] = [xcfg["param_grid"][0]]
        n_boot = 50
    else:
        n_boot = 1000

    train_mask, val_mask, test_mask = verify_split_guards(data)
    y_all = data["label"].to_numpy(dtype=np.int8)
    y_train_full = y_all[train_mask]
    y_val = y_all[val_mask]
    y_test = y_all[test_mask]

    split_stats = {
        sp: {
            "rows": int((data["split"] == sp).sum()),
            "positives": int(data.loc[data["split"] == sp, "label"].sum()),
        }
        for sp in ("train", "val", "test")
    }
    print_protocol_audit(cache_path, split_stats, seeds, args.smoke)

    # Save y_test for figures script
    np.save(prob_dir / "y_test.npy", y_test)

    # --- PRIORITY 1: Incremental + Leave-One-Out Ablations (20:1 downsampling) ---
    print("\n--- STAGE 1: Incremental & Leave-One-Group-Out Ablations (20:1 downsampling) ---", flush=True)
    has_g5 = bool(groups.get("G5"))
    inc_specs = [
        ("M0", "M0", ["G1"]),
        ("Inc", "G1_G2", ["G1", "G2"]),
        ("Inc", "G1_G2_G3", ["G1", "G2", "G3"]),
        ("Inc", "G1_G2_G3_G4", ["G1", "G2", "G3", "G4"]),
    ]
    if has_g5:
        inc_specs.append(("M1", "M1", ["G1", "G2", "G3", "G4", "G5"]))
        m1_grps = ["G1", "G2", "G3", "G4", "G5"]
    else:
        m1_grps = ["G1", "G2", "G3", "G4"]
    m2_grps = m1_grps + ["G6"]
    inc_specs.append(("M2", "M2", m2_grps))

    loo_specs = [
        ("Ablation", "M2_minus_G2", [g for g in m2_grps if g != "G2"]),
        ("Ablation", "M2_minus_G3", [g for g in m2_grps if g != "G3"]),
        ("Ablation", "M2_minus_G4", [g for g in m2_grps if g != "G4"]),
    ]
    if has_g5:
        loo_specs.append(("Ablation", "M2_minus_G5", [g for g in m2_grps if g != "G5"]))
    # Note: M2_minus_G6 == M1, so we reuse M1 results in ablation.csv

    all_ds_records: List[Dict[str, Any]] = []
    for model_tag, var_name, grp_list in inc_specs + loo_specs:
        cols = [c for g in grp_list for c in groups[g]]
        recs = fit_and_eval_variant(
            data=data,
            cols=cols,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            y_train_full=y_train_full,
            y_val=y_val,
            y_test=y_test,
            xcfg=xcfg,
            seeds=seeds,
            variant_name=var_name,
            model_tag=model_tag,
            features_label="+".join(grp_list),
            downsample_ratio=20,
            ckpt_dir=ckpt_dir,
            prob_dir=prob_dir,
            prob_prefix="ds20",
        )
        all_ds_records.extend(recs)

    agg_all = aggregate_seed_metrics(all_ds_records)

    # Incremental table
    inc_names = [x[1] for x in inc_specs]
    inc_df = agg_all[agg_all["variant"].isin(inc_names)].copy()
    inc_df["order"] = inc_df["variant"].map({n: i for i, n in enumerate(inc_names)})
    inc_df = inc_df.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    inc_df["delta_pr_auc_vs_prev"] = inc_df["pr_auc_mean"].diff().round(6)
    inc_df["exceeds_prev_seed_sd"] = (
        inc_df["delta_pr_auc_vs_prev"].abs()
        > np.maximum(inc_df["pr_auc_std"], inc_df["pr_auc_std"].shift(1))
    )
    inc_df.to_csv(out_dir / "ablation_incremental.csv", index=False)

    # Leave-one-group-out table (M0, M1, M2, M2_minus_G2..G6)
    m1_copy = agg_all[agg_all["variant"] == "M1"].copy()
    m1_copy["model"] = "Ablation"
    m1_copy["variant"] = "M2_minus_G6"
    loo_names = ["M0", "M1", "M2", "M2_minus_G2", "M2_minus_G3", "M2_minus_G4"]
    if has_g5:
        loo_names.append("M2_minus_G5")
    loo_df = pd.concat(
        [agg_all[agg_all["variant"].isin(loo_names)], m1_copy], ignore_index=True
    )
    m2_ap = float(loo_df.loc[loo_df["variant"] == "M2", "pr_auc_mean"].iloc[0])
    m2_sd = float(loo_df.loc[loo_df["variant"] == "M2", "pr_auc_std"].iloc[0])
    loo_df["delta_pr_auc_vs_M2"] = (loo_df["pr_auc_mean"] - m2_ap).round(6)
    loo_df["exceeds_seed_spread"] = loo_df["delta_pr_auc_vs_M2"].abs() > np.maximum(
        loo_df["pr_auc_std"], m2_sd
    )
    loo_df.to_csv(out_dir / "ablation.csv", index=False)
    print(f"Saved {out_dir / 'ablation_incremental.csv'} and {out_dir / 'ablation.csv'}", flush=True)

    # --- PRIORITY 2: Bootstrap 95% CIs ---
    print("\n--- STAGE 2: Bootstrap 95% CIs (test set) ---", flush=True)
    boot_path = out_dir / "bootstrap_ci.csv"
    if boot_path.exists():
        print(f"[SKIP] {boot_path} already exists.", flush=True)
    else:
        boot_df = compute_bootstrap_cis(
            y_test=y_test, prob_dir=prob_dir, seeds=seeds, n_resamples=n_boot, boot_seed=42
        )
        boot_df.to_csv(boot_path, index=False)
        print(f"Saved {boot_path}", flush=True)

    # --- PRIORITY 5: No-downsampling M0/M1/M2 (last, budget-aware) ---
    print("\n--- STAGE 3 (Last): Full-Train (No Negative Downsampling) M0/M1/M2 ---", flush=True)
    # Reserve 2000s for structures + figures
    total_budget_sec = args.budget_hours * 3600.0
    reserved_sec = 60.0 if args.smoke else 2000.0
    full_records: List[Dict[str, Any]] = []
    for model_tag, var_name, grp_list in [("M0", "M0", ["G1"]), ("M1", "M1", m1_grps), ("M2", "M2", m2_grps)]:
        elapsed = time.perf_counter() - t_start
        remaining = total_budget_sec - reserved_sec - elapsed
        if remaining < 30.0 and not args.smoke:
            print(
                f"[BUDGET STOP] Stopping before full-train {var_name}; remaining={remaining:.1f}s.",
                flush=True,
            )
            break
        cols = [c for g in grp_list for c in groups[g]]
        recs = fit_and_eval_variant(
            data=data,
            cols=cols,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            y_train_full=y_train_full,
            y_val=y_val,
            y_test=y_test,
            xcfg=xcfg,
            seeds=seeds,
            variant_name=var_name,
            model_tag=model_tag,
            features_label="+".join(grp_list),
            downsample_ratio=None,
            ckpt_dir=ckpt_dir,
            prob_dir=prob_dir,
            prob_prefix="full",
        )
        full_records.extend(recs)

    if full_records:
        full_agg = aggregate_seed_metrics(full_records)
        full_agg.to_csv(out_dir / "metrics_full_train.csv", index=False)

        ds_m = agg_all[agg_all["variant"].isin(["M0", "M1", "M2"])][
            ["model", "pr_auc_mean", "pr_auc_std", "recall_at_1_0pct_mean", "f1_mean"]
        ].copy()
        ds_m["training"] = "downsampled_20_to_1"
        fl_m = full_agg[
            ["model", "pr_auc_mean", "pr_auc_std", "recall_at_1_0pct_mean", "f1_mean"]
        ].copy()
        fl_m["training"] = "full_train_no_downsample"
        cmp_df = pd.concat([ds_m, fl_m], ignore_index=True).sort_values(["model", "training"])
        cmp_df.to_csv(out_dir / "downsampling_comparison.csv", index=False)
        print(f"Saved {out_dir / 'metrics_full_train.csv'} and {out_dir / 'downsampling_comparison.csv'}", flush=True)

    print(f"\nrun_phase1_ablations.py completed in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    import sys
    import traceback

    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(1)
