"""Evaluate XGBoost (M1/M2) + Temporal GNN (M3) ensemble strictly on seed 42."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.evaluate import compute_classification_metrics
from src.models import pick_best_f1_threshold, train_and_tune_xgboost


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p.astype(np.float64), eps, 1.0 - eps))


def _norm_rank(p: np.ndarray) -> np.ndarray:
    return rankdata(p, method="average") / float(len(p))


def _eval_pair(
    name: str,
    y_val: np.ndarray,
    y_test: np.ndarray,
    pv_xgb: np.ndarray,
    pt_xgb: np.ndarray,
    pv_gnn: np.ndarray,
    pt_gnn: np.ndarray,
    topk: list[float],
) -> list[dict]:
    rows = []
    weights = np.linspace(0.0, 1.0, 21)

    # 1. Probability blend
    best_w, best_ap = 0.5, -1.0
    for w in weights:
        ap = float(average_precision_score(y_val, w * pv_xgb + (1.0 - w) * pv_gnn))
        if ap > best_ap:
            best_ap, best_w = ap, float(w)
    val_blend = best_w * pv_xgb + (1.0 - best_w) * pv_gnn
    test_blend = best_w * pt_xgb + (1.0 - best_w) * pt_gnn
    thr, _ = pick_best_f1_threshold(y_val, val_blend)
    tm = compute_classification_metrics(y_test, test_blend, thr, top_k_fractions=topk)
    rows.append({"model": f"{name} (prob blend)", "w_xgb": round(best_w, 2), "val_pr_auc": best_ap, "threshold": thr, **tm})

    # 2. Log-odds (logit) blend
    lv_x, lt_x = _safe_logit(pv_xgb), _safe_logit(pt_xgb)
    lv_g, lt_g = _safe_logit(pv_gnn), _safe_logit(pt_gnn)
    best_w, best_ap = 0.5, -1.0
    for w in weights:
        ap = float(average_precision_score(y_val, expit(w * lv_x + (1.0 - w) * lv_g)))
        if ap > best_ap:
            best_ap, best_w = ap, float(w)
    val_blend = expit(best_w * lv_x + (1.0 - best_w) * lv_g)
    test_blend = expit(best_w * lt_x + (1.0 - best_w) * lt_g)
    thr, _ = pick_best_f1_threshold(y_val, val_blend)
    tm = compute_classification_metrics(y_test, test_blend, thr, top_k_fractions=topk)
    rows.append({"model": f"{name} (logit blend)", "w_xgb": round(best_w, 2), "val_pr_auc": best_ap, "threshold": thr, **tm})

    # 3. Percentile rank blend
    rv_x, rt_x = _norm_rank(pv_xgb), _norm_rank(pt_xgb)
    rv_g, rt_g = _norm_rank(pv_gnn), _norm_rank(pt_gnn)
    best_w, best_ap = 0.5, -1.0
    for w in weights:
        ap = float(average_precision_score(y_val, w * rv_x + (1.0 - w) * rv_g))
        if ap > best_ap:
            best_ap, best_w = ap, float(w)
    val_blend = best_w * rv_x + (1.0 - best_w) * rv_g
    test_blend = best_w * rt_x + (1.0 - best_w) * rt_g
    thr, _ = pick_best_f1_threshold(y_val, val_blend)
    tm = compute_classification_metrics(y_test, test_blend, thr, top_k_fractions=topk)
    rows.append({"model": f"{name} (rank blend)", "w_xgb": round(best_w, 2), "val_pr_auc": best_ap, "threshold": thr, **tm})

    return rows


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out = Path(cfg.get("output_dir", "results"))
    cache_path = Path((out / "feature_cache_path.txt").read_text(encoding="utf-8").strip())
    meta = json.loads((out / "feature_cache_metadata.json").read_text(encoding="utf-8"))
    gnn_meta = json.loads((out / "temporal_gnn_metrics.json").read_text(encoding="utf-8"))

    seed = int(gnn_meta.get("prediction_seed", 42))
    print(f"Using matched seed={seed} (from temporal_gnn_metrics.json)", flush=True)

    print(f"Loading cache: {cache_path}", flush=True)
    data = pd.read_parquet(cache_path)
    gnn_df = pd.read_csv(out / "temporal_gnn_predictions.csv")

    groups = meta["feature_groups"]
    train_mask = data.split.to_numpy() == "train"
    val_mask = data.split.to_numpy() == "val"
    test_mask = data.split.to_numpy() == "test"

    # Strict alignment check on tx_id, split, and label
    gnn_val = gnn_df[gnn_df.split == "val"].sort_values("tx_id")
    gnn_test = gnn_df[gnn_df.split == "test"].sort_values("tx_id")
    cache_val_ids = data.loc[val_mask, "tx_id"].to_numpy()
    cache_test_ids = data.loc[test_mask, "tx_id"].to_numpy()
    assert np.array_equal(cache_val_ids, gnn_val.tx_id.to_numpy()), "val tx_id mismatch!"
    assert np.array_equal(cache_test_ids, gnn_test.tx_id.to_numpy()), "test tx_id mismatch!"

    y_train_full = data.loc[train_mask, "label"].to_numpy(dtype=np.int8)
    y_val = data.loc[val_mask, "label"].to_numpy(dtype=np.int8)
    y_test = data.loc[test_mask, "label"].to_numpy(dtype=np.int8)
    assert np.array_equal(y_val, gnn_val.label.to_numpy(dtype=np.int8)), "val label mismatch!"
    assert np.array_equal(y_test, gnn_test.label.to_numpy(dtype=np.int8)), "test label mismatch!"
    print("Alignment check PASSED (exact tx_id + split + label match on val & test).", flush=True)

    pv_gnn = gnn_val.temporal_gnn_score.to_numpy(dtype=np.float64)
    pt_gnn = gnn_test.temporal_gnn_score.to_numpy(dtype=np.float64)

    # Train-only 20:1 negative downsampling (identical to train_cached_models.py)
    npos = int(y_train_full.sum())
    nneg = int(len(y_train_full) - npos)
    neg_keep = min(nneg, 20 * npos)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train_full == 1)
    neg_idx = np.flatnonzero(y_train_full == 0)
    sampled_neg = np.sort(rng.choice(neg_idx, size=neg_keep, replace=False)) if neg_keep < len(neg_idx) else neg_idx
    selected = np.sort(np.concatenate([pos_idx, sampled_neg]))
    y_sample = y_train_full[selected]
    weight = np.ones(len(selected), dtype=np.float32)
    weight[y_sample == 0] = nneg / max(1, len(sampled_neg))

    xcfg = cfg.get("models", {}).get("xgboost", {})
    topk = [0.001, 0.01]

    m1_groups = ["G1", "G2", "G3", "G4"] + (["G5"] if groups.get("G5") else [])
    model_cols = {
        "M1": [c for g in m1_groups for c in groups[g]],
        "M2": [c for g in (m1_groups + ["G6"]) for c in groups[g]],
    }

    preds = {}
    records = []

    # Standalone M3 (seed 42)
    thr_g, _ = pick_best_f1_threshold(y_val, pv_gnn)
    val_ap_g = float(average_precision_score(y_val, pv_gnn))
    tm_g = compute_classification_metrics(y_test, pt_gnn, thr_g, top_k_fractions=topk)
    records.append({"model": f"M3_TemporalGNN (seed {seed})", "w_xgb": 0.0, "val_pr_auc": val_ap_g, "threshold": thr_g, **tm_g})

    for mname, cols in model_cols.items():
        print(f"Training {mname} (seed={seed}, {len(cols)} features)...", flush=True)
        X_tr = data.loc[train_mask, cols].astype(np.float32, copy=False).iloc[selected]
        X_va = data.loc[val_mask, cols].astype(np.float32, copy=False)
        X_te = data.loc[test_mask, cols].astype(np.float32, copy=False)
        model, params, thr = train_and_tune_xgboost(
            X_tr, y_sample, X_va, y_val, cfg_xgb=xcfg, seed=seed,
            sample_weight=weight, full_train_class_counts=(npos, nneg),
        )
        pv = model.predict_proba(X_va)[:, 1].astype(np.float64)
        pt = model.predict_proba(X_te)[:, 1].astype(np.float64)
        preds[mname] = (pv, pt)
        tm = compute_classification_metrics(y_test, pt, thr, top_k_fractions=topk)
        records.append({"model": f"{mname}_XGBoost (seed {seed})", "w_xgb": 1.0, "val_pr_auc": float(params["val_pr_auc"]), "threshold": thr, **tm})
        print(f"  {mname} seed={seed}: val PR-AUC={params['val_pr_auc']:.6f}; test PR-AUC={tm['pr_auc']:.6f}; test ROC-AUC={tm['roc_auc']:.6f}", flush=True)

    # Pairwise ensembles: M1 + M3, M2 + M3
    for mname in ("M1", "M2"):
        pv_x, pt_x = preds[mname]
        records.extend(_eval_pair(f"{mname}+M3", y_val, y_test, pv_x, pt_x, pv_gnn, pt_gnn, topk))

    res_df = pd.DataFrame(records)
    res_df.to_csv(out / "ensemble_m2_m3_metrics.csv", index=False)

    # Find best single and best ensemble by val_pr_auc
    single_df = res_df[res_df.model.str.contains("XGBoost|TemporalGNN")]
    ens_df = res_df[~res_df.model.str.contains("XGBoost|TemporalGNN")]
    best_single = single_df.sort_values("val_pr_auc", ascending=False).iloc[0].to_dict()
    best_ens = ens_df.sort_values("val_pr_auc", ascending=False).iloc[0].to_dict()

    summary = {
        "seed": seed,
        "protocol": "Exact tx_id/split/label alignment; blend weight w and F1 threshold selected strictly on validation PR-AUC/F1; evaluated once on test.",
        "best_single_by_val": best_single,
        "best_ensemble_by_val": best_ens,
        "delta_test_pr_auc": float(best_ens["pr_auc"] - best_single["pr_auc"]),
        "delta_test_roc_auc": float(best_ens["roc_auc"] - best_single["roc_auc"]),
        "delta_test_recall_at_1pct": float(best_ens["recall_at_1_0pct"] - best_single["recall_at_1_0pct"]),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "ensemble_m2_m3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cols_show = ["model", "w_xgb", "val_pr_auc", "pr_auc", "roc_auc", "precision", "recall", "f1", "recall_at_0_1pct", "recall_at_1_0pct"]
    print("\n=== SEED 42 ENSEMBLE COMPARISON (WEIGHTS TUNED ON VAL ONLY) ===")
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nBest single (val): {best_single['model']} -> test PR-AUC={best_single['pr_auc']:.6f}, ROC-AUC={best_single['roc_auc']:.6f}")
    print(f"Best ensemble (val): {best_ens['model']} (w_xgb={best_ens['w_xgb']}) -> test PR-AUC={best_ens['pr_auc']:.6f}, ROC-AUC={best_ens['roc_auc']:.6f}")
    print(f"Delta test PR-AUC={summary['delta_test_pr_auc']:+.6f}, ROC-AUC={summary['delta_test_roc_auc']:+.6f}, Recall@1%={summary['delta_test_recall_at_1pct']:+.6f}")
    print(f"Elapsed: {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
