"""Export top SHAP-explained alerts, detected money-mule subgraphs, and metrics for the zero-install dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import load_dataset_from_config
from src.models import train_and_tune_xgboost
from src.rules import run_rule_engine_and_structural_stats


def temporal_gnn_metric_record(path: Path) -> dict | None:
    """Return dashboard-compatible three-seed metrics when M3 has been run."""
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    test = summary.get("seed_mean_std", {}).get("test", {})
    if "pr_auc" not in test:
        return None

    def mean(name: str) -> float:
        return float(test[name]["mean"])

    def std(name: str) -> float:
        return float(test[name]["std"])

    return {
        "model": "M3 (Temporal GNN)",
        "n_seeds": len(summary.get("seeds", [])),
        "pr_auc_mean": mean("pr_auc"), "pr_auc_std": std("pr_auc"),
        "roc_auc_mean": mean("roc_auc"), "roc_auc_std": std("roc_auc"),
        "minority_f1_mean": mean("f1"), "minority_f1_std": std("f1"),
        "precision_mean": mean("precision"), "precision_std": std("precision"),
        "recall_mean": mean("recall"), "recall_std": std("recall"),
        "recall_at_0_1pct_mean": mean("recall_at_0_1pct"),
        "recall_at_0_1pct_std": std("recall_at_0_1pct"),
        "recall_at_1_0pct_mean": mean("recall_at_1_0pct"),
        "recall_at_1_0pct_std": std("recall_at_1_0pct"),
    }


def main() -> None:
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out = Path(cfg.get("output_dir", "results"))
    cache_path = Path((out / "feature_cache_path.txt").read_text(encoding="utf-8").strip())
    meta = json.loads((out / "feature_cache_metadata.json").read_text(encoding="utf-8"))
    groups = meta["feature_groups"]

    print(f"Loading feature cache: {cache_path}", flush=True)
    data = pd.read_parquet(cache_path)
    m2_groups = ["G1", "G2", "G3", "G4"] + (["G5"] if groups.get("G5") else []) + ["G6"]
    cols = [c for g in m2_groups for c in groups[g]]

    train_mask = data.split.to_numpy() == "train"
    val_mask = data.split.to_numpy() == "val"
    test_mask = data.split.to_numpy() == "test"

    y_all = data.label.to_numpy(dtype=np.int8)
    y_train_full = y_all[train_mask]
    y_val = y_all[val_mask]

    npos = int(y_train_full.sum())
    nneg = int(len(y_train_full) - npos)
    neg_keep = min(nneg, 20 * npos)

    seed = int(cfg.get("seeds", [42])[0])
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train_full == 1)
    neg_idx = np.flatnonzero(y_train_full == 0)
    sampled_neg = np.sort(rng.choice(neg_idx, size=neg_keep, replace=False)) if neg_keep < len(neg_idx) else neg_idx
    selected = np.sort(np.concatenate([pos_idx, sampled_neg]))
    y_sample = y_train_full[selected]

    weight = np.ones(len(selected), dtype=np.float32)
    weight[y_sample == 0] = nneg / max(1, len(sampled_neg))

    X_train_all = data.loc[train_mask, cols].astype(np.float32, copy=False)
    X_val = data.loc[val_mask, cols].astype(np.float32, copy=False)
    X_test = data.loc[test_mask, cols].astype(np.float32, copy=False)

    print("Training M2 (seed=42) for alert explanations...", flush=True)
    xcfg = cfg.get("models", {}).get("xgboost", {})
    model, params, threshold = train_and_tune_xgboost(
        X_train_all.iloc[selected],
        y_sample,
        X_val,
        y_val,
        cfg_xgb=xcfg,
        seed=seed,
        sample_weight=weight,
        full_train_class_counts=(npos, nneg),
    )
    test_prob = model.predict_proba(X_test)[:, 1]

    # Top 25 highest-scoring test alerts
    top_n = 25
    top_local_idx = np.argsort(-test_prob)[:top_n]
    X_sub = X_test.iloc[top_local_idx]
    test_tx_ids = data.loc[test_mask, "tx_id"].to_numpy()[top_local_idx]

    import shap  # type: ignore

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sub)
    if isinstance(sv, list):
        sv = sv[-1]
    shap_matrix = np.asarray(sv)

    print("Loading raw window transactions and rule subgraphs...", flush=True)
    df, _ = load_dataset_from_config(cfg, mode="sample")
    rules_df, exported = run_rule_engine_and_structural_stats(
        df,
        cfg.get("rules", {}),
        max_exported_cycles=5000,
        max_exported_chains=5000,
        include_reasons=True,
    )

    df_by_tx = df.set_index("tx_id")
    rules_by_tx = rules_df.set_index(df["tx_id"])

    alerts = []
    for i, local_pos in enumerate(top_local_idx):
        tx_id = int(test_tx_ids[i])
        row = df_by_tx.loc[tx_id]
        r_row = rules_by_tx.loc[tx_id]
        vals = shap_matrix[i]
        top_k = np.argsort(-np.abs(vals))[:6]
        drivers = [
            {
                "feature": cols[j],
                "value": float(X_sub.iloc[i, j]),
                "shap": float(vals[j]),
            }
            for j in top_k
        ]
        alerts.append(
            {
                "rank": i + 1,
                "tx_id": tx_id,
                "timestamp": str(row["timestamp"]),
                "sender_id": str(row["sender_id"]),
                "receiver_id": str(row["receiver_id"]),
                "amount_paid": float(row["amount_paid"]),
                "payment_format": str(row["payment_format"]),
                "label": int(row["label"]),
                "m2_prob": round(float(test_prob[local_pos]), 6),
                "threshold": round(float(threshold), 6),
                "rules_hit": str(r_row["rule_reason"]) if r_row["rule_reason"] else "NONE",
                "drivers": drivers,
            }
        )

    # Pick diverse multi-hop cycle and layering chain examples (preferring confirmed positives and 3-6+ hops)
    def pick_diverse(items: list[dict], limit: int = 8) -> list[dict]:
        enriched = []
        seen_paths: set[str] = set()
        for item in items:
            path = str(item.get("accounts", ""))
            if not path or path in seen_paths:
                continue
            seen_paths.add(path)
            lbl = int(df_by_tx.loc[int(item["tx_id"]), "label"])
            enriched.append({**item, "label": lbl})
        enriched.sort(key=lambda c: (c["label"], int(c.get("hop_count", 0))), reverse=True)
        # Prefer one representative per (label, hop_count) first for diversity, then fill remaining slots
        chosen: list[dict] = []
        seen_buckets: set[tuple[int, int]] = set()
        for c in enriched:
            bucket = (c["label"], int(c.get("hop_count", 0)))
            if bucket not in seen_buckets:
                chosen.append(c)
                seen_buckets.add(bucket)
            if len(chosen) >= limit:
                return chosen
        chosen_ids = {c["tx_id"] for c in chosen}
        for c in enriched:
            if c["tx_id"] not in chosen_ids:
                chosen.append(c)
                if len(chosen) >= limit:
                    break
        return chosen

    cycles = pick_diverse(exported.get("cycles", []), limit=8)
    chains = pick_diverse(exported.get("chains", []), limit=8)

    metrics_df = pd.read_csv(out / "metrics.csv")
    model_metrics = metrics_df.to_dict(orient="records")
    temporal_metric = temporal_gnn_metric_record(out / "temporal_gnn_metrics.json")
    if temporal_metric is not None:
        model_metrics = [row for row in model_metrics if row.get("model") != temporal_metric["model"]]
        model_metrics.append(temporal_metric)
    rules_test_df = pd.read_csv(out / "rules_metrics_test.csv")

    ablation_inc = (
        pd.read_csv(out / "ablation_incremental.csv").to_dict(orient="records")
        if (out / "ablation_incremental.csv").exists()
        else []
    )
    ablation_loo = (
        pd.read_csv(out / "ablation.csv").to_dict(orient="records")
        if (out / "ablation.csv").exists()
        else []
    )
    bootstrap_ci = (
        pd.read_csv(out / "bootstrap_ci.csv").to_dict(orient="records")
        if (out / "bootstrap_ci.csv").exists()
        else []
    )
    comm_flagged = []
    comm_summary = {}
    if (out / "communities_flagged.csv").exists():
        cf_df = pd.read_csv(out / "communities_flagged.csv")
        if not cf_df.empty:
            flagged_df = cf_df[cf_df["flagged"].astype(int) == 1].copy()
            flagged_df = flagged_df.sort_values(
                ["flagged_test_transactions", "tx_count", "community_id"],
                ascending=[False, False, True],
            )
            comm_flagged = flagged_df.head(30).to_dict(orient="records")
            comm_summary = {
                "num_communities_evaluated": int(len(cf_df)),
                "num_flagged_communities": int(flagged_df.shape[0]),
                "metrics_note": "Aggregate transaction precision/recall are not included in this community export.",
            }
    if (out / "community_flagging_summary.json").exists():
        comm_summary.update(json.loads((out / "community_flagging_summary.json").read_text(encoding="utf-8")))

    payload = {
        "summary": {
            "window": f"{cfg['data']['time_window']['start_day']} to {cfg['data']['time_window']['end_day']}",
            "total_rows": int(meta["rows"]),
            "test_rows": int(test_mask.sum()),
            "test_positives": int(y_all[test_mask].sum()),
            "m2_threshold": round(float(threshold), 6),
            "m2_val_pr_auc": round(float(params["val_pr_auc"]), 6),
        },
        "model_metrics": model_metrics,
        "rule_metrics_test": rules_test_df.to_dict(orient="records"),
        "ablation_incremental": ablation_inc,
        "ablation_loo": ablation_loo,
        "bootstrap_ci": bootstrap_ci,
        "community_flagging_summary": comm_summary,
        "communities_flagged": comm_flagged,
        "top_alerts": alerts,
        "networks": {
            "cycles": cycles,
            "chains": chains,
        },
    }

    (out / "demo_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "demo_data.js").write_text(
        "window.DEMO_DATA = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"Wrote {out / 'demo_data.json'} and {out / 'demo_data.js'} ({len(alerts)} alerts, {len(cycles)} cycles, {len(chains)} chains).")


if __name__ == "__main__":
    main()
