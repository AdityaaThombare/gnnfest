"""Evaluation metrics, ablation tables, PR curves, SHAP explanations, and report generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import derive_account_labels

logger = logging.getLogger(__name__)


def recall_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> float:
    """Compute recall within the top `frac` fraction of ranked scores."""
    n = len(y_true)
    pos = int((y_true == 1).sum())
    if n == 0 or pos == 0:
        return 0.0
    k = max(1, int(np.ceil(frac * n)))
    order = np.argsort(-y_prob, kind="mergesort")[:k]
    hits = int((y_true[order] == 1).sum())
    return float(hits / pos)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    top_k_fractions: List[float] | None = None,
) -> Dict[str, float]:
    """Compute minority-class F1, precision, recall, PR-AUC, ROC-AUC, and recall@top-k."""
    if top_k_fractions is None:
        top_k_fractions = [0.001, 0.01]

    y_pred = (y_prob >= threshold).astype(np.int8)
    has_both = len(np.unique(y_true)) >= 2

    metrics: Dict[str, float] = {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else 0.0,
        "threshold": float(threshold),
        "predicted_positives": float(y_pred.sum()),
    }
    for frac in top_k_fractions:
        pct_str = f"{frac * 100:.1f}pct".replace(".", "_")
        metrics[f"recall_at_{pct_str}"] = recall_at_top_k(y_true, y_prob, frac)
    return metrics


def compute_account_level_metrics(
    test_df: pd.DataFrame,
    test_prob: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Secondary account-level evaluation using max tx probability touching each account."""
    acc_labels = derive_account_labels(test_df)
    if acc_labels.empty:
        return {"num_accounts": 0, "illicit_accounts": 0}

    s_df = pd.DataFrame({"account_id": test_df["sender_id"].to_numpy(), "prob": test_prob})
    r_df = pd.DataFrame({"account_id": test_df["receiver_id"].to_numpy(), "prob": test_prob})
    acc_prob = (
        pd.concat([s_df, r_df], ignore_index=True)
        .groupby("account_id", as_index=False)["prob"]
        .max()
    )
    merged = acc_labels.merge(acc_prob, on="account_id", how="left").fillna({"prob": 0.0})
    y_true = merged["is_illicit"].to_numpy()
    y_prob = merged["prob"].to_numpy()
    m = compute_classification_metrics(y_true, y_prob, threshold, top_k_fractions=[0.01])
    m["num_accounts"] = float(len(merged))
    m["illicit_accounts"] = float(y_true.sum())
    return m


def aggregate_seed_metrics(per_seed_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Aggregate per-seed metrics into mean and std per model/variant."""
    raw = pd.DataFrame(per_seed_records)
    if raw.empty:
        return raw

    metric_cols = [
        c
        for c in raw.columns
        if c not in ("model", "variant", "features", "seed", "effective_mode")
        and pd.api.types.is_numeric_dtype(raw[c])
    ]
    group_cols = [c for c in ("model", "variant", "features") if c in raw.columns]

    rows = []
    for key, grp in raw.groupby(group_cols, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, Any] = dict(zip(group_cols, key))
        row["n_seeds"] = int(len(grp))
        for mc in metric_cols:
            row[f"{mc}_mean"] = round(float(grp[mc].mean()), 6)
            row[f"{mc}_std"] = round(float(grp[mc].std(ddof=0)), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_pr_curves(
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    rule_points: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save Precision-Recall curves for M0, M1, M2 and rule operating points to PNG."""
    plt.figure(figsize=(8, 6))
    for name, prob in model_probs.items():
        if len(np.unique(y_test)) >= 2:
            prec, rec, _ = precision_recall_curve(y_test, prob)
            ap = average_precision_score(y_test, prob)
            plt.plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC={ap:.4f})")

    if not rule_points.empty:
        for _, r in rule_points.iterrows():
            plt.scatter(
                [r["recall"]],
                [r["precision"]],
                marker="x",
                s=70,
                label=f"Rule {r['rule']} (P={r['precision']:.2f}, R={r['recall']:.2f})",
            )

    baseline = float(y_test.mean()) if len(y_test) > 0 else 0.0
    plt.axhline(baseline, linestyle="--", color="gray", linewidth=1, label=f"Baseline ({baseline:.4f})")
    plt.xlabel("Recall (Minority Class)")
    plt.ylabel("Precision (Minority Class)")
    plt.title("Test-Set Precision-Recall Curves")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.legend(loc="best", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def explain_flagged_alerts(
    test_df: pd.DataFrame,
    test_rules_df: pd.DataFrame,
    X_test: pd.DataFrame,
    model: Any,
    test_prob: np.ndarray,
    threshold: float,
    num_alerts: int = 15,
) -> Tuple[pd.DataFrame, str]:
    """
    Generate per-alert explanations for a sample of flagged test transactions
    listing rules hit and top contributing features (SHAP if available, else gain importance).
    """
    flagged_idx = np.where(test_prob >= threshold)[0]
    if len(flagged_idx) == 0:
        # Fall back to top-scoring transactions if threshold yields 0
        flagged_idx = np.argsort(-test_prob)[: min(num_alerts, len(test_prob))]
    else:
        # Sort flagged by descending score and take up to num_alerts
        flagged_idx = flagged_idx[np.argsort(-test_prob[flagged_idx])][:num_alerts]

    X_sub = X_test.iloc[flagged_idx]
    feat_names = list(X_test.columns)

    method_used = "xgboost_feature_importance"
    shap_matrix: Optional[np.ndarray] = None
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sub)
        if isinstance(sv, list):
            sv = sv[-1]
        shap_matrix = np.asarray(sv)
        method_used = "shap.TreeExplainer"
    except Exception as exc:
        logger.info("SHAP explanation unavailable (%s); falling back to XGBoost importance.", exc)

    importances = getattr(model, "feature_importances_", np.ones(len(feat_names)))

    rows = []
    for local_i, row_pos in enumerate(flagged_idx):
        if shap_matrix is not None:
            vals = shap_matrix[local_i]
            top_k_idx = np.argsort(-np.abs(vals))[:5]
            top_feats_str = "; ".join(
                f"{feat_names[j]}={X_sub.iloc[local_i, j]:.3g} (shap={vals[j]:+.3f})"
                for j in top_k_idx
            )
        else:
            top_k_idx = np.argsort(-importances)[:5]
            top_feats_str = "; ".join(
                f"{feat_names[j]}={X_sub.iloc[local_i, j]:.3g} (imp={importances[j]:.3f})"
                for j in top_k_idx
            )

        reason = str(test_rules_df["rule_reason"].iloc[row_pos])
        rows.append(
            {
                "tx_id": int(test_df["tx_id"].iloc[row_pos]),
                "timestamp": str(test_df["timestamp"].iloc[row_pos]),
                "sender_id": str(test_df["sender_id"].iloc[row_pos]),
                "receiver_id": str(test_df["receiver_id"].iloc[row_pos]),
                "amount_paid": float(test_df["amount_paid"].iloc[row_pos]),
                "label": int(test_df["label"].iloc[row_pos]),
                "pattern_type": str(test_df["pattern_type"].iloc[row_pos]),
                "m2_prob": round(float(test_prob[row_pos]), 6),
                "rules_hit": reason if reason else "NONE",
                "top_features": top_feats_str,
            }
        )

    return pd.DataFrame(rows), method_used


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._\n"
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def write_markdown_report(
    out_path: Path,
    mode: str,
    split_stats: Dict[str, Any],
    runtimes: Dict[str, float],
    peak_mem_mb: float,
    g5_leakage_ok: bool,
    rule_metrics: pd.DataFrame,
    pattern_metrics: pd.DataFrame,
    comm_summary: Dict[str, Any],
    n_cycles: int,
    n_chains: int,
    metrics_agg: pd.DataFrame,
    ablation_agg: pd.DataFrame,
    account_agg: pd.DataFrame,
    m3_status: Dict[str, Any],
    alerts_df: pd.DataFrame,
    explain_method: str,
    snapshot_count: int,
) -> None:
    """Write an honest, reproducible markdown report summarizing all evidence."""
    lines: List[str] = []
    lines.append("# FT-04 Money-Mule / Layered Transaction Tester Report\n")
    lines.append(f"- **Run mode:** `{mode}`")
    lines.append(f"- **Peak memory (RSS):** `{peak_mem_mb:.1f} MB`")
    lines.append(f"- **Rolling past-only community snapshots (G5):** `{snapshot_count}` snapshots; leakage check passed = `{g5_leakage_ok}`")
    if not g5_leakage_ok:
        lines.append("  - G5 failed the leakage test and was excluded from M1/M2.")
    lines.append(f"- **Exported detected structures:** `{n_cycles}` cycles (`results/cycles.csv`), `{n_chains}` layering chains (`results/chains.csv`)\n")

    lines.append("## 1. Data Split & Runtime Summary\n")
    split_rows = [
        {"split": k, **v} for k, v in split_stats.items()
    ]
    lines.append(_df_to_md(pd.DataFrame(split_rows)))
    rt_rows = [{"stage": k, "runtime_sec": round(v, 3)} for k, v in runtimes.items()]
    lines.append(_df_to_md(pd.DataFrame(rt_rows)))

    lines.append("## 2. Rule Engine Evaluation (Test Set, No ML)\n")
    lines.append(_df_to_md(rule_metrics))
    if not pattern_metrics.empty:
        lines.append("### Rule Recall by Laundering Pattern Type\n")
        lines.append(_df_to_md(pattern_metrics))
    else:
        lines.append("_No pattern-file breakdown available for this run._\n")

    lines.append("## 3. Community Flagging Evaluation (Step 3b)\n")
    if comm_summary:
        lines.append(_df_to_md(pd.DataFrame([comm_summary])))
    else:
        lines.append("_No multi-account communities evaluated._\n")

    lines.append("## 4. Model Comparison (Test Set, Mean ± Std over 3 Seeds)\n")
    lines.append(_df_to_md(metrics_agg))

    lines.append("## 5. Feature Group Ablation (Test Set, Mean ± Std over 3 Seeds)\n")
    lines.append(_df_to_md(ablation_agg))

    lines.append("## 6. Secondary Account-Level Evaluation (Test Set)\n")
    lines.append(_df_to_md(account_agg))

    lines.append("## 7. Optional M3 (IBM Multi-GNN) Status\n")
    lines.append(f"- **Available:** `{m3_status.get('available', False)}`")
    lines.append(f"- **Note:** {m3_status.get('reason', 'Not attempted')}\n")

    lines.append(f"## 8. Sample Flagged Alerts ({explain_method})\n")
    lines.append(_df_to_md(alerts_df.head(10)))

    lines.append("## 9. Honest Findings, Assumptions & Limitations\n")
    # Derive honest bullet points directly from observed numbers
    m0_row = metrics_agg[metrics_agg["model"] == "M0"]
    m1_row = metrics_agg[metrics_agg["model"] == "M1"]
    m2_row = metrics_agg[metrics_agg["model"] == "M2"]
    if not m0_row.empty and not m1_row.empty and not m2_row.empty:
        m0_ap = float(m0_row["pr_auc_mean"].iloc[0])
        m1_ap = float(m1_row["pr_auc_mean"].iloc[0])
        m2_ap = float(m2_row["pr_auc_mean"].iloc[0])
        lines.append(f"- **M0 -> M1 PR-AUC:** `{m0_ap:.4f}` -> `{m1_ap:.4f}` (delta `{m1_ap - m0_ap:+.4f}`).")
        lines.append(f"- **M1 -> M2 (+G6 propagated risk) PR-AUC:** `{m1_ap:.4f}` -> `{m2_ap:.4f}` (delta `{m2_ap - m1_ap:+.4f}`).")
    if not ablation_agg.empty and "delta_pr_auc_vs_M2" in ablation_agg.columns:
        for _, r in ablation_agg.iterrows():
            if str(r["variant"]).startswith("M2_minus_"):
                d_ap = float(r["delta_pr_auc_vs_M2"])
                lines.append(
                    f"- **Ablation `{r['variant']}`:** PR-AUC delta vs M2 = `{d_ap:+.4f}` "
                    f"({'removing this group hurt performance, so it helped M2' if d_ap < -1e-4 else 'removing this group did not hurt or slightly improved PR-AUC'})."
                )
    lines.append("- **Assumptions & Limitations:**")
    lines.append("  - IBM AML HI-Small is synthetic transaction data; simulated laundering motifs may differ from real-world bank flows.")
    lines.append("  - Account-level labels are derived strictly within the evaluation split from transaction endpoints (`Is Laundering == 1`).")
    lines.append("  - Hyperparameters and decision thresholds (maximizing minority-class F1) were tuned on the validation split.")
    lines.append("  - Cycle search is bounded to `max_length` (default 4) and `window_hours` (default 24h) for scalability; longer or slower cycles are not detected by G4/CYCLE.")
    lines.append("  - Rolling G5 communities assign `'none'` (`size=0`, `density=0`) to accounts before the first snapshot boundary or unseen in prior snapshots.")
    lines.append("  - Cycle complexity: $O(1)$ fast-path when $\\deg^+(v)=0$ or $\\deg^-(u)=0$, $O(\\min(|N^+(v)|,|N^-(u)|))$ for 3-cycles, and meet-in-the-middle bounded by `max_visited=2000` for 4-cycles.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
