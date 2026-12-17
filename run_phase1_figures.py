"""Phase 1e: Generate slide-ready figures in results/figures/."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def make_pr_curves(out_fig: Path, prob_dir: Path, rules_csv: Path) -> None:
    y_path = prob_dir / "y_test.npy"
    if not y_path.exists():
        print(f"[SKIP] pr_curves.png: {y_path} not found.", flush=True)
        return
    y_test = np.load(y_path)

    plt.figure(figsize=(8, 5.5))
    for model_name in ("M0", "M1", "M2"):
        p_files = sorted(prob_dir.glob(f"{model_name}_seed*_test_prob.npy"))
        if not p_files:
            continue
        mean_prob = np.mean([np.load(p) for p in p_files], axis=0)
        prec, rec, _ = precision_recall_curve(y_test, mean_prob)
        ap = average_precision_score(y_test, mean_prob)
        plt.plot(rec, prec, linewidth=2.2, label=f"{model_name} (3-seed mean prob, PR-AUC={ap:.4f})")

    if rules_csv.exists():
        rdf = pd.read_csv(rules_csv)
        for _, r in rdf.iterrows():
            plt.scatter(
                [r["recall"]],
                [r["precision"]],
                marker="X",
                s=80,
                label=f"Rule {r['rule']} (P={r['precision']:.3f}, R={r['recall']:.3f})",
            )

    base = float(y_test.mean())
    plt.axhline(base, linestyle="--", color="gray", linewidth=1, label=f"Base rate ({base:.4%})")
    plt.xlabel("Recall (Minority Class)")
    plt.ylabel("Precision (Minority Class)")
    plt.title("Test-Set Precision-Recall Curves (Sep 3-10 Window)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.legend(loc="upper right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_fig / "pr_curves.png", dpi=180)
    plt.close()


def make_ablation_bars(out_fig: Path, inc_csv: Path, loo_csv: Path) -> None:
    if not inc_csv.exists() or not loo_csv.exists():
        print("[SKIP] ablation_bars.png: ablation CSVs not found.", flush=True)
        return
    inc = pd.read_csv(inc_csv)
    loo = pd.read_csv(loo_csv)
    loo_only = loo[loo["variant"].str.startswith("M2_minus_")].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(inc["variant"], inc["pr_auc_mean"], yerr=inc["pr_auc_std"], capsize=4, color="#2563eb")
    axes[0].set_title("Incremental Feature Groups (PR-AUC, 3-seed mean +/- SD)")
    axes[0].set_ylabel("Test PR-AUC")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.3)

    m2_val = float(loo.loc[loo["variant"] == "M2", "pr_auc_mean"].iloc[0])
    axes[1].bar(loo_only["variant"], loo_only["pr_auc_mean"], yerr=loo_only["pr_auc_std"], capsize=4, color="#0d9488")
    axes[1].axhline(m2_val, linestyle="--", color="#dc2626", linewidth=1.5, label=f"Full M2 ({m2_val:.4f})")
    axes[1].set_title("Leave-One-Group-Out from M2 (PR-AUC)")
    axes[1].set_ylabel("Test PR-AUC")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_fig / "ablation_bars.png", dpi=180)
    plt.close()


def make_rule_precision_lift(out_fig: Path, rules_csv: Path) -> None:
    if not rules_csv.exists():
        print("[SKIP] rule_precision_lift.png: rules_metrics_test.csv not found.", flush=True)
        return
    rdf = pd.read_csv(rules_csv)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].barh(rdf["rule"], rdf["precision"] * 100.0, color="#0284c7")
    axes[0].set_xlabel("Precision (%)")
    axes[0].set_title("Standalone Rule Precision (Test)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(rdf["rule"], rdf["lift"], color="#d97706")
    axes[1].set_xlabel("Lift over Base Rate (x)")
    axes[1].set_title("Standalone Rule Lift (Test)")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_fig / "rule_precision_lift.png", dpi=180)
    plt.close()


def make_topk_recall(out_fig: Path, inc_csv: Path) -> None:
    if not inc_csv.exists():
        print("[SKIP] topk_recall.png: ablation_incremental.csv not found.", flush=True)
        return
    df = pd.read_csv(inc_csv)
    sub = df[df["variant"].isin(["M0", "M1", "M2"])].copy()
    if sub.empty:
        return

    x = np.arange(len(sub))
    w = 0.35
    plt.figure(figsize=(7.5, 5))
    plt.bar(
        x - w / 2,
        sub["recall_at_0_1pct_mean"] * 100.0,
        yerr=sub["recall_at_0_1pct_std"] * 100.0,
        width=w,
        capsize=4,
        label="Recall @ Top 0.1%",
        color="#4f46e5",
    )
    plt.bar(
        x + w / 2,
        sub["recall_at_1_0pct_mean"] * 100.0,
        yerr=sub["recall_at_1_0pct_std"] * 100.0,
        width=w,
        capsize=4,
        label="Recall @ Top 1.0%",
        color="#059669",
    )
    plt.xticks(x, sub["variant"])
    plt.ylabel("Recall (%)")
    plt.title("Top-K Ranked Recall on Test Split (3-seed mean +/- SD)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_fig / "topk_recall.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1e: Generate slide-ready figures")
    parser.add_argument("--smoke", action="store_true", help="Use smoke_phase1 inputs/outputs")
    args = parser.parse_args()

    out_dir = Path("results") / ("smoke_phase1" if args.smoke else "")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    prob_dir = out_dir / "test_probs_phase1"
    rules_csv = Path("results/rules_metrics_test.csv")

    print("============================================================", flush=True)
    print("PROTOCOL AUDIT (run_phase1_figures.py)", flush=True)
    print(f"  Smoke mode: {args.smoke}", flush=True)
    print(f"  Reading results from: {out_dir}", flush=True)
    print(f"  Writing figures to:   {fig_dir}", flush=True)
    print("============================================================", flush=True)

    make_pr_curves(fig_dir, prob_dir, rules_csv)
    make_ablation_bars(fig_dir, out_dir / "ablation_incremental.csv", out_dir / "ablation.csv")
    make_rule_precision_lift(fig_dir, rules_csv)
    make_topk_recall(fig_dir, out_dir / "ablation_incremental.csv")
    print(f"Figures written to {fig_dir}: {[p.name for p in sorted(fig_dir.glob('*.png'))]}", flush=True)


if __name__ == "__main__":
    main()
