# FT-04 AML Tester — Slide Pack

## 1. One-Page Results Table

### Main Models & Standalone Rules (Sep 3–10, 2022 HI-Small, Test Split = 641,622 rows, 826 positives)
| System | PR-AUC (Mean ± SD) | ROC-AUC (Mean ± SD) | Minority F1 | Precision | Recall | Recall@0.1% | Recall@1% | Source File |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Rules (`ANY_RULE`)** | — | — | — | 0.23% (0.0023) | 16.83% (0.1683) | — | — | `results/rules_metrics_test.csv` |
| **Rule (`CYCLE`)** | — | — | — | 9.09% (70.6x lift) | 5.69% | — | — | `results/rules_metrics_test.csv` |
| **M0** (G1: 10 raw features) | 0.0491 ± 0.0049 | 0.9250 ± 0.0017 | 0.1339 | 9.54% | 22.76% | 7.06% | 40.40% | `results/metrics.csv` |
| **M1** (G1–G5: 61 features) | 0.2593 ± 0.0177 | 0.9679 ± 0.0031 | 0.2964 | 27.10% | 32.73% | 27.04% | 58.64% | `results/metrics.csv` |
| **M2** (G1–G6: 66 features) | 0.2596 ± 0.0195 | 0.9634 ± 0.0077 | 0.2930 | 27.99% | 31.28% | 27.20% | 59.40% | `results/metrics.csv` |

*(Incremental ablation, leave-one-group-out ablation, and 1,000-resample bootstrap 95% CIs will be populated from `results/ablation_incremental.csv`, `results/ablation.csv`, and `results/bootstrap_ci.csv` once the running Phase 1 background job completes.)*

---

## 2. Figures List (`results/figures/`)
- `results/figures/pr_curves.png` — Test-set Precision-Recall curves for M0, M1, and M2 overlaid with standalone rule operating points.
- `results/figures/ablation_bars.png` — Incremental feature group additions (`G1` → `G1..G6`) and leave-one-group-out ablations (`M2_minus_G2`..`M2_minus_G6`) with ±1 SD error bars.
- `results/figures/rule_precision_lift.png` — Standalone test-set precision (%) and lift over the `0.1287%` base rate for each rule.
- `results/figures/topk_recall.png` — Comparison of `Recall@0.1%` and `Recall@1%` (3-seed mean ± SD) across M0, M1, and M2.

---

## 3. FT-04 Requirement Coverage Table

| FT-04 Requirement | Status | Evidence |
|---|---|---|
| Transaction graph construction | **Done** | Directed temporal graph & collapsed weighted edges in `src/graph.py`, `src/rules.py` |
| Community detection | **Done** | Rolling past-only 6h Louvain snapshots (`31` snapshots, prefix-leakage verified) in `src/graph.py`, `run_phase1_structures.py` |
| Suspicious-account identification | **Done** | Past-only account history (G2), propagated account risk (G6), and community flagging (`communities_flagged.csv`) |
| Circular transaction detection | **Done** | Bounded past-only `CYCLE` rule + exported `results/cycles.csv` (`9.09%` test precision, `70.6x` lift) |
| Multi-hop analysis | **Done** | `LAYERING_CHAIN` (amount-tolerant multi-hop DP) + `results/chains.csv` + G3 chain depth |
| Risk propagation | **Done** | Label-free rule-seeded hop-decayed propagation (G6, `src/propagation.py`); honestly measured as no significant PR-AUC gain over M1 |
| Investigation dashboard | **Done** | Offline static `dashboard/index.html` with ranked alert queue, SHAP drivers, cycle/chain SVG + case report export, flagged communities, and JS Live Sandbox |
| End-to-end prototype with test data | **Done** | Evaluated on IBM AML HI-Small (`3.21M` rows Sep 3–10, 60/20/20 time split) + `pytest` unit/leakage/parity suite |
| Documented assumptions & limitations | **Done** | `README.md` Limitations section, `results/report.md`, and on-screen dashboard disclaimers |

---

## 4. Slide Deck Outline (9 Slides × 3 Bullets)

1. **Problem & Motivation (FT-04)**
   - Money-mule and layering networks disguise illicit flows across multi-hop transfers, hubs, and cycles.
   - Standalone threshold rules flood analysts (`59,415` test alerts for `139` positives = `0.23%` precision).
   - Goal: build an honest, strictly past-only tester pipeline measuring which graph signals actually help.
2. **Dataset & Strict Leakage-Free Protocol**
   - IBM AML HI-Small (synthetic), contiguous Sep 3–10, 2022 window (`3,207,867` rows, `0.1287%` test base rate).
   - Chronological 60/20/20 split with boundaries between distinct timestamps; no random split.
   - Every rule, history window, Louvain snapshot, and propagation hop uses strictly `ts < t` (verified by truncation tests).
3. **System Architecture (Rules + G1–G6 + XGBoost)**
   - 4 explainable rules (`CYCLE`, `RAPID_PASS_THROUGH`, `FAN_IN_FAN_OUT_HUB`, `LAYERING_CHAIN`).
   - 6 past-only feature groups: raw (`G1`), account history (`G2`), flow (`G3`), cycles (`G4`), rolling 6h Louvain (`G5`), rule-seeded propagation (`G6`).
   - XGBoost `M0` (`G1`), `M1` (`G1–G5`), `M2` (`G1–G6`) tuned on validation only across 3 seeds (`42, 123, 2024`).
4. **Standalone Rule Engine Results**
   - `ANY_RULE` captures `16.83%` recall at `0.23%` precision (`1.82x` lift).
   - `CYCLE` is the highest-precision single rule (`9.09%` precision, `70.6x` lift, `5.69%` recall).
   - Rules alone are noisy as a classifier, but provide strong structural features and propagation seeds.
5. **Model Progression: M0 → M1 → M2**
   - Adding past graph & temporal features (`M0` → `M1`) lifts test PR-AUC **5.3x** (`0.0491` → `0.2593`) and Recall@1% (`40.40%` → `58.64%`).
   - Adding label-free risk propagation (`M1` → `M2`) nudges Recall@1% (`58.64%` → `59.40%`) with `+0.0003` PR-AUC (within seed SD).
   - Top-1% ranked triage captures ~3/5 of test laundering while slashing review volume.
6. **Feature Ablation & Statistical Confidence**
   - Incremental additions (`G1` through `+G6`) and leave-one-group-out from `M2` (`results/ablation_bars.png`).
   - 1,000-resample test bootstrap 95% CIs (`results/bootstrap_ci.csv`) quantify uncertainty on `826` test positives.
   - Full-train vs. 20:1 downsampling comparison (`M1` validation PR-AUC `0.3134` full vs `0.2729` downsampled).
7. **Community Flagging & Detected Rings**
   - Rolling 6h past-only Louvain snapshots (`31` snapshots, prefix-leakage verified).
   - Exported `cycles.csv` and `chains.csv` with hop-by-hop accounts, amounts, and timestamps.
   - Flagged communities evaluated against test-split labels (`results/communities_flagged.csv`).
8. **Investigator Dashboard & Live Browser Sandbox**
   - Offline static dashboard (`dashboard/index.html`) with ranked alert queue, SHAP drivers, and one-click HTML/CSV case export.
   - Live Sandbox tab runs pure-JS `src/rules.py` port + hop-decayed propagation in the browser (3 presets + custom transfers).
   - Tested for 1-to-1 rule parity between JavaScript and Python (`tests/test_sandbox_parity.py`).
9. **Limitations & Honest Takeaways**
   - Synthetic IBM AML data, minute-level timestamps, ~62% pattern-file coverage, and no GNN.
   - `G6` propagation did not significantly improve PR-AUC over `M1` — reported transparently.
   - Reproducible, leakage-tested foundation ready for real-data validation.

---

## 5. 3-Minute Demo Script
1. **[0:00–0:45] Problem & Benchmark (Tab 1):** Open `http://localhost:8765/dashboard/index.html`. Point out the synthetic-data disclaimer banner, then compare `ANY_RULE` (`0.23%` precision) vs `M0` (`0.0491` PR-AUC) vs `M1`/`M2` (`0.259` PR-AUC, `59.4%` Recall@1%).
2. **[0:45–1:30] Alert Triage & SHAP (Tab 2):** Switch to **Ranked Alert Queue & SHAP**, click a top alert, and show both the triggered rule reason and the top SHAP drivers (e.g., past-only degree/pass-through/cycle features).
3. **[1:30–2:15] Ring Visualization & Case Export (Tab 3 & Tab 4):** Switch to **Cycles & Layering Chains**, inspect a multi-hop cycle SVG and hop table, click **Export Case Report (HTML)**, then briefly show **Flagged Communities**.
4. **[2:15–3:00] Live Sandbox (Tab 5):** Switch to **Live Sandbox**, note the *"Rules and propagation only; XGBoost is not used"* notice, load **Circular Flow**, add one more transfer linking `MULE_D -> MULE_E` or closing a loop, and highlight the `[NEW/CHANGED]` alert reason and updated propagated account risk.

---

## 6. Limitations Slide Text
- **Synthetic Data:** IBM AML HI-Small is agent-simulated; results do not guarantee real-world bank performance.
- **No GNN:** `M3` (IBM Multi-GNN) is not implemented (`torch` is unused by the main pipeline).
- **Negative / Null Result on G6:** Label-free risk propagation (`M2`) did not beat `M1` beyond 3-seed variance (`ΔPR-AUC = +0.0003` vs `SD = 0.0195`).
- **Data & Tuning Caveats:** Minute-level timestamp ties cannot see each other (`ts < t`); Sep 3–10 includes weekend days; `HI-Small_Patterns.txt` covers `61.99%` of positives; rules were initially explored on the whole window before validation-only tuning.
- **Prototype Scope:** Static offline dashboard on precomputed test data; Live Sandbox runs rules + propagation only.

---

## 7. Likely Judge Questions & Honest Answers
- **Q: Why didn't you use a GNN?**
  - *A:* We focused on verifiable, leakage-free tabular/graph features and baselines first. The optional IBM Multi-GNN probe has no dataset adapter implemented here, so we report `XGBoost` (`M0`/`M1`/`M2`) honestly with zero GNN claims.
- **Q: Why does G6 (risk propagation) show almost no gain over M1?**
  - *A:* `M1` already includes 36 past-only account history features (`G2`), rule/flow counts (`G3`), cycle flags (`G4`), and rolling Louvain communities (`G5`). Seeding propagation from noisy rule hits (`0.23%` precision) adds little signal beyond what `G2`–`G5` already capture.
- **Q: How do you guarantee there is no future data leakage?**
  - *A:* Chronological 60/20/20 split between distinct timestamps, strict `ts < t` flushing in rules/history/propagation, rolling 6h Louvain snapshots using only prior buckets, and an automated prefix-truncation `pytest` (`tests/test_leakage.py`) asserting identical features when future rows are removed.
- **Q: Why is precision ~28% even for M2?**
  - *A:* The test base rate is `0.1287%` (`826 / 641,622`). Achieving `28%` precision at `31%` recall represents ~217x lift over random and ~120x higher precision than standalone rules (`0.23%`).
- **Q: Is the Live Sandbox running XGBoost in the browser?**
  - *A:* No — it explicitly states on screen that it runs the JavaScript port of `src/rules.py` and hop-decayed propagation only (verified against Python in `tests/test_sandbox_parity.py`).
