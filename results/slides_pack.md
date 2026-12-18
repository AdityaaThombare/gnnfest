# FT-04 AML Tester — Presentation Draft

This draft reflects the currently checked-in results and the current dashboard behavior. Items listed as pending below should not be presented as completed results.

## Current Results (Synthetic HI-Small Data)

Evaluation window: Sep 3–10, 2022. Chronological 60/20/20 split. Test split: 641,622 transactions, 826 positive labels (0.1287%). Metrics below are the recorded three-seed means; the table does not include confidence intervals.

| Model | Feature groups | Test PR-AUC | Test ROC-AUC | Precision | Recall | Recall@1% |
|---|---|---:|---:|---:|---:|---:|
| M0 | G1 | 0.0491 | 0.9250 | 9.54% | 22.76% | 40.40% |
| M1 | G1–G5 | 0.2593 | 0.9679 | 27.10% | 32.73% | 58.64% |
| M2 | G1–G6 | 0.2596 | 0.9634 | 27.99% | 31.28% | 59.40% |
| M3 Temporal GNN (G1 + G2) | Temporal account graph + past-only history | 0.1344 ± 0.0294 | 0.9570 ± 0.0043 | 23.98% | 17.72% | 40.40% |
| M3 Temporal GNN + G3/G4/G5 | Temporal graph + rules, cycles, and past-only communities | 0.2255 ± 0.0360 | 0.9680 ± 0.0041 | 31.75% | 26.92% | 55.61% |

The M0→M1 comparison shows about a 5.3× PR-AUC increase on this synthetic test split. M2's PR-AUC is effectively unchanged from M1; do not claim a meaningful gain from G6 risk propagation.

M3 represents accounts as nodes and transfers as directed time-stamped edges, scores events from prior-hour account memory, and updates memory only after scoring each hour. Adding G3/G4/G5 to its edge inputs raised validation PR-AUC from the G2 baseline's ~0.208 to 0.258 ± 0.035; the selected model's held-out test PR-AUC was 0.2255 ± 0.0360 across three seeds. It improves on the earlier G2-only M3, but remains below M1/M2. These are seed-to-seed standard deviations, not confidence intervals, and the evaluation remains synthetic.

Standalone rules: `ANY_RULE` precision 0.23%, recall 16.83%; `CYCLE` precision 9.09%, recall 5.69%. The test base rate is 0.1287%. These are benchmark results on synthetic labels, not real-world AML performance.

## What Is Ready to Show

- Dashboard benchmark and recorded model metrics.
- Temporal GNN benchmark and interactive top-score graph-context view (seed 42 case scores; multi-seed mean ± SD metrics).
- Ranked alert queue with an investigation workspace: uncalibrated M2 score vs. validation threshold, rule-derived account path, SHAP feature drivers, and browser-session-only demo dispositions.
- Cycle/layering view with a graph, hop-by-hop replay, transaction table, and case-report/CSV export controls. Export files still need a final browser download check before the team relies on them live.
- Browser sandbox with circular-flow, layering-chain, and mule-hub presets, editable transfers, rule alerts, and propagated risk. It runs rules and propagation only; the trained XGBoost model is not run in the sandbox.
- Synthetic-data and offline-evaluation disclaimers are visible in the dashboard.

The Flagged Communities tab now shows 18 flagged community IDs from a 15,616-community past-only export. Aggregate community transaction precision/recall were not included in that export, so do not claim community-level performance from this table.

## Current FT-04 Coverage and Remaining Work

| Brief capability / deliverable | Current state |
|---|---|
| Transaction graph construction | Implemented in pipeline; dashboard case view is available |
| Community detection | Rolling past-only community flags are shown in the dashboard (18 flagged IDs); aggregate transaction precision/recall are not exported |
| Suspicious-account identification | Account-history and model-ranked alert views available; a production investigator workflow is out of scope |
| Circular transaction detection | Rule implemented; cycle view available; standalone `cycles.csv` export pending/unverified |
| Multi-hop transaction analysis | Layering rule and chain view available; standalone `chains.csv` export pending/unverified |
| Risk propagation | Implemented; measured G6 uplift is negligible within seed variation |
| Investigation dashboard | Benchmark, alert, network replay, flagged community examples, and rules-only sandbox views available |
| Ablation analysis and result figures | Pending; do not include ablation or figure claims |
| Bootstrap confidence intervals | Pending; do not report confidence intervals |
| Full-training vs. downsampling comparison | Pending for this presentation status; leave out the comparison |
| GNN | Temporal account-memory model with past-only G2/G3/G4/G5 inputs evaluated across 3 seeds; test PR-AUC 0.2255 ± 0.0360, below M1/M2 |
| Real-data validation | Not done; all reported evaluation data is synthetic |
| Trained-model live detection | Not implemented; interactive sandbox uses rules and propagation only |
| Code review | Pending |

## Suggested Deck (7 Slides)

1. **FT-04 and the detection problem** — explain why suspicious money movement can be a multi-account pattern; introduce the network-level goal.
2. **Data and evaluation setup** — IBM AML HI-Small is synthetic; show the Sep 3–10 window, 3.21M rows, chronological split, and 0.1287% test base rate.
3. **System overview** — four rules, past-only feature groups, M0/M1/M2 XGBoost, and M3 temporal account GNN. Label the sandbox as rules-only.
4. **Model comparison** — show M0→M1 PR-AUC (0.0491→0.2593), G2-only M3 (0.1344 ± 0.0294), and G2+G3/G4/G5 M3 (0.2255 ± 0.0360). Explain that added past-only structural inputs improved M3, but it still did not beat M1/M2. Keep the synthetic-data caveat on the slide.
5. **What propagation added** — M2 PR-AUC 0.2596 vs M1 0.2593; explain that the difference is within seed variation and does not support a meaningful improvement claim.
6. **Dashboard walkthrough** — benchmark → ranked alert explanation → cycle replay → temporal GNN case view → custom sandbox transfer. Use case exports only if the browser download is verified on the demo computer.
7. **Limitations and next steps** — synthetic-only evaluation, GNN underperforms M1/M2, no live XGBoost scoring, community/export/ablation/CI artifacts pending, code review and rehearsal still to do.

## Three-Minute Demo Walkthrough

1. **Benchmark (45 sec):** Show the synthetic-data notice and M0/M1/M2 comparison. Say explicitly that M1 is the meaningful observed jump; G6 did not materially improve PR-AUC.
2. **Alert workspace (45 sec):** Open Alert Triage and inspect the first row. Compare the uncalibrated M2 score with its validation threshold, show its rule-derived account path and SHAP drivers, then mark it “Keep for review.” Say that the positive label is synthetic and the disposition is stored only in this browser session.
3. **Network view (40 sec):** Select the first closed cycle, reset replay, then play the five transfers. Point out the return to the origin and the large amount change between hops 3 and 4. Call this a synthetic test-data pattern, not proof of real laundering.
4. **Temporal GNN view (40 sec):** Select a high-scoring M3 test transfer and inspect the highlighted edge plus previous-account context. State the three-seed test mean (0.2255 ± 0.0360 PR-AUC), say it improves on G2-only M3 but remains below M1/M2, and label the benchmark synthetic.
5. **Sandbox (25 sec):** Load Circular Flow and point out the rule-alert and propagated-risk changes. State that this interaction does not invoke a trained model.

## Limitations to State Clearly

- HI-Small is an agent-based synthetic dataset; performance does not establish performance on real bank data.
- The interactive sandbox runs rules and hop-decayed propagation only. It is not a live trained-model detector.
- M3's G3/G4/G5 extension improved three-seed test PR-AUC over the earlier G2-only model, but remains below M1/M2 and does not justify replacing them.
- G6 did not show a meaningful PR-AUC improvement over M1 in the recorded three-seed evaluation.
- Ablation results, bootstrap confidence intervals, full-training comparison, and result figures are pending/unverified. Cycle and chain example exports exist in the current working tree; confirm browser downloads and source provenance before treating them as verified deliverables.
- The system is a hackathon evaluation prototype, not a production AML decision system.

## Likely Questions

- **Why did you add a GNN?** To test whether temporal account-to-account message passing adds value over hand-built features. Past-only G3/G4/G5 inputs improved the GNN over its G2-only baseline, but it did not beat M1/M2, so it remains an experimental comparator.
- **Why include G6 if it did not improve PR-AUC?** It was evaluated as a candidate feature group. The measured result is weak, so the presentation reports that honestly rather than claiming a lift.
- **How did you reduce leakage risk?** The reported split is chronological and feature construction is designed to use strictly earlier events. State only the leakage checks that have been run and reviewed by the team.
- **Does the demo score new transfers with XGBoost?** No. The interactive sandbox reruns browser-side rules and propagation. The ranked model alerts are precomputed evaluation results.
- **Can this detect real laundering?** That has not been established. The current evaluation uses synthetic data and requires real-data validation before any such claim.
