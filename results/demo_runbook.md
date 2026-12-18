# FT-04 Judge Demo Runbook

## Demo objective

Show how the prototype turns a transaction pattern into an investigator lead that can be inspected hop by hop. State up front that the evaluation uses synthetic IBM AML HI-Small data; the dashboard is an offline prototype, not a live bank detector.

## Before presenting

1. Start the local dashboard server from the repository root: `python -m http.server 8765`.
2. Open `http://localhost:8765/dashboard/index.html` and confirm the synthetic-data notice is visible.
3. Open **03 · Network cases**. Keep **Closed Cycles (CYCLE)** and case **#1: 5 hops** selected.
4. Press **Reset**. Confirm the caption says `Ready: 5 transfers`.
5. Press **Export Case Report (HTML)** and **Export Hops (CSV)** once if the demo computer's downloads are enabled. Check that the files open and contain trigger TX `3025476`, five hop rows, and the synthetic-data notice. If downloads are unavailable, skip this optional action and continue with the visible path table.
6. Do one full replay before the judges arrive; reset to step 0 before starting the talk.

## Three-minute talk track

### 0:00–0:30 — Set expectations

“This prototype explores how graph patterns and transaction history can help prioritize AML reviews. These results use synthetic IBM AML HI-Small data. A dataset label is a benchmark label, not a real-world finding.”

Point to the data notice and benchmark headline. Say that M1's graph and account-history features improve PR-AUC over M0 on this test split, while adding G6 did not create a meaningful further gain.

### 0:30–1:10 — Inspect a ranked alert

Open **02 · Alert triage**. Select the first alert and describe its uncalibrated M2 score relative to the validation threshold, the rule-derived account path, and the top SHAP drivers. Point out that the positive label is a synthetic benchmark annotation. Mark **Keep for review** to demonstrate the investigator handoff, then use **Clear decision** before the next rehearsal. Dispositions are stored in the browser tab session only; there is no backend case system.

### 1:10–2:15 — Replay a cycle

Open **03 · Network cases** and keep the first five-hop closed cycle selected. Start at step zero, then press **Play flow**. Explain that the highlighted edge and table row move together. The flow goes through five transfers and returns to its starting account. The jump from about $485 to about $36,053 is a pattern worth investigating; the graph alone does not establish why it happened.

At the end, point out the replay-complete caption. If time permits, export the HTML case report or hop CSV and show the hop timestamps and amounts.

### 2:15–3:00 — Demonstrate the sandbox and close

Open **05 · Sandbox**, load the circular-flow preset, and show how a changed transfer set affects rule alerts and propagated risk. Explicitly say this is browser-side rules and propagation; the trained XGBoost model is not scoring new sandbox transfers.

Close with: “The prototype demonstrates an explainable, graph-aware investigation workflow on synthetic data. The next validation steps are stronger uncertainty and ablation analysis, full-data comparison, and eventual validation on appropriate real-world data.”

## Recovery cues

- **Replay starts mid-flow:** press **Reset** and continue.
- **No network case is available:** skip the graph replay and use the sandbox circular-flow preset; state that the precomputed network export is unavailable in this copy.
- **Export does not download:** do not troubleshoot during the talk. Use the on-screen table.
- **Browser/server issue:** use the screenshots or backup recording once prepared; keep the same synthetic-data qualification in narration.

## Claims to avoid

- Do not describe synthetic positive labels as real confirmed laundering.
- Do not claim that the sandbox invokes XGBoost or performs live bank monitoring.
- Do not claim G6 improves the result materially over M1.
- Do not imply results transfer to real financial institutions without validation.
