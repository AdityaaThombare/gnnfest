# FT-04 AML Tester — Running Status Log

## 2026-12-17 15:42 IST — Initial Diagnosis & Setup
- **Previous Phase 1 run diagnosis:** `results/phase1_summary.log` showed `START run_phase1_ablations.py` at `2026-12-17 14:51:05` with no `END` line; `Start-Process` child processes were terminated when the sandboxed command session exited.
- **Fix applied:** Hardened `run_phase1_ablations.py` with explicit exception traceback logging and `3.0`-hour budget (`--budget-hours 3.0`), updated `results/run_phase1_all.ps1` with `PYTHONUNBUFFERED=1`, and launched via WMI `Win32_Process.Create` so it survives independently (`powershell` PID `18652`, `python` PID `26056`).
- **`.gitignore` updated:** Added `results/smoke_phase1/`, `results/test_probs_phase1/`, and `results/checkpoints_phase1/`.

## 2026-12-17 15:52 IST — Phase 1 (Running Detached), Phase 2 & Phase 3 Complete
- **Phase 1 (Detached, Actively Running — PID `18652` / `26056`):**
  - `run_phase1_ablations.py --budget-hours 3.0` is actively running (`M0 seed=42` completed in `75.3s`, `M0 seed=123` completed in `60.3s`; `375.7s` CPU used, `2.40 GB` RSS).
  - Will sequentially run `run_phase1_structures.py` and `run_phase1_figures.py` next, logging to `results/phase1_summary.log` and per-script logs.
- **Phase 2 (Complete):**
  - Created [dashboard/sandbox_engine.js](dashboard/sandbox_engine.js): pure-JS port of `src/rules.py` (`CYCLE`, `RAPID_PASS_THROUGH`, `FAN_IN_FAN_OUT_HUB`, `LAYERING_CHAIN`) + hop-decayed risk propagation (`decay=0.5`, `max_hops=3`) + 3 presets (`circular_flow`, `layering_chain`, `mule_hub`).
  - Updated [dashboard/index.html](dashboard/index.html): added prominent synthetic-data/label disclaimer banner, Ranked Alert Queue (Tab 2), one-click HTML/CSV Case Report export on Cycles & Layering Chains (Tab 3), Flagged Communities view (Tab 4), and browser-only Live Sandbox tab (Tab 5, stating *"Rules and propagation only; the trained XGBoost model is not used here."*).
  - Updated [export_demo_data.py](export_demo_data.py) to include `ablation_incremental`, `ablation_loo`, `bootstrap_ci`, `communities_flagged`, and `community_flagging_summary` when available.
  - Added [tests/test_sandbox_parity.py](tests/test_sandbox_parity.py) verifying 1-to-1 rule parity between `dashboard/sandbox_engine.js` (via Node.js) and `src/rules.py` across all 3 presets.
- **Phase 3 (Complete for docs/tests; awaiting Phase 1 outputs to populate final numbers in `slides_pack.md`):**
  - Updated [README.md](README.md): removed stale cache-path/ablation notes, added Phase 1 commands, dashboard/sandbox usage, full limitations list, cache provenance, and baseline commit `88207fa` (`2026-12-16`).
  - Created [results/slides_pack.md](results/slides_pack.md) with 1-page results table, figures list, FT-04 requirement coverage table, 9-slide outline, 3-minute demo script, limitations slide text, and Q&A.

## What to Run After Phase 1 Finishes
1. Check Phase 1 completion:
   ```powershell
   Get-Content results\phase1_summary.log
   ```
2. Refresh `results/demo_data.js` / `results/demo_data.json` with the new Phase 1 community-flagging, ablation, and bootstrap CI outputs:
   ```powershell
   .\.venv\Scripts\python.exe .\export_demo_data.py
   ```
3. Launch the offline dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -m http.server 8765
   # Visit http://localhost:8765/dashboard/index.html
   ```
4. Review changes before committing (do not commit without reviewing `git status`):
   ```powershell
   git status
   git diff --stat
   .\.venv\Scripts\python.exe -m pytest -v
   ```
