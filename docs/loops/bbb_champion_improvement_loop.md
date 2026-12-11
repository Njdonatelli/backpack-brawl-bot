# Backpack Brawl Bot Champion Improvement Loop

**Adapted from:** Loop Library [#023 The self-improving champion loop](https://signals.forwardfuture.com/loop-library/loops/self-improving-champion-loop/) (with failure triage from [#004 The production error sweep](https://signals.forwardfuture.com/loop-library/loops/production-error-sweep/)).

## Loop Prompt

> Improve the active Backpack Brawl Bot hero (`enoch` or `ronan`) in bounded cycles without overfitting the simulator. Start from the current champion (`data/optimized_strategies.json`) and baseline (`runs/latest_digest.json`, `data/live_calibration_feedback.json`). Each cycle: (1) run 2 live ranked holdout matches (`bbb run --live --max-matches 2 --reassess-every-matches 2`), (2) autopsy only failed buys, unknown offers, or bad packs from those logs/previews and fix one root cause with `pytest`, `ruff`, and `architecture_audit` green, then (3) run offline tuning (`colab_tuning_sync.py` or `periodic_improve.ps1 -Mode Local`) plus `ev_calibration` and promote only regression-free wins confirmed on fresh live holdouts. Stop on clean holdout win, no progress across 2 cycles, or blocker. Ask before git push, schedule edits, or SMS/email flags.

## Grounded Execution Sequence

1. **Preflight (Fresh State)**
   - Confirm the target device (`bbb doctor`, "Target device" line) is `device` (`adb devices -l`), `BBB Live Feed` responds `200` on `http://127.0.0.1:8766/live`, and `run_architecture_and_data_audit().healthy` is `True`.
   - Record current incumbent metrics from `data/optimized_strategies.json`, `data/live_calibration_feedback.json`, and `runs/latest_digest.json`.

2. **Stage 1 — Live Holdout Burst (Ground Truth)**
   - Run 2 supervised ranked matches with JPEG previews and zero external alerts:
     ```powershell
     .\.venv\Scripts\bbb.exe run --live --hero <hero> --max-matches 2 --reassess-every-matches 2 --previews-dir runs/loop_previews_<stamp>
     ```

3. **Stage 2 — Targeted Image & Log Autopsy**
   - Summarize the new `runs/run_*.jsonl` via `build_reassessment_report`.
   - Inspect previews ONLY for turns with `unknown` shop slots, rich zero-buy turns, wasted storage turns, or dropped drags.
   - If an actionable execution/vision defect exists: patch one root cause, verify `pytest`, `ruff check --no-cache src/`, and `run_architecture_and_data_audit().healthy`, then re-run Stage 1 before tuning weights.

4. **Stage 3 — Offline Tuning & EV Calibration (Working Set)**
   - Push updated bundle to Google Drive for Colab:
     ```powershell
     .\.venv\Scripts\python.exe scripts/colab_tuning_sync.py push --hero <hero> --rank <rank> --force
     ```
   - Execute `BBB_Offline_Tuning.ipynb` on Colab (`Runtime -> Run all`) and pull via `scripts/colab_tuning_sync.py pull --hero <hero> --rank <rank>`, **or** run local fallback:
     ```powershell
     powershell -NoProfile -ExecutionPolicy Bypass -File scripts/periodic_improve.ps1 -Mode Local -Hero <hero> -Rank <rank> -NMatches 24
     ```
   - Calibrate `BoardEvaluator` weights against empirical `runs/*.jsonl` win/loss cohorts (`solver/ev_calibration.py`).
   - Promote challenger strategy only if `should_promote_strategy` (`cand_wr >= prev_wr`) and all must-pass checks pass.

5. **Stage 4 — Holdout Confirmation**
   - Run a fresh 2-match live holdout burst on the promoted challenger and compare round win rate, max round, and zero-buy/storage waste against the recorded incumbent.

## Terminal States & Guardrails

- **SUCCESS:** Promoted challenger beats or holds live holdout metrics with clean execution and all must-pass checks green.
- **CLEAN_NOOP:** Live execution is clean and challenger does not beat incumbent; keep champion and stop.
- **NO_PROGRESS:** Two consecutive cycles produce no live holdout improvement; stop and hand off remaining failure modes.
- **BLOCKED:** `DeviceSupervisor` exhausts recovery cap (2/hr), `architecture_audit` fails, or Drive/Colab sync errors; stop and report root cause.
- **APPROVAL_REQUIRED:** Ask Nick before `git push`, modifying Windows Scheduled Tasks, enabling `--milestone-sms` / `--round-email`, or spending paid credits.
