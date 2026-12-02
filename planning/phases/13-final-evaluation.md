# Phase 13 — Frozen held-out benchmark and error analysis

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C3, C4, C5. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Freeze candidate, prompts, model/config/policy/threshold, manifests and scorer BEFORE opening final test; record hashes. Run held-out real/synthetic separately, extraction/line/evidence metrics when labels exist, financial scenarios/duplicates/allocation/false clearance/coverage, risk calibration where applicable, robustness and controlled CUDA measurements. Compare predeclared baselines/fine-tuned/adaptive and selected ablations; uncertainty/paired comparisons when justified. Record actual outputs/CSV/JSON/logs/plots, hardware, exact commands, failures and limitations; do not tune on test. If failure requires model/threshold change, retire test as unbiased and procure new holdout before claim; reopen affected gates. Report no real-document generalization if no real holdout, not a fabricated claim. Publish negative results honestly.

## Exit gate (mandatory unless explicitly optional)
Frozen revisions and actual final test artifacts, reproducible scorer/plots, benchmark report with separate synthetic/real results, uncertainty and caveats; predeclared critical release thresholds satisfied or BLOCKED/re-scoped with user approval and re-evaluation. No test leakage.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/13.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
