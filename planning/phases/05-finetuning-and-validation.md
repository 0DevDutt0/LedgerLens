# Phase 05 — Full local adaptation and validation

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C4, C5. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Execute approved bounded local training from prior config/checkpoint, capture loss/LR/validation/steps, hardware and timing, checkpoint retention and resume. Compare base vs fine-tuned with same validation samples and documented decoding; evaluate unseen layouts, field/line/monetary accuracy and failure examples. Investigate overfitting/augmentation or modest hyperparameter change on validation only. Do not force positive result; retain best validated model, preserve actual trained adapter and negative result if not improved. Record model card draft, artifacts/hash, licenses, compute and environment. No test set access. Stop safely if thermal/OOM/interruption; record recovery. Do not rerun completed training unnecessarily.

## Exit gate (mandatory unless explicitly optional)
Completed real adaptation with parameter updates and recoverable adapter; reproducible command/config, training curves and validation comparisons; selection decision supported by measured evidence. No training evidence => BLOCKED, not a pass.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/05.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
