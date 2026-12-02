# Phase 04 — Training pipeline and smoke test

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C4, C5. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement reproducible SFT LoRA/QLoRA pipeline, canonical dataset adapter/collator, architecture-derived targets, target-only masking as applicable, seed/config, BF16/NF4 if supported, gradient checkpoint, metrics, checkpoints and resume. Start with small sample and conservative image token budget; verify loss semantics, trainable params and actual gradient/weight change. Run real CUDA forward/backward/update, save adapter/checkpoint, restore and infer. Measure peak allocated/reserved/device VRAM and RAM; estimate full training steps, time and disk from measured smoke; ask before full run. If blocked try smaller candidate/token budget and record diagnostic. No fake checkpoint or script-only success.

## Exit gate (mandatory unless explicitly optional)
Actual GPU smoke log, parameter-change evidence, saved/restored adapter, successful inference, peak memory and full-run estimate. Tests for labels/masking/collation/config/checkpoint. If no real training, remain BLOCKED.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/04.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
