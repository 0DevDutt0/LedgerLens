# Phase 08 — Risk calibration and measured optimization

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C2, C3, C4, C5. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement deterministic hard gating first. Build risk features (OCR quality, evidence/schema, model agreement, missing fields, arithmetic, matching ambiguity, document quality). If adequate labeled validation/calibration data, train small risk classifier, choose calibration/threshold outside test; report ECE/Brier, reliability, risk-coverage, false clearance among accepted/all, coverage/review. Otherwise documented conservative rule-only fallback; no invented confidence. Hard violation cannot be overridden. Profile actual CUDA OCR/VLM and compare fixed/adaptive, BF16/quantized when supported, token/resolution, batch vs serial and optional compile/attention. Record synchronized timing, repeated comparable runs, cold/warm, p50/p95, throughput, RAM/VRAM and thermal/power context. Prioritize few high-value experiments; optional optimizations only with justification. Preserve headroom/one GPU worker/OOM path. Test risk gates and profiler correctness.

## Exit gate (mandatory unless explicitly optional)
Measured dev risk/coverage or justified deterministic fallback; actual CUDA measurements and resource limits; selected optimization evidence or negative result; hard gates enforced; no final test access.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/08.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
