# Phase 00 — Feasibility and scope

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C1, C4, C5, C6. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Audit repo and actual environment; do not install everything. Write compact requirements, decisions, threat model and evaluation protocol. Verify `nvidia-smi`, Python/PyTorch CUDA tensor and BF16, architecture, storage/RAM; distinguish driver-reported CUDA from runtime. Check actual licenses/access and download sizes (FATURA, DocILE, SROIE, Qwen candidates), package compatibility and free alternatives. Estimate training, disk, cooling/power and resource budgets; user approval before large downloads. Establish supported English invoice and structured PO/GR use cases, explicit out-of-scope cases and synthetic/real claims. Set release thresholds with rationale and evidence requirements before final test. Plan concrete commands, test strategy, directory conventions and artifact paths. Approve scope with Superpowers before code. Create environment doctor script and dependency decision record; lock versions after verified install. If GPU setup requires user action, record exact steps and BLOCKED, no fake success.

## Exit gate (mandatory unless explicitly optional)
Doctor output including actual GPU op; compatibility and licensing report; approved scope and architecture; threat model; evaluation/threshold protocol and estimates. No unresolved feasibility blocker for the selected minimum model/data pipeline.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/00.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
