# Phase 14 — Final recruiter audit and handover

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C1, C3, C4, C6, C7. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Audit repository against gates and actual artifacts. Run documented clean/demo setup and critical regression; verify model/data licenses and no secrets/private data/weights in ordinary git. Produce concise README: problem, real demo/screens, measured results, architecture, financial scenario, fine-tuning/CUDA, quickstart/test/security/limitations; model card, data card, benchmark report, ADRs, threat model, troubleshooting and architecture diagrams. Provide real screenshots, thumbnail concept, 60–90s demo storyboard (actual recording only if exists) and technical walkthrough: valid invoice, evidence, partial receipt hold, correction, re-evaluation, audit and measured ML. Clearly label precomputed demo; no cloud, production, compliance, customer or CI claims without evidence. Prepare release summary and commands; no push/deploy without approval. Check that someone without GPU can run demo. Optional independent technical review, stronger model only if user authorizes.

## Exit gate (mandatory unless explicitly optional)
Every mandatory gate PASS with receipts, clean demo startup, actual benchmark/training evidence, truthful docs, critical regression and final audit; no unresolved critical issues. Final state COMPLETE only if all mandatory conditions met; otherwise BLOCKED/PARTIAL and exact remediation.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/14.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
