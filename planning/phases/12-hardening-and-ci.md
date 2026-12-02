# Phase 12 — Integrated security, reliability and CI

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C3, C4, C6, C7. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Review threat model against implementation; fix validated defects in signatures/limits/traversal/SQL/XSS/CSRF as applicable, prompt injection, model supply chain, authorization, logging, deletion and concurrent abuse. Test worker restart, DB interruption, OOM/timeouts, malformed and oversized files, duplicate exports and interrupted training recovery. Ensure offline execution after setup (no external telemetry). Run full CPU unit/property/PG integration/security/E2E, dataset/scorer/ML smoke and available GPU smoke separately. Configure efficient GitHub Actions for lint/type/tests/migrations/frontend build/selected E2E/secret and dependency audit; no expensive GPU CI. Use actual local outputs; no claimed passing remote CI unless observed. Verify lockfiles, fresh setup, ignored private assets and resource limits. Independent targeted review where possible; don't weaken tests.

## Exit gate (mandatory unless explicitly optional)
Fresh critical regression and security logs, reproducible setup and CI workflow validation, no known unresolved critical supported-workflow defects. Record unrun remote CI honestly; fix or block mandatory failures.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/12.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
