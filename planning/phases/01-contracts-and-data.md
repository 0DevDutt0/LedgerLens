# Phase 01 — Canonical schemas and datasets

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C1, C2, C4. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement domain document/extraction/evidence schemas and annotation format (schema version, transforms, null semantics). Build reproducible dataset acquisition/checksum/conversion/validation scripts, source/license registry and manifests; no restricted redistribution. Generate deterministic fictional linked invoices/PO/GR with varied layouts, exact ground truth, valid/invalid scenarios (partial/multiple receipts/invoices, duplicate, overbilling, price/total/tax, missing reference/currency). Group split by template/vendor/family/transaction; exact and near-duplicate checks; separate training, validation, calibration and locked final test; separate real/synthetic, document pretraining contamination. Transform labels correctly for augmentation; ensure derivatives cannot cross splits. Keep final test sealed from development. Stream data and record counts/quality; no private documents in git. Implement TDD for schema, generator determinism, split integrity and annotation geometry.

## Exit gate (mandatory unless explicitly optional)
Reproducible generator and split manifests with seed/hash; dataset cards/licenses; passing schema/geometry/duplicate/leakage tests; final test frozen and access procedure recorded; usable licensed development data. No fabricated real-document data.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/01.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
