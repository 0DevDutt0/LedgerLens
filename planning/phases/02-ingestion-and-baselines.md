# Phase 02 — Safe ingestion and OCR baselines

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C2, C4, C6. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement minimal ingestion library (signature/MIME, size/pages/pixels/time, SHA-256, safe paths, original preservation, controlled parser errors), native PDF text/geometry, render/orientation/deskew/resize with coordinate transforms. Implement classifier with unknown abstention, CPU OCR and CUDA OCR if supported; deterministic extraction of headers/line items using canonical schemas. Evaluate baseline on fixed validation manifest (not final test). Implement scorer with explicit normalization/line alignment and missing/extra/invalid penalties; test against hand-calculated fixtures. Include field/line/amount/evidence metrics plus latency and resource measurements. Log route and provenance. Measure preprocessing impact before enabling transformations. Test malformed files, bounds, coordinate round trip, empty/text-only/scanned docs. Keep API out of scope here.

## Exit gate (mandatory unless explicitly optional)
Real native/CPU OCR inference on sample invoices; baseline metrics from actual validation runs, documented scoring and test cases; safe ingestion tests pass. GPU OCR benchmark or documented unsupported/deferred result; no pretend CUDA.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/02.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
