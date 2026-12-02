# Phase 06 — Grounding and adaptive extraction

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C2, C4, C5. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement source evidence association using native text/OCR geometry and only validated VLM localization; match raw and normalized values, preserve source page/coordinate mapping and multiple regions, refuse fabricated/ambiguous grounding. Critical evidence gate separate from confidence. Build transparent router native→OCR→VLM according to text/layout/quality/schema/evidence and resource budget; bounded fallback, record reason and trace. Score evidence page/box/text support if labels exist; compare fixed vs adaptive validation pipeline. Test missing/contradictory evidence, repeated amounts, rotated/multipage documents, wrong-page alignment and malformed output. Review unverified fields, never invent. Produce route/field provenance contracts for later UI.

## Exit gate (mandatory unless explicitly optional)
Actual extraction-to-evidence pipeline and verified provenance; tests for ambiguous, invalid and missing evidence pass; measured route/grounding validation results; fallback limits and error states documented.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/06.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
