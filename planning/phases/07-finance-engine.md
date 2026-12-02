# Phase 07 — Deterministic financial rules and reconciliation

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C2, C3. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement pure domain policies and Decimal arithmetic, explicit currency/precision/rounding/tolerance/tax/discount/charge conventions; unknown conventions review. Validated structured PO/GR import. Three-way exact supplier/PO/currency/SKU matching, partial and multiple receipts, cumulative invoicing, allocation reserve/release/finalize semantics, duplicate hash/identifier/composite/suspected matches. Fuzzy candidates review only. Define states and legal transitions, machine-readable discrepancy reasons, evidence/policy provenance and reviewer correction contract. Handle retries/re-review without double counting and unsupported split/unit scenarios by hold/review. No AI decides financial correctness. TDD with hand-calculated examples and Hypothesis (boundaries, partials, multiple invoices, currency, duplicate, missing evidence, rounding, idempotency). Keep DB transaction proof for phase 09; don't imply unit tests establish concurrency.

## Exit gate (mandatory unless explicitly optional)
All deterministic financial invariants pass; reproducible scenario fixtures for valid and invalid transactions, no automatic clearance on hard violations, exact Decimal outputs; explicit transition and allocation contracts for persistence.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/07.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
