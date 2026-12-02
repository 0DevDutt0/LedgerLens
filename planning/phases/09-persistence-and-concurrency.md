# Phase 09 — Database and financial transaction safety

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C2, C3, C6. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement SQLAlchemy/PostgreSQL schema and Alembic migrations for documents/pages/extraction/evidence/jobs, suppliers/invoices/POs/GRs/lines, allocations, policies/models/calibration, discrepancies/reviews, exports/audit. Use PK/FK, unique/check constraints, decimal precision, UTC, indexes and controlled storage references. Atomic state transitions and lock/transaction strategy for reserve/release/finalize, cumulative allocations, duplicate exports and retries. Implement recoverable idempotent export ledger, safe CSV formula escaping, append-oriented audit (not tamper-proof). Run real PostgreSQL parallel integration tests (two invoices competing for same receipt; duplicate concurrent export; retry/crash/re-review); verify no over-allocation/duplicate and rollback/recovery. Use fresh migration test and restart persistence; SQLite not evidence for PG locks.

## Exit gate (mandatory unless explicitly optional)
Migrations and real PostgreSQL test logs including concurrency/rollback/idempotency; critical financial invariants still pass. Persistent audit/provenance and safe export. Mandatory gate must not pass on mocks or SQLite.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/09.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
