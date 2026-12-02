# Phase 10 — API, job worker and reliability

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C1, C2, C3, C6. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Implement versioned FastAPI endpoints for uploads, jobs, docs/invoices, PO/GR imports, reconcile/review, policy/model/benchmark metadata, exports/audit and health. Typed schemas, bounded pagination/filtering, error codes, request IDs, authorization, local trust boundary. Persistent worker lease/ownership, recoverable bounded retries/backoff, timeout/cancel, stale recovery, idempotency and graceful shutdown; one bounded GPU worker, no inference in handlers. Integrate actual extraction/finance/risk paths. Secure paths, parser resource limits, safe rendering, strict CORS/local binding, no privileged model tools/telemetry, redacted logs; document retention/deletion and isolation. Structured metrics, recover from worker/DB/model/OOM/timeouts. TDD/integration test upload→evidence→review→export, crash/restart, malicious inputs, unauthorized operations and concurrency. Do not expose services publicly.

## Exit gate (mandatory unless explicitly optional)
Actual API/worker integration and recovery evidence, local health/status, security regression tests, real persistence and no duplicate side effects. CPU and GPU path behavior tested where supported; no critical unresolved failures.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/10.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
