# Mandatory handoff before /clear
1. Finish current atomic task or record exact interrupted task. Do not leave uncontrolled subprocesses; record PID, log, checkpoint, resume command and ownership if authorized to continue a local job. Never duplicate an active training run.
2. Run phase gate commands and relevant prior regression tests; save actual commands, exit codes, timestamp, output/log paths and artifact hashes/IDs when relevant. Redact secrets/private data. Use `planning/receipts/NN.md` (template below); full logs may live under ignored `artifacts/`. A fresh checkout must have enough instructions to reproduce them; publish only safe measured summaries. Missing execution = NOT_RUN, not PASS.
3. Save approved plan and decisions. Record git status, branch/worktree, diff/commit and migration/config changes. Do not commit or merge without authorization; if dirty, record exact state and leave it intact. Do not push. If worktree isolated, ensure user knows where to resume or approve integration before advancing.
4. Update `planning/STATE.md`: status, active phase, completed gates, receipt, checkpoint, next exact action, unresolved blockers, running jobs. PASS alone advances to next numbered phase; a partial/blocked phase stays active. If an earlier gate regresses, reopen that gate or record dependency repair and rerun affected gates. Final PASS => COMPLETE, no next phase.
5. Brief user: phase/status, evidence paths, actual results, blockers, next command. User may run `/clear` after checking handoff. Never clear automatically.

## Receipt template
```
# Phase NN — PASS | PARTIAL | BLOCKED
Date/environment:
Plan / branch / worktree / commit or diff:
Deliverables (paths):
Gate checks: check | command | exit code | evidence path | PASS/FAIL/NOT_RUN
Regression checks:
Data/model/config revisions (if relevant):
Optional deferrals and reason:
Mandatory blockers / known limitations:
Running jobs / checkpoint / resume command:
Next exact action:
```
No invented passing evidence. A documented blocker is not a pass for a mandatory capability. Phase acceptance is distinct from overall release. Use compact status, not conversation transcripts.
