# Current state (update in place; keep concise)
Active phase: 01 (contracts-and-data) — PARTIAL. Phase 02 has NOT started.
Status: 00 PASS (receipt: planning/receipts/00.md). 01 PARTIAL (receipt: planning/receipts/01.md). All phase 01 work is complete except one freeze check: the read-back of the sealed locked test's seed commitment and index hash, which the user must approve.
Completed gates: 00
Checkpoint: the phases 00–01 checkpoint is pushed to origin/main (see `git log -1`). The commit authorization and the origin URL were both confirmed by the user's 2026-12-03 push request.
Superpowers: enabled via `/plugin` on 2026-12-03. Phase 00 and phase 01 ran with it disabled; they were executed manually from the cached SKILL.md files.
Phase 01 design: docs/superpowers/specs/2026-12-03-ledgerlens-phase-01-design.md (APPROVED 2026-12-03)
Phase 01 plan: docs/superpowers/plans/2026-12-03-ledgerlens-phase-01-plan.md (approved; executed inline)
Phase 01 evidence: 167 tests pass across phase 00 and phase 01 (artifacts/phase01/pytest-precommit.txt, exit 0); phase 00 doctor PASS; dev validation passed (1,553 documents); FATURA integrity 0 problems in each split; FATURA duplicate check 0 exact and 0 near pairs across splits; registry valid.
Datasets: synthetic dev (manifests/dev_synthetic.json; CC BY 4.0); FATURA v2 converted (manifests/fatura_dev.json; CC BY 4.0; 10,000 white-background documents, template-grouped); sealed locked test (manifests/locked_test.json; 300 documents in E:\ledgerlens-sealed, outside the repo; data and sealed material are not committed).
Environment: venv LedgerLens\ (Python 3.12.10); offline defaults in tests/conftest.py and scripts/doctor.py.
Open blockers/decisions:
- PHASE 01 FREEZE (needs the user): the read-back of the sealed seed commitment and index hash was blocked by the auto-mode classifier, because it reads sealed material. Options: (A) approve one logged read-back, recorded in docs/evaluation/locked-test-access-log.md; or (B) accept construction-based evidence (the commitment is correct by construction). Phase 01 stays PARTIAL until one is chosen.
- Phase 02 does not start until the user instructs it. The user runs /clear after reviewing receipt 01.
- DocILE licence: deferred. SROIE: excluded.
Pending for later phases: Qwen3.5-4B fit and BF16 LoRA at realistic length (phase 04; trigger rules in receipt 00); use_kernels=False on every from_pretrained (phase 03); FATURA line items are not labelled (no line-level evaluation from FATURA).
Running jobs/checkpoints: none.
Next action: the user decides on the locked-test freeze (A or B). Then the user decides whether to mark phase 01 PASS. Phase 02 starts only on the user's instruction.
