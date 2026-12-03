# Current state (update in place; keep concise)
Active phase: 03 (vlm-selection) is next. Not started. Advancing needs the user's review and /clear (no auto-advance).
Status: 00 PASS (receipt: planning/receipts/00.md). 01 PASS (receipt: planning/receipts/01.md; user decision 2026-12-03, option b). 02 PASS (receipt: planning/receipts/02.md; closing pass 2026-12-03; every mandatory exit item has final evidence, see ledger R40).
Completed gates: 00, 01, 02
Git: the phase 01 record commit (1a4b2a0) is on local main, not pushed. Phase 02 is committed on branch `phase-02-ingestion-baselines`: commit 810185c, then the Phase 02 record commit that contains this file (`git log -1`). The user approved the commit and the push on 2026-12-03, and both commits are on origin under the same branch name. origin/main still holds the phases 00 to 01 checkpoint (c09432a). Main has not been merged with phase 02. Commits carry no Claude co-author trailer (LedgerLens rule).
Phase 02 design: docs/superpowers/specs/2026-12-03-ledgerlens-phase-02-design.md (user waived design approval on 2026-12-03; decisions D1 to D14).
Phase 02 plan: docs/superpowers/plans/2026-12-03-ledgerlens-phase-02-plan.md (executed inline). The execution ledger is .superpowers/sdd/2026-12-03-ledgerlens-phase-02-plan/progress.md (git-ignored; holds every ruling, R0 to R42).
Phase 02 evidence (final):
- Gate suite after the last code edit: tests/phase00 tests/phase01 tests/phase02, 245 passed, exit 0 (artifacts/phase02/pytest-gate.txt).
- FATURA validation baseline (v3, final builder): 1,600 documents, 0 failures, exit 0 (artifacts/phase02/summary-fatura-ocr.json). Header micro P/R/F1 0.918 / 0.205 / 0.335. Superseded: summary-fatura-ocr-gt-v1.json and summary-fatura-ocr-gt-v2.json.
- Synthetic validation: native and OCR reruns on the final code are identical to the first runs (202 documents, 0 failures; summary-synthetic-native.json, summary-synthetic-ocr.json).
- Deskew ablation, 30 validation invoices, pre-registered rule: enabled (artifacts/phase02/ablation-deskew.json).
- OCR smoke test on the final engine: exit 0 (artifacts/phase02/ocr-smoke.txt; scripts/ocr_smoke.py).
- GPU OCR: documented as unsupported (artifacts/phase02/gpu-deferral-check.txt).
Running jobs: none.
Open blockers and decisions:
- GPU OCR benchmark deferred (design D13): onnxruntime-gpu is not installed, and its CUDA path is not verified for this stack.
- Extraction failure modes on FATURA and on synthetic documents are measured, not fixed (receipt limitation 3; ledger R39).
- Classifier abstention: 66% of synthetic documents and 34% of FATURA documents. Reported, not tuned.
- Deskew is enabled by the pre-registered rule (R26).
- FATURA scoring scope: header labels only; money printed with a bare "$" is unscored (R33); AMOUNT_DUE is unmapped (R34).
- DocILE licence: deferred. SROIE: excluded.
Pending for later phases: Qwen3.5-4B fit and BF16 LoRA at realistic length (phase 04; trigger rules in receipt 00); use_kernels=False on every from_pretrained (phase 03); FATURA line items are not labelled (no line-level evaluation from FATURA).
Next action: Phase 03 (vlm-selection) starts on a new branch, `phase-03-vlm-selection`, cut from the Phase 02 record commit. The user approved starting it on 2026-12-03, in a new session. Begin with the Superpowers design step. No model download before the licence and model-card check and a separate user approval. Do not merge phase 02 or phase 03 to main, or push phase 03, without a yes.
