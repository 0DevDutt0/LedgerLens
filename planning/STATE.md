# Current state (update in place; keep concise)
Active phase: 02 (ingestion-and-baselines). Implementation in progress. Not PASS.
Status: 00 PASS (receipt: planning/receipts/00.md). 01 PASS (receipt: planning/receipts/01.md; user decision 2026-12-03, option b). 02 PARTIAL: plan tasks 1 to 13 complete; task 14 baseline runs partly done; task 15 (receipt and gate decision) pending.
Completed gates: 00, 01
Git: the phase 01 record commit (1a4b2a0) is on main. Phase 02 work is committed on branch `phase-02-ingestion-baselines` and pushed to origin (see `git log -1` on that branch). origin/main still holds the phases 00 to 01 checkpoint (c09432a). Main has not been merged with phase 02. Commits carry no Claude co-author trailer (LedgerLens rule).
Phase 02 design: docs/superpowers/specs/2026-12-03-ledgerlens-phase-02-design.md (user waived design approval on 2026-12-03; decisions D1 to D14).
Phase 02 plan: docs/superpowers/plans/2026-12-03-ledgerlens-phase-02-plan.md (executed inline). The execution ledger is .superpowers/sdd/2026-12-03-ledgerlens-phase-02-plan/progress.md (git-ignored; holds every ruling).
Phase 02 evidence so far:
- Full suite before commit: tests/phase00 tests/phase01 tests/phase02, 238 passed, exit 0 (artifacts/phase02/precommit-suite.txt).
- Deskew ablation, 30 validation invoices, pre-registered rule: decision enabled (artifacts/phase02/ablation-deskew.json). Line F1 clean 0.740 with and without deskew; rotated 0.000 without and 0.740 with deskew.
- Real CPU OCR smoke test: artifacts/phase02/ocr-smoke.txt.
- Native baseline, synthetic validation (202 documents, 0 failures): artifacts/phase02/summary-synthetic-native.json.
- OCR baseline, synthetic validation (202 documents, 0 failures): artifacts/phase02/summary-synthetic-ocr.json.
Running jobs: FATURA OCR baseline, validation split (1,600 documents), started 2026-12-03 in the background. Processes: venv python pid 41036, child pid 24020. Log: artifacts/phase02/baseline-fatura-ocr.log. Per-document results: artifacts/phase02/runs/fatura-ocr/. The run is not resumable. A rerun starts from scratch: LedgerLens/Scripts/python.exe scripts/run_baseline.py --dataset fatura --route ocr
Open blockers and decisions:
- GPU OCR benchmark deferred (design D13): onnxruntime-gpu is not installed, and its CUDA path is not verified for this stack. The phase 02 receipt records the deferral.
- The classifier abstains on about two thirds of synthetic documents (invoices and purchase orders). Reported as measured, not tuned on validation.
- Deskew is enabled by the pre-registered rule. The phase 01 geometry gained rotate_deg (additive; phase 01 geometry tests still pass).
- FATURA carries header labels only: unlabelled fields and currency are unscored, and there are no line metrics or localisation for FATURA.
- DocILE licence: deferred. SROIE: excluded.
Pending for later phases: Qwen3.5-4B fit and BF16 LoRA at realistic length (phase 04; trigger rules in receipt 00); use_kernels=False on every from_pretrained (phase 03); FATURA line items are not labelled (no line-level evaluation from FATURA).
Next action: when the FATURA run finishes (summary-fatura-ocr.json written), write docs/evaluation/phase02-baseline.md (numbers only, from the summaries), then planning/receipts/02.md with fresh evidence, then decide PASS or PARTIAL for phase 02. Do not merge to main without a yes. Do not push further without a yes.
