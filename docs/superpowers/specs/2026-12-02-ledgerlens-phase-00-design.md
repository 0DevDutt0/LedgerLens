# LedgerLens Phase 00 — Feasibility and Scope Design

**Status: APPROVED by the user on 2026-12-02 ("Approve as drafted"), with the folder-layout and git answers recorded in §4 and §8.** Installs of the §7 packages are approved. Model and dataset downloads are not approved. The implementation plan needs its own review before implementation (Superpowers writing-plans handoff).

- Date: 2026-12-02 · Phase 00 (feasibility and scope) · Size: project (full design)
- Evidence: `artifacts/phase00/` (captured 2026-12-02T23:28:49+05:30) · Receipt: `planning/receipts/00.md`

## 1. Intent

Decide whether the local accounts-payable system (invoice extraction with source evidence, deterministic PO/GR reconciliation, conservative review, reproducible CUDA ML results) can be built on this machine with verified, licensed components. Fix scope, threat model and the evaluation protocol before any product code exists. The point is a system a recruiter can check, so overstated results would defeat the purpose.

## 2. Requirements

- **Scope (C1):** local English printed invoices (PDF/PNG/JPEG); structured CSV/JSON PO and GR; evidence, three-way matching, review, audit, local export.
- **Out of scope:** handwriting, credit notes, ambiguous tax or currency cases (reviewed or held), bank actions, ERP replacement, tax advice, fraud guarantees, compliance claims, public deployment, RAG/agents/MCP/vector DB/Kubernetes.
- **Hard rules (CLAUDE.md):** AI extracts and proposes; deterministic policy decides export eligibility; Decimal money; no fabricated fields or evidence; synthetic is not real; no fake metrics; offline after setup; no external inference or telemetry.
- **Resources (C5):** RTX 5090 Laptop (24 GB VRAM) and 32 GB RAM are limits, not a promise of fit. No driver changes, no hardware purchase.

## 3. Approaches

**A — Native Windows project venv (recommended).** Existing Python 3.12.10 venv; `torch==2.14.1+cu130` from the PyTorch CUDA 13.0 index; transformers, PEFT and accelerate from PyPI. The minimum training path is BF16 LoRA, which needs no bitsandbytes. bitsandbytes is optional and used only if its sm_120 test passes.
- Trade-offs: no WSL layer, and the GPU probe already runs through this Windows driver. Weakness: Windows wheels for CUDA extensions are less mature than Linux ones.

**B — WSL2 Ubuntu (already installed, currently stopped).** Same pins on Linux wheels, GPU through the Windows driver.
- Trade-offs: the usual ML toolchain and wider kernel coverage. Costs a second environment, separate caches and a `.wslconfig` resource budget. This is the fallback if A fails the bitsandbytes or Triton test, or if a Windows wheel blocks a pin.

**C — Docker Desktop GPU container.** Rejected for phase 00. It adds infrastructure, and C7 keeps Compose for local services, not for training.

**Recommendation:** A, with B as the documented fallback. Phase 00 verifies A, and the choice changes only on evidence.

## 4. Decisions

| # | Decision | Kind |
|---|---|---|
| D1 | Environment approach A; B is the fallback (§3). | My call |
| D2 | Minimum pipeline: BF16 LoRA on Qwen3.5-4B, or on Qwen3.5-2B if the 4B does not fit when measured. NF4 (bitsandbytes), Unsloth, Triton and MLflow are optional. | My call |
| D3 | Model candidates: primary Qwen/Qwen3.5-4B; fallback Qwen/Qwen3.5-2B; smoke-only Qwen/Qwen3.5-0.8B; alternative Qwen/Qwen3-VL-4B-Instruct (§5). | My call; you can veto |
| D4 | Data: project-generated synthetic invoices and PO/GR (seeded, labeled synthetic), plus FATURA (synthetic, CC BY 4.0) with grouped splits. DocILE and SROIE are deferred (§6). | My call; including DocILE is yours |
| D5 | Your answer: keep the venv at `E:\project\LedgerLens\LedgerLens\`. My call: the package lives in `src/ledgerlens/` (src layout), which avoids the collision and keeps the import name `ledgerlens`. Other directories as C1 suggests (`ml/`, `apps/{api,worker,web}`, `configs/`, `tests/`, `scripts/`, `benchmarks/`, `docs/`), created when first used. `artifacts/` is git-ignored. | Yours (venv); my call (package path) |
| D6 | Caches on E: (`HF_HOME`, `PIP_CACHE_DIR`), keeping C: clear. | My call |
| D7 | Locks: hash-pinned requirements generated with `uv` (installed under `%USERPROFILE%\.local\bin\uv.exe`) after a verified install. | My call |
| D8 | Your answer was the URL `https://github.com/0DevDutt0/LedgerLens`. Reading: `git init` locally, with that URL as `origin`. No fetch, no push, no commit without further authorization. | Yours (interpreted; flagged) |
| D9 | Enable the Superpowers plugin (`superpowers@superpowers-marketplace`, currently `false` in `~/.claude/settings.json`) via `/plugin`. | **Yours** |

## 5. Model candidates

Verified from Hugging Face model metadata (`artifacts/phase00/hf-candidate-metadata.json`). All are ungated and `image-text-to-text`. None ships a `.py` file, and none has an `auto_map`, so `trust_remote_code` is not needed.

| Model | Licence (HF tag) | Repo bytes | Architecture | Role |
|---|---|---|---|---|
| Qwen/Qwen3.5-4B | apache-2.0 | 9,342,907,469 | Qwen3_5ForConditionalGeneration | Primary |
| Qwen/Qwen3.5-2B | apache-2.0 | 4,571,274,023 | Qwen3_5ForConditionalGeneration | Fallback |
| Qwen/Qwen3.5-0.8B | apache-2.0 | 1,769,980,465 | Qwen3_5ForConditionalGeneration | Smoke test only |
| Qwen/Qwen3-VL-4B-Instruct | apache-2.0 | 8,887,292,732 | Qwen3VLForConditionalGeneration | Alternative |
| Qwen/Qwen3-VL-2B-Instruct | apache-2.0 | 4,266,648,961 | Qwen3VLForConditionalGeneration | Alternative |
| Qwen/Qwen3-VL-8B-Instruct | apache-2.0 | 17,545,915,883 | Qwen3VLForConditionalGeneration | Challenger (optional; needs NF4) |

- transformers 5.25.1 contains the `qwen3_5` package and the `Qwen3_5ForConditionalGeneration` auto-mapping. This was checked by reading the wheel in the scratchpad, not by installing it.
- Qwen2.5-VL-3B-Instruct returned no licence tag and is excluded until its licence is read.
- The Qwen3.5 benchmark claims are vendor claims. They are not measured here.

## 6. Dataset candidates

- **FATURA** (Zenodo 10371464, v2; `FATURA2.zip`, 690,717,658 bytes). Licence `cc-by-4.0` on the Zenodo record, checked in the record metadata. Its description says the images "are generated from 50 different templates" with 200 per template, so it is **synthetic**. Its metadata language is `eng`; this is the record field, and sample images must confirm it in phase 01. Its own evaluation splits randomly within each template, so we do not reuse that split. We split by template instead. A third-party page lists CC BY-NC-SA for the arXiv paper; that is not the dataset record, and we do not rely on it.
- **DocILE:** the code repository is MIT (`rossumai/docile` LICENSE). The dataset licence and access terms are **UNVERIFIED**: the README and the project site we could read do not state them, and access is token-gated. **Deferred**, not downloaded.
- **ICDAR 2019 SROIE:** receipts, outside C1's invoice scope. Third-party Hugging Face copies disagree (CC BY 4.0 and unknown), and no primary-source licence was read. **Excluded.**

## 7. Dependency record

Candidate pins, **not installed**. Sizes are from PyPI or the PyTorch index.

| Package | Candidate | Bytes | Status |
|---|---|---|---|
| torch | 2.14.1+cu130 (cp312, win_amd64) | 1,990,608,063 | Index verified. Install and sm_120 check NOT_RUN. |
| torchvision | 0.29.1+cu130 (expected pair for torch 2.14.1) | 6,566,385 | Index verified. Pairing to confirm at install. |
| transformers | 5.25.1 (py3-none-any) | 13,762,341 | Qwen3.5 classes verified in wheel. Runtime NOT_RUN. |
| peft | 0.22.0 | 886,740 | Compatibility with transformers 5.25.1 UNVERIFIED. |
| accelerate | 1.16.0 | 389,390 | Runtime UNVERIFIED. |
| pytest | 9.2.0 | 411,776 | Test runner for TDD. |
| hypothesis | 6.170.27 (cp312, win_amd64) | 694,414 | Property tests (phases 07 onward). |
| bitsandbytes | 0.50.2 (win_amd64) | 39,096,375 | **Optional.** NF4 test on sm_120 required before use. |

- transformers, PEFT, accelerate and pytest have no `win_amd64` wheel because they are pure Python (`py3-none-any`). That is not a gap.
- The nightly torch METADATA in miniforge lists 11 `Requires-Dist` entries and none for `nvidia-*`, so the CUDA libraries appear to ship inside the wheel. This is to be confirmed at install.
- Installed-size reference: the nightly torch package folder is 2.71 GB on disk. It is a nightly build, so it is only a reference.
- `kernels` 0.19.1 is installed as a transformers dependency; it is not one of the seven top-level pins. It loads precompiled kernels from the Hub. transformers enables Hub kernels by default: `USE_HUB_KERNELS` defaults to YES, and `from_pretrained` sets `use_kernels=True` when the argument is unset (`transformers/modeling_utils.py`, about line 4415 in 5.25.1). Project policy: `USE_HUB_KERNELS=NO` in tests and the doctor (set in `tests/conftest.py` and `scripts/doctor.py`), and `use_kernels=False` on every `from_pretrained` call. No Hub kernel binary is loaded without review under C6.

## 8. Directory collision (resolved by the user's answer)

The package folder `ledgerlens/` and the existing venv folder `LedgerLens\` are the **same folder** on Windows. Both paths resolve, and `pyvenv.cfg` is reachable through either name (`artifacts/phase00/folder-collision-check.txt`).

- **Decided by the user:** keep the venv at `LedgerLens\`. Nothing is deleted.
- **My call:** the package goes in `src/ledgerlens/`, so no folder name collides with the venv, and `ledgerlens` stays the import name.
- Not chosen: recreating the venv as `.venv\` and deleting `LedgerLens\`; renaming the package to `ledgerlens_core/`.

## 9. Doctor script (to build after approval, TDD)

Location `scripts/doctor.py`, run as `.venv\Scripts\python.exe scripts\doctor.py`. It writes JSON and a summary to `artifacts/phase00/doctor-<timestamp>.json`.

- **Mandatory checks.** Any FAIL or NOT_RUN gives exit code 1. A missing GPU is a FAIL and never a skip.
  - Python 3.12.x.
  - `nvidia-smi` reachable; compute capability 12.0.
  - `torch` imports; CUDA runtime major version 13.
  - `torch.cuda.is_available()`; `sm_120` in `torch.cuda.get_arch_list()`; `is_bf16_supported()`.
  - BF16 2048×2048 matmul on GPU, with synchronization, against an FP32 CPU reference. The gate is relative error ≤ 0.01. The supporting probe measured 0.00166, and BF16 unit roundoff is about 0.0039, so 0.01 catches gross kernel errors and allows normal rounding.
  - RAM ≥ 24 GiB (31.4 GiB reported). Free space on E: ≥ 50 GiB. Cache directories on E: are writable.
- **Informational (recorded, not gated):** driver-reported CUDA (13.1 in the `nvidia-smi` header), runtime CUDA (13.0 from torch), power cap (175 W), temperature, clocks, allocated and reserved VRAM after the op, and first-call versus warm timing.
- **Tests first:** parsing of the `nvidia-smi` CSV, aggregation of mandatory checks (a missing GPU is a FAIL), and the error-bound logic.

## 10. Threat model (C6)

Untrusted inputs: document bytes, filenames, PO/GR CSV and JSON, OCR and VLM output, and downloaded model files. Flow: upload → parse → model → strict schema → deterministic policy → database and export.

| Threat | Control | Phase |
|---|---|---|
| Malicious or oversized PDF or image (decompression bomb, huge page count) | Signature and MIME check; size, page, pixel and time limits; parsing in a worker process with resource limits. Describe the real boundary when built. | 02, 10 |
| Path traversal through filenames or export paths | Store by content hash. Never use client names in paths. | 10 |
| Remote code from model repositories | `trust_remote_code=False`; only safetensors and configs; pinned revisions. | 03 |
| Compiled kernels fetched from the Hub by transformers (`kernels` package) | `USE_HUB_KERNELS=NO` and `use_kernels=False` on every model load; offline variables set. Phase 00 smoke runs wrote no hub or kernel cache, and the smoke test never calls `from_pretrained`. | 03 |
| Prompt injection in invoice text | The model has no tools or network. Output goes into a strict schema. Deterministic policy decides. Injected text is kept as evidence only. | 06 |
| Invalid or hostile model output | Strict Pydantic types with bounded strings and collections. Rejected output goes to review. | 06 |
| SQL injection | ORM parameter binding; no string-built SQL. | 09 |
| XSS in the UI | Escaped rendering of document text; no raw HTML injection; CSP. | 11 |
| Spreadsheet formula injection in export | Escape leading `= + - @` and control characters. | 07, 10 |
| Duplicate or over-allocated export under concurrency | Database uniqueness; transactional reserve and finalize; PostgreSQL concurrency tests. | 07, 09 |
| Network exposure | Bind to 127.0.0.1; restricted CORS; no telemetry. After setup: `HF_HUB_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1`. | 10 |
| Secrets or personal data in logs | Redacted logger; no raw document text in logs by default. | 10 |
| Supply chain | Hash-pinned lock; sources limited to PyPI and the PyTorch index; dependency audit before release. | 12 |
| Audit tampering | Append-only audit table. It is not tamper-proof, and we say so. | 09 |

Residual risk: single-user local trust boundary. No sandbox or compliance claims.

## 11. Evaluation and release-threshold protocol (C4)

Proposal. Thresholds freeze before the locked test opens, and the freeze hash goes in the receipt.

- **Splits:** grouped by template, vendor or family. Augmentations stay in their source split. Near-duplicate checks use perceptual hashes and text similarity. Sets: train, validation, calibration, locked test. The locked test is opened once per release candidate. Any tuning on it voids it, and a compromised set is retired and reported.
- **Metrics (defined now):** normalized and exact field match; money (Decimal, quantized) and date exact match; micro and macro precision, recall and F1; missing, extra and invalid JSON; whole-document exact match; line detection and field scoring with documented alignment; box IoU only where labels exist; financial status, discrepancy, allocation and duplicate F1; false clearance on accepted and on all documents; review rate and coverage; ECE, Brier score, reliability and risk–coverage.
- **Proposed thresholds (provisional, to be checked against phase 03 baselines on validation data only):**
  1. Zero-tolerance gates: false clearance = 0, over-allocation = 0, duplicate export = 0, cleared documents with missing critical evidence = 0. Any zero count is reported with its 95% upper bound (rule of three: 3/n), so "zero observed" is not presented as zero risk.
  2. Critical-field micro-F1 ≥ 0.95 on the clean synthetic locked test.
  3. Coverage (share of clean synthetic locked-test documents verified automatically) ≥ 0.50, so the conservative policy does not send everything to review.
  4. Calibration ECE ≤ 0.05 on the calibration split.
  5. Latency and throughput are reported, not gated, until phase 08.
- **Rationale:** gate 1 follows the hard rules. Gates 2–4 are starting points that a conservative system should still clear. They are provisional until measured.
- **Evidence:** raw artifacts with hashes, seeds, versions and configs. Synthetic and real results are reported separately. No real-world claims from synthetic data. Qwen pretraining may include public invoice data, and this contamination caveat is stated.

## 12. Budgets and estimates

- **Phase 00 installs (after approval):** torch 1.99 GB; about 0.02 GB of pure-Python packages; transitive dependencies not yet measured; bitsandbytes 0.04 GB only if the optional test is approved. Installed torch footprint is about 2.7 GB (nightly reference).
- **Later downloads (each needs approval, phase 03 onward):** Qwen3.5-4B 9.34 GB; Qwen3.5-2B 4.57 GB; Qwen3.5-0.8B 1.77 GB; FATURA2.zip 0.69 GB (extracted size not measured).
- **Disk:** E: has 514.7 GiB free. The planned total is well under 50 GiB before phase 04.
- **VRAM (estimate, not measured):** BF16 4B weights are about 9.3 GB (8.7 GiB), including the vision tower, against 24,463 MiB (about 23.9 GiB). LoRA r16 and optimizer state are small. Activations are bounded by gradient checkpointing and microbatch 1. Expected to fit; phase 04 measures allocated and reserved VRAM. An 8B BF16 model (17.5 GB) leaves little headroom, so it is a challenger only if NF4 is approved and tested.
- **RAM:** 31.4 GiB. Safetensors are memory-mapped. To be measured.
- **Power and thermal:** the GPU power cap is 175 W. Sustained training will probably run near the cap, and throttling is possible. Record power draw, temperature and clocks in receipts. No driver or power-profile changes without approval.
- **Training time:** not estimated. No throughput has been measured. The phase 04 smoke test gives the first number, and a full-run budget needs approval after that.

## 13. Builder check (self-read; no subagent)

- **Answered by the project files:** scope, out-of-scope items, lock and cache rules, hard rules (CONTRACTS, CLAUDE.md).
- **My calls, marked in §4:** D1–D4, D6, D7, the doctor thresholds in §9, and the proposed release thresholds in §11.
- **Yours, asked in this turn:** D5 directory collision, D4 DocILE inclusion, D8 git initialization, D9 enabling Superpowers, and approval of this design and of the installs in §7.

## 14. Left to the builder after approval

1. Write the implementation plan at `docs/superpowers/plans/2026-12-02-ledgerlens-phase-00-plan.md`, with TDD tasks in this order: doctor tests, then the doctor, then the verified install, then the BF16 probe in the project environment, then the lock, then the receipt.
2. Check the Qwen3.5 load path using the config, processor and tokenizer only (tens of MB, no weights), and check PEFT compatibility.
3. Run the optional bitsandbytes NF4 test on sm_120 only if approved. Otherwise keep the BF16 path.
4. Record the revision SHA of each model when it is downloaded (phase 03).
