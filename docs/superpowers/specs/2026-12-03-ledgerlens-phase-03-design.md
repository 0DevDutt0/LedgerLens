# Phase 03 design: base VLM inference and model selection

Date: 2026-12-03. Phase file: `planning/phases/03-vlm-selection.md`. Branch: `phase-03-vlm-selection`, cut from the pushed phase 02 commit `f937a90`.
Status: approved by the user as written on 2026-12-03. The same answer authorised local commits (no push) of the design, plan and protocol documents on this branch, and download stages 1 and 2 (stage 2 only after the 0.8B smoke run passes; stage 3 is asked separately). The user chose the evaluation budget on 2026-12-03 (section 4). Every other decision below was my call, written down for the user to correct, and the user approved it as written.

## 1. Intent

Choose the base vision-language model that phase 04 will fine-tune, and measure how far zero-shot and fixed few-shot prompting get against the phase 02 OCR baseline on the same development documents. A reviewer will check these numbers early. Each one must come from a real run of a pinned model, with the failures left in.

## 2. Scope

In scope (the exit gate):
- Real base-VLM inference, with the raw model outputs saved.
- Proof that the model runs on the GPU, and offline after the download.
- A development benchmark against the phase 02 baselines: same documents, same scorer.
- A selected revision and precision with the reason, and a check that the model can be trained within this machine's limits.
- Tests for parsing, missing fields, output bounds, out-of-memory handling and unsupported models.

Out of scope:
- Training or saving an adapter (phases 04 and 05). This phase runs one forward-and-backward fit probe and nothing more.
- Evidence boxes and grounding (phase 06), calibration and risk (08), API and jobs (10), prompt-injection evaluation (12).
- The calibration split and the sealed locked test. Neither is read.
- GPU OCR. Phase 02 decision D13 pointed it at this phase, but installing `onnxruntime-gpu` changes the pinned environment and needs its own CUDA 13 and sm_120 check. It stays deferred to phase 08 unless the user wants it here.

Anti-goals: a result that looks good because a prompt was tuned on validation documents; a win over the OCR baseline that comes from parser coverage and is not labelled; a model chosen on the luck of one template; any claim about real invoices drawn from synthetic data.

## 3. Constraints

CONTRACTS C2, C4, C5 and C6 and the project CLAUDE.md apply. The ones that bind this design:
- Pin model revisions (full commit SHAs), licences, configs, seeds and the environment. Metrics and selection rules are written before any validation run. Prompts and pixel budgets are developed on the train split only.
- After download, everything runs from local files, offline, with no telemetry. Every `from_pretrained` call passes `trust_remote_code=False` and `use_kernels=False` (phase 00 kernels finding).
- Model output is untrusted. The schema is strict and bounded, the model has no tools, and nothing it writes reaches a path or a network call.
- Money is Decimal. A field the model leaves out is NULL, never zero. A VLM gives no boxes, so no field gets an evidence box.
- 24 GB of VRAM and 32 GB of RAM are limits, not a promise of fit. One GPU worker, bounded pixels and tokens, cold and warm timing recorded.
- Stack: torch 2.14.1+cu130, transformers 5.25.1, huggingface_hub 2.5.0. bitsandbytes is not installed, so precision is BF16. No package install may replace torch.
- GPU at the start of this phase: RTX 5090 Laptop, driver 592.01, 24,137 MiB free of 24,463 MiB, nothing else running. Disk: 508 GB free on E:.

## 4. Approaches considered

Inference stack:

| Option | Result |
|---|---|
| Hugging Face transformers with a thin adapter | **Chosen.** It is the stack CONTRACTS C1 names. Phase 04 trains the same classes through PEFT. It is installed, verified on sm_120, and loads from a local folder offline. Decoding is slower than in a serving engine, which this phase can afford. |
| vLLM or SGLang | Not chosen. It adds a server process and a new CUDA 13 and sm_120 install that nothing has verified here, for a speed gain this phase does not need. |
| llama.cpp with GGUF weights | Not chosen. Quantised weights cannot be fine-tuned through PEFT, so the benchmark would not match what phase 04 trains. Its support for Qwen3.5's hybrid attention is unchecked. |

Evaluation protocol (the user picked B):

| Option | GPU time (estimate) | Result |
|---|---|---|
| A. Every configuration on all 1,802 validation documents | 27 to 36 h | Not chosen. Too heavy for a laptop GPU. |
| B. Screen every candidate on all 202 synthetic documents plus a fixed FATURA subset of 200 (25 per template). Run only the winner on all 1,600 FATURA documents. | 10 to 13 h | **Chosen by the user.** |
| C. Subsets only | 6 to 9 h | Not chosen. It leaves no full-FATURA VLM number. |

The estimates assume 8 seconds per page for a 4B model and 6 to 8 configurations. Synthetic outputs are short (2 to 4 lines per train document), so the real figure may be lower. It is re-measured before any long run (rule 6 in section 6).

Harness: the new runner imports the phase 02 loaders and truth builders from `scripts/run_baseline.py` and leaves that file untouched, so the phase 02 evidence stays reproducible from its hashes. The costs are a duplicated per-document loop, and a small loader of its own for the train split, because the phase 02 loader is hard-wired to the validation folders. The alternatives were editing `run_baseline.py` (it is the file the phase 02 receipt hashes) or moving shared code into `src/` (it reopens finished phase 02 code for no gain).

## 5. Decisions

**D1 Candidates and pins.** Hub facts were read on 2026-12-03 and saved in `artifacts/phase03/hub-metadata-20261203.jsonl`, with the card files in `artifacts/phase03/model-cards-20261203/`. Every repo is Apache-2.0, ungated and has no Python files. Sizes match the phase 00 record. The Qwen3-VL-4B-Instruct repo has no LICENSE file at the pinned revision, so only its card states the licence.

| Role | Repo | Revision | Size |
|---|---|---|---|
| Primary | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 9.34 GB, 2 files |
| Fallback | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | 4.57 GB |
| Contrast | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | 8.89 GB, 2 files |
| Conditional | `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | 4.27 GB |
| Smoke only | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | 1.77 GB |
| Not used | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | 17.55 GB |

Qwen3.5-4B is the primary because phase 00 chose it. Qwen3-VL-4B is the contrast: it uses ordinary attention, while 24 of Qwen3.5-4B's 32 layers are linear attention that probably runs on a pure-PyTorch fallback (phase 00's named risk; its speed has not been measured). It needs its own architecture smoke test first (receipt 00). Qwen3-VL-2B joins only if Qwen3-VL-4B beats both Qwen3.5 models on screening. The 0.8B model is for the load, GPU and out-of-memory smoke tests and is never ranked. The 8B is left out: BF16 fine-tuning is unlikely to fit in 24 GB, bitsandbytes is not installed, and nothing yet shows it is needed.

**D2 Precision.** BF16 weights, SDPA attention, no quantisation. The 4B models need about 9 GB for weights, so quantising gains nothing today. NF4 on sm_120 was never tested. The ADR records the reasoning for the selected model.

**D3 Download and offline loading.** `scripts/fetch_vlm_models.py` downloads each approved model at its pinned revision into `models/vlm/<name>/` (git-ignored). It checks each large file's SHA-256 against the hash the Hub records, and records a SHA-256 for every other file at download time (the revision SHA already fixes their content). It writes the pins to `configs/vlm_candidates.json`. It is the only code that may touch the network, and only for the list the user approves (section 9). Everything else runs with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO` and `local_files_only=True`. The offline proof is a real-model smoke run with socket connections blocked in-process, next to a control that shows a blocked connection raises.

**D4 Model guard.** Before any weights load, the adapter reads `config.json` and refuses a `model_type` outside the allow-list (`qwen3_5`, `qwen3_vl`) with `UnsupportedModelError`. A missing folder raises `ModelNotAvailableError` and never starts a download. A file whose SHA-256 differs from its pin raises an integrity error, as the OCR pins do.

**D5 Page input.** The VLM route reuses the phase 02 ingestion: path and size checks, hashing of the original, the isolated worker and 150 dpi page rasters, with the limits unchanged. `process_document` does the page preparation and the OCR in one function, so the VLM route repeats its first steps (about 15 lines of orchestration) in the adapter package. It calls the same checking functions (`resolve_input`, `check_size`, `detect_kind`, `run_isolated`), and `pipeline.py` is not edited. The phase 02 hostile-input cases (bad signature, oversize file, too many pages, pixel bomb, symlink, path escape) are run against the VLM route with a fake model, and each must be rejected before any model call. The adapter receives page PNG paths, so the model only sees pixels from a checked, bounded render. Text inside a document can change what the model writes, but not how it is parsed: the output must pass the schema in D6, and every value goes through the deterministic mapping in D7.

**D6 Output schema and parser.** The model is asked for one JSON object:

```
document_type: "invoice" | "purchase_order" | "goods_receipt" | "other"
supplier_name, supplier_tax_id, document_number, document_date, due_date,
po_reference, currency, subtotal, tax_total, total: string or null
lines: [ { sku, description, quantity, unit, unit_price, tax_rate_percent,
           line_total, tax_amount: string or null } ]
```

The instruction tells it to copy values exactly as printed, never to compute or convert, and to use null for anything absent or unreadable. The parser is strict. These make the output invalid: an unknown key, a duplicate key, a field value that is not a string or null, a string over 200 characters, more than 50 lines (`MAX_LINES`), output over 32 KB, nesting deeper than 4 levels, and prose around the JSON (one fenced code block is accepted). A reply that stops at the token limit is invalid and is labelled truncated. A key the model leaves out reads as NULL.

**D7 Mapping to the canonical types.** Deterministic code turns the validated object into the phase 02 `Header`, `ExtractedLine` and kind.
- Text and identifiers: PRESENT with the printed text.
- Dates: ISO and day/month/year with slashes or dots go through `extract.dates.parse_date` (an order that cannot be told apart gives AMBIGUOUS). Month-name dates such as `03-Jan-1994` go through a reader in the adapter. `extract/dates.py` stays unchanged so the phase 02 numbers can be rerun. Part of any date-field gain over the OCR baseline will come from this parser coverage, and the report says so.
- Money: the phase 02 rule from `extract/header.py`. A value takes its currency from a three-letter code inside its own raw string, if `extract.money.parse_money` supports it (USD, EUR, GBP, TRY). Otherwise it takes the header currency. Otherwise it is UNKNOWN with the raw text kept (R21, R33). The header currency is PRESENT only when the model's string is exactly three capital letters, and INVALID otherwise. Symbols are never mapped to codes, so a bare "$" or "€" gives no currency. The instruction tells the model to return `currency` only when a three-letter code is printed, and null when only a symbol is. A model that turns a symbol into a code cannot be caught here, so VLM currency stays unverified until phase 06 grounding. The amount goes through `parse_money`.
- Quantities become canonical decimal strings, as on the OCR route. Line references run `L001`, `L002` and so on.
- Evidence: none. `evidence=()` and `verification="unverified"`. The report states "localisation: not available".
- Kind: invoice, purchase_order, goods_receipt and other map to invoice, po, gr and unknown. Unknown counts as an abstention, as with the keyword classifier.

**D8 Prompts.** One instruction text carries the schema and is the same for every candidate. Each model's own processor applies its chat template.
- Zero-shot: the page image or images, then the instruction.
- Few-shot: three synthetic train-split exemplars as earlier turns (image, then its gold JSON), then the target. The exemplars are one invoice, one purchase order and one goods receipt: single-page, from different vendors, with 3 or 4 lines. They are drawn with seed 0 at prompt freeze, recorded in `docs/evaluation/phase03-protocol.md`, and identical for every candidate and both datasets. FATURA few-shot is therefore cross-domain: its exemplars are synthetic pages. A tested function builds the gold JSON from the phase 01 ground truth.
- The instruction defines each field the way the phase 01 ground truth does for each document kind (what `document_number` and `po_reference` mean on an invoice, a purchase order and a goods receipt). The builder reads those conventions from `docs/datasets/` and the ground-truth files before writing the text.
- Prompts are developed on train documents only. The prompt text is hashed and frozen before the first validation run.
- Qwen3.5 starts a reasoning block unless `enable_thinking=False`, so it is run with thinking off. The adapter passes the flag only to templates that define it.

**D9 Decoding.** Greedy (`do_sample=False`) instead of the cards' sampling settings, so reruns can match. No repetition or presence penalty (the card's suggested presence penalty of 1.5 would discourage the repeated tokens that amounts and identifiers need), `max_new_tokens=2048`, a 120 second wall-clock limit per attempt, seed 0. At roughly 70 tokens a line, 2,048 tokens covers about 25 lines. The schema allows 50. The report states that denser documents need a higher cap or page-wise extraction (phase 06).

**D10 Retry.** At most one retry, and only after an invalid or truncated first output. Greedy decoding repeats itself, so the retry changes the prompt: it adds a fixed instruction naming the failure code and asking for the JSON object alone. It does not echo the earlier output. The report gives first-attempt validity, final validity and the retry count separately. A document still invalid after the retry scores as an empty prediction, the rule phase 02 used for ingestion failures.

**D11 Pixel budget.** The processors' defaults allow up to 16.7 megapixels (about 16,000 image tokens a page) and set a floor of 65,536 pixels. Both limits are set explicitly on every processor, through the processor's documented `min_pixels` and `max_pixels` options, checked against the installed 5.25.1 source before use. One image token covers 32 by 32 pixels. A FATURA page (595 by 841) is about 500 tokens at native size. A synthetic page at 150 dpi (1240 by 1754) is about 2,100.

Three budgets are tested once, on 30 FATURA train and 30 synthetic train documents, with Qwen3.5-4B zero-shot and the frozen instruction text:

| Budget | Tokens per page | `min_pixels` / `max_pixels` |
|---|---|---|
| S | 512 to 1,024 | 524,288 / 1,048,576 |
| M | 1,024 to 2,304 | 1,048,576 / 2,359,296 |
| L | 2,048 to 4,096 | 2,097,152 / 4,194,304 |

Rule, fixed before the test: take the budget with the fewest image tokens whose mean header F1 over the two train samples is within 0.01 of the best. That budget is then frozen for every candidate. Whatever the outcome, `max_pixels` stays at or below 4,194,304, so a 3000 by 4000 page from a user is scaled down instead of producing about 11,700 tokens.

**D12 Runtime guards and measurements (C5).**
- One GPU worker. Documents run one at a time. Peak memory counters are reset per document, and peak allocated and reserved VRAM are recorded.
- Each `generate` call is timed with `torch.cuda.synchronize()` around it. The first document of a run is recorded as cold. The p50 and p95 are computed over the rest (warm).
- Input, image and output token counts per document. Prefill and decode time are separated on the 10-document timing run only (prefill is a call that generates one token).
- RSS, GPU temperature, power draw and SM clock are sampled at the start, every 25 documents and at the end. AC power state is recorded.
- `torch.cuda.OutOfMemoryError` is caught around load and generate. The adapter clears the CUDA cache, returns `VlmUnavailable("cuda_oom")` and stays usable for the next document. The run counts it as a failure and goes on. Five unavailable results in a row (out of memory, timeout or a runtime error, not an invalid model reply) stop the run with exit code 3, so a broken state does not burn hours. An invalid reply is a scored outcome and never stops a run.
- Each document's result is written as soon as it finishes. A rerun skips documents already recorded under the same configuration hash, so a long run can resume.

**D13 Benchmark data.** Validation split only, as in phase 02.
- Synthetic validation: 202 documents, 217 pages (69 invoices, 65 purchase orders, 68 goods receipts). All of it is in screening.
- FATURA validation: 1,600 documents from 8 templates, 200 each. Screening uses 200 of them, 25 per template, drawn with a fixed seed. The ids go to `manifests/index/phase03_fatura_screening.jsonl`, and its SHA-256 is recorded before any run.
- Train split, for prompts, exemplars and the pixel test: synthetic train (1,200 documents) and FATURA train (7,600).
- Never read: the calibration split and the sealed locked test. `run_vlm_benchmark.py` accepts the validation split only and exits with code 2 for any other, as the phase 02 runner does. The development scripts (prompt, pixel test, timing, fit probe) accept the train split only. A test checks that no script can reach calibration or the locked test.

**D14 Metrics.** The phase 02 scorer and truth builders, imported, not copied. The rules are in `docs/evaluation/phase02-scoring.md`: header outcomes with micro precision, recall and F1, per-field counts, line precision, recall and F1 with field accuracy (synthetic only), classification accuracy and abstention. The FATURA scope is unchanged: header fields that have a truth region, money printed with a bare "$" unscored, `AMOUNT_DUE` unmapped, currency unscored. The VLM runs add:
- first-attempt valid-JSON rate, final valid rate, truncation count, retry count;
- input, image and output tokens; warm p50 and p95 latency per page and the cold first call; peak VRAM (allocated and reserved); RSS.
- Breakdowns per FATURA template and per synthetic document kind.
- A currency audit on the synthetic validation documents labelled `ambiguous_currency`: how often the model returned a definite currency anyway. The count is small, and it is reported as a count.
- A seeded document-level paired bootstrap (2,000 resamples) for the headline difference to the OCR baseline and between the top two candidates. Documents inside a template are correlated, so the interval is too narrow. With 8 templates, a difference smaller than the spread between templates is reported as a tie.

The OCR and native baselines are re-summarised on exactly the documents each VLM run covers, from the saved per-document outcomes in `artifacts/phase02/runs/`. No phase 02 run is repeated. The OCR baseline is the untuned phase 02 system, whose extractor has known vocabulary gaps (FATURA header recall 0.205). The report says so next to the comparison. A VLM win over it does not say much about a tuned OCR-and-rules system.

**D15 Selection rule (fixed before any validation run).**
1. Score: the mean of three numbers from the screening runs, weighted equally: synthetic header micro-F1, synthetic priced-line F1 (amendment A1, section 13) and FATURA-subset header micro-F1. Each candidate counts with its better prompt mode. A candidate is ineligible, and the report says why, if it cannot load and run offline on CUDA in BF16 under the guards in D4 and D12, or if its warm p50 latency per page at the frozen budget is over 20 seconds (my number, for a practical candidate; if every candidate is over it, the cap is dropped and the report says so).
2. Rank by score. If two neighbours in the ranking are within 0.02, the smaller model ranks first. If they are still tied, the lower warm p50 latency does.
3. The fit probe in D16 runs down the ranking until a candidate passes. That candidate is the primary for phase 04. A candidate that fails the probe is reported as untrainable here, with the numbers.
4. The fallback is the highest-ranked passing 2B-class model. If the primary is itself 2B-class, the fallback is the next passing candidate.
5. The gate sets no accuracy bar. A weak result is reported as weak.

The winning configuration then runs on all 1,600 FATURA validation documents. Synthetic validation is already complete from screening.

Selection bias: the winner is the best of several configurations on the screening documents, so its numbers on them run optimistic. The report gives the winner and the OCR baseline on the 1,400 FATURA documents that were not in screening as the cleaner estimate, next to the full-1,600 number. Those documents come from the same 8 templates, so they are unseen documents, not unseen layouts. Every synthetic validation document is in screening, so the synthetic results are labelled selection-set numbers. The sealed locked test in phase 13 is the unbiased estimate.

**D16 Training compatibility.** For the primary and the fallback of D15:
- List the linear layers PEFT would wrap, from the real model graph. Language model only, vision encoder frozen at first. Record the regex.
- One fit probe at the frozen pixel budget: LoRA r=16, alpha=32, gradient checkpointing, microbatch 1, BF16, on one two-page synthetic train document (the largest realistic input; 114 of the 1,200 train documents have two pages) with its full gold JSON as the target. Record the image-token count. One forward and backward pass, no optimiser step, nothing saved. Record peak allocated and reserved VRAM and the step time. It is labelled a probe, not training.
- A candidate passes if the probe finishes with at least 3 GiB of device memory free at its peak. That number is mine. Phase 04 sets its own thresholds before it measures, and the triggers in receipt 00 still apply there.

**D17 Schema change.** `ExtractedDocument.route` gains `"vlm"` (additive; `Evidence.extraction_route` already has it), with tests. `Provenance.engine_revision` holds the model and a short revision, for example `Qwen/Qwen3.5-4B@851bf6e8` (the field allows 80 characters).

**D18 Reproducibility.** Each run summary records the model repo and revision, file hashes, library versions, the prompt hash, a configuration hash (decoding, pixel budget, thinking flag), seeds, the subset file hash, the git HEAD with the working-tree state, GPU state and the command. A determinism check runs 10 documents twice and reports how many outputs are byte-identical. A timing control reruns 5 documents after the longest run. If warm p50 has drifted by more than 15%, the report says so (thermal throttling).

## 6. Rules fixed before any validation run

These go into `docs/evaluation/phase03-protocol.md`, committed before the first validation run. The commit is local, on `phase-03-vlm-selection`, and needs the user's yes, asked together with the design approval. Without that yes the pre-registration has no timestamp, and no validation run starts. A later change is written as a dated amendment, as with the phase 02 scoring rules.
1. Prompt freeze: the prompt text and the exemplar ids are hashed and recorded. No validation run happens before the freeze.
2. Pixel-budget rule: D11.
3. Selection rule: D15.
4. Retry rule and failure scoring: D10.
5. Estimates are labelled as estimates. Results come only from runs.
6. Budget check: after the 10-document timing run, the total is re-estimated from measured latency. The run goes ahead if the estimate is 15 GPU hours or less. If it is higher, I stop and ask.
7. Failure examples in the report show the field, the expected value and the model's output, for synthetic and FATURA documents only. Both are fictional data.

## 7. Order of work

The riskiest unknown goes first: whether the pinned stack runs a real Qwen checkpoint on sm_120.
1. Qwen3-VL architecture smoke test with tiny random weights (no download), as in phase 00. Check that `qwen3_vl` imports and trains adapters in transformers 5.25.1.
2. Fetch the 0.8B model. Load it offline, run one real page on CUDA, record VRAM and time, block sockets. This is the GPU and offline proof.
3. Adapter, parser, mapping and guards, test first. Include the oracle round trip: phase 02 ground truth rendered as model JSON must score all-correct through the adapter and the scorer.
4. Fetch the three main models, once the 0.8B run passes. Draft the instruction at budget M on train documents with Qwen3.5-4B. Freeze the instruction and the exemplar ids (hashes, recorded in the protocol document). Run the pixel-budget test with that frozen prompt and apply its rule. Freeze the budget. Commit the protocol document locally before any validation run.
5. Timing run on 10 train documents (5 synthetic, 5 FATURA) for each candidate and prompt mode. Re-estimate, apply rule 6.
6. Screening runs, then the selection by D15.
7. Full FATURA run for the winner. Fit probes. Determinism and timing controls.
8. Report, ADR (`docs/adr/0001-base-vlm-selection.md`), receipt `planning/receipts/03.md`, `planning/STATE.md`, handoff.

Checkpoints for the user: this design; local commits of the design, plan and protocol documents on `phase-03-vlm-selection`; the implementation plan; the downloads (section 9); the budget check in rule 6 if it triggers; any push.

## 8. Gate mapping

| Exit item | Evidence |
|---|---|
| Real base VLM inference and saved outputs | `artifacts/phase03/runs/<configuration>/<document>.json` (raw text, parsed result, outcomes) and `summary-*.json` |
| GPU proof | `artifacts/phase03/gpu-proof.json`: device, capability, dtype, memory counters, synchronised timing, run with sockets blocked |
| Dev benchmark against baselines | `docs/evaluation/phase03-vlm-baseline.md`, with the phase 02 OCR and native results on the same documents |
| Selected revision and precision, training compatibility | `docs/adr/0001-base-vlm-selection.md`, `artifacts/phase03/fit-probe-*.json` |
| Tests | `tests/phase03/` plus the phase 00 to 02 suites, saved as `artifacts/phase03/pytest-gate.txt` |
| Regression | The phase 00 to 02 suites (245 tests) and `scripts/doctor.py`, rerun after the last code change, with the output saved under `artifacts/phase03/` |

The tests cover parsing, missing fields, output bounds (including truncation), the retry limit, out-of-memory handling (an injected error, and one real out-of-memory provoked on the GPU by an oversized allocation inside the guard), unsupported models, the safe `from_pretrained` arguments, prompt hash stability, exemplars drawn from train only, subset determinism, and the oracle round trip. The real-model tests run only when `LEDGERLENS_RUN_GPU_TESTS=1` and the model folder exists. Their gate evidence is the saved output of `scripts/vlm_smoke.py`.

## 9. Downloads for approval

No download has happened. Approving this design does not approve downloads. I ask for them here, with the numbers.

| Stage | Models | Size | When |
|---|---|---|---|
| 1 | Qwen3.5-0.8B | 1.77 GB | After the plan is approved. |
| 2 | Qwen3.5-4B, Qwen3.5-2B, Qwen3-VL-4B-Instruct | 22.80 GB | Only after the stage 1 smoke run passes. |
| 3 | Qwen3-VL-2B-Instruct | 4.27 GB | Only if D1's condition is met. Asked separately. |

The most this phase can download is 28.84 GB, against 508 GB free. After download, each large file is checked against the Hub's SHA-256, and a hash is recorded for every other file.

## 10. Risks and checks

- Qwen3.5's linear-attention layers may run slowly on the pure-PyTorch fallback, or fail at long sequences. The 0.8B smoke run and the timing run measure it. If a Qwen3.5 model is too slow, the budget check applies, and Qwen3-VL-4B is the contrast.
- The model configs were written for transformers 4.57. Version 5.25.1 may warn about unexpected or missing keys (Qwen3.5 carries a multi-token-prediction head). I check the load report and treat missing keys as a failure.
- Pretraining contamination: FATURA is public and Qwen's training data is not documented here. The report states the caveat. The synthetic set was generated for this project and cannot be in that data, but it is synthetic.
- Eight FATURA templates give little statistical power. D14 handles the reporting.
- Greedy decoding can loop on a weak model. The token and time limits bound it, and a loop shows up as a truncated output.
- Laptop thermals and power. D12 and D18 record them and rerun a timing control.
- A long run can crash or the machine can sleep. Per-document writes and the resume rule in D12 limit the loss. Background jobs are recorded with their PID, log and resume command, as HANDOFF.md requires.
- Chat templates differ between families. The instruction text is the same, and each processor builds its own prompt. The prompt hash covers the instruction and the exemplar ids, not the rendered template, and the rendered token count is recorded per document.

## 11. Files

New:
- `src/ledgerlens/vlm/`: `__init__.py`, `pins.py`, `schema.py`, `parse.py`, `mapping.py`, `prompts.py`, `runtime.py`
- `scripts/`: `fetch_vlm_models.py`, `vlm_smoke.py`, `make_screening_subset.py`, `run_vlm_benchmark.py`, `vlm_fit_probe.py`
- `configs/vlm_candidates.json`
- `tests/phase03/`: parser, mapping, prompts, runtime guards, subset, the Qwen3-VL architecture smoke test, and the opt-in real-model tests
- `docs/evaluation/phase03-protocol.md`, `docs/evaluation/phase03-vlm-baseline.md`, `docs/adr/0001-base-vlm-selection.md`
- `planning/receipts/03.md`

Changed: `src/ledgerlens/extract/schema.py` (the `route` value), `planning/STATE.md`.
Untouched: every other phase 02 file. No new dependencies are expected: huggingface_hub, torchvision and Pillow are already installed.

## 12. Left to the builder

The exact instruction wording, the seeded exemplar draw, the module internals and function signatures, test case lists, the runner's command-line flags, and the text of the report. The decisions above fix what the results mean, not how the code is organised.

## 13. Amendments

**A1, found 2026-12-03 at plan review and approved by the user on 2026-12-04 with the plan: the line term in the selection score.** The phase 02 line scorer matches a line only when its similarity reaches 0.75. Similarity includes an amount match that is always 0 when the truth line has no `line_total`. Goods receipts carry no prices (train split: 395 goods receipts, 1,173 lines, none with a total), so every goods-receipt line counts as missed and every line a model extracts from one counts as extra. Invoices (423 documents) and purchase orders (382) are fully priced. Left as written, a third of the D15 score would reward a model that skips goods-receipt lines. The selection score in D15 step 1 therefore uses the line F1 over the documents whose truth lines all carry a `line_total` (invoices and purchase orders), called the priced-line F1. The all-documents line F1 stays in the comparison tables, because it is what the phase 02 baselines report. No phase 02 rule changes and no phase 02 run is repeated: the baselines' priced-line F1 is re-summarised from their saved per-document line counts and the ground truth.
