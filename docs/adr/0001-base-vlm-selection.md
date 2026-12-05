# ADR 0001: Base vision-language model for LedgerLens

Status: Accepted, 2026-12-06, together with the phase 03 receipt (`planning/receipts/03.md`). It was Proposed on 2026-12-05.

## Context

Phase 04 fine-tunes a vision-language model locally with LoRA, offline, on one 24 GB laptop GPU. Phase 03 had to choose the starting model by measurement. Every candidate got the same frozen prompt and the same frozen page-resolution budget, and the selection rule was written before any validation run (`docs/evaluation/phase03-protocol.md`, section 8).

## Decision

Qwen3.5-2B (`Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`) is the primary base model for phase 04. Qwen3-VL-4B-Instruct (`Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`) is the fallback.

Both run in BF16 with SDPA attention and no quantisation. Pages are rendered at pixel budget M (1,048,576 to 2,359,296 pixels), which a 60-document test on Qwen3.5-4B picked as the cheapest budget within 0.01 mean F1 of the best. The prompt is the frozen zero-shot instruction (SHA-256 `78a6315899d5dda77c67ecafb79eeb2d0ea098e523662a051c3a792ea5ba0d86`).

The order of the candidates is the result of a tie rule. It is not an accuracy win. The three scores sit within 0.008 of each other, and the protocol prefers the smallest model inside that band.

## Evidence

Each candidate ran zero-shot on all 202 synthetic validation documents and on a fixed 200-page FATURA subset (25 pages from each of 8 templates). The score is the mean of three equally weighted numbers: synthetic header micro-F1, synthetic priced-line F1 (invoices and purchase orders only), and FATURA-subset header micro-F1.

| Model | Synthetic header F1 | Synthetic priced-line F1 | FATURA header F1 | Score | Warm p50 per page | Peak VRAM, inference |
|---|---|---|---|---|---|---|
| Qwen3.5-2B | 0.961 | 0.957 | 0.976 | 0.965 | 10.1 s | 5.2 GiB |
| Qwen3-VL-4B | 0.975 | 0.942 | 1.000 | 0.973 | 12.6 s | 10.1 GiB |
| Qwen3.5-4B | 0.971 | 0.937 | 0.998 | 0.969 | 13.3 s | 9.7 GiB |

All 402 replies from each model were valid on the first attempt (the JSON parsed and passed the schema), no run spilled into shared memory, and the slowest median latency was 13.3 s against a cap of 20 s. All three candidates are therefore eligible. The rule treats everything within 0.02 of the best score as one group and ranks the smallest model in it first. That puts the 2B first, Qwen3-VL-4B second (it has the lower median latency of the two 4B models) and Qwen3.5-4B third.

A paired bootstrap over documents puts the 2B behind Qwen3-VL-4B by 0.014 on synthetic header F1 (95% interval 0.009 to 0.020) and by 0.024 on the FATURA subset (0.015 to 0.035). Those intervals are too narrow, since pages from one template are correlated and there are only eight templates. The 2B is ahead on priced-line F1.

After the ranking was fixed, the 2B ran on all 1,600 FATURA validation pages (the 200 screening records were reused). Header micro-F1 is 0.977 on all pages and 0.977 on the 1,400 pages outside the screening subset, against 0.335 for the untuned phase 02 OCR baseline, and all 1,600 replies were valid on the first attempt. The full run was not used to re-rank anything.

The fit probe is one LoRA forward and backward pass (r=16, alpha=32, gradient checkpointing, microbatch 1, BF16, language-model linear layers only) on a two-page training document of about 5,000 tokens, 4,160 of them image tokens, with the loss computed at the answer positions only. A candidate passes with at least 3 GiB of GPU memory free at the peak, a finite loss and gradients, and no spill into shared memory.

| Model | Probe | Peak reserved | Headroom | Trainable parameters | Step time |
|---|---|---|---|---|---|
| Qwen3.5-2B | pass | 6.77 GiB | 15.84 GiB | 16.8 million | 82.1 s first step, 3.13 s on a repeat |
| Qwen3-VL-4B | pass | 11.65 GiB | 10.95 GiB | 33.0 million | 5.9 s, one run |

The 2B's first step is slow, most likely because its kernels compile on first use; a repeat took 3.13 s and returned the same loss, 0.0276558. The probe checks feasibility and is not training. Phase 04 sets its own thresholds before it measures.

## Alternatives not chosen

Qwen3.5-4B was the phase 00 choice and ranked third. It sits in the same score band and needs about twice the memory at inference. Its probe was not run, because the 2B passed first.

Qwen3-VL-2B joins the comparison only if Qwen3-VL-4B outranks both Qwen3.5 models. It ranked second, so that model was never downloaded. Qwen3-VL-8B was left out because BF16 fine-tuning is unlikely to fit in 24 GB and bitsandbytes is not installed.

Quantised weights are not used. The 2B is 4.6 GB in BF16, so quantising gains little, and NF4 has never been tested on this GPU's architecture (sm_120).

Few-shot prompting is in the protocol but was not run. The timing runs estimated 32 GPU hours for all six configurations, over the 15-hour limit, so the three zero-shot configurations ran first with the owner's approval. This decision rests on zero-shot results only.

## Consequences for phase 04

- Start from Qwen3.5-2B at budget M, with LoRA through PEFT, BF16, SDPA, `use_kernels=False` on every `from_pretrained`, and the loss computed at the answer positions only. On the 0.8B smoke model, the full-sequence loss reserved 19.16 GiB at 5,000 tokens, against 4.08 GiB for the answer-position loss.
- Move to Qwen3-VL-4B if the 2B misses the phase 04 targets or trips a trigger. It is the only other candidate that was probed, and it passed with 10.95 GiB of headroom.
- The triggers in `planning/receipts/00.md` still apply. Phase 04 sets their thresholds before it measures.
- The main FATURA error is label copying: 142 of 1,600 `document_number` values came back with the printed label in front (`INVOICE # 7775-094`), and all other header fields together had 9 wrong values. In 129 of the 142 the reply is exactly the text FATURA annotates for the field, and the phase 02 truth builder strips that label from the expected value while the scorer does not strip it from replies. Phase 04 should report this error on its own, before and after fine-tuning, and also after the same deterministic label strip. Otherwise a fine-tuned model that only learns to drop the label could show a gain of up to 8.9 points on this field that a one-line post-process would also give.
- The measurements here used flash-linear-attention 0.6.1, which phase 03 installed after its first timing runs. `causal_conv1d` is not installed and falls back to PyTorch on every run. The pixel-budget test ran before the kernels were installed.

## Limits of this evidence

The synthetic documents are the selection set, so their scores run optimistic. FATURA is public and the models may have seen it, and the subset has 8 templates. The score gaps are small enough that another 200-page subset could reorder the candidates. Real invoices are outside this evidence.

Latency figures come from a controlled machine state: GPU clocks locked at 1,800 MHz and AC power. The state was not always stable inside that control, as the next paragraphs show. For part of one night the machine ran more than twice as slow, and the cause was not found. The Qwen3.5-4B synthetic run was repeated in the faster state. Its outputs matched the first run on all 202 documents, so only the timing differed. The first run is kept in `artifacts/phase03/superseded-slowstate/`. That folder and the other run files are not committed.

A smaller slowdown happened inside the full FATURA run: for 43 minutes (200 pages) the 2B produced about 33 output tokens a second instead of 40 to 44, and the GPU drew about 49.5 W instead of 57 W, with the clock, temperature and AC power unchanged. Its cause is also unknown. Five of those pages rerun afterwards in the normal state were 24% faster with identical replies, and five early pages rerun after the whole run drifted by +2.0% (`artifacts/phase03/timing-control.json`). The 2B's warm median is 10.72 s over all pages and 10.53 s outside the slow stretch.

The results for the full 1,600 FATURA pages are in `docs/evaluation/phase03-vlm-baseline.md`.
