# Phase 03 — Base multimodal inference and model selection

Read CLAUDE.md, STATE, GATES, HANDOFF and CONTRACTS sections C2, C4, C5. Prior receipts/ADRs only as needed. Prerequisite: previous gate PASS (00 has none). Resume existing approved plan or use installed Superpowers to plan scoped tasks with exact files, tests and commands. Implement actual code, TDD where applicable; do not start later phases.

## Work
Inspect current official model cards and licenses. Shortlist 2B/4B Qwen-family or suitable open-weight models, optional 8B if evidence warrants. Download only approved candidate assets pinned by revision. Implement local VLM adapter with strict bounded schema, limited retry, null handling, no arbitrary remote code without review. Evaluate zero-shot and fixed few-shot against same dev benchmark; document prompt and decoding config, image tokens, model size, latency/RAM/VRAM, accuracy and failure examples. Verify actual CUDA execution and offline inference after download. Compare OCR baseline and select a practical trainable candidate. Do not tune on final test. Provide controlled OOM/unsupported model handling.

## Exit gate (mandatory unless explicitly optional)
Real base VLM inference and saved outputs, GPU proof, dev benchmark against baselines, selected revision/quantization rationale and training compatibility; tests for parsing, missing fields, output bounds and OOM handling.

## Handoff
Run fresh checks and relevant prior regressions. Save receipt `planning/receipts/03.md`, logs/artifacts and compact state per HANDOFF. Advance active phase only after PASS. If blocked or partial, record exact next step and stay here. Stop for user review and `/clear`.
