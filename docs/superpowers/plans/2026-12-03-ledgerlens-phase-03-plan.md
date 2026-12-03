# Phase 03 Implementation Plan: Base VLM Inference and Model Selection

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax. The user chooses native or subagent-driven execution at plan review. The project CLAUDE.md prefers native, inline execution and no parallel large agents.

**Goal:** Run real Qwen vision-language models offline on this GPU through a strict, bounded adapter, score them on the phase 02 development documents against the OCR baseline, and select the base model that phase 04 fine-tunes.

**Architecture:** The package `ledgerlens.vlm` loads a pinned model from a local folder, builds chat prompts from rendered page images, decodes greedily, parses the reply under a strict schema, and maps it into the phase 02 `Header` and `ExtractedLine` types with deterministic code. Scripts fetch models, prove CUDA and offline use, run the benchmark with the phase 02 scorer and truth builders, and compute the pre-registered selection. Pure logic (parser, mapping, selection, statistics) is tested without a GPU. Real-model checks are opt-in and their output is saved as evidence.

**Tech Stack:** Python 3.12 (project venv `LedgerLens\`), torch 2.14.1+cu130, transformers 5.25.1, huggingface_hub 2.5.0, peft 0.22.0, pydantic 2 (strict), pypdfium2, Pillow 13, scipy, numpy, psutil, pytest 9.2.0. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-03-ledgerlens-phase-03-design.md` (decisions D1 to D18, approved 2026-12-03). Phase file: `planning/phases/03-vlm-selection.md`.

**Status:** approved by the user on 2026-12-04, together with design amendment A1. Execution: native and inline, with superpowers:executing-plans.

## Global Constraints

- Branch `phase-03-vlm-selection`. Run Python as `LedgerLens\Scripts\python.exe`. Run tests as `LedgerLens\Scripts\python.exe -m pytest <path> -q -p no:cacheprovider`. Baseline before this plan: `tests\phase00 tests\phase01 tests\phase02` gave 245 passed.
- Packages stay as installed. `pip check` stays clean. torch is never replaced.
- Offline by default (`tests/conftest.py`): `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `USE_HUB_KERNELS=NO`. Only `scripts/fetch_vlm_models.py` may set `HF_HUB_OFFLINE=0`, and only when run as a program with `--yes`.
- Every model and processor load passes `trust_remote_code=False` and `local_files_only=True`. Models also pass `use_kernels=False`, `dtype=torch.bfloat16` and `attn_implementation="sdpa"`.
- Output bounds: a string is at most 200 characters; at most 50 lines (`ledgerlens.extract.schema.MAX_LINES`); the reply is at most 32768 characters; JSON nesting is at most 4 levels.
- Decoding: greedy (`do_sample=False`), `max_new_tokens=2048`, `max_time=120.0` seconds, seed 0, no repetition or presence penalty. Qwen3.5 runs with `enable_thinking=False`, passed only to chat templates that define it.
- Pixel budgets (`min_pixels` / `max_pixels`): S 524288 / 1048576, M 1048576 / 2359296, L 2097152 / 4194304. `max_pixels` never exceeds 4194304. Input token cap: 16384 (this plan's call).
- One retry at most. Five unavailable results in a row (`cuda_oom`, `no_cuda`, `runtime_error`) stop a run with exit code 3. An invalid reply is a scored outcome and never stops a run. The benchmark accepts the validation split only (exit code 2 otherwise). Development scripts accept the train split only.
- Rule values: ranking tie width 0.02; warm p50 latency cap 20 s per page; fit-probe headroom at least 3 GiB; budget re-check at 15 GPU hours; bootstrap 2000 resamples, seed 0; screening subset 25 documents per template, seed 0; exemplar seed 0; pixel test 30 FATURA train plus 30 synthetic train documents, seed 0; timing run 10 train documents (5 synthetic, 5 FATURA).
- Money is `Decimal`. An absent field is NULL, never zero. No field gets an evidence box: `evidence=()`, `verification="unverified"`.
- Never read the calibration split or the sealed locked test. No `.py` file under `src`, `scripts` or `tests` may contain the sealed location's name (`tests/phase01/test_locked_test.py` enforces it).
- Phase 02 files stay untouched, except `src/ledgerlens/extract/schema.py` (Task 9: the `route` value). `tests/phase03/` must not contain a module named `helpers` (it would clash with `tests/phase02/helpers.py`); the shared module is `p3_helpers.py`.
- Commits: only the three documents the user authorised (design, this plan, the protocol document), local, no push, no Claude co-author trailer. Every task ends with a checkpoint (`git status --short` lists only the task's paths), not a commit.
- Downloads: only through `scripts/fetch_vlm_models.py`. Stage 1 after plan approval. Stage 2 only after Task 5 passes. Stage 3 is asked separately.
- Run long jobs in the background, one GPU job at a time. Record PID, log path and the resume command in `planning/STATE.md` as HANDOFF.md requires.

## Review Focus

1. A reply of the wrong shape (a JSON array, two objects, numbers where strings are required, prose around the JSON, a flood of text) must give a fixed failure code and at most one retry, never a crash or a guess. Tests: Task 6 and Task 9.
2. A run killed in the middle of a write must not leave a file that resume trusts. Test: Task 12.
3. A page or document that is too large, or a machine with no usable CUDA, must give a controlled unavailable result before generation. A driver that spills into shared system memory instead of raising out-of-memory must be detected, not trusted. Tests: Tasks 4, 9, 12 and 14.
4. A bare "$", a symbol, an invented code and a day/month-ambiguous date must give UNKNOWN, INVALID or AMBIGUOUS, never a guess. Test: Task 7.
5. Null, empty and omitted fields and an empty `lines` list must give NULL fields and no lines, never zeros or invented values. Test: Task 7.

## File Structure

New, under `src/ledgerlens/vlm/`:
- `schema.py`: strict output model and its bounds.
- `parse.py`: reply text to a validated `VlmOutput`, with fixed failure codes.
- `mapping.py`: `VlmOutput` to phase 02 types (dates, currency, money, quantities, kind).
- `pins.py`: candidate pins, model-folder guard.
- `prompts.py`: instruction text, gold JSON, exemplars, chat messages, retry text.
- `runtime.py`: load, guards, greedy generation, measurements.
- `route.py`: one document in, extraction result out (ingestion reuse, retry, mapping).
- `selection.py`: the D15 ranking rule.
- `lora.py`: LoRA target discovery for the fit probe.

New, other: `src/ledgerlens/eval/bootstrap.py`; scripts `fetch_vlm_models.py`, `vlm_smoke.py`, `vlm_common.py`, `make_screening_subset.py`, `run_vlm_benchmark.py`, `summarise_phase03.py`, `vlm_fit_probe.py`, `vlm_dev.py`; `configs/vlm_candidates.json`; `manifests/index/phase03_fatura_screening.jsonl`; `tests/phase03/`; `docs/evaluation/phase03-protocol.md`, `docs/evaluation/phase03-vlm-baseline.md`; `docs/adr/0001-base-vlm-selection.md`; `planning/receipts/03.md`.

Changed: `src/ledgerlens/extract/schema.py`, `planning/STATE.md`.

## Calls made in this plan (not in the design, or amending it; correct them at review)

- **Amendment to the approved design (A1, design section 13).** The selection score uses the priced-line F1 (invoices and purchase orders), not the all-documents line F1. In the phase 02 scorer a line matches only when its similarity reaches 0.75, and similarity includes an amount match that is always 0 when the truth line has no `line_total`. Goods receipts carry no prices (train split: 395 documents, 1,173 lines, no totals), so every goods-receipt line counts as missed and every line a model extracts from one counts as extra. Left alone, a third of the score would reward a model that skips goods-receipt lines. The all-documents line F1 stays in the comparison tables. This changed an approved decision, and the user approved it with this plan on 2026-12-04.
- The few-shot input cap is checked, not assumed: Task 15 has a unit test for the worst case (three exemplar pages plus a two-page target) and Task 18 asserts that the measured maximum stays under 16384.
- Driver memory spill (Windows can let the NVIDIA driver use shared system memory instead of raising out-of-memory) is detected from a reserved peak above the device total, and it fails the fit probe.
- Files beyond the design's list: `vlm/route.py`, `vlm/selection.py`, `vlm/lora.py`, `eval/bootstrap.py`, `scripts/vlm_common.py`, `scripts/vlm_dev.py`, `scripts/summarise_phase03.py`, `tests/phase03/p3_helpers.py`.
- Input token cap of 16384: a request above it returns `VlmUnavailable("input_too_large")` before generation. It is not counted toward the five-in-a-row stop.
- `max_time` ends generation gracefully and the reply counts as truncated, so there is no separate timeout reason.
- Ranking (D15 step 2) is made exact: take the best remaining score `s`; everything within 0.02 of `s` forms a group; the group's smallest model (then lowest warm p50) ranks next; repeat on the rest. Model size is the nominal size in the name (0.8, 2, 4 billion).
- Gold JSON for exemplars comes from the annotation `raw` strings (what is printed), not from derived truth values. `tax_amount` is not printed on synthetic pages, so it is null in gold.
- Exemplar pages are rendered through the same ingestion path as target pages.
- The GPU proof uses a fixed short question, not the frozen instruction, because the instruction is drafted later (Task 17). The smoke script is self-contained (its own `nvidia-smi` sampler and train-index read), so the proof does not wait on Task 10.
- Prompt drafting is limited to five edit rounds on train documents. The prompt at the end of round five is frozen as it stands.
- The protocol document embeds the full frozen instruction text, so the committed pre-registration can be checked without the code.
- The budget re-check estimate is `(sum over configurations of 417 pages x warm p50 + 1400 pages x the largest warm p50) / 3600` GPU hours. 417 is 217 synthetic pages plus 200 FATURA pages.

## Tasks

### Task 1: Qwen3-VL architecture smoke test (no download)

**Files:**
- Create: `tests/phase03/test_qwen3vl_architecture_smoke.py`

**Interfaces:**
- Consumes: `transformers.Qwen3VLConfig`, `Qwen3VLForConditionalGeneration`; `peft.LoraConfig`, `get_peft_model`; the pattern in `tests/phase00/test_qwen35_architecture_smoke.py`.
- Produces: evidence that Qwen3-VL builds and runs on this stack. Receipt 00 requires it before Qwen3-VL-4B is downloaded. Task 16 reads the result.

- [ ] **Step 1: Write five tests.** Tiny model on CUDA in bfloat16. Assert `torch.cuda.is_available()` inside the builder so the tests fail instead of skipping. Config: text `vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512` with `rope_parameters={"rope_type": "default", "mrope_section": [3, 3, 2], "mrope_interleaved": True, "rope_theta": 10000.0}` (the section sums to `head_dim // 2`); vision `depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, num_position_embeddings=16, patch_size=16, deepstack_visual_indexes=[0]`; top level `image_token_id=250, vision_start_token_id=248, vision_end_token_id=249`. If the installed config class rejects a key, read `configuration_qwen3_vl.py` and adjust the key, not the intent.
  - `test_config_builds_with_deepstack_inside_the_vision_depth`: `config.vision_config.deepstack_visual_indexes == [0]` and `0 < config.vision_config.depth`.
  - `test_language_model_exposes_expected_linear_projections`: `{"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}` is a subset of the leaf names of `torch.nn.Linear` modules in `model.model.language_model`.
  - `test_text_forward_on_cuda_bf16_gives_finite_logits`: input ids shape `(1, 12)`; logits shape `(1, 12, 256)`, dtype `torch.bfloat16`, all finite.
  - `test_image_forward_on_cuda_bf16_gives_finite_logits`: `pixel_values` random bfloat16 of shape `(16, 1536)` (3 channels x temporal 2 x 16 x 16), `image_grid_thw=torch.tensor([[1, 4, 4]])`, `input_ids=[[248, 250, 250, 250, 250, 249, 1, 2, 3, 4]]` (16 patches merged 2 by 2 give four image tokens); logits finite.
  - `test_lora_trains_only_adapters_and_gives_them_finite_gradients`: as in phase 00. Regex of the full names `model.language_model.<name>` of language-model `Linear` layers; `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0)`; every trainable parameter name contains `lora_`; every gradient is finite after `loss.backward()`.
- [ ] **Step 2: Run** `LedgerLens\Scripts\python.exe -m pytest tests\phase03\test_qwen3vl_architecture_smoke.py -q -p no:cacheprovider`. Expected: `5 passed`. This tests installed code, so no failing state comes first. If a test fails inside transformers (not in the tiny config), stop: the Qwen3-VL candidates are dropped and design D1 is amended with the finding.
- [ ] **Step 3: Negative control.** Copy the LoRA test to the scratchpad with `target_modules=r"^nomatch$"` and run it. Expected: exit 1 with `NoMatchingPeftModuleError`. Save both outputs under `artifacts/phase03/`.
- [ ] **Step 4: Checkpoint.** `git status --short` lists only the new test file and `planning/STATE.md`.

### Task 2: Pins and the model guard

**Files:**
- Create: `src/ledgerlens/vlm/__init__.py` (docstring only), `src/ledgerlens/vlm/pins.py`
- Test: `tests/phase03/test_pins.py`

**Interfaces:**
- Consumes: `ledgerlens.ocr.pins.verify_model_file`, `ModelIntegrityError`.
- Produces:
  ```python
  ALLOWED_MODEL_TYPES: frozenset[str]            # {"qwen3_5", "qwen3_vl"}
  class UnsupportedModelError(ValueError)
  class ModelNotAvailableError(FileNotFoundError)
  @dataclass(frozen=True) class FilePin: filename: str; sha256: str
  @dataclass(frozen=True) class CandidatePin: name: str; repo_id: str; revision: str; license: str; role: str; files: tuple[FilePin, ...]
  def load_pins(path: Path) -> dict[str, CandidatePin]          # file schema: {"schema_version": 1, "candidates": [...]}
  def check_model_dir(model_dir: Path, pin: CandidatePin | None = None) -> str   # returns the config's model_type
  ```

- [ ] **Step 1: Write failing tests** (all in `tmp_path`):
  - `test_missing_folder_raises_model_not_available_and_never_touches_the_network`: with `socket.socket.connect` patched to raise, `check_model_dir(tmp_path / "absent")` raises `ModelNotAvailableError`.
  - `test_unsupported_model_type_is_refused_from_the_config_alone`: a folder holding only `config.json` with `{"model_type": "llava"}` raises `UnsupportedModelError`.
  - `test_supported_types_return_the_model_type`: `qwen3_5` and `qwen3_vl` configs return those strings.
  - `test_hash_mismatch_raises_integrity_error`: a pin whose `sha256` is `"0" * 64` for a small file raises `ModelIntegrityError`; the correct SHA-256 passes.
  - `test_load_pins_rejects_a_revision_that_is_not_40_hex_characters`: raises `ValueError`.
  - `test_load_pins_reads_schema_version_1`: a two-candidate file returns a dict keyed by `name`.
- [ ] **Step 2: Run** `pytest tests\phase03\test_pins.py`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the interface above. `check_model_dir` reads `config.json` first and checks `model_type` before it verifies any file hash. Revision pattern `^[0-9a-f]{40}$`.
- [ ] **Step 4: Run** the same command. Expected: `6 passed`.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the three new paths.

### Task 3: Fetch script and the stage 1 download

**Files:**
- Create: `scripts/fetch_vlm_models.py`; at run time `configs/vlm_candidates.json`, `models/vlm/qwen3.5-0.8b/`
- Test: `tests/phase03/test_fetch_vlm_models.py`

**Interfaces:**
- Consumes: `CandidatePin`, `FilePin` from Task 2; `huggingface_hub.HfApi.model_info(repo_id, revision=..., files_metadata=True)` (siblings carry `lfs.sha256` for large files); `huggingface_hub.snapshot_download(repo_id, revision=..., local_dir=...)`.
- Produces:
  ```python
  CANDIDATES: dict[str, dict]    # name -> {"repo_id", "revision", "role", "license", "size_bytes"}
  STAGES: dict[int, tuple[str, ...]]
  def plan_files(model_info) -> list[tuple[str, int, str | None]]            # (filename, size, hub sha256 or None)
  def verify_download(model_dir: Path, entries) -> tuple[FilePin, ...]       # only the files in `entries` are sized and hashed (a `.cache` metadata folder inside `local_dir` is ignored); large files are checked against the Hub hash
  def write_pins(path: Path, pins: Sequence[CandidatePin]) -> None           # merges by name, keeps other candidates
  def main(argv: Sequence[str] | None = None) -> int                         # --stage N | --models a,b ; downloads only with --yes
  ```
  `CANDIDATES` (copied from design D1; sizes in bytes):

  | name | repo_id | revision | role | size_bytes |
  |---|---|---|---|---|
  | `qwen3.5-4b` | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | primary | 9342907469 |
  | `qwen3.5-2b` | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | fallback | 4571274023 |
  | `qwen3-vl-4b` | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | contrast | 8887292732 |
  | `qwen3-vl-2b` | `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | conditional | 4266648961 |
  | `qwen3.5-0.8b` | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | smoke | 1769980465 |

  `STAGES = {1: ("qwen3.5-0.8b",), 2: ("qwen3.5-4b", "qwen3.5-2b", "qwen3-vl-4b"), 3: ("qwen3-vl-2b",)}`. All licences are `apache-2.0`.

- [ ] **Step 1: Write failing tests.**
  - `test_stage_table_matches_the_design`: stage 1 sums to 1769980465 bytes; stage 2 sums to 22801474224; stage 3 sums to 4266648961; every revision is 40 hex characters.
  - `test_verify_download_raises_when_a_large_file_differs_from_the_hub_hash`: a file with a different Hub `sha256` raises `ModelIntegrityError`.
  - `test_verify_download_records_a_hash_for_every_file`: small files (no Hub hash) get their computed SHA-256 in the returned pins.
  - `test_verify_download_ignores_the_hub_cache_folder`: a `.cache/huggingface/x.metadata` file inside the model folder is neither pinned nor counted.
  - `test_verify_download_raises_when_a_file_size_differs_from_the_hub_size`.
  - `test_write_pins_merges_and_keeps_other_candidates`: writing `a` then `b` leaves both in the file.
  - `test_without_yes_nothing_is_downloaded`: with `snapshot_download` patched to raise `AssertionError`, `main(["--stage", "1"])` returns 0 and prints the planned files and sizes.
- [ ] **Step 2: Run** the file. Expected: FAIL.
- [ ] **Step 3: Implement.** Without `--yes` the script lists files and sizes and exits 0 (a dry run). With `--yes` it sets `os.environ["HF_HUB_OFFLINE"] = "0"` before importing `huggingface_hub`, downloads each model into `models/vlm/<name>/` at its pinned revision, verifies, and writes the pins. Exit 1 on any verification failure.
- [ ] **Step 4: Run** the file. Expected: `7 passed`.
- [ ] **Step 5: Run stage 1** (authorised): `LedgerLens\Scripts\python.exe scripts\fetch_vlm_models.py --stage 1 --yes > artifacts\phase03\fetch-stage1.txt`. Expected: exit 0; `models\vlm\qwen3.5-0.8b\config.json` has `"model_type": "qwen3_5"`; the files the Hub lists total 1769980465 bytes on disk (a `.cache` metadata folder that `snapshot_download` may add inside the model folder is neither counted nor pinned); `configs\vlm_candidates.json` holds the 0.8B pin with a 64-hex SHA-256 per file; `check_model_dir` on the folder returns `qwen3_5`.
- [ ] **Step 6: Checkpoint.** `git status --short` lists the script, the test and `configs/vlm_candidates.json` (the models folder is git-ignored).

### Task 4: Runtime, guards and decoding

**Files:**
- Create: `src/ledgerlens/vlm/runtime.py`, `tests/phase03/p3_helpers.py`
- Test: `tests/phase03/test_runtime_guards.py`

**Interfaces:**
- Consumes: `check_model_dir`, `CandidatePin` (Task 2); transformers `AutoProcessor`, `AutoModelForImageTextToText`.
- Produces:
  ```python
  @dataclass(frozen=True) class PixelBudget: name: str; min_pixels: int; max_pixels: int
  BUDGETS: dict[str, PixelBudget]                  # "S", "M", "L" from Global Constraints
  MAX_NEW_TOKENS = 2048; MAX_TIME_S = 120.0; MAX_INPUT_TOKENS = 16384
  @dataclass(frozen=True) class GenerationResult: text: str; truncated: bool; input_tokens: int; image_tokens: int; output_tokens: int; seconds: float; peak_allocated_bytes: int; peak_reserved_bytes: int
  @dataclass(frozen=True) class VlmUnavailable: reason: Literal["no_cuda", "cuda_oom", "input_too_large", "runtime_error"]; detail: str
  def run_guarded(fn: Callable[[], T]) -> T | VlmUnavailable        # OOM -> cuda_oom after torch.cuda.empty_cache(); other RuntimeError -> runtime_error (type name only)
  class VlmRuntime:
      def __init__(self, model, processor, model_revision: str) -> None
      @classmethod def load(cls, model_dir: Path, budget: PixelBudget, pin: CandidatePin | None = None) -> "VlmRuntime | VlmUnavailable"
      def generate(self, messages: list[dict], max_new_tokens: int = MAX_NEW_TOKENS) -> GenerationResult | VlmUnavailable
      model_revision: str                                              # "Qwen/Qwen3.5-4B@851bf6e8", or the folder name without a pin
  ```
  `p3_helpers.py` produces `FakeRuntime(replies)`: `replies` items are `str`, `(str, truncated: bool)` or `VlmUnavailable`; attributes `calls: list[list[dict]]` (the messages of each `generate` call) and `model_revision = "fake/model@00000000"`; `generate` returns `GenerationResult` with zero memory and one second. It also re-exports the phase 02 helpers (`make_pdf`, `make_png`, `png_header_only`, `make_invoice_png`, `make_text_pdf`) by adding `tests/phase02` to `sys.path`.

- [ ] **Step 1: Write failing tests** with fake model and processor classes defined in the test file; the loaders are module-level functions `_load_processor(model_dir, budget)` and `_load_model(model_dir)` that tests patch:
  - `test_load_passes_the_safe_arguments`: the recorded model kwargs include `trust_remote_code=False`, `use_kernels=False`, `local_files_only=True`, `dtype=torch.bfloat16`, `attn_implementation="sdpa"`; the processor kwargs include `local_files_only=True`, `trust_remote_code=False`, `min_pixels=1048576`, `max_pixels=2359296` for budget M.
  - `test_unsupported_model_type_is_refused_before_any_loader_runs`: loaders patched to raise `AssertionError`; a `llava` config gives `UnsupportedModelError`.
  - `test_no_cuda_returns_unavailable`: `torch.cuda.is_available` patched to False; `load` returns `VlmUnavailable` with `reason == "no_cuda"`.
  - `test_generate_uses_greedy_decoding_with_the_pinned_limits`: the fake model records `do_sample=False`, `max_new_tokens=2048`, `max_time=120.0` and no `temperature`, `top_p`, `repetition_penalty` or `presence_penalty` key.
  - `test_enable_thinking_false_only_when_the_template_defines_it`: a template string containing `enable_thinking` makes `apply_chat_template` receive `enable_thinking=False`; one without it receives no such key.
  - `test_output_without_an_end_token_is_marked_truncated`: new tokens whose last id is not an end-of-sequence id give `truncated=True`; ending in one gives `False`.
  - `test_oom_in_generate_is_unavailable_clears_the_cache_and_the_next_call_works`: the first call raises `torch.cuda.OutOfMemoryError` and returns `reason == "cuda_oom"`, `torch.cuda.empty_cache` is called once, the second call returns a `GenerationResult`.
  - `test_oom_in_load_is_unavailable`.
  - `test_input_over_the_cap_is_refused_before_generate`: 16385 input tokens give `reason == "input_too_large"` and the fake model's `generate` is never called.
- [ ] **Step 2: Run** the file. Expected: FAIL.
- [ ] **Step 3: Implement.** `generate` builds inputs with `processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **template_kwargs)`, moves them to the model device, calls `model.generate(**inputs, do_sample=False, max_new_tokens=..., max_time=MAX_TIME_S)`, and decodes only the new tokens with `skip_special_tokens=True`. Reset peak-memory counters before the call and wrap it in `torch.cuda.synchronize()` for timing. Image tokens are the count of `config.image_token_id` in the input ids. End-of-sequence ids come from `model.generation_config.eos_token_id` (int or list) plus the tokenizer's.
- [ ] **Step 4: Run** the file. Expected: `9 passed`.
- [ ] **Step 5: Real out-of-memory test (opt-in)** in `tests/phase03/test_real_model.py`, skipped unless `LEDGERLENS_RUN_GPU_TESTS=1`: `test_real_oom_is_controlled`: `run_guarded(lambda: torch.empty(1 << 41, dtype=torch.uint8, device="cuda"))` returns `VlmUnavailable` with `reason == "cuda_oom"`, and a following `torch.empty(1 << 20, device="cuda")` succeeds. Run it with `$env:LEDGERLENS_RUN_GPU_TESTS="1"`. Expected: `1 passed`.
- [ ] **Step 6: Checkpoint.** `git status --short` lists the new source, helper and test files.

### Task 5: Real-model smoke (the GPU and offline proof)

**Files:**
- Create: `scripts/vlm_smoke.py`; at run time `artifacts/phase03/gpu-proof.json`
- Modify: `tests/phase03/test_real_model.py` (add the test below)

**Interfaces:**
- Consumes: `VlmRuntime`, `BUDGETS` (Task 4); `check_model_dir`, `load_pins` (Task 2); the 0.8B model folder (Task 3).
- Produces: `artifacts/phase03/gpu-proof.json` with keys `torch_version`, `cuda_runtime`, `device_name`, `capability`, `model_device`, `dtype`, `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `peak_reserved_bytes`, `device_total_bytes`, `spilled`, `load_seconds`, `generate_seconds`, `input_tokens`, `image_tokens`, `output_tokens`, `text`, `control_blocked`, `network_blocked_during_run`, `nvidia_smi` (temperature, power draw, SM clock, memory used), `ac_power`, `env` (the four offline flags), `git_head`, `generated_at_utc`, `command`. Exit 0 only when `model_device` starts with `cuda`, `dtype` is `torch.bfloat16`, `text` is non-empty, both network keys are true, and `spilled` is false.

- [ ] **Step 1: Write the opt-in test** `test_smoke_script_proves_cuda_bf16_offline`: runs `scripts/vlm_smoke.py --model qwen3.5-0.8b --budget M` with `subprocess` and asserts return code 0 and the JSON keys above. Skipped unless `LEDGERLENS_RUN_GPU_TESTS=1`.
- [ ] **Step 2: Implement the script.** It is self-contained on purpose (its own `nvidia-smi` sampler, and it reads the train index directly for the first invoice), so the GPU proof does not depend on later tasks. Block sockets in-process (`socket.socket.connect` and `socket.create_connection` raise `OSError`), run a control connect to `("127.0.0.1", 9)` that must raise (`control_blocked`), then load the runtime from `models/vlm/<name>` with the pin, take the first synthetic train invoice page (`page-1.png` in its folder), and ask the fixed question `What is the document number printed on this page? Answer with the number only.` with `max_new_tokens=64`. Record whether the answer contains the truth document number as information, not as a pass condition.
- [ ] **Step 3: Run** `LedgerLens\Scripts\python.exe scripts\vlm_smoke.py --model qwen3.5-0.8b --budget M`. Expected: exit 0, the JSON written, `spilled` false, and `image_tokens` equal to 2080 (the count for a 1275 x 1650 page at budget M; a different value means the processor is not applying the budget, so fix that before going on). If it fails because Qwen3.5 does not run on this stack (an exception, or more than 5 minutes for one page), stop: do not start stage 2, record the exact failure, and report. That is a blocker for the phase file's "real base VLM inference" item.
- [ ] **Step 4: Run the opt-in test.** Expected: `1 passed`.
- [ ] **Step 5: Checkpoint.** Stage 2 (Task 16) may now run. `git status --short` lists the script and the test change.

### Task 6: Output schema and parser

**Files:**
- Create: `src/ledgerlens/vlm/schema.py`, `src/ledgerlens/vlm/parse.py`
- Test: `tests/phase03/test_parse.py`

**Interfaces:**
- Consumes: `ledgerlens.extract.schema.MAX_LINES`.
- Produces:
  ```python
  # schema.py
  MAX_STRING_CHARS = 200; MAX_OUTPUT_CHARS = 32768; MAX_JSON_DEPTH = 4
  HEADER_STRING_FIELDS = ("supplier_name", "supplier_tax_id", "document_number", "document_date", "due_date", "po_reference", "currency", "subtotal", "tax_total", "total")
  LINE_STRING_FIELDS = ("sku", "description", "quantity", "unit", "unit_price", "tax_rate_percent", "line_total", "tax_amount")
  class VlmLine(BaseModel)      # strict, extra="forbid", frozen; each field str | None = None, max_length 200
  class VlmOutput(BaseModel)    # same config; document_type: Literal["invoice","purchase_order","goods_receipt","other"] | None = None; the ten header fields str | None = None; lines: tuple[VlmLine, ...] = () with max_length 50
  # parse.py
  class ParseCode(str, Enum)    # EMPTY="empty", TOO_LARGE="too_large", TRUNCATED="truncated", NOT_JSON="not_json", PROSE_AROUND_JSON="prose_around_json", MULTIPLE_BLOCKS="multiple_blocks", DUPLICATE_KEY="duplicate_key", TOO_DEEP="too_deep", SCHEMA="schema"
  class VlmParseError(ValueError)   # .code: ParseCode; the message is a fixed string and never contains reply text
  def parse_output(text: str, truncated: bool = False) -> VlmOutput
  ```
  Order inside `parse_output`: truncated flag, empty, size, fence handling (exactly one fenced block is accepted, two or more give `MULTIPLE_BLOCKS`), `json.loads` with a duplicate-key hook (a failure gives `PROSE_AROUND_JSON` when the text contains `{`, else `NOT_JSON`), depth check, then strict schema validation (`SCHEMA`, message built from the first error's location and type only).

- [ ] **Step 1: Write failing tests** (input to expected):
  - `test_valid_object_parses`: `'{"document_type": "invoice", "total": "GBP 14,253.33", "lines": []}'` gives `total == "GBP 14,253.33"` and `lines == ()`.
  - `test_omitted_keys_are_none`: `'{}'` gives every header field `None` and `lines == ()`.
  - `test_one_fenced_block_is_accepted`: ```` ```json\n{"total": null}\n``` ```` parses; two fenced blocks raise `MULTIPLE_BLOCKS`.
  - `test_prose_around_json_is_rejected`: `'Sure! {"total": null}'` raises `PROSE_AROUND_JSON`; so does `'{"a": "1"} {"b": "2"}'` (two objects).
  - `test_non_object_and_non_json`: `'[]'` raises `SCHEMA`; `'hello'` raises `NOT_JSON`.
  - `test_duplicate_key_is_rejected`: `'{"total": "1", "total": "2"}'` raises `DUPLICATE_KEY`.
  - `test_unknown_key_and_wrong_types_are_schema_errors`: `'{"bogus": "x"}'` and `'{"total": 1234.5}'` and `'{"lines": [{"quantity": 3}]}'` each raise `SCHEMA`.
  - `test_bounds`: a 201-character string raises `SCHEMA`; 51 lines raise `SCHEMA`; 50 lines parse; `"x" * 40000` raises `TOO_LARGE` before any JSON parsing; `'{"lines": [[[[[]]]]]}'` raises `TOO_DEEP`.
  - `test_truncated_reply_is_invalid_even_when_it_parses`: `parse_output('{"total": null}', truncated=True)` raises `TRUNCATED`; `''` and `'  '` raise `EMPTY`.
  - `test_error_messages_never_contain_reply_text`: `parse_output('{"bogus_SECRET": "x"}')` raises an error whose `str()` does not contain `SECRET`.
- [ ] **Step 2: Run** `pytest tests\phase03\test_parse.py`. Expected: FAIL.
- [ ] **Step 3: Implement** the interface above. Validate with `VlmOutput.model_validate_json(text)` after the duplicate-key and depth checks: a strict model rejects a Python `list` for a `tuple` field, but accepts a JSON array through the JSON path.
- [ ] **Step 4: Run** the file. Expected: all pass.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths.

### Task 7: Mapping to the canonical types

**Files:**
- Create: `src/ledgerlens/vlm/mapping.py`
- Test: `tests/phase03/test_mapping.py`

**Interfaces:**
- Consumes: `VlmOutput`, `VlmLine` (Task 6); `ledgerlens.domain.documents.Header`; `ledgerlens.domain.values.FieldState`, `FieldValue`; `ledgerlens.extract.dates.parse_date`; `ledgerlens.extract.money.parse_money`, `EXPONENTS`; `ledgerlens.extract.header.CURRENCY_CODE`; `ledgerlens.extract.schema.ExtractedLine`.
- Produces:
  ```python
  MONTH_NAME_FORMATS = ("%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%d %B %Y")
  KIND_BY_TYPE: dict[str | None, str]   # invoice->invoice, purchase_order->po, goods_receipt->gr, other->unknown, None->unknown
  @dataclass(frozen=True) class MappedDocument: kind: str; header: Header; lines: tuple[ExtractedLine, ...]
  def read_date(raw: str | None) -> FieldValue
  def read_currency(raw: str | None) -> FieldValue
  def read_money(raw: str | None, header_currency: str | None) -> FieldValue   # header money: own code, else header currency, else UNKNOWN
  def map_output(output: VlmOutput) -> MappedDocument
  ```
  Rules, mirroring `extract/header.py` and `extract/lines.py`: empty or whitespace text is NULL. Currency is PRESENT only when it fully matches `[A-Z]{3}`, else INVALID. Header money takes the first `CURRENCY_CODE` match inside its own string if that code is in `EXPONENTS`, else the header currency, else UNKNOWN with the raw text kept; the amount goes through `parse_money`. Line money cells take the header currency only (UNKNOWN when there is none). Line quantity and `tax_rate_percent` must match `^\d+(?:\.\d{1,3})?$` (else INVALID) and are stored as `format(Decimal(text).normalize(), "f")`. Line `unit` must match `^[A-Z]{2,4}$` (else INVALID). Line refs are `L001`, `L002`, and so on. Symbols are never mapped to codes.

- [ ] **Step 1: Write failing tests:**
  - `test_dates`: `read_date("2026-06-03")` is PRESENT `date(2026, 6, 3)`; `"03-Jan-1994"` PRESENT `date(1994, 1, 3)`; `"3 January 1994"` PRESENT `date(1994, 1, 3)`; `"31/12/2021"` PRESENT `date(2021, 12, 31)`; `"03/04/2021"` AMBIGUOUS; `"2021-02-30"` INVALID; `""` and `None` NULL.
  - `test_currency`: `"GBP"` PRESENT with normalized `"GBP"`; `"$"` INVALID; `"gbp"` INVALID; `None` NULL.
  - `test_money_follows_the_phase_02_rule`: `read_money("GBP 13,327.45", None)` is PRESENT `Money(Decimal("13327.45"), "GBP", 2)`; `read_money("13,327.45", "GBP")` the same; `read_money("EUR 5.00", "USD")` is PRESENT in EUR (own code wins); `read_money("€1.234,50", "EUR")` is PRESENT `Decimal("1234.50")` EUR; `read_money("$ 13,327.45", None)` and `read_money("13,327.45", None)` and `read_money("CHF 10.00", None)` are UNKNOWN with `raw` kept; `read_money("10.00", "CHF")` is UNSUPPORTED.
  - `test_lines_follow_the_phase_02_rule`: with header currency `"GBP"`, line `quantity "10"` gives normalized `"10"`; `"1,5"` INVALID; `unit "KG"` PRESENT; `"kg"` INVALID; `line_total "6,056.50"` gives `Money(Decimal("6056.50"), "GBP", 2)`; with no header currency the same line total is UNKNOWN; refs run `L001`, `L002`.
  - `test_kind_mapping`: the four `document_type` values and `None` map to `invoice`, `po`, `gr`, `unknown`, `unknown`.
  - `test_missing_fields_become_null_never_zero` (Review Focus 5): `map_output(VlmOutput())` gives every header field `state is FieldState.NULL` with `normalized is None`, and `lines == ()`; an explicit `"total": ""` also gives NULL.
  - `test_no_evidence_and_unverified`: every PRESENT field in a fully filled output has `evidence == ()` and `verification == "unverified"`.
- [ ] **Step 2: Run** `pytest tests\phase03\test_mapping.py`. Expected: FAIL.
- [ ] **Step 3: Implement** the interface and rules above.
- [ ] **Step 4: Run** the file. Expected: all pass.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths.

### Task 8: Prompts, gold JSON and the oracle round trip

**Files:**
- Create: `src/ledgerlens/vlm/prompts.py`
- Test: `tests/phase03/test_prompts.py`

**Interfaces:**
- Consumes: `parse_output`, `ParseCode` (Task 6); `map_output` (Task 7); `AnnotationDocument` (phase 01); `score_header`, `score_lines` (phase 02); `data/synthetic/train/` and `manifests/index/dev_synthetic_train.jsonl`.
- Produces:
  ```python
  INSTRUCTION: str                      # a draft in this task; frozen in Task 17
  EXEMPLAR_SEED = 0
  def instruction_hash() -> str         # SHA-256 hex of INSTRUCTION
  def prompt_fingerprint(exemplar_ids: Sequence[str]) -> str   # SHA-256 over INSTRUCTION and the ids
  @dataclass(frozen=True) class Exemplar: document_id: str; kind: str; pages: tuple[Image.Image, ...]; answer: str
  def gold_json(annotations: AnnotationDocument, document_kind: str) -> str
  def select_exemplar_ids(train_rows: Sequence[dict], line_count_of: Callable[[dict], int], seed: int = EXEMPLAR_SEED) -> tuple[str, str, str]   # (invoice, po, gr)
  def retry_instruction(code: ParseCode) -> str
  def build_messages(pages: Sequence[Image.Image], exemplars: Sequence[Exemplar] = (), retry_code: ParseCode | None = None) -> list[dict]
  ```
  Messages use the processor's chat format: each user turn is `{"role": "user", "content": [{"type": "image", "image": <PIL image>} per page, {"type": "text", "text": INSTRUCTION}]}`; each exemplar adds that user turn and `{"role": "assistant", "content": [{"type": "text", "text": answer}]}` before the target turn; a `retry_code` appends a second text item `retry_instruction(code)` to the target turn. `gold_json` reads the annotation `raw` strings by field name (header names as they are; lines from `line_<n>_<field>` with `tax_rate` mapped to `tax_rate_percent`), uses null for anything not annotated, and maps the kind to the schema's `document_type` (`po` to `purchase_order`, `gr` to `goods_receipt`). Exemplar rules: one invoice, one purchase order, one goods receipt; single page; 3 or 4 lines; three different `group_keys.vendor_id` values; drawn with `random.Random(seed)` from the sorted candidates.

- [ ] **Step 1: Write failing tests:**
  - `test_instruction_names_every_schema_key_and_the_copy_rule`: each of `HEADER_STRING_FIELDS`, `LINE_STRING_FIELDS`, `document_type` and `lines` appears in `INSTRUCTION`; it contains `exactly as printed`, `null`, `three-letter code` and `symbol`.
  - `test_instruction_hash_is_stable`: two calls agree; 64 hex characters.
  - `test_select_exemplar_ids_is_deterministic_and_valid`: on the real train rows, two calls return the same three ids; they are one invoice, one `po`, one `gr`; each row has `split == "train"`, `page_count == 1` and 3 or 4 lines; the vendor ids differ pairwise.
  - `test_gold_json_uses_printed_values`: for `TX-ANY-787840-INV1` (train), `parse_output(gold_json(...))` gives `total == "GBP 14,253.33"`, `document_date == "2026-06-03"`, `currency == "GBP"`, three lines, first `line_total == "6,056.50"`, and `tax_amount is None`.
  - `test_oracle_round_trip_scores_all_correct`: for 12 train documents (the first four of each kind in sorted id order), gold JSON through `parse_output` and `map_output` scores against the truth header with no outcome in `{"wrong", "missing", "flagged", "extra"}`; for the invoices among them `score_lines` gives `fp == 0` and `fn == 0` and `tp` equal to the truth line count. Assert that the data folders exist so the test fails loudly instead of skipping.
  - `test_build_messages_shapes`: zero-shot gives one user message whose content is one image item per page then one text item equal to `INSTRUCTION`; three exemplars give 6 earlier messages then the target; a `retry_code` adds a second text item containing the code's wording and no document text.
  - `test_prompt_fingerprint_changes_with_the_exemplar_ids`.
- [ ] **Step 2: Run** `pytest tests\phase03\test_prompts.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** Write a draft `INSTRUCTION`: field definitions follow the phase 01 ground-truth conventions per document kind (read `docs/datasets/` and a few train `annotations.json` files first), values copied exactly as printed, null for anything absent, `currency` only when a three-letter code is printed and null when only a symbol is, and a reply that is the JSON object alone.
- [ ] **Step 4: Run** the file. Expected: all pass. If the oracle test shows a field the mapping cannot reproduce, fix the mapping or the gold builder, not the scorer.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths.

### Task 9: Document route with retry, ingestion reuse and the `vlm` route value

**Files:**
- Create: `src/ledgerlens/vlm/route.py`
- Modify: `src/ledgerlens/extract/schema.py` (`ExtractedDocument.route` gains `"vlm"`)
- Test: `tests/phase03/test_route.py`

**Interfaces:**
- Consumes: `FakeRuntime` (Task 4); `build_messages`, `retry_instruction` (Task 8); `parse_output`, `ParseCode`, `VlmParseError` (Task 6); `map_output` (Task 7); the phase 02 functions `resolve_input`, `check_size`, `detect_kind`, `run_isolated`, `DPI`.
- Produces:
  ```python
  @dataclass(frozen=True) class VlmDocumentResult:
      status: Literal["ok", "invalid", "unavailable"]
      document: ExtractedDocument | None
      attempts: int
      first_attempt_valid: bool
      failure_code: str | None          # a ParseCode value or a VlmUnavailable reason
      raw_texts: tuple[str, ...]
      generations: tuple[GenerationResult, ...]
  def extract_document(path: Path, allowed_root: Path, work_dir: Path, runtime, exemplars: Sequence[Exemplar] = ()) -> VlmDocumentResult
  ```
  `extract_document` repeats the first steps of `ledgerlens.pipeline.process_document` (resolve, size check, copy to `work_dir/original.bin`, SHA-256, kind detection, the isolated worker job with `dpi=DPI`), opens each page PNG as RGB, and raises `IngestError` for hostile input before any model call. It does not edit `pipeline.py`. The `ExtractedDocument` it returns has `route="vlm"`, `provenance.engine_revision=runtime.model_revision` and `provenance.dpi=150`.

- [ ] **Step 1: Write failing tests** (use `make_invoice_png`, `make_pdf`, `make_png`, `png_header_only` from `p3_helpers`):
  - `test_route_value_vlm_is_accepted`: `ExtractedDocument(route="vlm", ...)` validates.
  - `test_valid_first_reply_gives_ok_with_one_attempt`: reply `'{"document_type": "invoice", "document_number": "INV-100234", "total": "1,250.00 USD"}'` on the invoice PNG gives `status == "ok"`, `attempts == 1`, `first_attempt_valid is True`, `document.route == "vlm"`, total PRESENT `Money(Decimal("1250.00"), "USD", 2)`, `provenance.engine_revision == "fake/model@00000000"`.
  - `test_invalid_then_valid_uses_exactly_one_retry`: replies `["not json", valid]` give `attempts == 2`, `first_attempt_valid is False`, `status == "ok"`; the second call's messages contain `retry_instruction(ParseCode.NOT_JSON)`.
  - `test_two_invalid_replies_give_invalid_with_no_third_call`: `len(runtime.calls) == 2`, `status == "invalid"`, `failure_code == "not_json"`, `document is None`.
  - `test_truncated_reply_is_retried`: reply `('{"total": null}', True)` then a valid one gives `attempts == 2`.
  - `test_unavailable_runtime_is_not_retried` (Review Focus 3): a `VlmUnavailable("cuda_oom", ...)` reply gives `status == "unavailable"`, `attempts == 1`, one call.
  - `test_pages_reach_the_runtime_as_rgb_images_in_order`: a 2-page PDF gives two PIL images with `mode == "RGB"` in the target turn.
  - `test_hostile_inputs_are_rejected_before_any_model_call` (parametrised; each asserts `runtime.calls == []`): text bytes named `x.pdf` give `IngestCode.UNSUPPORTED_TYPE`; `make_pdf(9)` gives `TOO_MANY_PAGES`; `png_header_only(30000, 30000)` gives `TOO_MANY_PIXELS`; `MAX_FILE_BYTES + 1` bytes give `TOO_LARGE`; a path outside `allowed_root` gives `PATH_REJECTED`; a symlink gives `PATH_REJECTED` (skip only when the OS refuses to create it, as in phase 02).
- [ ] **Step 2: Run** `pytest tests\phase03\test_route.py`. Expected: FAIL.
- [ ] **Step 3: Implement** the route and the one-word schema change.
- [ ] **Step 4: Run** `pytest tests\phase03 tests\phase02 -q -p no:cacheprovider`. Expected: all pass, with the phase 02 count unchanged.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new route and test, and `src/ledgerlens/extract/schema.py`.

### Task 10: Shared script support and the split guards

**Files:**
- Create: `scripts/vlm_common.py`
- Test: `tests/phase03/test_vlm_common.py`

**Interfaces:**
- Consumes: `run_baseline` (imported from `scripts/`: `load_documents`, `fatura_truth_header`, `synthetic_truth`, `_empty_prediction`); the train indexes and folders.
- Produces:
  ```python
  BENCHMARK_SPLIT = "validation"; DEV_SPLIT = "train"
  def require_split(split: str, allowed: str) -> None     # prints "refused: ..." and raises SystemExit(2) unless split == allowed
  @dataclass(frozen=True) class BenchDocument: id: str; dataset: str; source: Path; truth_header: Header; truth_lines: tuple; truth_kind: str; pages: int; template: str | None; annotations: Path | None; scenario_labels: tuple[str, ...]
  def load_documents(dataset: Literal["synthetic", "fatura"], split: str, allowed: str) -> list[BenchDocument]   # sorted by id
  def draw_train_sample(dataset: str, n: int, seed: int = 0) -> list[BenchDocument]
  def first_two_page_train_invoice() -> BenchDocument
  def is_priced_document(doc: BenchDocument) -> bool       # truth has lines and every line carries a line_total
  def gpu_sample() -> dict                                # nvidia-smi temperature, power draw, SM clock, memory used, plus ac_power (psutil battery state); {"error": ...} on failure
  ```
  Validation documents come from `run_baseline.load_documents`; train documents use `manifests/index/dev_synthetic_train.jsonl` with `data/synthetic/train/<transaction_id>/<document_id>/` and the FATURA rows with `split == "train"` with truth under `data/interim/fatura/converted/train/<transaction_id>/<document_id>/fatura.json`. The `template` is the FATURA `transaction_id`.

- [ ] **Step 1: Write failing tests:**
  - `test_require_split_exits_2_for_other_splits`: `require_split("calibration", "validation")` and `require_split("validation", "train")` raise `SystemExit` with code 2.
  - `test_benchmark_loader_returns_the_validation_documents`: synthetic gives 202 documents, FATURA 1600 with 8 distinct `template` values and 200 each.
  - `test_dev_loader_returns_train_documents_only`: synthetic gives 1200, FATURA 7600; their ids are disjoint from the validation ids.
  - `test_wrong_split_for_the_caller_is_refused`: `load_documents("synthetic", "train", allowed="validation")` and `load_documents("fatura", "calibration", allowed="train")` raise `SystemExit` code 2.
  - `test_draw_train_sample_is_deterministic`: same arguments give the same 30 sorted ids.
  - `test_first_two_page_train_invoice`: returns an invoice with `pages == 2`.
  - `test_is_priced_document`: true for an invoice and for a purchase order, false for a goods receipt.
  - `test_no_phase03_file_names_the_calibration_or_locked_paths`: over `src/ledgerlens/vlm/*.py`, `src/ledgerlens/eval/bootstrap.py` and every phase 03 script except `vlm_common.py`, neither `calibration` nor `locked_test` occurs.
- [ ] **Step 2: Run** `pytest tests\phase03\test_vlm_common.py`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the file. Expected: all pass.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths.

### Task 11: Screening subset

**Files:**
- Create: `scripts/make_screening_subset.py`; at run time `manifests/index/phase03_fatura_screening.jsonl`
- Test: `tests/phase03/test_subset.py`

**Interfaces:**
- Consumes: `load_documents` (Task 10).
- Produces: `def select_screening_subset(rows: Sequence[dict], per_template: int = 25, seed: int = 0) -> list[dict]` (rows are index rows with `document_id` and `transaction_id`; returns rows sorted by `document_id`).

- [ ] **Step 1: Write failing tests:** `test_25_per_template_across_8_templates` (on the real validation rows: 200 rows, every template 25); `test_selection_is_deterministic_and_sorted`; `test_every_selected_row_is_a_validation_row`; `test_too_few_rows_in_a_template_raises_value_error`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Per template (sorted), `random.Random(seed).sample(sorted_document_ids, per_template)`. The script writes the JSONL and prints the count and the SHA-256 of the file.
- [ ] **Step 4: Run the tests.** Expected: `4 passed`. Then run `LedgerLens\Scripts\python.exe scripts\make_screening_subset.py` and keep the printed SHA-256 for Task 17.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the script, the test and the manifest.

### Task 12: Benchmark runner

**Files:**
- Create: `scripts/run_vlm_benchmark.py`
- Test: `tests/phase03/test_run_benchmark.py`

**Interfaces:**
- Consumes: `extract_document` (Task 9); `load_documents`, `gpu_sample` (Task 10); phase 02 `score_header`, `score_lines`, `summarise`; `run_baseline._empty_prediction`; `FakeRuntime` (Task 4).
- Produces:
  ```python
  def config_hash(parts: Mapping[str, object]) -> str                # SHA-256 of canonical JSON; parts: model revision, prompt fingerprint, decoding, budget, thinking flag, dataset (never the subset)
  def record_is_complete(path: Path, expected_hash: str) -> bool     # parses, "complete" is true, config_hash matches
  def write_record(path: Path, record: dict) -> None                 # temp file then os.replace
  def summarise_records(records: Sequence[dict], documents: Sequence[BenchDocument]) -> dict
  def main(argv: Sequence[str] | None = None, runtime=None) -> int
  ```
  CLI: `--model NAME --mode {zero_shot,few_shot} --budget {S,M,L} --dataset {synthetic,fatura} --subset {all,screening,non_screening} [--limit N] [--split validation]`. Run folder `artifacts/phase03/runs/<dataset>-<model>-<mode>-<budget>/` holds `<document_id>.json` and `telemetry.jsonl` (a `gpu_sample` at start, every 25 executed documents and the end). Summary `artifacts/phase03/summary-<dataset>-<model>-<mode>-<budget>-<subset>.json`. Exit codes: 0 done, 2 refused split, 3 five unavailable results in a row. A per-document record holds: `id, config_hash, complete, status, attempts, first_attempt_valid, failure_code, raw_texts, outcomes, lines, kind_truth, kind_pred, tokens {input, image, output}, seconds_total, cold, peak_allocated_bytes, peak_reserved_bytes, spilled, template, scenario_labels`. `cold` is true for the first document executed in each process. A status other than `ok` scores as an empty prediction. An `IngestError` from the route is recorded as `status: "ingest_error"` with `failure_code` set to the error code value, and also scores as an empty prediction. The summary mirrors the phase 02 keys (`dataset, split, documents, header, lines, classification, latency, peak_rss_mib, git_head, generated_at_utc, command`) and adds `lines_priced` (line counts and F1 over `is_priced_document` documents only), `validity {first_attempt_valid, final_valid, truncated, retried, invalid_after_retry, unavailable}`, `tokens`, `latency {cold_s, warm_p50_s, warm_p95_s}` (per page, warm = not cold), `memory {peak_allocated_mib, peak_reserved_mib, device_total_mib, spilled_documents}` (a document is spilled when its peak reserved bytes exceed the device total, which means the driver used shared system memory), `localisation {"available": false}`, and the D18 fields: model repo and revision, file hashes, library versions, prompt fingerprint, configuration hash, seeds, subset file hash, git working-tree state, GPU state.

- [ ] **Step 1: Write failing tests** (a `FakeRuntime` is passed to `main`):
  - `test_other_splits_exit_2`: run as a subprocess with `--split train` and with `--split calibration`: return code 2 both times.
  - `test_resume_skips_complete_records_and_reruns_a_half_written_one` (Review Focus 2): a run folder holds one complete record, one record cut off in the middle of its JSON, and one complete record with a different `config_hash`; over those three documents the fake runtime is called exactly twice, and the first record's bytes are unchanged.
  - `test_write_record_never_leaves_partial_content`: with `os.replace` patched to raise, no file exists at the final path.
  - `test_five_unavailable_in_a_row_exit_3_but_invalid_replies_never_do`: five scripted `VlmUnavailable("cuda_oom", ...)` give exit 3 after the fifth document; ten invalid replies give exit 0.
  - `test_unavailable_input_too_large_does_not_count_toward_the_stop`.
  - `test_invalid_reply_scores_as_an_empty_prediction`: every PRESENT truth field is `missing`, and `lines` is `tp == 0`.
  - `test_oracle_runtime_scores_perfectly`: a runtime replaying `gold_json` from each document's annotations, over the first 6 synthetic validation documents by id, gives header micro-F1 `1.0`.
  - `test_config_hash_changes_with_model_revision_prompt_budget_and_mode_but_not_with_the_subset`.
  - `test_summary_reports_first_attempt_and_final_validity_separately`.
  - `test_lines_priced_excludes_documents_without_truth_totals`: a goods receipt predicted perfectly adds fp and fn to `lines` and nothing to `lines_priced`.
  - `test_spilled_documents_are_counted`: a record whose peak reserved bytes exceed the device total is counted in `memory.spilled_documents`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Per document: render and extract with `extract_document`; score exactly as `run_baseline.main` does; write the record atomically. Build the exemplars once per process for `few_shot` (`select_exemplar_ids` then rendered through the ingestion path).
- [ ] **Step 4: Run** the file. Expected: all pass.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths. The first real-model run of this runner is Task 19 step 1, after the protocol commit. No validation document is run before then.

### Task 13: Selection rule, statistics and the summary script

**Files:**
- Create: `src/ledgerlens/vlm/selection.py`, `src/ledgerlens/eval/bootstrap.py`, `scripts/summarise_phase03.py`
- Test: `tests/phase03/test_selection.py`, `tests/phase03/test_bootstrap.py`, `tests/phase03/test_summarise_phase03.py`

**Interfaces:**
- Produces:
  ```python
  # selection.py
  LATENCY_CAP_S = 20.0; TIE_DELTA = 0.02; PROBE_HEADROOM_BYTES = 3 * 1024**3
  @dataclass(frozen=True) class ConfigScore: model: str; size_billion: float; mode: str; budget: str; synthetic_header_f1: float; synthetic_priced_line_f1: float; fatura_header_f1: float; warm_p50_s: float; ineligible_reason: str | None = None
  def score_of(c: ConfigScore) -> float                                    # mean of synthetic header F1, synthetic priced-line F1 (amendment A1) and FATURA-subset header F1
  def best_mode_per_model(configs: Sequence[ConfigScore]) -> list[ConfigScore]
  def rank(configs: Sequence[ConfigScore], latency_cap_s: float = LATENCY_CAP_S, tie_delta: float = TIE_DELTA) -> list[ConfigScore]
  def choose(ranking: Sequence[ConfigScore], probe_passes: Callable[[ConfigScore], bool]) -> tuple[ConfigScore | None, ConfigScore | None]   # (primary, fallback)
  # bootstrap.py
  def micro_f1_from_counts(counts: np.ndarray) -> float                    # columns: correct, wrong, missing, flagged, extra
  def paired_bootstrap_difference(counts_a: np.ndarray, counts_b: np.ndarray, resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]   # (mean difference, 2.5th, 97.5th percentile)
  ```
  `size_billion` is parsed from the model name (`4b` gives 4, `2b` gives 2, `0.8b` gives 0.8). `rank` applies D15: configurations over the latency cap are ineligible (reason recorded) unless every configuration is over it, in which case the cap is dropped and each keeps a note; it uses the grouped tie rule from "Calls made in this plan". `choose` runs down the ranking until `probe_passes` is true (primary); the fallback is the highest-ranked passing configuration of size 2 or less that is not the primary (if the primary is itself size 2 or less, the next passing configuration).
  `summarise_phase03.py` reads the run folders and summaries and writes `artifacts/phase03/selection.json` and `artifacts/phase03/report-tables.md`: per-configuration scores (with both the all-documents and the priced-document line F1); the winner and the OCR and native baselines re-summarised from `artifacts/phase02/runs/<run>/<id>.json` over exactly the same document ids; the same on the 1400 non-screening FATURA documents; per-template and per-kind breakdowns; the paired bootstrap; the currency audit (synthetic `ambiguous_currency` documents where the model returned a definite currency, as a count).

- [ ] **Step 1: Write failing tests:**
  - `test_highest_mean_score_ranks_first`.
  - `test_models_within_0_02_tie_to_the_smaller_then_the_lower_p50`: scores 0.700 (size 4, p50 9 s) and 0.685 (size 2, p50 5 s) rank the size 2 first; 0.700 and 0.678 rank the size 4 first; two size-4 models within 0.02 rank by lower p50.
  - `test_latency_over_20_s_is_ineligible_unless_every_configuration_is`.
  - `test_best_mode_per_model_keeps_the_higher_score`.
  - `test_choose_runs_down_the_ranking_until_a_probe_passes`: a failing first candidate is skipped; the primary is the first passing one.
  - `test_fallback_is_the_highest_ranked_passing_2b_class_model`; `test_fallback_is_the_next_passing_candidate_when_the_primary_is_2b_class`.
  - `test_micro_f1_from_counts_matches_the_phase_02_summarise`: on fixed outcome dictionaries the value equals `summarise(...)["micro"]["f1"]`.
  - `test_identical_inputs_give_a_zero_difference_and_a_zero_width_interval`; `test_a_clear_difference_has_an_interval_above_zero`; `test_bootstrap_is_deterministic_for_a_seed`.
  - `test_baseline_resummary_uses_only_the_requested_ids` and `test_currency_audit_counts_definite_currency_on_ambiguous_documents` (tiny fixture run folders in `tmp_path`).
  - `test_priced_line_f1_ignores_goods_receipt_lines`: a goods receipt predicted perfectly adds fp and fn to the all-documents line counts and nothing to the priced-document counts; the OCR baseline's priced-line F1 is re-summarised from its saved per-document line counts and the ground truth.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Bootstrap by resampling document rows of the count arrays with `numpy.random.default_rng(seed)` and recomputing the micro-F1 of each side on the same resample.
- [ ] **Step 4: Run** the three files. Expected: all pass.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths.

### Task 14: LoRA targets and the fit probe

**Files:**
- Create: `src/ledgerlens/vlm/lora.py`, `scripts/vlm_fit_probe.py`
- Test: `tests/phase03/test_lora_targets.py`

**Interfaces:**
- Consumes: `VlmRuntime`, `BUDGETS` (Task 4); `first_two_page_train_invoice` (Task 10); `gold_json`, `build_messages` (Task 8); the tiny models from Task 1.
- Produces:
  ```python
  PROBE_RANK = 16; PROBE_ALPHA = 32
  def language_model_linear_names(model) -> list[str]     # full PEFT names, language model only
  def lora_target_regex(model) -> str
  def headroom_bytes(device_total: int, baseline_used: int, peak_reserved: int) -> int   # total - (baseline + peak reserved); negative when the driver spilled into system memory
  def probe_passes(headroom: int) -> bool                 # headroom >= PROBE_HEADROOM_BYTES (3 GiB); a negative headroom never passes
  ```
  `vlm_fit_probe.py --model NAME --budget M` loads the runtime, records `baseline_used` (device total minus free, before loading), wraps the model with `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=<regex>)`, enables gradient checkpointing and input gradients, builds one training example from `first_two_page_train_invoice()` (user turn with both pages and the instruction, assistant turn with `gold_json`; labels masked to -100 before the assistant tokens; this masking is for the probe only), runs one forward and backward pass in bfloat16 with no optimiser step and nothing saved, and writes `artifacts/phase03/fit-probe-<model>.json`: `passes` (headroom at least 3 GiB), `headroom_bytes`, `spilled` (peak reserved above the device total; a spill fails the probe), `peak_allocated_bytes`, `peak_reserved_bytes`, `step_seconds`, `input_tokens`, `image_tokens`, `target_regex`, `trainable_parameters`, `budget`, `label: "probe, not training"`.

- [ ] **Step 1: Write failing tests** on the tiny random Qwen3.5 and Qwen3-VL models from Task 1 (build them with the same helper code, copied into `p3_helpers.py` if needed):
  - `test_regex_matches_only_language_model_linears`: after `get_peft_model` with `lora_target_regex(model)`, every trainable parameter name contains `language_model` and none contains `visual`, and at least one `lora_A` exists; for both architectures.
  - `test_names_exclude_the_vision_tower_and_the_head`: no returned name contains `visual` or equals `lm_head`.
  - `test_headroom_arithmetic`: `headroom_bytes(24463 * 2**20, 600 * 2**20, 18000 * 2**20) == 5863 * 2**20` and `probe_passes` of it is True; `headroom_bytes(24463 * 2**20, 600 * 2**20, 25000 * 2**20)` is negative and `probe_passes` of it is False.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the helpers and the script.
- [ ] **Step 4: Run** the file. Expected: all pass. The probe script itself runs in Task 20.
- [ ] **Step 5: Checkpoint.** `git status --short` lists the new paths.

### Task 15: Development tooling (draft, pixel test, timing)

**Files:**
- Create: `scripts/vlm_dev.py`
- Test: `tests/phase03/test_pixel_rule.py`

**Interfaces:**
- Consumes: `draw_train_sample` (Task 10); `extract_document` (Task 9); `BUDGETS` (Task 4); `smart_resize` from `transformers.models.qwen2_vl.image_processing_qwen2_vl`.
- Produces:
  ```python
  def expected_image_tokens(width: int, height: int, budget: PixelBudget, factor: int = 32) -> int
  def choose_budget(mean_f1: Mapping[str, float], mean_tokens: Mapping[str, float], tolerance: float = 0.01) -> str   # fewest tokens within tolerance of the best mean F1
  def estimate_gpu_hours(p50_by_config: Mapping[str, float], screening_pages: int = 417, remaining_full_pages: int = 1400) -> float
  ```
  `vlm_dev.py` subcommands, all train split only: `try --model N --budget B --n K` (runs K train documents, prints raw replies, parse status and scores); `pixel-test --model qwen3.5-4b` (zero-shot with the frozen instruction, budgets S, M and L, 30 FATURA train plus 30 synthetic train documents, writes `artifacts/phase03/pixel-test.json` with the mean header F1 of each sample, tokens and the decision); `timing --model N --mode M --budget B` (10 train documents, 5 synthetic including `first_two_page_train_invoice()` and 5 FATURA: cold, warm p50 and p95, prefill versus decode from a one-token call, tokens, `max_input_tokens`, VRAM; writes `artifacts/phase03/timing-<config>.json`); `timing-estimate` (reads the timing files, prints `estimate_gpu_hours` and whether it is at most 15, and fails when any file's `max_input_tokens` is at or above `MAX_INPUT_TOKENS`); `determinism --model N --mode M --budget B` (10 screening documents twice, byte-identical count, writes `artifacts/phase03/determinism-<config>.json`).

- [ ] **Step 1: Write failing tests:**
  - `test_expected_image_tokens_match_smart_resize`: FATURA 595 x 841 gives 540, 1053 and 2106 tokens at budgets S, M and L; Letter at 150 dpi (1275 x 1650) gives 1008, 2080 and 2080; a 3000 x 4000 page gives 972, 2255 and 4015 (all at most 4096).
  - `test_choose_budget_takes_the_fewest_tokens_within_0_01_of_the_best`: F1 `{S: 0.50, M: 0.60, L: 0.605}` with tokens `{S: 700, M: 1500, L: 3000}` gives `"M"`; F1 `{S: 0.595, M: 0.60, L: 0.605}` gives `"S"`.
  - `test_estimate_gpu_hours_formula`: p50 `{"a": 6.0, "b": 8.0}` gives `(417 * 6 + 417 * 8 + 1400 * 8) / 3600`.
  - `test_few_shot_two_page_worst_case_is_under_the_input_cap`: for each of S, M and L, with `t = expected_image_tokens(1275, 1650, budget)`, `3 * t + 2 * t + 4000 < 16384` (three exemplar pages, a two-page target, and 4000 tokens for four copies of the instruction and three gold answers).
- [ ] **Step 2: Run** `pytest tests\phase03\test_pixel_rule.py`. Expected: FAIL.
- [ ] **Step 3: Implement** the three functions and the subcommands.
- [ ] **Step 4: Run** the file. Expected: `4 passed`.
- [ ] **Step 5: Run the whole phase 03 suite:** `pytest tests\phase03 -q -p no:cacheprovider`. Expected: all pass (opt-in tests skipped), and `pytest tests\phase00 tests\phase01 tests\phase02 -q -p no:cacheprovider` still gives 245 passed.
- [ ] **Step 6: Checkpoint.** `git status --short` lists the new paths. All code is now in place.

### Task 16: Stage 2 downloads

- [ ] **Step 1: Gate.** Task 5 exited 0 and its test passed. Task 1 passed for the Qwen3-VL model. If Task 1 failed, run with `--models qwen3.5-4b,qwen3.5-2b` only.
- [ ] **Step 2: Run** `LedgerLens\Scripts\python.exe scripts\fetch_vlm_models.py --stage 2 --yes > artifacts\phase03\fetch-stage2.txt`. Expected: exit 0; three model folders; their sizes sum to 22801474224 bytes; `configs\vlm_candidates.json` lists every pin with a SHA-256 per file; `check_model_dir` returns `qwen3_5`, `qwen3_5` and `qwen3_vl`.
- [ ] **Step 3: Offline load check for each model** with `scripts\vlm_dev.py try --model <name> --budget M --n 1`. Expected: each model answers one train document on CUDA with no network (offline flags set). Record any load warning about unexpected or missing keys; a missing key is a failure (design section 10).
- [ ] **Step 4: Checkpoint.** `git status --short` shows `configs/vlm_candidates.json` changed.

### Task 17: Draft the instruction, freeze it, run the pixel test, write the protocol

**Files:**
- Modify: `src/ledgerlens/vlm/prompts.py` (`INSTRUCTION`)
- Create: `docs/evaluation/phase03-protocol.md`
- Test: add `test_instruction_matches_the_protocol_document` to `tests/phase03/test_prompts.py`

- [ ] **Step 1: Draft on train documents.** Up to five edit rounds of `INSTRUCTION` with `vlm_dev.py try --model qwen3.5-4b --budget M --n 10`, reading raw replies and parse status. Stop after round five, or earlier when ten of ten replies parse on the first attempt. Never run a validation document.
- [ ] **Step 2: Freeze.** Record `instruction_hash()`, the three exemplar ids from `select_exemplar_ids` and `prompt_fingerprint(ids)`.
- [ ] **Step 3: Pixel test.** `vlm_dev.py pixel-test --model qwen3.5-4b`. Apply D11's rule through `choose_budget`; the result is the frozen budget for every candidate.
- [ ] **Step 4: Write the protocol document** with: the full instruction text in a code block and its hash; the exemplar ids and fingerprint; the pixel-test numbers and the frozen budget; the subset file's SHA-256 from Task 11; the selection rule (D15 with amendment A1, which uses the priced-line F1, and the grouped tie rule); the retry and failure-scoring rules; the metric list; the latency cap, probe threshold and budget re-check; the estimates, labelled as estimates; the contamination caveat; the amendment policy (a later change is a dated amendment).
- [ ] **Step 5: Write the test** `test_instruction_matches_the_protocol_document`: the instruction text in the protocol's code block equals `INSTRUCTION`, and the recorded hash equals `instruction_hash()`.
- [ ] **Step 6: Run** `pytest tests\phase03\test_prompts.py`. Expected: all pass.
- [ ] **Step 7: Commit the protocol document only** (authorised): `git add docs/evaluation/phase03-protocol.md`, then a local commit with no trailer and no push, message `Phase 03 protocol: frozen prompt, pixel budget and selection rule`. Expected: `git show --stat HEAD` lists one file. No validation run may start before this commit exists.

### Task 18: Timing runs and the budget check

- [ ] **Step 1: Run** `vlm_dev.py timing` for each configuration: `qwen3.5-4b`, `qwen3.5-2b`, `qwen3-vl-4b`, each in `zero_shot` and `few_shot`, at the frozen budget. Expected: six `timing-*.json` files, each with cold and warm p50 and p95, prefill and decode seconds, tokens, `max_input_tokens` (below 16384) and peak VRAM.
- [ ] **Step 2: Run** `vlm_dev.py timing-estimate`. Expected: a printed `estimate_gpu_hours`.
- [ ] **Step 3: Decide.** At 15 GPU hours or less, go on. Above it, stop and ask the user with the measured numbers. Record the estimate and the decision in `planning/STATE.md`.

### Task 19: Screening runs and the selection

- [ ] **Step 1: Harness check first** (the protocol commit from Task 17 exists, so validation runs may start). For the first configuration run `run_vlm_benchmark.py --dataset synthetic --subset all --limit 3`, then read the three records and the summary. Keep them: they carry the configuration hash, so the full run reuses them and nothing is deleted.
- [ ] **Step 2: Run each configuration** in the background, one at a time: `run_vlm_benchmark.py --dataset synthetic --subset all` and `--dataset fatura --subset screening` for each of the six configurations. Record the PID, the log path and the resume command in `STATE.md`. A killed run resumes with the same command.
- [ ] **Step 3: Check each summary.** Expected per run: `documents` equal to 202 (synthetic) or 200 (FATURA screening); `validity` filled; `memory.spilled_documents` equal to 0 (a spill means shared system memory was used and the latencies are not comparable, so report it); no run stopped with exit 3. A run that did stop is diagnosed (`systematic-debugging`), not rerun blindly.
- [ ] **Step 4: Run** `LedgerLens\Scripts\python.exe scripts\summarise_phase03.py`. Expected: `artifacts\phase03\selection.json` with the ranking and any ineligible reasons.
- [ ] **Step 5: Conditional stage 3.** If `qwen3-vl-4b` ranks above both Qwen3.5 models, ask the user for stage 3 (4.27 GB) with the numbers; if approved, fetch it, run its two configurations the same way, and rerun the summary.
- [ ] **Step 6: Checkpoint.** Nothing from `runs\` or `summary-*.json` is committed (git-ignored).

### Task 20: Winner, fit probes and controls

- [ ] **Step 1: Fit probes down the ranking.** `vlm_fit_probe.py --model <name> --budget <frozen>` for the top-ranked model, then the next, until one passes (primary); then the best 2B-class model that passes (fallback). Expected: `fit-probe-<model>.json` for each model tried.
- [ ] **Step 2: Full FATURA run for the primary's winning configuration:** `run_vlm_benchmark.py --dataset fatura --subset all`. Resume reuses the 200 screening records. Expected: 1600 records, summary written.
- [ ] **Step 3: Determinism.** `vlm_dev.py determinism` on the winning configuration. Expected: a byte-identical count out of 10, reported as it is.
- [ ] **Step 4: Timing control.** Rerun 5 documents of the winning configuration after the long run. Report the warm p50 drift; above 15% the report says so.
- [ ] **Step 5: Final summary.** `summarise_phase03.py`. Expected: `report-tables.md` with the winner and baselines on the full 1600, on the 1400 non-screening documents, the bootstrap intervals, per-template and per-kind breakdowns and the currency audit.

### Task 21: Report, ADR, receipt, state and handoff

- [ ] **Step 1: Write `docs/evaluation/phase03-vlm-baseline.md`.** Numbers from `report-tables.md`, with both line F1 values (all documents, and priced documents per design amendment A1). State: synthetic results are selection-set numbers; the 1400 non-screening FATURA documents are the cleaner estimate (same 8 templates); date-field gains partly reflect parser coverage; the OCR baseline is the untuned phase 02 system; FATURA is public so contamination is possible; localisation is not available; failure examples show field, expected value and model output for synthetic and FATURA documents only. No claim beyond the measurements.
- [ ] **Step 2: Write `docs/adr/0001-base-vlm-selection.md`:** decision, the ranking evidence, rejected alternatives, precision rationale (BF16, SDPA, no quantisation), training-compatibility evidence from the probes, consequences for phase 04 (primary, fallback, frozen budget, receipt 00 triggers still apply).
- [ ] **Step 3: Fresh regression.** `pytest tests\phase00 tests\phase01 tests\phase02 tests\phase03 -q -p no:cacheprovider > artifacts\phase03\pytest-gate.txt`; then with `$env:LEDGERLENS_RUN_GPU_TESTS="1"` run `pytest tests\phase03 -q`; then `LedgerLens\Scripts\python.exe scripts\doctor.py`, with its output saved. Expected: no failures; record the counts.
- [ ] **Step 4: Receipt.** `planning/receipts/03.md` in the HANDOFF template: PASS only if every exit item has fresh evidence from this phase (real inference and saved outputs, GPU proof, dev benchmark against baselines, selected revision with rationale and training compatibility, the tests); otherwise PARTIAL or BLOCKED and the phase stays active. List any NOT_RUN as NOT_RUN.
- [ ] **Step 5: Update `planning/STATE.md`** (status, completed gates, receipt, evidence paths, git state, running jobs, next action). Advance the active phase to 04 only on PASS.
- [ ] **Step 6: Git.** Record `git status`, the branch and the diff summary in the receipt. Do not commit, merge or push; ask the user whether to make the phase 03 record commit.
- [ ] **Step 7: Brief the user** (phase, status, evidence paths, results, blockers, next command), then stop for the user's review and `/clear`.
