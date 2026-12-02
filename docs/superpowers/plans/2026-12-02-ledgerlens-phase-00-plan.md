# LedgerLens Phase 00 Feasibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline, per the project CLAUDE.md; no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove the GPU stack and the pinned toolchain work in the project venv, lock them, and record the gate receipt for phase 00.

**Architecture:** One read-only doctor (`scripts/doctor.py`) with pure check functions, tested first, that runs a real BF16 matmul on the GPU. A random-weight Qwen3.5 architecture smoke test proves the model class, LoRA wrapping and gradients without any weight download. The verified versions are locked with hashes.

**Tech Stack:** Python 3.12.10 venv at `E:\project\LedgerLens\LedgerLens`; torch 2.14.1+cu130; torchvision 0.29.1+cu130; transformers 5.25.1; PEFT 0.22.0; accelerate 1.16.0; pytest 9.2.0; hypothesis 6.170.27; uv for the lock.

**Spec:** `docs/superpowers/specs/2026-12-02-ledgerlens-phase-00-design.md` (approved 2026-12-02). The plan argues from the spec, and conflicts resolve against the spec.

## Global Constraints

- Interpreter for every command: `E:\project\LedgerLens\LedgerLens\Scripts\python.exe` (Python 3.12.10).
- Exact pins: `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `transformers==5.25.1`, `peft==0.22.0`, `accelerate==1.16.0`, `pytest==9.2.0`, `hypothesis==6.170.27`. bitsandbytes is **not** installed (optional, not approved).
- Environment for every command: `PIP_CACHE_DIR=E:\cache\pip`, `HF_HOME=E:\cache\hf`, `HF_HUB_DISABLE_TELEMETRY=1`.
- No model or dataset downloads. No `git fetch`, `git push` or `git commit`. The repo is local with `origin` set; committing needs a later authorization (HANDOFF).
- No `src/ledgerlens/` in phase 00 (no empty scaffolding). Phase 00 code lives in `scripts/` and `tests/phase00/`.
- Doctor thresholds: compute capability exactly `12.0`; CUDA runtime major `13`; BF16 relative error ≤ `0.01`; RAM ≥ `24.0` GiB; free space on E: ≥ `50.0` GiB.
- A PASS needs a command run in this session after the last relevant change, with output saved under `artifacts/phase00/`. Mocks and fakes appear only in unit tests of plumbing; GPU results come only from real runs.

## Review Focus

1. No GPU visible to the venv torch → doctor FAIL, never skipped (test: `summarize` returns exit 1 when a mandatory check fails).
2. CPU-only torch wheel (`torch.version.cuda` is None) → FAIL, with a hint to install the cu130 wheel (test: `check_cuda_runtime(None)`).
3. Wrong CUDA major, such as a cu128 build → FAIL (test: `check_cuda_runtime("12.8")`).
4. `nvidia-smi` prints `[N/A]` for power fields, or lists several GPUs → parse without crashing (tests: `parse_nvidia_smi_csv`).
5. Threshold boundaries: RAM 23.9 vs 24.0 GiB; disk 49.9 vs 50.0 GiB; BF16 error 0.0099 vs 0.0101 (tests: `check_ram`, `check_disk`, `check_bf16_matmul_error`).

---

### Task 1: Git and ignore rules (applied)

**Files:** `.gitignore` (created 2026-12-02). No commit.

- [x] **Step 1:** `git -C E:\project\LedgerLens check-ignore -v LedgerLens/pyvenv.cfg artifacts/phase00/nvidia-smi-full.txt`
  Expected: both paths matched by `.gitignore` lines (`/LedgerLens/`, `/artifacts/`).

### Task 2: Install the approved packages into the existing venv

**Files:** writes `artifacts/phase00/pip-install-torch.log`, `pip-install.log`, `pip-freeze.txt`.

- [ ] **Step 1: CUDA torch and torchvision**
  Run: `$env:PIP_CACHE_DIR='E:\cache\pip'; & 'E:\project\LedgerLens\LedgerLens\Scripts\python.exe' -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130' 'torchvision==0.29.1+cu130' 2>&1 | Tee-Object -FilePath E:\project\LedgerLens\artifacts\phase00\pip-install-torch.log`
  Expected: exit 0; "Successfully installed" lists `torch-2.14.1+cu130` and `torchvision-0.29.1+cu130`.
- [ ] **Step 2: remaining pins from PyPI**
  Run: `& '...python.exe' -m pip install 'transformers==5.25.1' 'peft==0.22.0' 'accelerate==1.16.0' 'pytest==9.2.0' 'hypothesis==6.170.27' 2>&1 | Tee-Object -FilePath ...\pip-install.log`
  Expected: exit 0.
- [ ] **Step 3: dependency consistency**
  Run: `& '...python.exe' -m pip check`
  Expected: `No broken requirements found.`
- [ ] **Step 4: versions as seen by Python**
  Run: `& '...python.exe' -c "import sys, torch, transformers, peft; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__)"`
  Expected: `3.12.10 2.14.1+cu130 13.0 5.25.1 0.22.0`.
- [ ] **Step 5: freeze**
  Run: `& '...python.exe' -m pip freeze > E:\project\LedgerLens\artifacts\phase00\pip-freeze.txt`

If torch resolves to a different build (a PyPI CPU wheel, or any version other than `2.14.1+cu130`), stop, record the ruling in the receipt, and do not continue to Task 3.

### Task 3: Doctor check logic (TDD, pure functions)

**Files:**
- Create: `scripts/doctor.py` (pure functions only in this task)
- Create: `tests/conftest.py` (inserts `scripts/` into `sys.path`)
- Create: `tests/phase00/test_doctor_checks.py`

**Interfaces** (exact names; later tasks rely on them):

```python
@dataclass(frozen=True)
class GpuInfo:
    name: str; driver_version: str; compute_cap: str; memory_total_mib: int
    power_limit_w: float | None; power_draw_w: float | None; temperature_c: int | None

@dataclass(frozen=True)
class CheckResult:
    name: str; status: str  # "PASS" | "FAIL" | "NOT_RUN" | "INFO"; detail: str

def parse_nvidia_smi_csv(text: str) -> list[GpuInfo]          # header + rows; "[N/A]" -> None; "23.48 W" -> 23.48; "24463 MiB" -> 24463
def parse_driver_cuda_version(full_smi_text: str) -> str | None  # from "CUDA Version: 13.1"
def check_gpu_present(gpus: list[GpuInfo]) -> CheckResult      # FAIL when empty
def check_compute_capability(cc: str) -> CheckResult           # PASS iff cc == "12.0"
def check_cuda_runtime(version: str | None) -> CheckResult     # PASS iff major == "13"; None -> FAIL, detail names the cu130 index
def check_sm120_arch(arch_list: list[str]) -> CheckResult      # PASS iff "sm_120" in arch_list
def check_bf16_supported(flag: bool) -> CheckResult
def check_bf16_matmul_error(rel_err: float, limit: float = 0.01) -> CheckResult  # NaN -> FAIL
def check_ram(total_gib: float, minimum_gib: float = 24.0) -> CheckResult
def check_disk(path: str, free_gib: float, minimum_gib: float = 50.0) -> CheckResult
def relative_error(actual, reference) -> float                 # torch tensors; ||a-r|| / ||r|| in float64
def summarize(checks: list[CheckResult]) -> tuple[str, int]    # INFO ignored; no mandatory checks -> ("FAIL", 1); any FAIL or NOT_RUN -> 1
```

- [ ] **Step 1: write the failing tests**
  Key assertions (the implementer writes the bodies and the remaining cases from the list above):

  ```python
  def test_parse_real_nvidia_smi_row():
      text = ("name, driver_version, compute_cap, memory.total [MiB], power.limit [W], power.draw [W], temperature.gpu\n"
              "NVIDIA GeForce RTX 5090 Laptop GPU, 592.01, 12.0, 24463 MiB, [N/A], 23.48 W, 56\n")
      (gpu,) = parse_nvidia_smi_csv(text)
      assert gpu.compute_cap == "12.0" and gpu.memory_total_mib == 24463
      assert gpu.power_limit_w is None and gpu.power_draw_w == 23.48 and gpu.temperature_c == 56

  def test_bf16_error_boundary():
      assert check_bf16_matmul_error(0.0099).status == "PASS"
      assert check_bf16_matmul_error(0.0101).status == "FAIL"
      assert check_bf16_matmul_error(float("nan")).status == "FAIL"

  def test_cuda_runtime_rejects_cpu_build_and_cu128():
      assert check_cuda_runtime("13.0").status == "PASS"
      assert check_cuda_runtime("12.8").status == "FAIL"
      assert check_cuda_runtime(None).status == "FAIL"
  ```
  Also write: multi-GPU parsing (two rows → two `GpuInfo`); empty input → `[]`; `check_ram(23.9)` FAIL and `check_ram(24.0)` PASS; `check_disk("E:", 49.9)` FAIL and `check_disk("E:", 50.0)` PASS; `summarize([])` → `("FAIL", 1)`; `summarize` with an INFO and a PASS → `("PASS", 0)`; `summarize` with one NOT_RUN → `("FAIL", 1)`; `relative_error(torch.ones(2,2), torch.ones(2,2)) == 0.0`; a known 1% scale error ≈ 0.01 (absolute tolerance 1e-6).

- [ ] **Step 2: run and confirm RED**
  Run: `& '...python.exe' -m pytest E:\project\LedgerLens\tests\phase00\test_doctor_checks.py -q 2>&1 | Tee-Object -FilePath E:\project\LedgerLens\artifacts\phase00\pytest-red-doctor-checks.txt`
  Expected: collection or import errors (the functions do not exist yet). This is the failing run that proves the tests reach the code.
- [ ] **Step 3: implement the functions in `scripts/doctor.py`** to the interfaces above. Keep to the standard library plus torch (for `relative_error`).
- [ ] **Step 4: run and confirm GREEN**
  Run: the same pytest command, output to `pytest-green-doctor-checks.txt`.
  Expected: `N passed` with N equal to the number of tests written; `0 failed`.

### Task 4: Doctor runner (TDD with injected probes)

**Files:** Modify `scripts/doctor.py`. Create `tests/phase00/test_doctor_runner.py`.

**Interfaces:**

```python
def run_nvidia_smi(timeout_s: float = 30) -> tuple[str, str]   # (csv_query_text, full_text); FileNotFoundError -> ("", "")
def probe_torch() -> dict   # real probe: version, cuda_build, is_available, device_name, capability, arch_list, bf16_supported, rel_err, allocated_mib, reserved_mib; any exception -> {"error": str}
def system_memory_gib() -> float   # stdlib ctypes GlobalMemoryStatusEx
def collect_checks(smi_csv: str, smi_full: str, probe: dict, ram_gib: float, disk_path: str, disk_free_gib: float) -> list[CheckResult]
def main(argv=None, probe_fn=probe_torch, smi_fn=run_nvidia_smi, ram_fn=system_memory_gib) -> int
```

`main` writes JSON to `--out` (default `artifacts/phase00/doctor-<UTC timestamp>.json`), prints a summary, and returns the exit code from `summarize`. It also creates the cache directories `E:\cache\hf` and `E:\cache\pip` if they are missing and checks they are writable.

- [ ] **Step 1: write failing tests with injected fakes (plumbing only)**
  Cases: all-good fake probe → every mandatory check PASS and exit 0; `{"error": "boom"}` → GPU-op checks FAIL and exit 1; `cuda_build: None` → FAIL; the JSON file contains every check name; `main` with a failing probe returns 1.
- [ ] **Step 2: run, confirm RED**, then **Step 3: implement, Step 4: run, confirm GREEN**, saving output to `artifacts/phase00/pytest-*-doctor-runner.txt`.

### Task 5: Real doctor run in the project environment (GPU op)

**Files:** writes `artifacts/phase00/doctor-<timestamp>.json`.

- [ ] **Step 1:** `$env:HF_HOME='E:\cache\hf'; $env:HF_HUB_DISABLE_TELEMETRY='1'; & '...python.exe' E:\project\LedgerLens\scripts\doctor.py`
  Expected: exit code 0. The BF16 matmul check is PASS with relative error < 0.01. The `nvidia-smi` header shows CUDA 13.1 as an INFO entry, and torch shows runtime 13.0.
- [ ] **Step 2:** open the saved JSON and confirm every mandatory check is PASS. Record the values in the receipt.

If the GPU op fails, use superpowers:systematic-debugging. Do not change a threshold to make it pass.

### Task 6: Qwen3.5 architecture smoke (random weights, no download)

**Files:** Create `tests/phase00/test_qwen35_architecture_smoke.py`.

- [ ] **Step 1: read the installed source first**
  Find the package path: `& '...python.exe' -c "import transformers, os; print(os.path.dirname(transformers.__file__))"`. Read `models/qwen3_5/configuration_qwen3_5.py` and `models/qwen3_5/modeling_qwen3_5.py` for the exact field names. Do not rely on memory.
- [ ] **Step 2: write failing tests**
  The test builds a tiny random `Qwen3_5ForConditionalGeneration` from a config defined in the test (2–4 layers, hidden size ≤ 128, a minimal vision tower). It does not call `from_pretrained`, does not use the network, and does not set `trust_remote_code`. It runs on CUDA in bfloat16.
  1. Forward pass on random input ids gives logits of shape `(1, T, vocab_size)`, all finite.
  2. PEFT `LoraConfig(r=16, lora_alpha=32, target_modules=...)`, with target names read from the model's Linear layers, wraps the model. Only LoRA parameters have `requires_grad=True`.
  3. One forward and backward pass: every LoRA parameter has a non-None, finite gradient.
  The module docstring says: "architecture smoke with random weights; not a model-quality or accuracy result."
- [ ] **Step 3: run, confirm RED, implement the test wiring, run, confirm GREEN.** Save outputs to `artifacts/phase00/pytest-*-qwen35-smoke.txt`.

If the linear-attention layers need optional kernels (for example `flash-linear-attention` or `causal-conv1d`), record the fallback path and its speed in the receipt. Do not install them without a recorded ruling, because they are not approved.

### Task 7: Lock the verified environment

**Files:** Create `requirements.in` and `requirements.lock` at the project root.

- [ ] **Step 1:** `requirements.in` lists the seven pins exactly as in Global Constraints.
- [ ] **Step 2:** `& "$env:USERPROFILE\.local\bin\uv.exe" pip compile E:\project\LedgerLens\requirements.in --generate-hashes --python-version 3.12 --python-platform x86_64-pc-windows-msvc --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --output-file E:\project\LedgerLens\requirements.lock`
  Expected: exit 0; the lock contains `torch==2.14.1+cu130` with `--hash=sha256:` lines.
  If uv cannot resolve the cu130 local versions, record the exact error in the receipt and stop; do not substitute hashes from another source without a ruling.
- [ ] **Step 3:** compare the versions in `artifacts/phase00/pip-freeze.txt` with `requirements.lock`. Expected: no version mismatch for any package installed in the venv.

### Task 8: Full verification and receipt

- [ ] **Step 1:** `& '...python.exe' -m pytest E:\project\LedgerLens\tests\phase00 -v 2>&1 | Tee-Object -FilePath E:\project\LedgerLens\artifacts\phase00\pytest-phase00.txt`. Expected: every test passes, with the count stated.
- [ ] **Step 2:** re-run the Task 5 doctor command. Expected: exit 0. Keep the new JSON.
- [ ] **Step 3:** `pip check` is clean.
- [ ] **Step 4:** `git -C E:\project\LedgerLens status --short` records the untracked files. There are no commits.
- [ ] **Step 5:** update `planning/receipts/00.md` with the actual commands, exit codes and evidence paths. Mark an item PASS only with evidence from this session. Record these deferrals explicitly:
  - bitsandbytes: not installed (optional).
  - FATURA language check and sample review: phase 01, needs approval for the 0.69 GB download.
  - Qwen3.5-4B VRAM fit: measured in phase 04.
  - Model revision SHAs: recorded at the phase 03 download.
  - DocILE: deferred (licence and access unverified). SROIE: excluded.
- [ ] **Step 6:** update `planning/STATE.md`. Stop at the phase boundary. Do not start phase 01. The user runs `/clear` after reviewing the handoff.

## Self-Review

- Spec coverage: doctor (§9) → Tasks 3–5; dependencies and installs (§7) → Tasks 2 and 7; Qwen3.5 candidates (§5) → Task 6; threat model (§10), evaluation protocol (§11) and estimates (§12) are approved document deliverables, recorded in receipt 00; folder layout (§8) and git (D8) → Task 1 and the design record.
- Type consistency: `CheckResult`, `GpuInfo`, `summarize` and `collect_checks` are used with the same names in Tasks 3, 4 and 5.
- No placeholders: each step names its command, its expected output, or its test assertions.
