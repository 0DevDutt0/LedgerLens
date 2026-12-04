"""Opt-in checks that need the GPU and, later in this phase, downloaded models.

Skipped unless LEDGERLENS_RUN_GPU_TESTS=1. In the default gate run they are reported as skipped, and the
evidence for the real-model items is the saved output of the scripts they exercise (artifacts/phase03/).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from ledgerlens.vlm.runtime import VlmUnavailable, run_guarded

REPO = Path(__file__).resolve().parents[2]
GPU_TESTS = pytest.mark.skipif(
    os.environ.get("LEDGERLENS_RUN_GPU_TESTS") != "1",
    reason="set LEDGERLENS_RUN_GPU_TESTS=1 to run the GPU tests",
)
PROOF_KEYS = {
    "torch_version", "cuda_runtime", "device_name", "capability", "model_device", "dtype",
    "allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes",
    "device_total_bytes", "spilled", "load_seconds", "generate_seconds", "input_tokens",
    "image_tokens", "output_tokens", "text", "prompt_tail", "control_blocked",
    "network_blocked_during_run", "blocked_attempts", "nvidia_smi", "ac_power", "env",
    "git_head", "generated_at_utc", "command",
}  # fmt: skip


@GPU_TESTS
def test_real_oom_is_controlled():
    # 2 TiB exceeds the 24 GB of VRAM and the system RAM a driver could spill into, so it must fail.
    result = run_guarded(lambda: torch.empty(1 << 41, dtype=torch.uint8, device="cuda"))
    assert isinstance(result, VlmUnavailable) and result.reason == "cuda_oom"
    follow_up = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    assert follow_up.numel() == 1 << 20


@GPU_TESTS
def test_smoke_script_proves_cuda_bf16_offline(tmp_path):
    out = tmp_path / "gpu-proof.json"
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "vlm_smoke.py"), "--model", "qwen3.5-0.8b", "--budget", "M", "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    proof = json.loads(out.read_text(encoding="utf-8"))
    assert PROOF_KEYS <= set(proof)
    assert proof["model_device"].startswith("cuda") and proof["dtype"] == "torch.bfloat16"
    assert proof["text"].strip() != ""
    assert proof["control_blocked"] is True and proof["network_blocked_during_run"] is True
    assert proof["spilled"] is False
    assert proof["image_tokens"] == 2080  # a 1275 x 1650 page at budget M; anything else means the budget is not applied
    assert proof["env"]["USE_HUB_KERNELS"] == "NO" and proof["env"]["HF_HUB_OFFLINE"] == "1"
    assert "<think>\n\n</think>" in proof["prompt_tail"]  # thinking is off


FIT_PROBE_KEYS = {
    "model", "model_revision", "document_id", "budget", "passes", "headroom_bytes", "peak_allocated_bytes",
    "peak_reserved_bytes", "device_total_bytes", "baseline_used_bytes", "spilled", "step_seconds", "input_tokens",
    "image_tokens", "loss", "loss_is_finite", "grads_finite", "prefix_matches", "target_regex", "target_modules",
    "target_suffixes", "trainable_parameters", "label", "git_head", "generated_at_utc", "command",
    "loss_path", "answer_tokens",
}  # fmt: skip


@GPU_TESTS
def test_fit_probe_script_runs_on_the_smallest_model(tmp_path):
    out = tmp_path / "probe.json"
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "vlm_fit_probe.py"), "--model", "qwen3.5-0.8b", "--budget", "M", "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    probe = json.loads(out.read_text(encoding="utf-8"))
    assert FIT_PROBE_KEYS <= set(probe)
    assert probe["label"] == "probe, not training" and probe["spilled"] is False
    assert probe["passes"] is True and probe["headroom_bytes"] >= 3 * 1024**3
    assert probe["loss_is_finite"] is True and probe["grads_finite"] is True and probe["trainable_parameters"] > 0
    assert probe["image_tokens"] == 2 * 2080  # a two-page document at budget M
    # The default loss path computes logits at the answer positions only. The library's full-sequence loss
    # reserved 19.16 GiB for this model and document (artifacts/phase03/fit-probe-fulllogits-qwen3.5-0.8b.json).
    assert probe["loss_path"] == "answer_positions" and 0 < probe["answer_tokens"] < 1000
    assert probe["peak_reserved_bytes"] < 12 * 2**30


@GPU_TESTS
def test_vlm_dev_try_and_timing_run_on_the_smallest_model(tmp_path):
    common = ["--model", "qwen3.5-0.8b", "--budget", "M", "--artifacts-dir", str(tmp_path)]
    tried = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "vlm_dev.py"), "try", *common, "--n", "2", "--dataset", "synthetic"],
        capture_output=True, text=True, cwd=REPO,
    )  # fmt: skip
    assert tried.returncode == 0, tried.stdout[-1500:] + tried.stderr[-1500:]
    assert "TX-ANY" in tried.stdout and "status" in tried.stdout
    assert "ingest_error" not in tried.stdout, tried.stdout[-1500:]  # a document must reach the model
    timed = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "vlm_dev.py"), "timing", *common, "--mode", "zero_shot", "--synthetic", "1", "--fatura", "1"],
        capture_output=True, text=True, cwd=REPO,
    )  # fmt: skip
    assert timed.returncode == 0, timed.stdout[-1500:] + timed.stderr[-1500:]
    timing = json.loads((tmp_path / "timing-qwen3.5-0.8b-zero_shot-M.json").read_text(encoding="utf-8"))
    assert {"documents", "cold_s", "warm_p50_s_per_page", "warm_p95_s_per_page", "max_input_tokens", "prefill_median_s", "decode_median_s", "peak_reserved_bytes"} <= set(timing)
    assert len(timing["documents"]) == 2 and timing["max_input_tokens"] > 2000
