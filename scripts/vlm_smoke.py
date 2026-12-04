"""Real-model smoke check: the GPU and offline proof for phase 03 (design D3 and D12, plan Task 5).

Loads a pinned model from models/vlm/<name> in BF16 on CUDA with the network blocked in-process, runs one
rendered synthetic page through it, and writes artifacts/phase03/gpu-proof.json. The question is fixed and
short; it is not the frozen extraction instruction, and whether the answer is right is information, not a
pass condition. Exit code 0 only when the model sat on CUDA in bfloat16, the reply is not empty, the network
was blocked for the whole run and a control connection was refused, CUDA memory did not spill into shared
system memory, and the page gave the number of image tokens the pixel budget implies.

Run: LedgerLens\\Scripts\\python.exe scripts\\vlm_smoke.py --model qwen3.5-0.8b --budget M
This script is self-contained on purpose (its own nvidia-smi sampler and train-index read), so the proof
does not depend on later phase 03 code.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

for _name, _value in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("USE_HUB_KERNELS", "NO"),
):
    os.environ[_name] = _value  # forced, before transformers is imported: the proof is about offline use

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import psutil  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402

from ledgerlens.vlm.pins import load_pins  # noqa: E402
from ledgerlens.vlm.runtime import BUDGETS, VlmRuntime, VlmUnavailable  # noqa: E402

QUESTION = "What is the document number printed on this page? Answer with the number only."
TRAIN_INDEX = REPO / "manifests" / "index" / "dev_synthetic_train.jsonl"
TRAIN_ROOT = REPO / "data" / "synthetic" / "train"


def _gpu_sample() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        temperature, power, clock, used = (value.strip() for value in out.splitlines()[0].split(","))
        return {
            "temperature_c": float(temperature),
            "power_w": float(power),
            "sm_clock_mhz": float(clock),
            "memory_used_mib": float(used),
        }
    except Exception as exc:  # a sampling failure must not fail the proof
        return {"error": type(exc).__name__}


def _first_train_invoice() -> tuple[str, Path, str]:
    rows = [json.loads(line) for line in TRAIN_INDEX.read_text(encoding="utf-8").splitlines() if line.strip()]
    row = sorted(
        (r for r in rows if r["document_kind"] == "invoice" and r["page_count"] == 1), key=lambda r: r["document_id"]
    )[0]
    folder = TRAIN_ROOT / row["transaction_id"] / row["document_id"]
    truth = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
    return row["document_id"], folder / "page-1.png", truth["header"]["document_number"]["normalized"]


def _git_head() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="candidate name, for example qwen3.5-0.8b")
    parser.add_argument("--budget", choices=sorted(BUDGETS), default="M")
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "phase03" / "gpu-proof.json")
    args = parser.parse_args(argv)

    model_dir = REPO / "models" / "vlm" / args.model
    pin = load_pins(REPO / "configs" / "vlm_candidates.json")[args.model]
    document_id, page_path, truth_number = _first_train_invoice()
    image = Image.open(page_path).convert("RGB")
    budget = BUDGETS[args.budget]
    height, width = smart_resize(image.height, image.width, factor=32, min_pixels=budget.min_pixels, max_pixels=budget.max_pixels)
    expected_image_tokens = (height // 32) * (width // 32)
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": QUESTION}]}]

    attempts = 0

    def refuse(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise OSError("network blocked for the offline proof")

    smi_before = _gpu_sample()
    with (
        mock.patch.object(socket.socket, "connect", refuse),
        mock.patch.object(socket, "create_connection", refuse),
        mock.patch.object(socket, "getaddrinfo", refuse),
    ):
        started = time.perf_counter()
        runtime = VlmRuntime.load(model_dir, budget, pin)
        load_seconds = time.perf_counter() - started
        if isinstance(runtime, VlmUnavailable):
            print(f"FAILED: the model did not load: {runtime.reason}: {runtime.detail}", file=sys.stderr)
            return 1
        result = runtime.generate(messages, max_new_tokens=64)
        blocked_attempts = attempts  # anything that tried to reach the network during load or generate
        try:
            socket.create_connection(("127.0.0.1", 9), timeout=1)
            control_blocked = False
        except OSError:
            control_blocked = True
    if isinstance(result, VlmUnavailable):
        print(f"FAILED: generation was unavailable: {result.reason}: {result.detail}", file=sys.stderr)
        return 1

    parameter = next(runtime.model.parameters())
    properties = torch.cuda.get_device_properties(0)
    battery = psutil.sensors_battery()
    proof = {
        "model": args.model,
        "model_revision": runtime.model_revision,
        "budget": args.budget,
        "document_id": document_id,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device_name": properties.name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "model_device": str(parameter.device),
        "dtype": str(parameter.dtype),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": result.peak_allocated_bytes,
        "peak_reserved_bytes": result.peak_reserved_bytes,
        "device_total_bytes": int(properties.total_memory),
        "spilled": result.peak_reserved_bytes > int(properties.total_memory),
        "load_seconds": round(load_seconds, 2),
        "generate_seconds": round(result.seconds, 3),
        "input_tokens": result.input_tokens,
        "image_tokens": result.image_tokens,
        "expected_image_tokens": expected_image_tokens,
        "output_tokens": result.output_tokens,
        "truncated": result.truncated,
        "text": result.text,
        "prompt_tail": result.prompt_tail,
        "answer_contains_truth": truth_number.lower() in result.text.lower(),
        "control_blocked": control_blocked,
        "network_blocked_during_run": True,
        "blocked_attempts": blocked_attempts,
        "nvidia_smi": {"before": smi_before, "after": _gpu_sample()},
        "ac_power": None if battery is None else battery.power_plugged,
        "env": {name: os.environ.get(name) for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "USE_HUB_KERNELS")},
        "git_head": _git_head(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proof, indent=2), encoding="utf-8")

    ok = (
        proof["model_device"].startswith("cuda")
        and proof["dtype"] == "torch.bfloat16"
        and proof["text"].strip() != ""
        and proof["control_blocked"]
        and proof["network_blocked_during_run"]
        and not proof["spilled"]
        and proof["image_tokens"] == expected_image_tokens
    )
    print(
        f"{args.model} on {proof['device_name']} ({proof['model_device']}, {proof['dtype']}): "
        f"load {proof['load_seconds']} s, generate {proof['generate_seconds']} s, "
        f"{proof['input_tokens']} input / {proof['image_tokens']} image / {proof['output_tokens']} output tokens, "
        f"peak reserved {proof['peak_reserved_bytes'] / 2**20:.0f} MiB, blocked attempts {blocked_attempts}"
    )
    print(f"reply: {proof['text']!r} (truth {truth_number!r}, contains truth: {proof['answer_contains_truth']})")
    print(f"wrote {args.out}; {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
