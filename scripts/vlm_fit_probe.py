"""Fit probe: one LoRA forward and backward pass at the frozen pixel budget (design D16, plan Task 14).

Usage (from the repository root):
  LedgerLens\\Scripts\\python.exe scripts\\vlm_fit_probe.py --model qwen3.5-4b --budget M

Loads the model offline in BF16 on CUDA, wraps the language model's Linear layers with LoRA (r=16, alpha=32),
turns on gradient checkpointing, builds one training example from the first two-page synthetic train invoice
(both page images and the instruction as the prompt, the gold JSON as the target; labels before the answer
are masked, for the probe only), and runs one forward and backward pass with microbatch 1. No optimiser
step is taken and nothing is saved. It records peak allocated and reserved memory, the step time and the
headroom: the device total, minus what was already on the device before loading, minus the peak reserved
memory. The probe passes when the headroom is at least 3 GiB, the step ends with a finite loss and finite
gradients, and the driver did not spill into shared system memory. Running out of memory is a result
(passes false), not a crash. It is labelled a probe, not training: phase 04 sets its own thresholds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _name, _value in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("USE_HUB_KERNELS", "NO"),
):
    os.environ[_name] = _value  # forced before transformers is imported

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402
import vlm_common  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

from ledgerlens.domain.annotations import AnnotationDocument  # noqa: E402
from ledgerlens.vlm.lora import (  # noqa: E402
    PROBE_ALPHA,
    PROBE_RANK,
    headroom_bytes,
    language_model_linear_names,
    lora_target_regex,
    probe_passes,
)
from ledgerlens.vlm.pins import load_pins  # noqa: E402
from ledgerlens.vlm.prompts import build_messages, gold_json  # noqa: E402
from ledgerlens.vlm.route import prepare_pages  # noqa: E402
from ledgerlens.vlm.runtime import BUDGETS, VlmRuntime, VlmUnavailable, run_guarded  # noqa: E402


def _git_head() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="candidate name, for example qwen3.5-4b")
    parser.add_argument("--budget", choices=sorted(BUDGETS), default="M")
    parser.add_argument(
        "--loss",
        choices=("answer", "full"),
        default="answer",
        help="answer: logits at the answer positions only (what a real training loop should do); "
        "full: the library's full-sequence loss, kept for comparison",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or REPO / "artifacts" / "phase03" / f"fit-probe-{args.model}.json"

    if not torch.cuda.is_available():
        print("FAILED: CUDA is not available", file=sys.stderr)
        return 1
    document = vlm_common.first_two_page_train_invoice()
    free_before, device_total = torch.cuda.mem_get_info()
    baseline_used = device_total - free_before
    pin = load_pins(REPO / "configs" / "vlm_candidates.json")[args.model]
    runtime = VlmRuntime.load(REPO / "models" / "vlm" / args.model, BUDGETS[args.budget], pin)

    record = {
        "model": args.model,
        "model_revision": pin.revision,
        "document_id": document.id,
        "budget": args.budget,
        "device_total_bytes": int(device_total),
        "baseline_used_bytes": int(baseline_used),
        "label": "probe, not training",
        "git_head": _git_head(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }
    if isinstance(runtime, VlmUnavailable):
        if runtime.reason == "no_cuda":
            print(f"FAILED: {runtime.reason}: {runtime.detail}", file=sys.stderr)
            return 1
        record.update(passes=False, unavailable=runtime.reason, headroom_bytes=None)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"{args.model}: probe could not load the model ({runtime.reason}); passes false")
        return 0

    work = REPO / "artifacts" / "phase03" / "work" / "fit-probe"
    try:
        _, pages = prepare_pages(document.source, vlm_common.run_baseline.DATA, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    annotations = AnnotationDocument.model_validate_json(document.annotations.read_text(encoding="utf-8"))
    answer = gold_json(annotations, document.truth_kind)
    prompt_messages = build_messages(pages)
    full_messages = prompt_messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    processor, model = runtime.processor, runtime.model
    template = dict(tokenize=True, return_dict=True, return_tensors="pt", **runtime.template_kwargs)
    prompt = processor.apply_chat_template(prompt_messages, add_generation_prompt=True, **template)
    full = processor.apply_chat_template(full_messages, add_generation_prompt=False, **template)
    prompt_length = prompt["input_ids"].shape[-1]
    prefix_matches = bool(torch.equal(full["input_ids"][:, :prompt_length], prompt["input_ids"]))
    labels = full["input_ids"].clone()
    labels[:, :prompt_length] = -100  # probe-only masking; the real masking is phase 04's
    image_tokens = int((full["input_ids"] == model.config.image_token_id).sum())
    full = full.to(model.device)
    labels = labels.to(model.device)

    regex = lora_target_regex(model)
    names = language_model_linear_names(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = get_peft_model(
        model, LoraConfig(r=PROBE_RANK, lora_alpha=PROBE_ALPHA, lora_dropout=0.0, target_modules=regex)
    )
    peft_model.train()
    trainable = sum(parameter.numel() for parameter in peft_model.parameters() if parameter.requires_grad)

    answer_tokens = int(full["input_ids"].shape[-1]) - int(prompt_length)
    targets = full["input_ids"][:, prompt_length:]

    def step() -> dict:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        if args.loss == "answer":
            # Logits only for the positions that predict the answer: the output head sees about 300 positions
            # instead of 5000, which is what keeps a 248,320-token vocabulary affordable.
            logits = peft_model(**full, logits_to_keep=answer_tokens + 1, use_cache=False).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        else:
            loss = peft_model(**full, labels=labels, use_cache=False).loss
        loss.backward()
        torch.cuda.synchronize()
        gradients = [p.grad for p in peft_model.parameters() if p.requires_grad and p.grad is not None]
        return {
            "seconds": time.perf_counter() - started,
            "loss": float(loss.detach().float()),
            "grads_finite": bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients),
        }

    result = run_guarded(step)
    peak_allocated, peak_reserved = int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
    ran = not isinstance(result, VlmUnavailable)
    loss_is_finite = ran and result["loss"] == result["loss"] and abs(result["loss"]) != float("inf")
    headroom = headroom_bytes(device_total, baseline_used, peak_reserved)
    spilled = peak_reserved > device_total
    passes = bool(ran and loss_is_finite and result["grads_finite"] and not spilled and probe_passes(headroom))
    record.update(
        passes=passes,
        headroom_bytes=int(headroom),
        peak_allocated_bytes=peak_allocated,
        peak_reserved_bytes=peak_reserved,
        spilled=spilled,
        step_seconds=round(result["seconds"], 3) if ran else None,
        input_tokens=int(full["input_ids"].shape[-1]),
        image_tokens=image_tokens,
        loss=result["loss"] if ran else None,
        loss_is_finite=bool(loss_is_finite),
        grads_finite=bool(ran and result["grads_finite"]),
        prefix_matches=prefix_matches,
        loss_path="answer_positions" if args.loss == "answer" else "full_sequence",
        answer_tokens=answer_tokens,
        target_regex=regex,
        target_modules=len(names),
        target_suffixes=sorted({name.rsplit(".", 1)[-1] for name in names}),
        trainable_parameters=trainable,
        **({} if ran else {"unavailable": result.reason}),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(
        f"{args.model} fit probe at budget {args.budget}: {'PASS' if passes else 'FAIL'}; "
        f"peak reserved {peak_reserved / 2**30:.2f} GiB, headroom {headroom / 2**30:.2f} GiB, "
        f"{record['input_tokens']} tokens ({image_tokens} image), step {record['step_seconds']} s, "
        f"{trainable} trainable parameters; wrote {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
