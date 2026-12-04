"""LoRA target discovery and the fit-probe arithmetic (phase 03, design D16; plan Task 14).

The targets are the Linear layers of the language model only: the vision tower and the output head are
left frozen at first (CONTRACTS C5). Names are read from the real model graph, so the same code serves the
hybrid-attention Qwen3.5 and the dense Qwen3-VL, and the regex matches exactly the layers found.

Headroom is the device total minus everything that was already on the device before loading (driver,
context, other processes) minus the peak reserved memory of the probe step. A negative value means the
driver let the step spill into shared system memory, which is never a pass.
"""

from __future__ import annotations

import re

import torch

from ledgerlens.vlm.selection import PROBE_HEADROOM_BYTES

PROBE_RANK = 16
PROBE_ALPHA = 32
LANGUAGE_MODEL_PREFIX = "model.language_model."


def language_model_linear_names(model) -> list[str]:
    """Full module names (as PEFT matches them) of the language model's Linear layers."""
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name.startswith(LANGUAGE_MODEL_PREFIX)
    ]


def lora_target_regex(model) -> str:
    return "|".join(re.escape(name) for name in language_model_linear_names(model))


def headroom_bytes(device_total: int, baseline_used: int, peak_reserved: int) -> int:
    return device_total - (baseline_used + peak_reserved)


def probe_passes(headroom: int) -> bool:
    return headroom >= PROBE_HEADROOM_BYTES
