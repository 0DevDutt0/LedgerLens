"""Shared helpers for phase 03 tests (fixtures are built in code; no download, no sealed or private data).

The module is named p3_helpers because tests/phase02/helpers.py already owns the name "helpers" and the
test folders have no __init__.py files.
"""

from __future__ import annotations

import torch

VOCAB = 256


def tiny_qwen3vl_config():
    """A tiny Qwen3-VL config: 4 text layers, 2 vision layers, a 256-token vocabulary."""
    from transformers import Qwen3VLConfig

    text = {
        "vocab_size": VOCAB,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 512,
        # mrope_section sums to head_dim // 2 (3 + 3 + 2 = 8)
        "rope_parameters": {
            "rope_type": "default",
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
            "rope_theta": 10000.0,
        },
    }
    vision = {
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
        "patch_size": 16,
        "deepstack_visual_indexes": [0],
    }
    return Qwen3VLConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=250,
        vision_start_token_id=248,
        vision_end_token_id=249,
    )


def tiny_qwen3vl():
    """The tiny Qwen3-VL model on CUDA in bfloat16. Fails, never skips, when CUDA is missing."""
    from transformers import Qwen3VLForConditionalGeneration

    assert torch.cuda.is_available(), "CUDA is required for this smoke test; it must not skip"
    torch.manual_seed(0)
    model = Qwen3VLForConditionalGeneration(tiny_qwen3vl_config())
    return model.to(device="cuda", dtype=torch.bfloat16)


# ---- helpers for the route and runner tests (Task 9 onwards) ----
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase02"))
from helpers import make_invoice_png, make_pdf, make_png, make_text_pdf, png_header_only  # noqa: E402,F401
from ledgerlens.vlm.runtime import MAX_NEW_TOKENS, GenerationResult, VlmUnavailable  # noqa: E402


class FakeRuntime:
    """Stands in for VlmRuntime in route and runner tests.

    replies are str, (str, truncated) or VlmUnavailable, consumed in order. calls records the messages of
    every generate call.
    """

    model_revision = "fake/model@00000000"

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    def generate(self, messages, max_new_tokens=MAX_NEW_TOKENS):
        self.calls.append(messages)
        reply = self._replies.pop(0)
        if isinstance(reply, VlmUnavailable):
            return reply
        text, truncated = reply if isinstance(reply, tuple) else (reply, False)
        return GenerationResult(
            text=text,
            truncated=truncated,
            input_tokens=100,
            image_tokens=50,
            output_tokens=10,
            seconds=1.0,
            peak_allocated_bytes=0,
            peak_reserved_bytes=0,
        )


def tiny_qwen35_config():
    """A tiny Qwen3.5 config (as in the phase 00 smoke test): 3 linear-attention layers and 1 full-attention layer."""
    from transformers import Qwen3_5Config

    text = {
        "vocab_size": VOCAB,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "max_position_embeddings": 512,
    }
    vision = {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
        "patch_size": 16,
    }
    return Qwen3_5Config(text_config=text, vision_config=vision)


def tiny_qwen35():
    """The tiny Qwen3.5 model on CUDA in bfloat16. Fails, never skips, when CUDA is missing."""
    from transformers import Qwen3_5ForConditionalGeneration

    assert torch.cuda.is_available(), "CUDA is required for this smoke test; it must not skip"
    torch.manual_seed(0)
    return Qwen3_5ForConditionalGeneration(tiny_qwen35_config()).to(device="cuda", dtype=torch.bfloat16)
