"""Qwen3-VL architecture smoke test with random weights. No download, no network.

Checks that the installed transformers classes build, run a text-only and an image forward pass on CUDA
in bfloat16, accept PEFT LoRA adapters, and give finite gradients to those adapters. This is an
architecture smoke test, not a model-quality or accuracy result. Receipt 00 requires it to pass before
Qwen3-VL-4B is downloaded.
"""

from __future__ import annotations

import re

import torch
from p3_helpers import VOCAB, tiny_qwen3vl, tiny_qwen3vl_config
from peft import LoraConfig, get_peft_model

EXPECTED_LM_PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def test_config_builds_with_deepstack_inside_the_vision_depth():
    config = tiny_qwen3vl_config()
    assert list(config.vision_config.deepstack_visual_indexes) == [0]
    assert 0 < config.vision_config.depth


def test_language_model_exposes_expected_linear_projections():
    model = tiny_qwen3vl()
    leaves = {
        name.rsplit(".", 1)[-1]
        for name, module in model.model.language_model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    assert EXPECTED_LM_PROJECTIONS <= leaves


def test_text_forward_on_cuda_bf16_gives_finite_logits():
    model = tiny_qwen3vl()
    input_ids = torch.randint(0, VOCAB, (1, 12), device="cuda")
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    assert logits.shape == (1, 12, VOCAB)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


def test_image_forward_on_cuda_bf16_gives_finite_logits():
    model = tiny_qwen3vl()
    # 16 patches (1 x 4 x 4) of 3 channels x temporal 2 x 16 x 16 values; a 2 x 2 merge gives four image tokens.
    pixel_values = torch.randn(16, 1536, device="cuda", dtype=torch.bfloat16)
    image_grid_thw = torch.tensor([[1, 4, 4]], device="cuda")
    input_ids = torch.tensor([[248, 250, 250, 250, 250, 249, 1, 2, 3, 4]], device="cuda")
    # transformers 5.25.1 needs mm_token_type_ids for M-RoPE whenever image data is passed (0 text, 1 image).
    # The real processor returns it next to input_ids, so a caller must pass every key the processor gives.
    mm_token_type_ids = torch.tensor([[0, 1, 1, 1, 1, 0, 0, 0, 0, 0]], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        ).logits
    assert logits.shape == (1, 10, VOCAB)
    assert torch.isfinite(logits).all()


def test_lora_trains_only_adapters_and_gives_them_finite_gradients():
    model = tiny_qwen3vl()
    lm_linear_names = [
        f"model.language_model.{name}"
        for name, module in model.model.language_model.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    # Target only the language model's Linear layers, using full module names read from the model.
    target_regex = "|".join(re.escape(name) for name in lm_linear_names)
    peft_model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=target_regex),
    )
    trainable = [(name, param) for name, param in peft_model.named_parameters() if param.requires_grad]
    assert trainable, "no trainable parameters after LoRA wrapping"
    assert any("lora_A" in name for name, _ in trainable), "no LoRA adapters attached"
    assert all("lora_" in name for name, _ in trainable), "only LoRA adapters may train"

    peft_model.train()
    input_ids = torch.randint(0, VOCAB, (1, 12), device="cuda")
    logits = peft_model(input_ids=input_ids).logits
    loss = logits.float().square().mean()
    loss.backward()
    for name, param in trainable:
        assert param.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
