"""Qwen3.5 architecture smoke test with random weights. No download, no network.

Checks that the installed transformers classes build, run a text-only forward pass on
CUDA in bfloat16, accept PEFT LoRA adapters, and give finite gradients to those adapters.
This is an architecture smoke test, not a model-quality or accuracy result.
"""

from __future__ import annotations

import re

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

VOCAB = 256
EXPECTED_LM_PROJECTIONS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
}


def _tiny_config() -> Qwen3_5Config:
    text = {
        "vocab_size": VOCAB,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,  # default full_attention_interval=4 gives 3 linear + 1 full attention layers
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


def _build() -> Qwen3_5ForConditionalGeneration:
    assert torch.cuda.is_available(), "CUDA is required for this smoke test; it must not skip"
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(_tiny_config())
    return model.to(device="cuda", dtype=torch.bfloat16)


def test_config_builds_both_attention_kinds():
    layer_types = set(_tiny_config().text_config.layer_types)
    assert layer_types == {"linear_attention", "full_attention"}


def test_language_model_exposes_expected_linear_projections():
    model = _build()
    leaves = {
        name.rsplit(".", 1)[-1]
        for name, module in model.model.language_model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    assert EXPECTED_LM_PROJECTIONS <= leaves


def test_text_forward_on_cuda_bf16_gives_finite_logits():
    model = _build()
    input_ids = torch.randint(0, VOCAB, (1, 12), device="cuda")
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    assert logits.shape == (1, 12, VOCAB)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


def test_lora_trains_only_adapters_and_gives_them_finite_gradients():
    model = _build()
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
