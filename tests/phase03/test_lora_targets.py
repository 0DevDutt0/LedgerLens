import pytest
import torch
from ledgerlens.vlm.lora import PROBE_ALPHA, PROBE_RANK, headroom_bytes, language_model_linear_names, lora_target_regex, probe_passes
from p3_helpers import tiny_qwen3vl, tiny_qwen35
from peft import LoraConfig, get_peft_model

BUILDERS = pytest.mark.parametrize("build", [tiny_qwen35, tiny_qwen3vl], ids=["qwen3_5", "qwen3_vl"])


def test_probe_settings_match_the_design():
    assert (PROBE_RANK, PROBE_ALPHA) == (16, 32)


@BUILDERS
def test_regex_matches_only_language_model_linears(build):
    model = build()
    peft_model = get_peft_model(
        model, LoraConfig(r=PROBE_RANK, lora_alpha=PROBE_ALPHA, lora_dropout=0.0, target_modules=lora_target_regex(model))
    )
    trainable = [name for name, parameter in peft_model.named_parameters() if parameter.requires_grad]
    assert trainable and any("lora_A" in name for name in trainable)
    assert all("language_model" in name and "visual" not in name and "lora_" in name for name in trainable)


@BUILDERS
def test_names_exclude_the_vision_tower_and_the_head(build):
    model = build()
    names = language_model_linear_names(model)
    assert names and not any("visual" in name or name == "lm_head" for name in names)
    assert all(name.startswith("model.language_model.") for name in names)
    all_linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    assert any("visual" in n for n in all_linear) and "lm_head" in all_linear  # the exclusions are real, not vacuous


@BUILDERS
def test_every_language_model_linear_layer_is_a_target(build):
    model = build()
    expected = sum(isinstance(m, torch.nn.Linear) for _, m in model.model.language_model.named_modules())
    assert len(language_model_linear_names(model)) == expected > 0


def test_headroom_arithmetic():
    mib = 2**20
    assert headroom_bytes(24463 * mib, 600 * mib, 18000 * mib) == 5863 * mib
    assert probe_passes(5863 * mib) is True
    spilled = headroom_bytes(24463 * mib, 600 * mib, 25000 * mib)
    assert spilled < 0 and probe_passes(spilled) is False
    assert probe_passes(3 * 1024**3) is True and probe_passes(3 * 1024**3 - 1) is False
