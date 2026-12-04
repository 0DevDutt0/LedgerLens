import json
from types import SimpleNamespace

import pytest
import torch
from ledgerlens.vlm import runtime
from ledgerlens.vlm.pins import CandidatePin, UnsupportedModelError
from ledgerlens.vlm.runtime import BUDGETS, GenerationResult, VlmRuntime, VlmUnavailable, run_guarded

IMAGE_TOKEN = 250
EOS = 99
IM_END = 98


class FakeInputs(dict):
    def to(self, device):
        self.moved_to = device
        return self


class FakeTokenizer:
    eos_token_id = EOS
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return IM_END if token == "<|im_end|>" else None

    def decode(self, ids):
        return "TAIL"


class FakeProcessor:
    def __init__(self, n_tokens=10, chat_template="{% if enable_thinking is true %}think{% endif %}"):
        self.n_tokens = n_tokens
        self.chat_template = chat_template
        self.tokenizer = FakeTokenizer()
        self.template_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append(kwargs)
        ids = torch.arange(1, self.n_tokens + 1).unsqueeze(0)
        ids[0, 2:5] = IMAGE_TOKEN
        return FakeInputs(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            mm_token_type_ids=torch.zeros_like(ids),
            pixel_values=torch.zeros(1, 4),
        )

    def batch_decode(self, sequences, **kwargs):
        return ["decoded text"]


class FakeModel:
    device = torch.device("cpu")
    config = SimpleNamespace(image_token_id=IMAGE_TOKEN)
    generation_config = SimpleNamespace(eos_token_id=[EOS])

    def __init__(self, tail=(5, 6, EOS), raises=()):
        self.tail = tail
        self.raises = list(raises)
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            error = self.raises.pop(0)
            if error is not None:
                raise error
        return torch.cat([kwargs["input_ids"], torch.tensor([list(self.tail)])], dim=1)

    def to(self, *args, **kwargs):
        self.moved = (args, kwargs)
        return self


def _runtime(model=None, processor=None):
    return VlmRuntime(model or FakeModel(), processor or FakeProcessor(), "fake/model@00000000")


def _folder(tmp_path, model_type="qwen3_5", name="model"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    return folder


def _patch_loaders(monkeypatch, recorded, model, processor):
    monkeypatch.setattr(
        runtime,
        "AutoModelForImageTextToText",
        SimpleNamespace(from_pretrained=lambda path, **kwargs: (recorded.update(model=kwargs), model)[1]),
    )
    monkeypatch.setattr(
        runtime,
        "AutoProcessor",
        SimpleNamespace(from_pretrained=lambda path, **kwargs: (recorded.update(processor=kwargs), processor)[1]),
    )


def test_load_passes_the_safe_arguments(tmp_path, monkeypatch):
    recorded, model, processor = {}, FakeModel(), FakeProcessor()
    _patch_loaders(monkeypatch, recorded, model, processor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    result = VlmRuntime.load(_folder(tmp_path), BUDGETS["M"])
    assert isinstance(result, VlmRuntime)
    assert recorded["model"] == {
        "trust_remote_code": False,
        "use_kernels": False,
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }
    assert recorded["processor"] == {
        "local_files_only": True,
        "trust_remote_code": False,
        "min_pixels": 1048576,
        "max_pixels": 2359296,
    }
    assert model.moved[0] == ("cuda",)


def test_pixel_budgets_match_the_design():
    assert (BUDGETS["S"].min_pixels, BUDGETS["S"].max_pixels) == (524288, 1048576)
    assert (BUDGETS["M"].min_pixels, BUDGETS["M"].max_pixels) == (1048576, 2359296)
    assert (BUDGETS["L"].min_pixels, BUDGETS["L"].max_pixels) == (2097152, 4194304)
    assert all(budget.max_pixels <= 4194304 for budget in BUDGETS.values())


def test_model_revision_label_uses_the_pin_when_given(tmp_path, monkeypatch):
    _patch_loaders(monkeypatch, {}, FakeModel(), FakeProcessor())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pin = CandidatePin("x", "Qwen/x", "a" * 40, "apache-2.0", "smoke", ())
    assert VlmRuntime.load(_folder(tmp_path, name="with-pin"), BUDGETS["M"], pin).model_revision == "Qwen/x@aaaaaaaa"
    assert VlmRuntime.load(_folder(tmp_path, name="no-pin"), BUDGETS["M"]).model_revision == "no-pin"


def test_unsupported_model_type_is_refused_before_any_loader_runs(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a loader ran")

    monkeypatch.setattr(runtime, "_load_model", boom)
    monkeypatch.setattr(runtime, "_load_processor", boom)
    with pytest.raises(UnsupportedModelError):
        VlmRuntime.load(_folder(tmp_path, "llava"), BUDGETS["M"])


def test_no_cuda_returns_unavailable(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a loader ran")

    monkeypatch.setattr(runtime, "_load_model", boom)
    monkeypatch.setattr(runtime, "_load_processor", boom)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = VlmRuntime.load(_folder(tmp_path), BUDGETS["M"])
    assert isinstance(result, VlmUnavailable) and result.reason == "no_cuda"


def test_oom_in_load_is_unavailable(tmp_path, monkeypatch):
    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (secret document text)")

    cleared = []
    monkeypatch.setattr(runtime, "_load_processor", lambda *a, **k: FakeProcessor())
    monkeypatch.setattr(runtime, "_load_model", out_of_memory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(1))
    result = VlmRuntime.load(_folder(tmp_path), BUDGETS["M"])
    assert isinstance(result, VlmUnavailable) and result.reason == "cuda_oom"
    assert "secret" not in result.detail
    assert cleared == [1]


def test_generate_uses_greedy_decoding_with_the_pinned_limits():
    model = FakeModel()
    _runtime(model).generate([{"role": "user", "content": []}])
    kwargs = model.calls[0]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 2048
    assert kwargs["max_time"] == 120.0
    assert not {"temperature", "top_p", "top_k", "repetition_penalty", "presence_penalty"} & set(kwargs)


def test_generate_passes_every_processor_key_and_the_explicit_end_ids():
    model = FakeModel()
    _runtime(model).generate([])
    kwargs = model.calls[0]
    assert {"input_ids", "attention_mask", "mm_token_type_ids", "pixel_values"} <= set(kwargs)
    assert kwargs["eos_token_id"] == [IM_END, EOS]  # sorted: the <|im_end|> id and the tokenizer/config end id


def test_enable_thinking_false_only_when_the_template_defines_it():
    with_flag = FakeProcessor(chat_template="{% if enable_thinking is true %}x{% endif %}")
    _runtime(processor=with_flag).generate([])
    assert with_flag.template_calls[0]["enable_thinking"] is False
    assert with_flag.template_calls[0]["add_generation_prompt"] is True
    assert with_flag.template_calls[0]["return_dict"] is True and with_flag.template_calls[0]["tokenize"] is True

    without_flag = FakeProcessor(chat_template="plain template")
    _runtime(processor=without_flag).generate([])
    assert "enable_thinking" not in without_flag.template_calls[0]


def test_generation_result_counts_tokens_and_keeps_the_prompt_tail():
    result = _runtime().generate([])
    assert isinstance(result, GenerationResult)
    assert (result.input_tokens, result.image_tokens, result.output_tokens) == (10, 3, 3)
    assert result.text == "decoded text" and result.prompt_tail == "TAIL"
    assert result.seconds >= 0 and result.peak_allocated_bytes == 0 and result.peak_reserved_bytes == 0


def test_output_without_an_end_token_is_marked_truncated():
    assert _runtime(FakeModel(tail=(5, 6, 7))).generate([]).truncated is True
    assert _runtime(FakeModel(tail=(5, 6, EOS))).generate([]).truncated is False
    assert _runtime(FakeModel(tail=(5, 6, IM_END))).generate([]).truncated is False


def test_oom_in_generate_is_unavailable_clears_the_cache_and_the_next_call_works(monkeypatch):
    cleared = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(1))
    model = FakeModel(raises=[torch.cuda.OutOfMemoryError("CUDA out of memory"), None])
    rt = _runtime(model)
    first = rt.generate([])
    assert isinstance(first, VlmUnavailable) and first.reason == "cuda_oom"
    assert cleared == [1]
    assert isinstance(rt.generate([]), GenerationResult)


def test_input_over_the_cap_is_refused_before_generate():
    model = FakeModel()
    result = _runtime(model, FakeProcessor(n_tokens=16385)).generate([])
    assert isinstance(result, VlmUnavailable) and result.reason == "input_too_large"
    assert model.calls == []
    assert isinstance(_runtime(FakeModel(), FakeProcessor(n_tokens=16384)).generate([]), GenerationResult)


def test_other_runtime_errors_report_only_the_exception_type():
    result = run_guarded(lambda: (_ for _ in ()).throw(RuntimeError("secret document text")))
    assert isinstance(result, VlmUnavailable) and result.reason == "runtime_error"
    assert result.detail == "RuntimeError" and "secret" not in result.detail


def test_run_guarded_returns_the_value_unchanged():
    assert run_guarded(lambda: 42) == 42


def test_template_kwargs_are_exposed_for_callers_that_build_their_own_inputs():
    assert _runtime(processor=FakeProcessor(chat_template="{% if enable_thinking is true %}x{% endif %}")).template_kwargs == {"enable_thinking": False}
    assert _runtime(processor=FakeProcessor(chat_template="plain")).template_kwargs == {}
