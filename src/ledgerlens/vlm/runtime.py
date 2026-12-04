"""VLM runtime: load a pinned model from a local folder, guard it, decode greedily (phase 03, D2 to D12).

Loading passes trust_remote_code=False, use_kernels=False and local_files_only=True, BF16 weights and SDPA
attention. The processor gets an explicit pixel budget, because the library default allows about 16.7
megapixels (more than 16000 image tokens a page). Generation is greedy with no sampling arguments, a token
cap, a time cap and explicit end-of-sequence ids: the Qwen3.5 repos ship no generation_config.json, and the
config-derived end id is <|endoftext|>, not the <|im_end|> that closes a chat turn.

Failures are values, not crashes. Out of memory, a missing CUDA device, an over-large input and other
runtime errors come back as VlmUnavailable with a fixed detail text that never carries exception text
(CONTRACTS C6: redacted errors). The CUDA cache is cleared after an out-of-memory error, so the next
document can run.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from ledgerlens.vlm.pins import CandidatePin, check_model_dir

T = TypeVar("T")

MAX_NEW_TOKENS = 2048
MAX_TIME_S = 120.0
MAX_INPUT_TOKENS = 16384
PROMPT_TAIL_TOKENS = 12
MODEL_LOAD_KWARGS = {
    "trust_remote_code": False,
    "use_kernels": False,
    "local_files_only": True,
    "dtype": torch.bfloat16,
    "attn_implementation": "sdpa",
}


@dataclass(frozen=True)
class PixelBudget:
    name: str
    min_pixels: int
    max_pixels: int


BUDGETS: dict[str, PixelBudget] = {
    "S": PixelBudget("S", 524_288, 1_048_576),
    "M": PixelBudget("M", 1_048_576, 2_359_296),
    "L": PixelBudget("L", 2_097_152, 4_194_304),
}


@dataclass(frozen=True)
class GenerationResult:
    text: str
    truncated: bool
    input_tokens: int
    image_tokens: int
    output_tokens: int
    seconds: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    prompt_tail: str = ""


@dataclass(frozen=True)
class VlmUnavailable:
    reason: Literal["no_cuda", "cuda_oom", "input_too_large", "runtime_error"]
    detail: str


def run_guarded(fn: Callable[[], T]) -> T | VlmUnavailable:
    """Run fn. Out of memory clears the CUDA cache and gives cuda_oom; another RuntimeError gives its type name."""
    try:
        return fn()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return VlmUnavailable("cuda_oom", "CUDA out of memory")
    except RuntimeError as exc:
        return VlmUnavailable("runtime_error", type(exc).__name__)


def _load_processor(model_dir: Path, budget: PixelBudget):
    return AutoProcessor.from_pretrained(
        str(model_dir),
        trust_remote_code=False,
        local_files_only=True,
        min_pixels=budget.min_pixels,
        max_pixels=budget.max_pixels,
    )


def _load_model(model_dir: Path):
    return AutoModelForImageTextToText.from_pretrained(str(model_dir), **MODEL_LOAD_KWARGS)


def _end_token_ids(model, processor) -> tuple[int, ...]:
    ids: set[int] = set()
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(configured, int):
        ids.add(configured)
    elif configured:
        ids.update(int(value) for value in configured)
    tokenizer = processor.tokenizer
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != getattr(tokenizer, "unk_token_id", None):
        ids.add(im_end)
    return tuple(sorted(ids))


class VlmRuntime:
    def __init__(self, model, processor, model_revision: str) -> None:
        self.model = model
        self.processor = processor
        self.model_revision = model_revision
        self._end_ids = _end_token_ids(model, processor)
        template = getattr(processor, "chat_template", None) or ""
        self._template_kwargs = {"enable_thinking": False} if "enable_thinking" in str(template) else {}
        self._image_token_id = getattr(getattr(model, "config", None), "image_token_id", None)
        self._pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)

    @property
    def template_kwargs(self) -> dict:
        """The extra chat-template arguments this model needs (thinking off where the template defines it)."""
        return dict(self._template_kwargs)

    @classmethod
    def load(cls, model_dir: Path, budget: PixelBudget, pin: CandidatePin | None = None) -> VlmRuntime | VlmUnavailable:
        model_dir = Path(model_dir)
        check_model_dir(model_dir, pin)  # unsupported type, missing folder or bad hash: raised before any load
        if not torch.cuda.is_available():
            return VlmUnavailable("no_cuda", "CUDA is not available")

        def build():
            processor = _load_processor(model_dir, budget)
            model = _load_model(model_dir).to("cuda")
            return processor, model

        built = run_guarded(build)
        if isinstance(built, VlmUnavailable):
            return built
        processor, model = built
        label = f"{pin.repo_id}@{pin.revision[:8]}" if pin is not None else model_dir.name
        return cls(model, processor, label)

    def generate(self, messages: list[dict], max_new_tokens: int = MAX_NEW_TOKENS) -> GenerationResult | VlmUnavailable:
        def run() -> GenerationResult | VlmUnavailable:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **self._template_kwargs,
            )
            inputs = inputs.to(self.model.device)
            input_ids = inputs["input_ids"]
            input_tokens = int(input_ids.shape[-1])
            if input_tokens > MAX_INPUT_TOKENS:
                return VlmUnavailable("input_too_large", f"{input_tokens} input tokens")
            image_tokens = int((input_ids == self._image_token_id).sum()) if self._image_token_id is not None else 0
            prompt_tail = self.processor.tokenizer.decode(input_ids[0, -PROMPT_TAIL_TOKENS:].tolist())

            on_gpu = torch.cuda.is_available() and str(self.model.device).startswith("cuda")
            if on_gpu:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            extra = {} if self._pad_token_id is None else {"pad_token_id": self._pad_token_id}
            started = time.perf_counter()
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                max_time=MAX_TIME_S,
                eos_token_id=list(self._end_ids),
                **extra,
            )
            if on_gpu:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started

            new_ids = output[0, input_tokens:]
            text = self.processor.batch_decode([new_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            output_tokens = int(new_ids.shape[-1])
            return GenerationResult(
                text=text,
                truncated=bool(output_tokens) and int(new_ids[-1]) not in self._end_ids,
                input_tokens=input_tokens,
                image_tokens=image_tokens,
                output_tokens=output_tokens,
                seconds=seconds,
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if on_gpu else 0,
                peak_reserved_bytes=int(torch.cuda.max_memory_reserved()) if on_gpu else 0,
                prompt_tail=prompt_tail,
            )

        return run_guarded(run)
