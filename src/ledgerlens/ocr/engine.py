"""RapidOCR adapter for the phase 02 CPU baseline (decisions D1, D7 and D8; ruling R3).

The engine runs on the CPU through onnxruntime with the three pinned ONNX models. Each model file
is checked by SHA-256 before the engine is built, and the adapter confirms that the engine took
exactly those paths, so it cannot fall back to a download. Boxes are clamped to the image and
returned on its pixel grid (px_topleft_v1).

The page orientation check calls RapidOCR's detection and classifier steps directly, without
recognition. Those steps are internal to the pinned version 3.10.0 (rapidocr/main.py), and a test
pins the behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from rapidocr import RapidOCR

from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.extract.tokens import Token
from ledgerlens.ingest.coords import quad_to_box
from ledgerlens.ocr.pins import MODEL_PINS, ModelIntegrityError, ModelPin, verify_model_file

ENGINE_REVISION = "rapidocr-3.10.0+ppocrv6-small-det-rec+ppocrv4-cls"
TEXT_SCORE = 0.5
CLS_THRESHOLD = 0.9
MIN_ORIENTATION_LINES = 3


@dataclass(frozen=True)
class OcrLine:
    text: str
    score: float
    box: BoundingBox
    quad: tuple[tuple[float, float], ...]


class LineOcr:
    """Text-line OCR on the CPU with pinned models. Construction verifies every model file first."""

    def __init__(self, model_dir: Path, pins: tuple[ModelPin, ...] = MODEL_PINS) -> None:
        paths: dict[str, Path] = {}
        for pin in pins:
            path = Path(model_dir) / pin.filename
            if not path.exists():
                raise ModelIntegrityError(f"{pin.filename}: model file is missing")
            verify_model_file(path, pin.sha256)
            paths[pin.role] = path
        self._engine = RapidOCR(
            params={
                "Det.model_path": str(paths["det"]),
                "Cls.model_path": str(paths["cls"]),
                "Rec.model_path": str(paths["rec"]),
                "Global.use_cls": True,
                "Global.text_score": TEXT_SCORE,
                "EngineConfig.onnxruntime.use_cuda": False,
                "Global.return_word_box": True,
            }
        )
        cfg = self._engine.cfg
        taken = (str(cfg.Det.model_path), str(cfg.Cls.model_path), str(cfg.Rec.model_path))
        expected = (str(paths["det"]), str(paths["cls"]), str(paths["rec"]))
        if taken != expected:
            raise ModelIntegrityError("the engine did not take the pinned model paths")
        self.engine_revision = ENGINE_REVISION

    def recognize(self, image: Image.Image) -> list[OcrLine]:
        """Text lines of the image, in the engine's order, with boxes on the image pixel grid."""
        rgb = image.convert("RGB")
        width, height = rgb.size
        output = self._engine(np.asarray(rgb))
        if output.boxes is None or output.txts is None or output.scores is None:
            return []
        lines: list[OcrLine] = []
        for quad, text, score in zip(output.boxes, output.txts, output.scores):
            points = tuple(
                (min(max(float(x), 0.0), float(width)), min(max(float(y), 0.0), float(height)))
                for x, y in quad
            )
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            if max(xs) <= min(xs) or max(ys) <= min(ys):
                continue
            lines.append(OcrLine(text=str(text), score=float(score), box=quad_to_box(points), quad=points))
        return lines

    def page_is_upside_down(self, image: Image.Image) -> bool | None:
        """Majority vote of RapidOCR's text-line angle classifier. None when there is too little text."""
        rgb = image.convert("RGB")
        prepared, op_record = self._engine.preprocess_img(self._engine.load_img(np.asarray(rgb)))
        crops, _ = self._engine.detect_and_crop(prepared, op_record)
        if len(crops) < MIN_ORIENTATION_LINES:
            return None
        _, classified = self._engine.cls_and_rotate(crops)
        confident = [label for label, score in (classified.cls_res or []) if score >= CLS_THRESHOLD]
        if len(confident) < MIN_ORIENTATION_LINES:
            return None
        return sum(1 for label in confident if label == "180") * 2 > len(confident)

    def recognize_words(self, image: Image.Image, page_index: int = 0) -> list[Token]:
        """Word tokens (source ocr) with the engine's word boxes, on the image pixel grid.

        word_results is a tuple of lines. Each line is a tuple of (text, score, four-point box)
        tuples, as probed on the pinned version.
        """
        rgb = image.convert("RGB")
        width, height = rgb.size
        output = self._engine(np.asarray(rgb))
        tokens: list[Token] = []
        for word_line in output.word_results or ():
            for word in word_line or ():
                if not (isinstance(word, tuple) and len(word) == 3 and isinstance(word[0], str)):
                    continue
                text, score, quad = word
                if quad is None:
                    continue
                points = tuple(
                    (min(max(float(x), 0.0), float(width)), min(max(float(y), 0.0), float(height)))
                    for x, y in quad
                )
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                if max(xs) <= min(xs) or max(ys) <= min(ys):
                    continue
                tokens.append(
                    Token(text=text, box=quad_to_box(points), page_index=page_index, source="ocr", score=float(score))
                )
        return tokens
