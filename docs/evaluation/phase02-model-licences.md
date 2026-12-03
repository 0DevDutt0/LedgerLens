# Phase 02 model licence record

Recorded 2026-12-03. Scope: every file the phase 02 OCR engine loads. Nothing here is a model weight or dataset from this project.

## Engine and code

| Component | Version | Licence | Evidence |
|---|---|---|---|
| RapidOCR (`rapidocr` on PyPI) | 3.10.0 | Apache-2.0 | Repository LICENSE, `RapidAI/RapidOCR` (fetched 2026-12-03). |
| onnxruntime | 1.32.0 | MIT | Installed package metadata, 2026-12-03. |
| pypdfium2 | 5.15.2 | BSD-3-Clause, Apache-2.0 | Installed package metadata, 2026-12-03. |
| scipy | 1.18.1 | BSD-3-Clause (classifier: BSD License) | Installed package metadata, 2026-12-03. |
| psutil | 7.2.2 | BSD-3-Clause | Installed package metadata, 2026-12-03. |

## Model artifacts (ONNX, pinned)

| Role | Filename | SHA-256 | Registry line | Upstream licence |
|---|---|---|---|---|
| det | `PP-OCRv6_det_small.onnx` | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` | `python/rapidocr/default_models.yaml` line 441 | Apache-2.0. RapidOCR `python/MODEL_LICENSES.md` states that every registered model is Apache-2.0 and derives from PaddleOCR. The upstream Hugging Face card `PaddlePaddle/PP-OCRv6_small_det_onnx` declares `license: apache-2.0`. |
| rec | `PP-OCRv6_rec_small.onnx` | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` | line 451 | As for det. |
| cls | `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` | line 370 | As for det (PP-OCRv4 angle classifier, PaddleOCR). |

Model download URLs are the ModelScope `resolve` URLs in the registry, at tag `v3.10.0`. The three SHA-256 values match both the registry and the licence table.

## Character dictionary for the recogniser

The registry lists a `dict_url` for the MNN and Paddle formats of `multi_PP-OCRv6_rec_small`, but not for the ONNX format used here (lines 449 to 451 and 596 to 598 have no `dict_url`). The RapidOCR notice excludes separately listed dictionaries from its Apache-2.0 declaration. Therefore the ONNX recogniser must read its character set from the model file.

Status: **verified 2026-12-03**. `PP-OCRv6_rec_small.onnx` carries a `character` metadata entry of 37,415 characters, read with onnxruntime. RapidOCR reads it through `have_key('character')` (`rapidocr/inference_engine/onnxruntime/main.py:113`) and loads no separate dictionary (`rapidocr/ch_ppocr_rec/main.py:61-63`). The dictionary is therefore part of the Apache-2.0 model artifact, and no separate dictionary file is needed or loaded.

## Not used

- docTR (`python-doctr`) pretrained weights from `doctr-static.mindee.com`: no licence stated anywhere in the package. Not downloaded and not used.
- MNN and Paddle variants of the same models: not loaded.
