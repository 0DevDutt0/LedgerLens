import pytest
from ledgerlens.ocr.pins import MODEL_PINS, ModelIntegrityError, verify_model_file


def test_three_pins_with_registry_hashes():
    assert [p.role for p in MODEL_PINS] == ["det", "rec", "cls"]
    assert all(len(p.sha256) == 64 for p in MODEL_PINS)


def test_mismatch_is_refused(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not the model")
    with pytest.raises(ModelIntegrityError):
        verify_model_file(model, "0" * 64)


def test_match_passes(tmp_path):
    import hashlib
    model = tmp_path / "m.onnx"
    model.write_bytes(b"abc")
    verify_model_file(model, hashlib.sha256(b"abc").hexdigest())
