import hashlib
import json
import socket

import pytest
from ledgerlens.ocr.pins import ModelIntegrityError
from ledgerlens.vlm.pins import (
    ALLOWED_MODEL_TYPES,
    CandidatePin,
    FilePin,
    ModelNotAvailableError,
    UnsupportedModelError,
    check_model_dir,
    load_pins,
)

REVISION = "a" * 40


def _folder(tmp_path, model_type, name="model"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    return folder


def _pin(*files):
    return CandidatePin(
        name="x", repo_id="Qwen/x", revision=REVISION, license="apache-2.0", role="smoke", files=tuple(files)
    )


def _entry(name, revision=REVISION, sha="0" * 64):
    return {
        "name": name,
        "repo_id": f"Qwen/{name}",
        "revision": revision,
        "license": "apache-2.0",
        "role": "smoke",
        "files": [{"filename": "model.safetensors", "sha256": sha}],
    }


def test_allow_list_is_exactly_the_two_reviewed_families():
    assert ALLOWED_MODEL_TYPES == frozenset({"qwen3_5", "qwen3_vl"})


def test_missing_folder_raises_model_not_available_and_never_touches_the_network(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the network was used")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    with pytest.raises(ModelNotAvailableError):
        check_model_dir(tmp_path / "absent")


def test_unsupported_model_type_is_refused_from_the_config_alone(tmp_path):
    folder = _folder(tmp_path, "llava")
    with pytest.raises(UnsupportedModelError):
        check_model_dir(folder)


def test_supported_types_return_the_model_type(tmp_path):
    assert check_model_dir(_folder(tmp_path, "qwen3_5", "a")) == "qwen3_5"
    assert check_model_dir(_folder(tmp_path, "qwen3_vl", "b")) == "qwen3_vl"


def test_hash_mismatch_raises_integrity_error(tmp_path):
    folder = _folder(tmp_path, "qwen3_5")
    (folder / "weights.bin").write_bytes(b"abc")
    right = hashlib.sha256(b"abc").hexdigest()
    with pytest.raises(ModelIntegrityError):
        check_model_dir(folder, _pin(FilePin("weights.bin", "0" * 64)))
    assert check_model_dir(folder, _pin(FilePin("weights.bin", right))) == "qwen3_5"


def test_missing_pinned_file_raises_model_not_available(tmp_path):
    folder = _folder(tmp_path, "qwen3_5")
    with pytest.raises(ModelNotAvailableError):
        check_model_dir(folder, _pin(FilePin("weights.bin", "0" * 64)))


def test_pinned_filename_cannot_escape_the_model_folder(tmp_path):
    folder = _folder(tmp_path, "qwen3_5")
    (tmp_path / "outside.bin").write_bytes(b"abc")
    right = hashlib.sha256(b"abc").hexdigest()
    with pytest.raises(ValueError):
        check_model_dir(folder, _pin(FilePin("../outside.bin", right)))


def test_unsupported_check_comes_before_any_hash_is_read(tmp_path):
    folder = _folder(tmp_path, "llava")
    with pytest.raises(UnsupportedModelError):
        check_model_dir(folder, _pin(FilePin("never-opened.bin", "0" * 64)))


def test_load_pins_rejects_a_revision_that_is_not_40_hex_characters(tmp_path):
    path = tmp_path / "pins.json"
    for bad in ("abc", "A" * 40, "g" * 40):
        path.write_text(
            json.dumps({"schema_version": 1, "candidates": [_entry("m", revision=bad)]}), encoding="utf-8"
        )
        with pytest.raises(ValueError):
            load_pins(path)


def test_load_pins_reads_schema_version_1(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text(
        json.dumps({"schema_version": 1, "candidates": [_entry("one"), _entry("two", sha="1" * 64)]}),
        encoding="utf-8",
    )
    pins = load_pins(path)
    assert set(pins) == {"one", "two"}
    assert pins["two"].files == (FilePin("model.safetensors", "1" * 64),)
    assert pins["one"].revision == REVISION and pins["one"].license == "apache-2.0"


def test_load_pins_rejects_an_unknown_schema_version(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps({"schema_version": 2, "candidates": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_pins(path)
