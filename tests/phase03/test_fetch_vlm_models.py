import hashlib
import json
import re
from types import SimpleNamespace

import fetch_vlm_models as fetch
import pytest
from ledgerlens.ocr.pins import ModelIntegrityError
from ledgerlens.vlm.pins import CandidatePin, FilePin, check_model_dir, load_pins


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _info(*files):
    """A stand-in for huggingface_hub ModelInfo: files are (rfilename, size, lfs_sha256 or None)."""
    siblings = [
        SimpleNamespace(rfilename=name, size=size, lfs=SimpleNamespace(sha256=sha) if sha else None)
        for name, size, sha in files
    ]
    return SimpleNamespace(siblings=siblings)


def _pin(name, revision="b" * 40, files=()):
    return CandidatePin(
        name=name, repo_id=f"Qwen/{name}", revision=revision, license="apache-2.0", role="smoke", files=tuple(files)
    )


def test_stage_table_matches_the_design():
    sizes = {name: entry["size_bytes"] for name, entry in fetch.CANDIDATES.items()}
    assert fetch.STAGES[1] == ("qwen3.5-0.8b",)
    assert fetch.STAGES[2] == ("qwen3.5-4b", "qwen3.5-2b", "qwen3-vl-4b")
    assert fetch.STAGES[3] == ("qwen3-vl-2b",)
    assert sum(sizes[name] for name in fetch.STAGES[1]) == 1769980465
    assert sum(sizes[name] for name in fetch.STAGES[2]) == 22801474224
    assert sum(sizes[name] for name in fetch.STAGES[3]) == 4266648961
    revisions = {name: entry["revision"] for name, entry in fetch.CANDIDATES.items()}
    assert revisions == {
        "qwen3.5-4b": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "qwen3.5-2b": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "qwen3-vl-4b": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "qwen3-vl-2b": "89644892e4d85e24eaac8bacfd4f463576704203",
        "qwen3.5-0.8b": "2fc06364715b967f1860aea9cf38778875588b17",
    }
    for entry in fetch.CANDIDATES.values():
        assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
        assert entry["license"] == "apache-2.0"


def test_plan_files_reads_names_sizes_and_hub_hashes():
    info = _info(("config.json", 10, None), ("model.safetensors", 20, "c" * 64))
    assert fetch.plan_files(info) == [("config.json", 10, None), ("model.safetensors", 20, "c" * 64)]


def test_verify_download_raises_when_a_large_file_differs_from_the_hub_hash(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    entries = [("model.safetensors", 7, "0" * 64)]
    with pytest.raises(ModelIntegrityError):
        fetch.verify_download(tmp_path, entries)


def test_verify_download_records_a_hash_for_every_file(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    entries = [("config.json", 2, None), ("model.safetensors", 7, _sha(b"weights"))]
    pins = fetch.verify_download(tmp_path, entries)
    assert pins == (FilePin("config.json", _sha(b"{}")), FilePin("model.safetensors", _sha(b"weights")))


def test_verify_download_ignores_the_hub_cache_folder(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    cache = tmp_path / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "config.json.metadata").write_bytes(b"etag")
    pins = fetch.verify_download(tmp_path, [("config.json", 2, None)])
    assert [pin.filename for pin in pins] == ["config.json"]


def test_verify_download_raises_when_a_file_size_differs_from_the_hub_size(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(ModelIntegrityError):
        fetch.verify_download(tmp_path, [("config.json", 3, None)])


def test_write_pins_merges_and_keeps_other_candidates(tmp_path):
    path = tmp_path / "pins.json"
    fetch.write_pins(path, [_pin("a", files=[FilePin("x.bin", "1" * 64)])])
    fetch.write_pins(path, [_pin("b", files=[FilePin("y.bin", "2" * 64)])])
    pins = load_pins(path)
    assert set(pins) == {"a", "b"}
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1
    fetch.write_pins(path, [_pin("a", files=[FilePin("x.bin", "3" * 64)])])
    assert load_pins(path)["a"].files == (FilePin("x.bin", "3" * 64),)
    assert set(load_pins(path)) == {"a", "b"}


def test_without_yes_nothing_is_downloaded(monkeypatch, capsys, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("the network was used")

    monkeypatch.setattr(fetch, "_hub_api", refuse)
    monkeypatch.setattr(fetch, "_hub_downloader", refuse)
    code = fetch.main(["--stage", "1", "--models-dir", str(tmp_path / "models"), "--pins", str(tmp_path / "p.json")])
    out = capsys.readouterr().out
    assert code == 0
    assert "Qwen/Qwen3.5-0.8B" in out and "1769980465" in out and "dry run" in out
    assert not (tmp_path / "models").exists() and not (tmp_path / "p.json").exists()


def test_yes_downloads_verifies_and_writes_pins_with_injected_fakes(monkeypatch, tmp_path):
    config = json.dumps({"model_type": "qwen3_5"}).encode()
    weights = b"w" * 50
    info = _info(("config.json", len(config), None), ("model.safetensors", len(weights), _sha(weights)))
    monkeypatch.setitem(
        fetch.CANDIDATES,
        "qwen3.5-0.8b",
        {**fetch.CANDIDATES["qwen3.5-0.8b"], "size_bytes": len(config) + len(weights)},
    )
    calls = []

    def api(repo_id, revision):
        calls.append(("api", repo_id, revision))
        return info

    def downloader(repo_id, revision, local_dir):
        calls.append(("download", repo_id, revision))
        local_dir.mkdir(parents=True)
        (local_dir / "config.json").write_bytes(config)
        (local_dir / "model.safetensors").write_bytes(weights)
        (local_dir / ".cache").mkdir()
        (local_dir / ".cache" / "noise").write_bytes(b"ignored")

    pins_path = tmp_path / "pins.json"
    code = fetch.main(
        ["--models", "qwen3.5-0.8b", "--yes", "--models-dir", str(tmp_path / "models"), "--pins", str(pins_path)],
        api=api,
        downloader=downloader,
    )
    assert code == 0
    revision = fetch.CANDIDATES["qwen3.5-0.8b"]["revision"]
    assert calls == [("api", "Qwen/Qwen3.5-0.8B", revision), ("download", "Qwen/Qwen3.5-0.8B", revision)]
    pin = load_pins(pins_path)["qwen3.5-0.8b"]
    assert {item.filename for item in pin.files} == {"config.json", "model.safetensors"}
    assert check_model_dir(tmp_path / "models" / "qwen3.5-0.8b", pin) == "qwen3_5"


def test_a_size_total_that_differs_from_the_pinned_total_fails(monkeypatch, tmp_path):
    info = _info(("config.json", 2, None))
    code = fetch.main(
        ["--models", "qwen3.5-0.8b", "--yes", "--models-dir", str(tmp_path / "m"), "--pins", str(tmp_path / "p.json")],
        api=lambda repo_id, revision: info,
        downloader=lambda repo_id, revision, local_dir: (local_dir.mkdir(parents=True), (local_dir / "config.json").write_bytes(b"{}")),
    )
    assert code == 1
    assert not (tmp_path / "p.json").exists()
