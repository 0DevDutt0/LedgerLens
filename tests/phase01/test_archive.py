from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from ledgerlens.datasets.archive import extract_safely, safe_members


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "C:/windows/win.ini", "a/../../b.txt"])
def test_unsafe_member_names_are_rejected(tmp_path, name):
    archive_path = _zip(tmp_path / "bad.zip", {name: b"x"})
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError):
            safe_members(archive)


def test_ordinary_nested_names_are_accepted(tmp_path):
    archive_path = _zip(tmp_path / "ok.zip", {"images/one.jpg": b"1", "annotations/a.json": b"{}"})
    with zipfile.ZipFile(archive_path) as archive:
        assert len(safe_members(archive)) == 2


def test_the_member_cap_is_a_parameter_and_is_enforced(tmp_path):
    archive_path = _zip(tmp_path / "three.zip", {"a.txt": b"1", "b.txt": b"2", "c.txt": b"3"})
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="members"):
            safe_members(archive, max_files=2)
        assert len(safe_members(archive, max_files=3)) == 3


def test_a_highly_compressible_member_is_refused_as_a_possible_bomb(tmp_path):
    archive_path = _zip(tmp_path / "bomb.zip", {"zeros.bin": b"\0" * (4 * 1024 * 1024)})
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="ratio"):
            safe_members(archive)


def test_extract_safely_writes_the_expected_files(tmp_path):
    archive_path = _zip(tmp_path / "ok.zip", {"images/one.jpg": b"1", "annotations/a.json": b"{}"})
    destination = tmp_path / "out"
    assert extract_safely(archive_path, destination) == 2
    assert (destination / "images" / "one.jpg").read_bytes() == b"1"
    assert (destination / "annotations" / "a.json").read_bytes() == b"{}"
