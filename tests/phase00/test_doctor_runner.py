from __future__ import annotations

import json
from pathlib import Path

from doctor import collect_checks, main, summarize

REAL_CSV = (
    "name, driver_version, compute_cap, memory.total [MiB], power.limit [W], power.draw [W], temperature.gpu\n"
    "NVIDIA GeForce RTX 5090 Laptop GPU, 592.01, 12.0, 24463 MiB, [N/A], 23.48 W, 56\n"
)
REAL_FULL = "| NVIDIA-SMI 592.01    Driver Version: 592.01    CUDA Version: 13.1 |"

GOOD_PROBE = {
    "version": "2.14.1+cu130",
    "cuda_build": "13.0",
    "is_available": True,
    "device_name": "NVIDIA GeForce RTX 5090 Laptop GPU",
    "capability": [12, 0],
    "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
    "bf16_supported": True,
    "rel_err": 0.00166,
    "allocated_mib": 56.0,
    "reserved_mib": 88.0,
}


def _collect(probe: dict, smi_csv: str = REAL_CSV) -> list:
    return collect_checks(
        smi_csv, REAL_FULL, probe, ram_gib=31.4, disk_path="E:\\", disk_free_gib=514.7
    )


def test_collect_checks_pass_on_known_good_inputs():
    checks = _collect(GOOD_PROBE)
    by_name = {c.name: c for c in checks}
    for name in (
        "gpu_present",
        "compute_capability",
        "cuda_runtime",
        "sm120_arch",
        "bf16_supported",
        "bf16_matmul_error",
        "ram",
        "disk_free",
    ):
        assert by_name[name].status == "PASS", name
    assert by_name["driver_cuda"].status == "INFO"
    assert "13.1" in by_name["driver_cuda"].detail
    assert summarize(checks) == ("PASS", 0)


def test_probe_error_fails_the_run_and_shows_the_error():
    checks = _collect({"error": "RuntimeError: no CUDA device"})
    failed = [c for c in checks if c.status == "FAIL"]
    assert any("no CUDA device" in c.detail for c in failed)
    assert summarize(checks) == ("FAIL", 1)


def test_cpu_only_torch_build_fails_cuda_runtime():
    probe = {**GOOD_PROBE, "cuda_build": None, "is_available": False}
    checks = _collect(probe)
    assert {c.name: c.status for c in checks}["cuda_runtime"] == "FAIL"
    assert summarize(checks) == ("FAIL", 1)


def test_missing_gpu_in_nvidia_smi_fails_gpu_present():
    checks = _collect(GOOD_PROBE, smi_csv="")
    assert {c.name: c.status for c in checks}["gpu_present"] == "FAIL"
    assert summarize(checks) == ("FAIL", 1)


def test_main_writes_json_report_and_returns_zero_on_pass(tmp_path: Path):
    out = tmp_path / "doctor.json"
    code = main(
        ["--out", str(out), "--cache-root", str(tmp_path / "cache"), "--disk-path", "E:\\"],
        probe_fn=lambda: GOOD_PROBE,
        smi_fn=lambda: (REAL_CSV, REAL_FULL),
        ram_fn=lambda: 31.4,
        disk_fn=lambda path: 514.7,
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    names = [c["name"] for c in report["checks"]]
    assert "gpu_present" in names and "cache_dirs_writable" in names
    assert report["summary"] == "PASS" and report["exit_code"] == 0
    assert report["torch"]["version"] == "2.14.1+cu130"
    assert (tmp_path / "cache" / "hf").is_dir() and (tmp_path / "cache" / "pip").is_dir()


def test_main_returns_one_when_the_probe_fails(tmp_path: Path):
    code = main(
        ["--out", str(tmp_path / "d.json"), "--cache-root", str(tmp_path / "cache")],
        probe_fn=lambda: {"error": "boom"},
        smi_fn=lambda: (REAL_CSV, REAL_FULL),
        ram_fn=lambda: 31.4,
        disk_fn=lambda path: 514.7,
    )
    assert code == 1
