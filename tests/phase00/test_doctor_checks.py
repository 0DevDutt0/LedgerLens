from __future__ import annotations

import pytest
import torch

from doctor import (
    CheckResult,
    check_bf16_matmul_error,
    check_bf16_supported,
    check_compute_capability,
    check_cuda_runtime,
    check_disk,
    check_gpu_present,
    check_ram,
    check_sm120_arch,
    parse_driver_cuda_version,
    parse_nvidia_smi_csv,
    relative_error,
    summarize,
)

REAL_CSV = (
    "name, driver_version, compute_cap, memory.total [MiB], power.limit [W], power.draw [W], temperature.gpu\n"
    "NVIDIA GeForce RTX 5090 Laptop GPU, 592.01, 12.0, 24463 MiB, [N/A], 23.48 W, 56\n"
)


def test_parse_real_nvidia_smi_row():
    (gpu,) = parse_nvidia_smi_csv(REAL_CSV)
    assert gpu.name == "NVIDIA GeForce RTX 5090 Laptop GPU"
    assert gpu.driver_version == "592.01"
    assert gpu.compute_cap == "12.0"
    assert gpu.memory_total_mib == 24463
    assert gpu.power_limit_w is None
    assert gpu.power_draw_w == 23.48
    assert gpu.temperature_c == 56


def test_parse_multiple_gpus_returns_one_entry_per_row():
    extra = "NVIDIA RTX 6000 Ada Generation, 592.01, 8.9, 49140 MiB, 300.00 W, 40.00 W, 50\n"
    gpus = parse_nvidia_smi_csv(REAL_CSV + extra)
    assert [g.compute_cap for g in gpus] == ["12.0", "8.9"]


def test_parse_header_only_returns_no_gpus():
    assert parse_nvidia_smi_csv("") == []
    assert parse_nvidia_smi_csv(REAL_CSV.splitlines()[0] + "\n") == []


def test_parse_ignores_non_csv_text_and_short_rows_without_crashing():
    assert parse_nvidia_smi_csv("No devices were found\n") == []
    assert parse_nvidia_smi_csv("NVIDIA GeForce RTX 5090 Laptop GPU, 592.01\n") == []


def test_parse_driver_cuda_version_from_full_output():
    full = "| NVIDIA-SMI 592.01    Driver Version: 592.01    CUDA Version: 13.1 |"
    assert parse_driver_cuda_version(full) == "13.1"
    assert parse_driver_cuda_version("no header here") is None


def test_gpu_present_requires_at_least_one_gpu():
    assert check_gpu_present([]).status == "FAIL"
    (gpu,) = parse_nvidia_smi_csv(REAL_CSV)
    assert check_gpu_present([gpu]).status == "PASS"


def test_compute_capability_must_be_exactly_12_0():
    assert check_compute_capability("12.0").status == "PASS"
    assert check_compute_capability("8.9").status == "FAIL"
    assert check_compute_capability("12.1").status == "FAIL"


def test_cuda_runtime_rejects_cpu_build_and_cu128():
    assert check_cuda_runtime("13.0").status == "PASS"
    assert check_cuda_runtime("12.8").status == "FAIL"
    assert check_cuda_runtime(None).status == "FAIL"
    assert "cu130" in check_cuda_runtime(None).detail


def test_sm120_must_be_in_torch_arch_list():
    assert check_sm120_arch(["sm_80", "sm_120"]).status == "PASS"
    assert check_sm120_arch(["sm_80", "sm_90"]).status == "FAIL"


def test_bf16_supported_flag():
    assert check_bf16_supported(True).status == "PASS"
    assert check_bf16_supported(False).status == "FAIL"


def test_bf16_error_boundary():
    assert check_bf16_matmul_error(0.0099).status == "PASS"
    assert check_bf16_matmul_error(0.0101).status == "FAIL"
    assert check_bf16_matmul_error(float("nan")).status == "FAIL"


def test_ram_boundary_is_24_gib():
    assert check_ram(24.0).status == "PASS"
    assert check_ram(23.9).status == "FAIL"


def test_disk_boundary_is_50_gib():
    assert check_disk("E:", 50.0).status == "PASS"
    assert check_disk("E:", 49.9).status == "FAIL"


def test_relative_error_zero_for_identical_tensors():
    t = torch.ones(2, 2)
    assert relative_error(t, t) == 0.0


def test_relative_error_for_one_percent_scale():
    ref = torch.ones(4, 4)
    assert relative_error(ref * 1.01, ref) == pytest.approx(0.01, abs=1e-6)


def test_summarize_empty_is_failure():
    assert summarize([]) == ("FAIL", 1)


def test_summarize_ignores_info_and_passes():
    checks = [CheckResult("a", "PASS", ""), CheckResult("driver", "INFO", "")]
    assert summarize(checks) == ("PASS", 0)


def test_summarize_fails_on_fail_and_on_not_run():
    assert summarize([CheckResult("a", "PASS", ""), CheckResult("b", "FAIL", "")]) == ("FAIL", 1)
    assert summarize([CheckResult("a", "PASS", ""), CheckResult("b", "NOT_RUN", "")]) == ("FAIL", 1)
