"""Environment doctor for LedgerLens phase 00.

Pure check functions turn observed values into CheckResult entries with status PASS,
FAIL, NOT_RUN or INFO. The runner probes the GPU and torch, writes a JSON report, and
returns the exit code. Run it with the project venv interpreter from the project root.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

BF16_LIMIT = 0.01
RAM_MIN_GIB = 24.0
DISK_MIN_GIB = 50.0
REQUIRED_COMPUTE_CAP = "12.0"
REQUIRED_CUDA_MAJOR = "13"
# Offline and no-telemetry defaults for every run (threat model C6).
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "USE_HUB_KERNELS": "NO",
}


@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver_version: str
    compute_cap: str
    memory_total_mib: int
    power_limit_w: float | None
    power_draw_w: float | None
    temperature_c: int | None


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "PASS" | "FAIL" | "NOT_RUN" | "INFO"
    detail: str


def _optional_number(cell: str, unit: str) -> float | None:
    text = cell.strip()
    if not text or text.startswith("[") or text.lower() == "n/a":
        return None
    if unit and text.endswith(unit):
        text = text[: -len(unit)].strip()
    return float(text)


def parse_nvidia_smi_csv(text: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=... --format=csv` output (header row optional)."""
    gpus: list[GpuInfo] = []
    reader = csv.reader(io.StringIO(text), skipinitialspace=True)
    for row in reader:
        if not row or not any(cell.strip() for cell in row):
            continue
        if row[0].strip() == "name":
            continue
        if len(row) < 7:  # not a GPU row; gpu_present reports the outcome instead of crashing
            continue
        name, driver, cc, mem, plimit, pdraw, temp = (cell.strip() for cell in row[:7])
        temp_value = _optional_number(temp, "")
        gpus.append(
            GpuInfo(
                name=name,
                driver_version=driver,
                compute_cap=cc,
                memory_total_mib=int(_optional_number(mem, "MiB") or 0),
                power_limit_w=_optional_number(plimit, "W"),
                power_draw_w=_optional_number(pdraw, "W"),
                temperature_c=int(temp_value) if temp_value is not None else None,
            )
        )
    return gpus


def parse_driver_cuda_version(full_smi_text: str) -> str | None:
    match = re.search(r"CUDA Version:\s*(\d+\.\d+)", full_smi_text)
    return match.group(1) if match else None


def check_gpu_present(gpus: list[GpuInfo]) -> CheckResult:
    if not gpus:
        return CheckResult("gpu_present", "FAIL", "nvidia-smi reported no NVIDIA GPU")
    return CheckResult("gpu_present", "PASS", f"{len(gpus)} NVIDIA GPU(s); first: {gpus[0].name}")


def check_compute_capability(cc: str) -> CheckResult:
    if cc == REQUIRED_COMPUTE_CAP:
        return CheckResult("compute_capability", "PASS", f"compute capability {cc}")
    return CheckResult(
        "compute_capability",
        "FAIL",
        f"compute capability {cc}; this phase requires exactly {REQUIRED_COMPUTE_CAP} (sm_120)",
    )


def check_cuda_runtime(version: str | None) -> CheckResult:
    if version is None:
        return CheckResult(
            "cuda_runtime",
            "FAIL",
            "torch.version.cuda is None: CPU-only torch build; install the cu130 wheel "
            "from https://download.pytorch.org/whl/cu130",
        )
    major = version.split(".")[0]
    if major == REQUIRED_CUDA_MAJOR:
        return CheckResult("cuda_runtime", "PASS", f"torch CUDA runtime {version}")
    return CheckResult(
        "cuda_runtime",
        "FAIL",
        f"torch CUDA runtime {version}; this phase requires CUDA {REQUIRED_CUDA_MAJOR}.x (cu130 build)",
    )


def check_sm120_arch(arch_list: list[str]) -> CheckResult:
    if "sm_120" in arch_list:
        return CheckResult("sm120_arch", "PASS", "sm_120 present in torch.cuda.get_arch_list()")
    return CheckResult("sm120_arch", "FAIL", f"sm_120 missing from torch arch list {arch_list}")


def check_bf16_supported(flag: bool) -> CheckResult:
    if flag:
        return CheckResult("bf16_supported", "PASS", "torch.cuda.is_bf16_supported() is True")
    return CheckResult("bf16_supported", "FAIL", "torch.cuda.is_bf16_supported() is False")


def check_bf16_matmul_error(rel_err: float, limit: float = BF16_LIMIT) -> CheckResult:
    if math.isnan(rel_err):
        return CheckResult("bf16_matmul_error", "FAIL", "relative error is NaN")
    if rel_err <= limit:
        return CheckResult("bf16_matmul_error", "PASS", f"relative error {rel_err:.5f} <= {limit}")
    return CheckResult("bf16_matmul_error", "FAIL", f"relative error {rel_err:.5f} > {limit}")


def check_ram(total_gib: float, minimum_gib: float = RAM_MIN_GIB) -> CheckResult:
    if total_gib >= minimum_gib:
        return CheckResult("ram", "PASS", f"{total_gib:.1f} GiB RAM >= {minimum_gib} GiB")
    return CheckResult("ram", "FAIL", f"{total_gib:.1f} GiB RAM < {minimum_gib} GiB")


def check_disk(path: str, free_gib: float, minimum_gib: float = DISK_MIN_GIB) -> CheckResult:
    if free_gib >= minimum_gib:
        return CheckResult("disk_free", "PASS", f"{path} free {free_gib:.1f} GiB >= {minimum_gib} GiB")
    return CheckResult("disk_free", "FAIL", f"{path} free {free_gib:.1f} GiB < {minimum_gib} GiB")


def relative_error(actual, reference) -> float:
    """Return ||actual - reference|| / ||reference|| computed in float64."""
    import torch

    a = actual.detach().double().reshape(-1)
    r = reference.detach().double().reshape(-1)
    return float(torch.linalg.vector_norm(a - r) / torch.linalg.vector_norm(r))


def summarize(checks: list[CheckResult]) -> tuple[str, int]:
    """Return ("PASS", 0) only when every mandatory check passed. INFO entries do not gate."""
    mandatory = [check for check in checks if check.status != "INFO"]
    if not mandatory:
        return ("FAIL", 1)
    if all(check.status == "PASS" for check in mandatory):
        return ("PASS", 0)
    return ("FAIL", 1)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NVIDIA_QUERY = "name,driver_version,compute_cap,memory.total,power.limit,power.draw,temperature.gpu"
GIB = 2**30


def run_nvidia_smi(timeout_s: float = 30) -> tuple[str, str]:
    """Return (csv_query_text, full_text) from nvidia-smi, or ("", "") when it is unavailable."""
    try:
        query = subprocess.run(
            ["nvidia-smi", f"--query-gpu={NVIDIA_QUERY}", "--format=csv"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        full = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ("", "")
    csv_text = query.stdout if query.returncode == 0 else ""
    full_text = full.stdout if full.returncode == 0 else ""
    return (csv_text, full_text)


def probe_torch() -> dict:
    """Run a real BF16 matmul on the GPU and report torch details. Failures become {"error": ...}."""
    try:
        import time

        import torch

        info: dict = {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "is_available": bool(torch.cuda.is_available()),
        }
        if not info["is_available"]:
            return info
        info["device_name"] = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        info["capability"] = [major, minor]
        info["arch_list"] = list(torch.cuda.get_arch_list())
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        torch.manual_seed(0)
        a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        _ = a @ b  # warm-up so CUDA and cuBLAS initialization is not timed
        torch.cuda.synchronize()
        start = time.perf_counter()
        c = a @ b
        torch.cuda.synchronize()
        info["matmul_ms_after_warmup"] = round((time.perf_counter() - start) * 1000, 3)
        reference = a.float().cpu() @ b.float().cpu()
        info["rel_err"] = relative_error(c.float().cpu(), reference)
        info["out_dtype"] = str(c.dtype)
        info["allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
        info["reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20, 1)
        return info
    except Exception as exc:  # the doctor reports failures instead of crashing
        return {"error": f"{type(exc).__name__}: {exc}"}


def system_memory_gib() -> float:
    """Total physical RAM in GiB, read with GlobalMemoryStatusEx (Windows, standard library)."""
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status.ullTotalPhys / GIB


def free_disk_gib(path: str) -> float:
    return shutil.disk_usage(path).free / GIB


def collect_checks(
    smi_csv: str,
    smi_full: str,
    probe: dict,
    ram_gib: float,
    disk_path: str,
    disk_free_gib: float,
) -> list[CheckResult]:
    gpus = parse_nvidia_smi_csv(smi_csv)
    checks = [check_gpu_present(gpus)]
    if gpus:
        checks.append(check_compute_capability(gpus[0].compute_cap))
    else:
        checks.append(CheckResult("compute_capability", "FAIL", "no GPU reported by nvidia-smi"))
    driver_cuda = parse_driver_cuda_version(smi_full)
    checks.append(
        CheckResult(
            "driver_cuda",
            "INFO",
            f"driver-reported CUDA {driver_cuda}"
            if driver_cuda
            else "driver-reported CUDA not found in nvidia-smi output",
        )
    )
    if "error" in probe:
        checks.append(CheckResult("torch_probe", "FAIL", probe["error"]))
        for name in ("cuda_runtime", "sm120_arch", "bf16_supported", "bf16_matmul_error"):
            checks.append(CheckResult(name, "NOT_RUN", "torch probe failed"))
    else:
        checks.append(check_cuda_runtime(probe.get("cuda_build")))
        if probe.get("is_available"):
            checks.append(check_sm120_arch(list(probe.get("arch_list", []))))
            checks.append(check_bf16_supported(bool(probe.get("bf16_supported"))))
            bf16 = check_bf16_matmul_error(float(probe.get("rel_err", float("nan"))))
            out_dtype = probe.get("out_dtype", "torch.bfloat16")
            if out_dtype != "torch.bfloat16":
                bf16 = CheckResult(
                    "bf16_matmul_error",
                    "FAIL",
                    f"matmul output dtype {out_dtype}, expected torch.bfloat16",
                )
            checks.append(bf16)
        else:
            for name in ("sm120_arch", "bf16_supported", "bf16_matmul_error"):
                checks.append(CheckResult(name, "FAIL", "torch.cuda.is_available() is False"))
    checks.append(check_ram(ram_gib))
    checks.append(check_disk(disk_path, disk_free_gib))
    return checks


def _check_cache_dirs(root: Path) -> tuple[bool, str]:
    try:
        for sub in ("hf", "pip"):
            folder = root / sub
            folder.mkdir(parents=True, exist_ok=True)
            marker = folder / ".doctor_write_test"
            marker.write_text("ok", encoding="utf-8")
            marker.unlink()
    except OSError as exc:
        return (False, f"cache directory not writable under {root}: {exc}")
    return (True, f"{root}: hf and pip directories exist and are writable")


def main(
    argv: list[str] | None = None,
    probe_fn=probe_torch,
    smi_fn=run_nvidia_smi,
    ram_fn=system_memory_gib,
    disk_fn=free_disk_gib,
) -> int:
    parser = argparse.ArgumentParser(description="LedgerLens phase 00 environment doctor")
    parser.add_argument("--out", type=Path, default=None, help="path for the JSON report")
    parser.add_argument("--cache-root", type=Path, default=Path("E:/cache"))
    parser.add_argument("--disk-path", default="E:/")
    args = parser.parse_args(argv)
    for name, value in OFFLINE_ENV.items():
        os.environ.setdefault(name, value)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or PROJECT_ROOT / "artifacts" / "phase00" / f"doctor-{stamp}.json"
    smi_csv, smi_full = smi_fn()
    probe = probe_fn()
    checks = collect_checks(
        smi_csv, smi_full, probe, ram_fn(), args.disk_path, disk_fn(args.disk_path)
    )
    cache_ok, cache_detail = _check_cache_dirs(args.cache_root)
    checks.append(
        CheckResult("cache_dirs_writable", "PASS" if cache_ok else "FAIL", cache_detail)
    )
    summary, exit_code = summarize(checks)
    report = {
        "timestamp_utc": stamp,
        "python": sys.version.split()[0],
        "torch": probe,
        "env": {name: os.environ.get(name) for name in OFFLINE_ENV},
        "checks": [asdict(check) for check in checks],
        "summary": summary,
        "exit_code": exit_code,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"doctor: {summary} (exit {exit_code}); report: {out}")
    for check in checks:
        print(f"  [{check.status}] {check.name}: {check.detail}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
