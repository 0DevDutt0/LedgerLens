"""Supporting BF16 probe for phase 00 evidence (read-only; no files written).

Run with -I (isolated mode) and any Python that has a CUDA torch build, for example:
    <python> -I scripts/phase00_probe_bf16.py
The project gate uses scripts/doctor.py in the project venv; this probe is supporting evidence.
"""

import sys
import time

import torch

print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit(2)
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("sm_120_in_arch_list", "sm_120" in torch.cuda.get_arch_list())
print("bf16_supported", torch.cuda.is_bf16_supported())
torch.manual_seed(0)
a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
start = time.perf_counter()
c = a @ b
torch.cuda.synchronize()
elapsed_ms = (time.perf_counter() - start) * 1000
ref = a.float().cpu() @ b.float().cpu()
rel = ((c.float().cpu() - ref).norm() / ref.norm()).item()
print("bf16_matmul_2048 out_dtype", str(c.dtype), "rel_err_vs_fp32_cpu", round(rel, 5), "first_call_ms_incl_init", round(elapsed_ms, 2))
print("allocated_MB", round(torch.cuda.memory_allocated() / 2**20, 1), "reserved_MB", round(torch.cuda.memory_reserved() / 2**20, 1))
