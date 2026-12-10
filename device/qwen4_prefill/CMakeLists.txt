# SPDX-License-Identifier: AGPL-3.0-only
# High-speed 10K-1M prefill kernels for Qwen4-35B-A3B on 2x RTX 3090 (sm_86, PTX 9.3).
engine_device_ptx(qwen4_prefill SOURCE qwen4_prefill.cu)
