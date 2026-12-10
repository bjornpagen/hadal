# SPDX-License-Identifier: AGPL-3.0-only
# Persistent 82-CTA dual-GPU megakernel for Qwen4-35B-A3B compiled to sm_86 PTX 9.3 with static occupancy/budget gate.
engine_device_ptx(qwen4_mega SOURCE qwen4_mega.cu)
