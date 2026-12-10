# SPDX-License-Identifier: AGPL-3.0-only
# The primitives' self-check kernels, compiled to sm_86 PTX 9.3 and checked by the static budget/occupancy gate.
engine_device_ptx(prims_check SOURCE check.cu)
# Qwen4 primitives instantiation check: NvFp4Tile, Fp8E4m3Tile, Int8PerChanTile, Bf16Tile, SFU, FP64 RoPE, NVLinkOneSided.
engine_device_ptx(prims_qwen4 SOURCE qwen4_check.cu)
