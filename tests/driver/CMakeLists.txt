# SPDX-License-Identifier: AGPL-3.0-only
engine_test(driver SOURCES driver.test.cc LINK
	engine_driver engine_driver_double engine_qwen4_mega engine_qwen4_prefill engine_qwen4_draft
	engine_hugepage engine_ptx engine_prims engine_model engine_core
)
