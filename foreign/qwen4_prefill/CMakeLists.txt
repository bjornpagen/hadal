# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_qwen4_prefill)
target_sources(engine_qwen4_prefill PUBLIC FILE_SET CXX_MODULES FILES qwen4_prefill.cc)
target_link_libraries(engine_qwen4_prefill PUBLIC engine_language_profile engine_core engine_driver engine_prims engine_ptx)
target_include_directories(engine_qwen4_prefill PRIVATE "${PROJECT_SOURCE_DIR}/device")
engine_embed_ptx(engine_qwen4_prefill SOURCE qwen4_prefill.cc IMAGES qwen4_prefill)
