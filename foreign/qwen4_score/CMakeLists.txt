# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_qwen4_score)
target_sources(engine_qwen4_score PUBLIC FILE_SET CXX_MODULES FILES qwen4_score.cc)
target_link_libraries(engine_qwen4_score PUBLIC engine_language_profile engine_driver engine_prims engine_ptx)
target_include_directories(engine_qwen4_score PRIVATE "${PROJECT_SOURCE_DIR}/device")
engine_embed_ptx(engine_qwen4_score SOURCE qwen4_score.cc IMAGES qwen4_score)
