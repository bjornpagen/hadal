# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_score)
target_sources(engine_score PUBLIC FILE_SET CXX_MODULES FILES score.cc)
target_link_libraries(engine_score PUBLIC engine_language_profile engine_core engine_model)

add_executable(hadal-score main.cc)
target_link_libraries(hadal-score PRIVATE engine_language_profile engine_cli engine_engine engine_qwen4_score engine_score)
