# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_glimmer)
target_sources(engine_glimmer PUBLIC FILE_SET CXX_MODULES FILES glimmer.cc memory.cc corpus.cc eval.cc recording.cc compare.cc)
target_link_libraries(engine_glimmer PUBLIC
	engine_language_profile engine_core engine_model engine_json engine_http engine_net engine_sha256 engine_hadal
)
add_executable(glimmer-bench main.cc)
target_link_libraries(glimmer-bench PRIVATE
	engine_glimmer engine_hadal engine_cli engine_language_profile engine_core engine_json engine_net engine_file_write
)
