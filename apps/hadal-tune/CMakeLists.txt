# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_tune_app)
target_sources(engine_tune_app PUBLIC FILE_SET CXX_MODULES FILES
	tune_app.cc
	cli.cc
	bar0.cc
	budget.cc
	check.cc
	ordering.cc
)
target_link_libraries(engine_tune_app PUBLIC
	engine_language_profile
	engine_core
	engine_cli
	engine_kv
	engine_model
	engine_driver
	engine_hugepage
	engine_file
	engine_json
	engine_ptx
	engine_prims
	engine_qwen4_prefill
)

add_executable(hadal-tune main.cc)
target_link_libraries(hadal-tune PRIVATE engine_tune_app engine_language_profile engine_core engine_cli)
