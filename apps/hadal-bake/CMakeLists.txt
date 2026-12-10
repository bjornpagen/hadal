# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_bake_app)
target_sources(engine_bake_app PUBLIC FILE_SET CXX_MODULES FILES
	bake_app.cc
	error.cc
	cli.cc
	plan.cc
	run.cc
)
target_link_libraries(engine_bake_app PUBLIC
	engine_language_profile
	engine_core
	engine_model
	engine_bake
	engine_safetensors
	engine_sha256
	engine_file
	engine_file_write
	engine_hugepage
	engine_thread_pool
)

add_executable(hadal-bake main.cc)
target_link_libraries(hadal-bake PRIVATE
	engine_bake_app
	engine_language_profile
	engine_core
	engine_model
	engine_bake
)
