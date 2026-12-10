# SPDX-License-Identifier: AGPL-3.0-only
add_executable(hadal-server main.cc)
target_link_libraries(hadal-server PRIVATE
	engine_language_profile
	engine_core
	engine_engine
	engine_http
	engine_hugepage
	engine_model
	engine_net
	engine_openai
	engine_sampling
	engine_spec
)
