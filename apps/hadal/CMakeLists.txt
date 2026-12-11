# SPDX-License-Identifier: AGPL-3.0-only
add_executable(hadal main.cc)
target_link_libraries(hadal PRIVATE
	engine_language_profile
	engine_cli
	engine_core
	engine_engine
	engine_http
	engine_json
	engine_model
	engine_net
	engine_openai
	engine_sampling
	engine_sha256
)
