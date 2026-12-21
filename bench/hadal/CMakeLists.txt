# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_hadal)
target_sources(engine_hadal PUBLIC FILE_SET CXX_MODULES FILES
	hadal.cc
	stats.cc
	client.cc
)
target_link_libraries(engine_hadal PUBLIC
	engine_language_profile engine_model_card
	engine_core
	engine_model
	engine_json
	engine_chat
	engine_tokenizer
	engine_http
	engine_net
	engine_handle
)

add_executable(hadal-bench main.cc)
target_link_libraries(hadal-bench PRIVATE
	engine_hadal
	engine_cli
	engine_file_write
	engine_language_profile
	engine_core
	engine_model
	engine_net
)
