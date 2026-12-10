# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_json)
target_sources(engine_json PUBLIC FILE_SET CXX_MODULES FILES
	json.cc
	bounds.cc
	error.cc
	text.cc
	value.cc
	containers.cc
	reader.cc
	write.cc
	decode_error.cc
	request.cc
	decode_support.cc
	decode_neutral.cc
	decode_format.cc
	decode_tools.cc
	decode_input.cc
	decode.cc
	response.cc
	chat_request.cc
	decode_chat.cc
	chat_response.cc
)
target_link_libraries(engine_json PUBLIC engine_language_profile engine_core engine_model engine_simdjson)
