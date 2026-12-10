# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_http)
target_sources(engine_http PUBLIC FILE_SET CXX_MODULES FILES
	http.cc
	status.cc
	method.cc
	error.cc
	request.cc
	target.cc
	head.cc
	inbound.cc
	outbound.cc
	write.cc
	exchange.cc
	connections.cc
	server.cc
)
target_link_libraries(engine_http PUBLIC engine_language_profile engine_core engine_handle engine_model engine_net engine_store)
