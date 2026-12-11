# SPDX-License-Identifier: AGPL-3.0-only
engine_test(http.inbound SOURCES inbound.test.cc LINK engine_core engine_http engine_http_test_client)

# Independent protocol oracle (response reader, SSE decoder, form-urlencoded query writer) for HTTP and OpenAI tests.
add_library(engine_http_test_client)
target_sources(engine_http_test_client PUBLIC FILE_SET CXX_MODULES FILES client.cc)
target_link_libraries(engine_http_test_client PUBLIC engine_language_profile engine_core engine_net)

engine_test(http.server SOURCES server.test.cc LINK engine_core engine_http engine_http_test_client engine_json engine_json_model engine_net engine_thread_pool)
