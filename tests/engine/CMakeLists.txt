# SPDX-License-Identifier: AGPL-3.0-only
engine_test(engine SOURCES engine.test.cc
	LINK
		engine_engine
		engine_bake
		engine_chat
		engine_core
		engine_driver
		engine_driver_double
		engine_file_write
		engine_grammar
		engine_http
		engine_http_test_client
		engine_hugepage
		engine_json
		engine_kv
		engine_model
		engine_net
		engine_openai
		engine_sampling
		engine_sampling_device
		engine_sched
		engine_spec
		engine_tokenizer
)
