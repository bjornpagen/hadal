# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_engine)
if(ENGINE_PROFILER)
	set(phase_timing timing.profile.cc)
else()
	set(phase_timing timing.cc)
endif()
target_sources(engine_engine PUBLIC FILE_SET CXX_MODULES FILES
	engine.cc
	${phase_timing}
	error.cc
	image.cc
	weights.cc
	backend.cc
	runtime.cc
	service.cc
)
target_link_libraries(engine_engine PUBLIC
	engine_language_profile
	engine_bake
	engine_chat
	engine_core
	engine_driver
	engine_file
	engine_grammar
	engine_handle
	engine_http
	engine_hugepage
	engine_json
	engine_kv
	engine_model
	engine_net
	engine_openai
	engine_ple
	engine_prefix
	engine_prims
	engine_ptx
	engine_qwen4_draft
	engine_qwen4_mega
	engine_qwen4_prefill
	engine_sampling
	engine_sched
	engine_sha256
	engine_spec
	engine_thread_pool
	engine_tokenizer
)
