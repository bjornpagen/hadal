# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_spec)
target_sources(engine_spec PUBLIC FILE_SET CXX_MODULES FILES
	spec.cc
	sam.cc
	numeric.cc
	suffix.cc
	policy.cc
	controller.cc
)
target_link_libraries(engine_spec PUBLIC
	engine_language_profile
	engine_core
	engine_model
	engine_tokenizer
	engine_grammar
)
