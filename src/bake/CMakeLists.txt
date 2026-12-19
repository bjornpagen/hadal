# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_bake)
target_sources(engine_bake PUBLIC FILE_SET CXX_MODULES FILES
	bake.cc
	error.cc
	image_format.cc
	mma_pack.cc
	lm_head_split.cc
	shard_plan.cc
)
target_link_libraries(engine_bake PUBLIC engine_language_profile engine_model_card engine_core engine_model engine_prims engine_sha256 engine_tokenizer_image engine_safetensors)
