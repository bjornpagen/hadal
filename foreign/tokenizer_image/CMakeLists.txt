# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_tokenizer_image)
target_sources(engine_tokenizer_image PUBLIC FILE_SET CXX_MODULES FILES tokenizer_image.cc)
target_link_libraries(engine_tokenizer_image PUBLIC engine_language_profile)
engine_embed_data(engine_tokenizer_image SOURCE tokenizer_image.cc DIR "${PROJECT_SOURCE_DIR}/data/tokenizer" FILES qwen.tok)
