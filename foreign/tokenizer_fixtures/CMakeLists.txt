# SPDX-License-Identifier: AGPL-3.0-only
# Test-only: the tokenizer's reference fixtures, built into the tokenizer test.
add_library(engine_tokenizer_fixtures)
target_sources(engine_tokenizer_fixtures PUBLIC FILE_SET CXX_MODULES FILES tokenizer_fixtures.cc)
target_link_libraries(engine_tokenizer_fixtures PUBLIC engine_language_profile)
engine_embed_data(engine_tokenizer_fixtures SOURCE tokenizer_fixtures.cc DIR "${PROJECT_SOURCE_DIR}/data/tokenizer/fixtures" FILES encode.fix decode.fix)
