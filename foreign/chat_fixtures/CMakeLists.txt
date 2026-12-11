# SPDX-License-Identifier: AGPL-3.0-only
# Test-only: the chat format's reference fixtures, built into the chat tests.
add_library(engine_chat_fixtures)
target_sources(engine_chat_fixtures PUBLIC FILE_SET CXX_MODULES FILES chat_fixtures.cc)
target_link_libraries(engine_chat_fixtures PUBLIC engine_language_profile)
engine_embed_data(engine_chat_fixtures SOURCE chat_fixtures.cc DIR "${PROJECT_SOURCE_DIR}/data/chat/fixtures" FILES render.json parse.json numbers.json)
