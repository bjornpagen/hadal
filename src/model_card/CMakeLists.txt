# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_model_card)
target_sources(engine_model_card PUBLIC FILE_SET CXX_MODULES FILES model_card.cc)
target_link_libraries(engine_model_card PUBLIC engine_language_profile)
