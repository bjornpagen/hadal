# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_cli)
target_sources(engine_cli PUBLIC FILE_SET CXX_MODULES FILES cli.cc)
target_link_libraries(engine_cli PUBLIC engine_language_profile engine_core engine_file engine_file_write engine_net)
