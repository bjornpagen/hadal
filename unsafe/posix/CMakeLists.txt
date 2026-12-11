# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_posix)
target_sources(engine_posix PUBLIC FILE_SET CXX_MODULES FILES posix.cc)
target_link_libraries(engine_posix PUBLIC engine_language_profile engine_core)
