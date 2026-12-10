# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_ple)
target_sources(engine_ple PUBLIC FILE_SET CXX_MODULES FILES ple.cc error.cc hash.cc prefetch.cc)
target_link_libraries(engine_ple PUBLIC engine_language_profile engine_core engine_exec engine_model engine_thread_pool)
