# SPDX-License-Identifier: AGPL-3.0-only
engine_test(glimmer
	SOURCES glimmer.test.cc
	LINK engine_glimmer engine_hadal engine_cli engine_http engine_json engine_net engine_thread_pool
	WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
)
