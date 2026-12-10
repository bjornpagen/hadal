# SPDX-License-Identifier: AGPL-3.0-only
# The writer's files go where the test runs: a scratch directory of its own under the build tree.
engine_test(file_write SOURCES file_write.test.cc LINK engine_file_write engine_file engine_core WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
