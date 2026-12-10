// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>

namespace engine::gtest::detail {

struct RawTest {
	char const* name;
	std::size_t name_len;
	char const* file;
	int line;
	void (*invoke)(void* context);
	void* context;
};

/** Parses GoogleTest flags out of `argc`/`argv` once per process; safe to call again. */
auto init(int& argc, char** argv) -> void;

/** Registers every test under `suite` with GoogleTest and runs `RUN_ALL_TESTS()`. */
[[nodiscard]] auto register_and_run(int& argc, char** argv, char const* suite, std::size_t suite_len, RawTest const* tests,
                                    std::size_t count) -> int;

/** Records a non-fatal GoogleTest expectation failure at `file:line` with `message`. */
auto record_failure(char const* file, int line, char const* message, std::size_t message_len) -> void;

}
