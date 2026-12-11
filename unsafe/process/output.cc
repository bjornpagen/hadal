// SPDX-License-Identifier: AGPL-3.0-only
module;

// stdout is a C runtime macro, confined here to flush standard output immediately on write.
#include <cstdio>

export module engine.process:output;

import std;

namespace engine::process {

/** Writes `text` to stdout and flushes immediately so piped readers observe it without buffering delay. */
export auto output(std::string_view text) -> void {
	/* SAFETY: stdout is the C runtime's process-lifetime stream, borrowed for this call only. */
	std::print(stdout, "{}", text);
	std::ignore = std::fflush(stdout);
}

export auto output_line(std::string_view line) -> void {
	/* SAFETY: as in `output`. */
	std::println(stdout, "{}", line);
	std::ignore = std::fflush(stdout);
}

}
