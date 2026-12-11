// SPDX-License-Identifier: AGPL-3.0-only
//
// Where a thread is, from the special registers (ungated nvvm builtins, so no inline ptx), and the warp roles of a
// warp-specialized kernel as types: a role is a fixed range of warps chosen at compile time, and a kernel's roles
// must tile its block exactly.
#pragma once

#include "prims/budget.h"
#include "prims/isa.h"

namespace engine::device::prims {

static_assert(available(isa::special_registers));

[[nodiscard]] __attribute__((device)) inline auto lane() -> unsigned {
	return static_cast<unsigned>(__nvvm_read_ptx_sreg_laneid());
}

/** The thread's index in its block; blocks are one-dimensional. */
[[nodiscard]] __attribute__((device)) inline auto thread_in_block() -> unsigned {
	return static_cast<unsigned>(__nvvm_read_ptx_sreg_tid_x());
}

/** The warp's index in its block, from the thread index (`%warpid` moves under preemption and is not an index). */
[[nodiscard]] __attribute__((device)) inline auto warp_in_block() -> unsigned {
	return thread_in_block() / 32U;
}

/** The block's index in its grid; grids are one-dimensional. */
[[nodiscard]] __attribute__((device)) inline auto block() -> unsigned {
	return static_cast<unsigned>(__nvvm_read_ptx_sreg_ctaid_x());
}

/** Total blocks launched in the one-dimensional grid. */
[[nodiscard]] __attribute__((device)) inline auto grid_blocks() -> unsigned {
	return static_cast<unsigned>(__nvvm_read_ptx_sreg_nctaid_x());
}

[[nodiscard]] __attribute__((device)) inline auto lanes_below() -> unsigned {
	return static_cast<unsigned>(__nvvm_read_ptx_sreg_lanemask_lt());
}

/** The SM's cycle counter, for the self-check kernels' timings. */
[[nodiscard]] __attribute__((device)) inline auto cycles() -> unsigned long long {
	return static_cast<unsigned long long>(__nvvm_read_ptx_sreg_clock64());
}

}
