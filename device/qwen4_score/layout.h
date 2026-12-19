// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "prims/budget.h"
#include "qwen4/lm_head.h"

namespace engine::device::qwen4_score {

struct Params {
	qwen4::LmHeadPlanes planes;
	prims::Bf16 const* hidden;
	float* logits;
	unsigned tokens;
};

struct Shared { alignas(128) prims::Bf16 hidden[model::hidden]; };
inline constexpr prims::Budget budget{.threads = 256, .registers_per_thread = 128, .shared_bytes = sizeof(Shared), .blocks_per_sm = 2};
static_assert(prims::fits(budget) && sizeof(Shared) == budget.threads * sizeof(prims::Chunk));

}
