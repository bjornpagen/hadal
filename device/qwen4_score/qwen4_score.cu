// SPDX-License-Identifier: AGPL-3.0-only
#include "qwen4_score/layout.h"

namespace score = engine::device::qwen4_score;
namespace model = engine::model;
namespace qwen = engine::device::qwen4;
namespace prims = engine::device::prims;

extern "C" {
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_student_logits = score::budget;

// Teacher logits include every output column, even alignment rows that the serving sampler excludes.
__attribute__((global, launch_bounds(score::budget.threads, score::budget.blocks_per_sm))) void
hadal_student_logits(score::Params p) {
	auto& shared = prims::shared_layout<score::budget, score::Shared>();
	auto const tid = prims::thread_in_block();
	auto const reused = prims::policy<prims::Eviction::Last>();
	constexpr auto warps = static_cast<unsigned>(prims::warps(score::budget));
	unsigned const first = prims::block() * warps + prims::warp_in_block(), stride = prims::grid_blocks() * warps;
	for (unsigned i = 0; i < p.tokens; ++i) {
		auto const h = p.hidden + model::Count{i} * model::hidden;
		prims::store_shared(prims::shared_address(shared.hidden).plus(tid * sizeof(prims::Chunk)),
		                    prims::load(qwen::vector_at<prims::Chunk>(h, tid), reused));
		prims::sync_block();
		for (unsigned r = first; r < model::vocab_per_card; r += stride) {
			float const value = qwen::exact_row_dot_warp(p.planes, shared.hidden, r, prims::lane());
			if (prims::lane() == 0U) { p.logits[model::Count{i} * model::vocab + p.planes.row_offset + r] = value; }
		}
		prims::sync_block();
	}
}
}
