// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace prims = engine::device::prims;
namespace t = engine::testing;
using prims::Budget, prims::Fit;

// Residency oracle: place `blocks_per_sm` blocks warp-by-warp across 4 schedulers and charge hardware quanta.
[[nodiscard]] auto resident(Budget const& b) -> bool {
	if (b.threads < 32 || b.threads % 32 != 0 || b.threads > 1024 || b.registers_per_thread < 1 || b.registers_per_thread > 255 ||
	    b.shared_bytes < 0 || b.shared_bytes > 99 * 1024 || b.blocks_per_sm < 1 || b.blocks_per_sm > 16) {
		return false;
	}
	auto regs = std::array<int, 4>{};
	auto threads = 0;
	auto shared = 0;
	for (auto block = 0; block < b.blocks_per_sm; ++block) {
		for (auto warp = 0; warp < b.threads / 32; ++warp) {
			regs[static_cast<std::size_t>(warp % 4)] += (b.registers_per_thread * 32 + 255) / 256 * 256;
			threads += 32;
		}
		shared += (b.shared_bytes + 127) / 128 * 128 + 1024;
	}
	return threads <= 1536 && shared <= 100 * 1024 && std::ranges::all_of(regs, [](int used) { return used <= 16'384; });
}

auto fit_agrees_with_residency_everywhere(t::Context& ctx) -> void {
	for (auto threads = 0; threads <= 1056; threads += 16) {
		for (auto blocks = 0; blocks <= 17; ++blocks) {
			auto const share = blocks == 0 ? 0 : 100 * 1024 / blocks - 1024;
			for (auto regs = 0; regs <= 256; ++regs) {
				for (auto const shared : {0, 1, share - 1, share, share + 1, 99 * 1024, 99 * 1024 + 1}) {
					auto const b = Budget{.threads = threads, .registers_per_thread = regs, .shared_bytes = shared, .blocks_per_sm = blocks};
					if (!ctx.expect_eq(prims::check(b) == Fit::Fits, resident(b))) { return; }
				}
			}
		}
	}
}

auto register_cap_is_largest_fitting_count(t::Context& ctx) -> void {
	for (auto threads = 32; threads <= 1024; threads += 32) {
		for (auto blocks = 1; blocks * threads <= 1536 && blocks <= 16; ++blocks) {
			auto const at = [&](int regs) {
				return Budget{.threads = threads, .registers_per_thread = regs, .shared_bytes = 0, .blocks_per_sm = blocks};
			};
			auto const cap = prims::register_cap(at(1));
			if (!ctx.expect(resident(at(cap)) && (cap == 255 || !resident(at(cap + 1))), "register cap exact")) { return; }
		}
	}
}

struct GoodWarpSchedule {
	static constexpr Budget budget = {.threads = 384, .registers_per_thread = 160, .shared_bytes = 64 * 1024, .blocks_per_sm = 1};
	static constexpr int smem_bytes = 48 * 1024;
	static constexpr int named_barriers_used = 2;
	static constexpr int stages = 3;
	using Producers = prims::Warps<0, 4>;
	using Consumers = prims::Warps<4, 8>;
	using ActSwizzle = prims::fragment::XorSwizzle<128, 64>;
};

struct BadBarrierSchedule {
	static constexpr Budget budget = {.threads = 256, .registers_per_thread = 64, .shared_bytes = 4096, .blocks_per_sm = 1};
	static constexpr int smem_bytes = 4096;
	static constexpr int named_barriers_used = 16;
};

struct BadSmemSchedule {
	static constexpr Budget budget = {.threads = 256, .registers_per_thread = 64, .shared_bytes = 4096, .blocks_per_sm = 1};
	static constexpr int smem_bytes = 4097;
	static constexpr int named_barriers_used = 1;
};

static_assert(prims::fits({.threads = 256, .registers_per_thread = 255, .shared_bytes = 99 * 1024, .blocks_per_sm = 1}) &&
              prims::fits({.threads = 288, .registers_per_thread = 168, .shared_bytes = 0, .blocks_per_sm = 1}) &&
              prims::check({.threads = 288, .registers_per_thread = 224, .shared_bytes = 0, .blocks_per_sm = 1}) == Fit::RegisterFile &&
              prims::check({.threads = 256, .registers_per_thread = 32, .shared_bytes = 50 * 1024, .blocks_per_sm = 2}) == Fit::SharedPerSm &&
              prims::ValidKernelSchedule<GoodWarpSchedule> && prims::WarpSpecializedSchedule<GoodWarpSchedule> &&
              !prims::ValidKernelSchedule<BadBarrierSchedule> && !prims::ValidKernelSchedule<BadSmemSchedule>);

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.budget",
	              {t::test("fit_agrees_with_residency_everywhere", fit_agrees_with_residency_everywhere),
	               t::test("register_cap_is_largest_fitting_count", register_cap_is_largest_fitting_count)});
}
