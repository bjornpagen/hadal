// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace fragment = engine::device::prims::fragment;
namespace t = engine::testing;

template<int row_bytes_, int rows_>
struct Unswizzled {
	static constexpr int row_bytes = row_bytes_, rows = rows_, chunk_bytes = 16, chunks_per_row = row_bytes / 16, bytes = row_bytes * rows;
	[[nodiscard]] static constexpr auto offset(int row, int chunk) -> int { return row * row_bytes + chunk * chunk_bytes; }
};

struct BadSwizzleMissingOffset {
	static constexpr int row_bytes = 128, rows = 8, chunk_bytes = 16, chunks_per_row = 8, bytes = 1024;
};

static_assert(fragment::verify_m16n8k16_bijection() && fragment::SwizzleLayout<fragment::XorSwizzle<128, 8>> &&
              fragment::SwizzleLayout<Unswizzled<256, 16>> && !fragment::SwizzleLayout<BadSwizzleMissingOffset> &&
              fragment::conflict_free<fragment::XorSwizzle<128, 8>>() && fragment::conflict_free<fragment::XorSwizzle<128, 16>>() &&
              fragment::conflict_free<fragment::XorSwizzle<256, 32>>() && fragment::conflict_free<fragment::XorSwizzle<512, 64>>() &&
              !fragment::conflict_free<Unswizzled<256, 16>>());

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.fragment",
	              {t::test("fragment_bijection_and_swizzle_hold", [](t::Context& ctx) {
		              ctx.expect(fragment::verify_m16n8k16_bijection() && fragment::conflict_free<fragment::XorSwizzle<128, 8>>() &&
		                             fragment::conflict_free<fragment::XorSwizzle<128, 16>>() &&
		                             fragment::conflict_free<fragment::XorSwizzle<256, 32>>() &&
		                             fragment::conflict_free<fragment::XorSwizzle<512, 64>>() &&
		                             !fragment::conflict_free<Unswizzled<256, 16>>(),
		                         "single-source MMA bijection and 32-lane ldmatrix swizzle oracle hold");
	              })});
}
