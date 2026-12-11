// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared oracles and concept-constrained decoder helpers for `tests/prims/`.
export module engine.prims_test_support;

import std;
import engine.prims;
import engine.testing;

namespace engine::prims_test {

namespace device = engine::device::prims;
namespace fragment = device::fragment;
namespace t = engine::testing;

/** Independent IEEE FP8 E4M3FN value formula for any finite 8-bit code. */
export [[nodiscard]] auto e4m3_value(std::uint8_t code) -> double {
	auto const sign = (code & 0x80U) != 0U ? -1.0 : 1.0;
	auto const exp = static_cast<int>((static_cast<unsigned>(code) >> 3U) & 0xfU);
	auto const mant = static_cast<double>(code & 0x7U);
	return sign * (exp == 0 ? std::ldexp(mant / 8.0, -6) : std::ldexp(1.0 + mant / 8.0, exp - 7));
}

/** Draws a uniform random finite E4M3FN code (excluding ±NaN). */
export [[nodiscard]] auto draw_finite_e4m3(std::mt19937_64& rng) -> device::E4m3 {
	for (;;) {
		if (auto const code = device::E4m3{.bits = static_cast<unsigned char>(rng() & 0xffU)}; device::finite(code)) { return code; }
	}
}

/** Brute-force nearest-even index in `[0, count)` for non-negative `ax` against `value_of(idx)`. */
export template<class ValueOf>
[[nodiscard]] auto nearest_even_index(double ax, std::size_t count, ValueOf value_of) -> std::size_t {
	auto best = std::size_t{0};
	auto best_dist = std::numeric_limits<double>::infinity();
	for (auto idx = std::size_t{0}; idx < count; ++idx) {
		if (auto const dist = std::abs(ax - value_of(idx)); dist < best_dist || (dist == best_dist && (idx & 1U) == 0U)) {
			best_dist = dist;
			best = idx;
		}
	}
	return best;
}

/** Whether `coords` visits every cell of a `rows x cols` grid exactly once. */
export [[nodiscard]] constexpr auto covers_once(std::span<fragment::Coordinate const> coords, int rows, int cols) -> bool {
	auto const total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
	if (coords.size() != total) { return false; }
	auto seen = std::vector<int>(total, 0);
	for (auto const& at : coords) {
		if (at.row < 0 || at.row >= rows || at.column < 0 || at.column >= cols) { return false; }
		seen[static_cast<std::size_t>(at.row) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(at.column)] += 1;
	}
	return std::ranges::all_of(seen, [](int count) { return count == 1; });
}

/** Concept-constrained epilogue scale check shared across all `WeightTileDecoder` tiers. */
export template<device::WeightTileDecoder Decoder>
auto check_tile_epilogue(t::Context& ctx, device::Accumulator acc, typename Decoder::EpilogueScale const& scale,
                         std::array<float, 4> const& expected) -> void {
	auto const got = Decoder::apply_epilogue(acc, scale);
	for (auto i = std::size_t{0}; i < 4; ++i) { ctx.expect_eq(got.reg[i], expected[i]); }
}

/** Exercises the full `WeightTileDecoder` decode -> step-scale -> epilogue pipeline on a finite chunk. */
export template<device::WeightTileDecoder Decoder>
[[nodiscard]] constexpr auto exercise_decoder(device::Chunk chunk, typename Decoder::StepScale const& step_scale,
                                              typename Decoder::EpilogueScale const& epilogue_scale) -> bool {
	auto const decoded = Decoder::decode_model(chunk);
	auto const finite_bf16x2 = [](unsigned b) { return (b & 0x7fffU) < 0x7f80U && ((b >> 16U) & 0x7fffU) < 0x7f80U; };
	for (auto s = 0; s < Decoder::k_steps_per_chunk; ++s) {
		if (!std::ranges::all_of(Decoder::apply_step_scale_model(decoded.step[s], step_scale).reg, finite_bf16x2)) { return false; }
	}
	auto const ep = Decoder::apply_epilogue({.reg = {1.0F, 2.0F, 3.0F, 4.0F}}, epilogue_scale);
	return std::ranges::all_of(ep.reg, [](float v) { return (std::bit_cast<std::uint32_t>(v) & 0x7f80'0000U) != 0x7f80'0000U; });
}

}
