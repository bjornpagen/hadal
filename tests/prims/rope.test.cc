// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace rope = engine::device::prims::rope;
namespace t = engine::testing;

[[nodiscard]] auto oracle_inv_freq(unsigned pair) -> double {
	return std::pow(rope::theta, -2.0 * static_cast<double>(pair) / static_cast<double>(rope::rotary_dim));
}

auto inverse_frequency_tables_match_formula(t::Context& ctx) -> void {
	for (auto pair = 0U; pair < rope::pairs; ++pair) {
		auto const exact = oracle_inv_freq(pair);
		auto const got_f64 = rope::inverse_frequency_f64[pair];
		auto const got_f32 = rope::inverse_frequency_f32[pair];
		auto const rel_f64 = std::abs(got_f64 - exact) / exact;
		ctx.expect_lt(rel_f64, 1.0e-15);
		ctx.expect_eq(got_f32, static_cast<float>(exact));
	}
}

/** Exact FP64 RoPE phase accuracy at and above 262,144 through 1M context (pos = 262,144, 524,288, 1,048,575). */
auto fp64_rope_is_accurate_through_1m_context(t::Context& ctx) -> void {
	auto const positions = std::array{262'144U, 262'145U, 524'288U, 786'432U, 1'048'575U};
	auto max_err = 0.0;
	auto max_unit_err = 0.0;
	for (auto const pos : positions) {
		for (auto pair = 0U; pair < rope::pairs; ++pair) {
			auto const got = rope::rotation(pos, pair);
			auto const exact_angle = static_cast<double>(pos) * oracle_inv_freq(pair);
			auto const exact_cos = std::cos(exact_angle);
			auto const exact_sin = std::sin(exact_angle);
			max_err = std::max(max_err, std::abs(static_cast<double>(got.cos) - exact_cos));
			max_err = std::max(max_err, std::abs(static_cast<double>(got.sin) - exact_sin));
			auto const norm2 =
			    static_cast<double>(got.cos) * static_cast<double>(got.cos) + static_cast<double>(got.sin) * static_cast<double>(got.sin);
			max_unit_err = std::max(max_unit_err, std::abs(norm2 - 1.0));
		}
	}
	// Verify that naive FP32 angle multiplication at 1M genuinely drifts (> 1e-2) so the FP64 switch is essential.
	auto const naive_angle = static_cast<float>(1'048'575U) * rope::inverse_frequency_f32[1];
	auto const exact_angle = static_cast<double>(1'048'575U) * oracle_inv_freq(1U);
	auto const fp32_drift = std::max(std::abs(std::cos(static_cast<double>(naive_angle)) - std::cos(exact_angle)),
	                                 std::abs(std::sin(static_cast<double>(naive_angle)) - std::sin(exact_angle)));
	ctx.expect_lt(max_err, 1.5e-7);
	ctx.expect_lt(max_unit_err, 3.0e-7);
	ctx.expect_gt(fp32_drift, 1.0e-2);
}

/** Fast FP32 RoPE below 262,144 (pos = 0, 1, 127, 4,096, 65,535, 262,143). */
auto fp32_rope_is_accurate_below_threshold(t::Context& ctx) -> void {
	auto const positions = std::array{0U, 1U, 127U, 4'096U, 65'535U, 262'143U};
	auto max_err = 0.0;
	for (auto const pos : positions) {
		for (auto pair = 0U; pair < rope::pairs; ++pair) {
			auto const got = rope::rotation(pos, pair);
			auto const f32_angle = static_cast<double>(static_cast<float>(pos) * rope::inverse_frequency_f32[pair]);
			max_err = std::max(max_err, std::abs(static_cast<double>(got.cos) - std::cos(f32_angle)));
			max_err = std::max(max_err, std::abs(static_cast<double>(got.sin) - std::sin(f32_angle)));
			if (pos == 0U) {
				ctx.expect_eq(got.cos, 1.0F);
				ctx.expect_eq(got.sin, 0.0F);
			}
		}
	}
	ctx.expect_lt(max_err, 2.0e-6);
}

/** Interleaved mRoPE section {11, 11, 10} partitions all 32 pairs and applies orthogonal rotations. */
auto interleaved_mrope_and_pair_rotation_hold(t::Context& ctx, std::uint64_t seed) -> void {
	auto counts = std::array<unsigned, 3>{0U, 0U, 0U};
	auto const pos3 = rope::Position3{.t = 1'048'575U, .h = 123U, .w = 262'144U};
	for (auto pair = 0U; pair < rope::pairs; ++pair) {
		auto const axis = rope::mrope_axis(pair);
		ctx.expect_lt(axis, 3U);
		counts.at(axis) += 1U;
		auto const expected_pos = axis == 0U ? pos3.t : (axis == 1U ? pos3.h : pos3.w);
		ctx.expect_eq(rope::mrope_position(pos3, pair), expected_pos);
		auto const rot3 = rope::rotation(pos3, pair);
		auto const rot1 = rope::rotation(expected_pos, pair);
		ctx.expect_eq(rot3.cos, rot1.cos);
		ctx.expect_eq(rot3.sin, rot1.sin);
		auto const text3 = rope::rotation(rope::Position3{.t = 524'288U, .h = 524'288U, .w = 524'288U}, pair);
		auto const text1 = rope::rotation(524'288U, pair);
		ctx.expect_eq(text3.cos, text1.cos);
		ctx.expect_eq(text3.sin, text1.sin);
	}
	ctx.expect_eq(counts[0], 11U);
	ctx.expect_eq(counts[1], 11U);
	ctx.expect_eq(counts[2], 10U);

	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-10.0F, 10.0F};
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto const lo = dist(random);
		auto const hi = dist(random);
		auto const pos = static_cast<unsigned>(random() % rope::max_context);
		auto const pair = static_cast<unsigned>(trial) % rope::pairs;
		auto const turned = rope::apply_pair(lo, hi, rope::rotation(pos, pair));
		auto const before = static_cast<double>(lo) * static_cast<double>(lo) + static_cast<double>(hi) * static_cast<double>(hi);
		auto const after = static_cast<double>(turned.lo) * static_cast<double>(turned.lo) +
		                   static_cast<double>(turned.hi) * static_cast<double>(turned.hi);
		if (!ctx.expect_near(after, before, 1.0e-4 * std::max(before, 1.0))) {
			return;
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.rope",
	              {
	                  t::test("inverse_frequency_tables_match_formula", inverse_frequency_tables_match_formula),
	                  t::test("fp64_rope_accurate_through_1m_context", fp64_rope_is_accurate_through_1m_context),
	                  t::test("fp32_rope_accurate_below_threshold", fp32_rope_is_accurate_below_threshold),
	                  t::test("interleaved_mrope_and_pair_rotation_seed_71",
	                          [](t::Context& ctx) { interleaved_mrope_and_pair_rotation_hold(ctx, 71); }),
	              });
}
