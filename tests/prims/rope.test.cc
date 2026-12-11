// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace rope = engine::device::prims::rope;
namespace t = engine::testing;

[[nodiscard]] auto sq(float x) -> double { return static_cast<double>(x) * static_cast<double>(x); }
[[nodiscard]] auto oracle_inv_freq(unsigned pair) -> double {
	return std::pow(rope::theta, -2.0 * static_cast<double>(pair) / static_cast<double>(rope::rotary_dim));
}

[[nodiscard]] constexpr auto mrope_partition_exact() -> bool {
	auto counts = std::array<unsigned, 3>{0U, 0U, 0U};
	auto constexpr pos3 = rope::Position3{.t = 1'048'575U, .h = 123U, .w = 262'144U};
	for (auto pair = 0U; pair < rope::pairs; ++pair) {
		auto const axis = rope::mrope_axis(pair);
		if (axis >= 3U || rope::mrope_position(pos3, pair) != (axis == 0U ? pos3.t : (axis == 1U ? pos3.h : pos3.w))) { return false; }
		counts[axis] += 1U;
	}
	return counts == std::array{11U, 11U, 10U};
}

static_assert(mrope_partition_exact(), "interleaved mRoPE {11, 11, 10} partitions all 32 pairs");

auto inverse_frequency_and_rope_accuracy(t::Context& ctx) -> void {
	for (auto pair = 0U; pair < rope::pairs; ++pair) {
		auto const exact = oracle_inv_freq(pair);
		ctx.expect(std::abs(rope::inverse_frequency_f64[pair] - exact) / exact < 1.0e-15 &&
		               rope::inverse_frequency_f32[pair] == static_cast<float>(exact),
		           "inverse frequency tables match formula");
	}
	auto max_f64 = 0.0, max_unit = 0.0, max_f32 = 0.0;
	for (auto const pos : std::array{262'144U, 262'145U, 524'288U, 786'432U, 1'048'575U}) {
		for (auto pair = 0U; pair < rope::pairs; ++pair) {
			auto const got = rope::rotation(pos, pair);
			auto const ang = static_cast<double>(pos) * oracle_inv_freq(pair);
			max_f64 = std::max({max_f64, std::abs(static_cast<double>(got.cos) - std::cos(ang)),
			                    std::abs(static_cast<double>(got.sin) - std::sin(ang))});
			max_unit = std::max(max_unit, std::abs(sq(got.cos) + sq(got.sin) - 1.0));
		}
	}
	// Pin that naive FP32 angle math at 1M genuinely drifts (> 1e-2) so the FP64 switchover is essential.
	auto const naive = static_cast<float>(1'048'575U) * rope::inverse_frequency_f32[1];
	auto const exact = static_cast<double>(1'048'575U) * oracle_inv_freq(1U);
	ctx.expect(max_f64 < 1.5e-7 && max_unit < 3.0e-7 &&
	               std::max(std::abs(std::cos(static_cast<double>(naive)) - std::cos(exact)),
	                        std::abs(std::sin(static_cast<double>(naive)) - std::sin(exact))) > 1.0e-2,
	           "FP64 RoPE accurate through 1M and FP32 switchover is essential");
	for (auto const pos : std::array{0U, 1U, 127U, 4'096U, 65'535U, 262'143U}) {
		for (auto pair = 0U; pair < rope::pairs; ++pair) {
			auto const got = rope::rotation(pos, pair);
			auto const ang = static_cast<double>(static_cast<float>(pos) * rope::inverse_frequency_f32[pair]);
			max_f32 = std::max({max_f32, std::abs(static_cast<double>(got.cos) - std::cos(ang)),
			                    std::abs(static_cast<double>(got.sin) - std::sin(ang))});
			if (pos == 0U) { ctx.expect(got.cos == 1.0F && got.sin == 0.0F, "pos 0 is identity"); }
		}
	}
	ctx.expect_lt(max_f32, 2.0e-6);
}

auto interleaved_mrope_and_pair_rotation(t::Context& ctx, std::uint64_t seed) -> void {
	auto constexpr pos3 = rope::Position3{.t = 1'048'575U, .h = 123U, .w = 262'144U};
	for (auto pair = 0U; pair < rope::pairs; ++pair) {
		auto const r3 = rope::rotation(pos3, pair), r1 = rope::rotation(rope::mrope_position(pos3, pair), pair);
		auto const t3 = rope::rotation({.t = 524'288U, .h = 524'288U, .w = 524'288U}, pair), t1 = rope::rotation(524'288U, pair);
		ctx.expect(r3.cos == r1.cos && r3.sin == r1.sin && t3.cos == t1.cos && t3.sin == t1.sin, "mRoPE matches 1D");
	}
	auto rng = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-10.0F, 10.0F};
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto const lo = dist(rng), hi = dist(rng);
		auto const turned = rope::apply_pair(lo, hi, rope::rotation(static_cast<unsigned>(rng() % rope::max_context),
		                                                            static_cast<unsigned>(trial) % rope::pairs));
		auto const before = sq(lo) + sq(hi);
		if (!ctx.expect_near(sq(turned.lo) + sq(turned.hi), before, 1.0e-4 * std::max(before, 1.0))) { return; }
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.rope",
	              {t::test("inverse_frequency_and_rope_accuracy", inverse_frequency_and_rope_accuracy),
	               t::test("interleaved_mrope_and_pair_rotation_seed_71",
	                       [](t::Context& ctx) { interleaved_mrope_and_pair_rotation(ctx, 71); })});
}
