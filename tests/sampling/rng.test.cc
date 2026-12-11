// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.sampling;
import engine.testing;

namespace {

namespace s = engine::sampling;
namespace t = engine::testing;
using s::Block, s::Key, s::Philox_key, s::Purpose;

struct KnownAnswer { Block counter; Philox_key key; Block output; };
[[nodiscard]] constexpr auto blk(std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3) -> Block {
	return {.w0 = w0, .w1 = w1, .w2 = w2, .w3 = w3};
}

// Random123 kat_vectors for philox4x32-10.
constexpr auto known_answers = std::array{
    KnownAnswer{.counter = blk(0, 0, 0, 0), .key = {.k0 = 0, .k1 = 0}, .output = blk(0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)},
    KnownAnswer{.counter = blk(0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff),
                .key = {.k0 = 0xffffffff, .k1 = 0xffffffff},
                .output = blk(0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)},
    KnownAnswer{.counter = blk(0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344),
                .key = {.k0 = 0xa4093822, .k1 = 0x299f31d0},
                .output = blk(0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)},
};

[[nodiscard]] auto random_key(std::mt19937_64& rng) -> Key {
	auto words = std::uniform_int_distribution<std::uint32_t>{};
	auto purposes = std::uniform_int_distribution<int>{0, 3};
	return {.seed = rng(), .request = words(rng), .position = words(rng), .step = words(rng), .purpose = static_cast<Purpose>(purposes(rng))};
}

[[nodiscard]] auto chi_square_uniform(std::span<double const> counts, double expected) -> double {
	return std::ranges::fold_left(
	    counts | std::views::transform([expected](double c) { return (c - expected) * (c - expected) / expected; }), 0.0, std::plus{});
}

auto known_answers_hold_at_run_time(t::Context& ctx) -> void {
	auto const answers = std::vector(known_answers.begin(), known_answers.end());
	for (auto const& a : answers) {
		auto const got = s::philox(a.counter, a.key);
		ctx.expect(got.w0 == a.output.w0 && got.w1 == a.output.w1 && got.w2 == a.output.w2 && got.w3 == a.output.w3, "philox KAT exact");
	}
}

auto uniform_is_documented_function(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto round = 0; round < 100'000; ++round) {
		auto const k = random_key(rng);
		auto const out = s::philox(blk(k.position, k.request, k.step, static_cast<std::uint32_t>(k.purpose)),
		                           Philox_key{.k0 = static_cast<std::uint32_t>(k.seed), .k1 = static_cast<std::uint32_t>(k.seed >> 32U)});
		auto const u = s::uniform(k);
		auto const exp = std::ldexp(static_cast<double>((std::uint64_t{out.w0} << 21U) | (out.w1 >> 11U)), -53);
		if (!ctx.expect(u == exp && u >= 0.0 && u < 1.0 && std::ldexp(u, 53) == std::floor(std::ldexp(u, 53)) && s::uniform(k) == u,
		                "uniform matches documented 53-bit philox fraction")) {
			return;
		}
	}
}

auto every_key_field_matters(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto round = 0; round < 20'000; ++round) {
		auto const k = random_key(rng);
		auto const u = s::uniform(k);
		auto variants = std::array{k, k, k, k, k, k};
		variants[0].seed ^= 1ULL << 40U;
		variants[1].seed ^= 1ULL;
		variants[2].request ^= 1U;
		variants[3].position += 1U;
		variants[4].step += 1U;
		variants[5].purpose = static_cast<Purpose>((static_cast<int>(k.purpose) + 1) % 4);
		for (auto const& changed : variants) {
			if (!ctx.expect_ne(s::uniform(changed), u)) { return; }
		}
	}
}

auto positions_are_uniform(t::Context& ctx, std::uint64_t seed) -> void {
	auto constexpr buckets = std::size_t{1024};
	auto constexpr draws = std::uint32_t{1U << 20U};
	auto counts = std::vector<double>(buckets, 0.0);
	for (auto pos = std::uint32_t{0}; pos < draws; ++pos) {
		counts[static_cast<std::size_t>(s::uniform({.seed = seed, .request = 0, .position = pos, .step = 0, .purpose = Purpose::Sample}) * buckets)] += 1.0;
	}
	ctx.expect_lt(chi_square_uniform(counts, double{draws} / buckets), 1255.0);
}

auto accept_and_residual_are_independent(t::Context& ctx, std::uint64_t seed) -> void {
	auto constexpr side = std::size_t{32};
	auto constexpr draws = std::uint32_t{1U << 18U};
	auto counts = std::vector<double>(side * side, 0.0);
	for (auto pos = std::uint32_t{0}; pos < draws; ++pos) {
		auto const r = static_cast<std::size_t>(s::uniform({.seed = seed, .request = 7, .position = pos, .step = 2, .purpose = Purpose::Accept}) * side);
		auto const c = static_cast<std::size_t>(s::uniform({.seed = seed, .request = 7, .position = pos, .step = 2, .purpose = Purpose::Residual}) * side);
		counts[r * side + c] += 1.0;
	}
	ctx.expect_lt(chi_square_uniform(counts, double{draws} / (side * side)), 1255.0);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.rng",
	              {
	                  t::test("philox4x32_known_answers_hold", known_answers_hold_at_run_time),
	                  t::test("uniform_is_documented_function_seed_3", [](t::Context& ctx) { uniform_is_documented_function(ctx, 3); }),
	                  t::test("every_key_field_matters_seed_4", [](t::Context& ctx) { every_key_field_matters(ctx, 4); }),
	                  t::test("positions_uniform_chi_square_seed_5", [](t::Context& ctx) { positions_are_uniform(ctx, 5); }),
	                  t::test("positions_uniform_chi_square_seed_2_63", [](t::Context& ctx) { positions_are_uniform(ctx, 1ULL << 63U); }),
	                  t::test("accept_and_residual_independent_seed_6", [](t::Context& ctx) { accept_and_residual_are_independent(ctx, 6); }),
	              });
}
