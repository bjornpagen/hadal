// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.model;
import engine.qwen4_mega;
import engine.score;
import engine.testing;

namespace {

namespace model = engine::model;
namespace q = engine::qwen4_mega;
namespace score = engine::score;
namespace t = engine::testing;

auto tiles(t::Context& ctx) -> void {
	using enum q::LogitWork;
	constexpr auto choices = std::array{Open, Sparse, Screened};
	for (auto seed = 0U; seed < 6561U; ++seed) {
		auto modes = std::array<q::LogitWork, model::max_verify_rows>{};
		auto plan = q::MaskPlan{};
		auto code = seed;
		for (auto row = 0U; row < modes.size(); ++row) {
			if (row % 8U == 0) { code = seed; }
			modes[row] = choices[code % choices.size()];
			code /= 3;
			if (modes[row] != Open) { plan.constrained |= 1ULL << row; }
			if (modes[row] == Sparse) { plan.sparse |= 1ULL << row; }
		}
		auto packed = 0U;
		for (auto first = 0U; first < modes.size();) {
			auto const width = plan.width(first, engine::core::narrow<unsigned>(modes.size()) - first);
			if (!ctx.expect(width > 0 && first + width <= modes.size(), "tile makes bounded progress")) { return; }
			for (auto row = first; row < first + width; ++row) {
				if (!ctx.expect(plan.work(row) == modes[first] && modes[row] == modes[first], "one scoring law per tile")) { return; }
				if (modes[row] != Open) { ctx.expect_eq(plan.index(row), packed++); }
			}
			first += width;
		}
	}
}

auto corpus(t::Context& ctx) -> void {
	auto const data = std::array{3U, 1U, 3U, 7U, 2U, 2U, 3U, 1U, 7U};
	auto const bytes = std::as_bytes(std::span{data});
	for (auto n = 0UZ; n < bytes.size(); ++n) { ctx.expect(!score::read_corpus(bytes.first(n)), "truncation rejected"); }
	auto const valid = score::read_corpus(bytes);
	if (!ctx.expect(valid && valid->size() == 1, "complete sequence")) { return; }
	ctx.expect_eq(valid->front().prefix, (std::vector<std::uint32_t>{1, 3}));
	ctx.expect_eq(valid->front().support.size(), 2UZ);
	auto both = std::array{data, data};
	auto const packed = std::as_bytes(std::span{both});
	auto const loaded = score::read_corpus(packed);
	ctx.expect(loaded && loaded->size() == 2, "consecutive records");
	both.back().front() = 1;
	ctx.expect(!score::read_corpus(packed), "reject a bad suffix before initializing either GPU");
	for (auto const id : {0U, 2U, 4U, 0xffffffffU}) {
		auto bad = data;
		bad[6] = id;
		ctx.expect(!score::read_corpus(std::as_bytes(std::span{bad})), "unordered, duplicate or missing target");
	}
}

auto mass(t::Context& ctx) -> void {
	auto logits = std::vector<float>(model::vocab, 1000.0F);
	auto const row = std::span{logits}.first<model::vocab>();
	auto const support = std::array{0U, 1U};
	auto const flat = score::logprobs(row, support);
	if (!ctx.expect(flat.has_value(), "flat logits")) { return; }
	ctx.expect_near(flat->front(), -std::log(static_cast<double>(model::vocab)), 1.0e-12);
	logits.back() = 1010.0F;
	auto const changed = score::logprobs(row, support);
	if (!ctx.expect(changed.has_value(), "last column changes normalization")) { return; }
	ctx.expect_near(changed->front(), -std::log(static_cast<double>(model::vocab - 1) + std::exp(10.0)), 1.0e-10);
	logits[model::vocab_per_card] = std::numeric_limits<float>::quiet_NaN();
	ctx.expect(!score::logprobs(row, support), "nonfinite unrequested logit invalidates the partition");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "score", {t::test("mixed_tiles", tiles), t::test("prefixes", corpus), t::test("full_vocabulary", mass)});
}
