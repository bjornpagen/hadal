// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.engine;
import engine.grammar;
import engine.json;
import engine.kv;
import engine.model;
import engine.qwen4_mega;
import engine.sampling;
import engine.testing;

namespace {

namespace eng = engine::engine;
namespace g = engine::grammar;
namespace kv = engine::kv;
namespace model = engine::model;
namespace t = engine::testing;

auto compact(t::Context& ctx) -> void {
	using enum engine::qwen4_mega::LogitWork;
	constexpr auto high = engine::core::narrow<g::Token>(model::sampled_vocabulary - 1);
	auto tokens = std::vector<g::TokenBytes>{{.token = high, .bytes = "b", .row = high}};
	for (auto id = 0U; id < model::vocab_per_card; ++id) {
		tokens.push_back(g::TokenBytes{.token = id, .bytes = "a", .row = id});
	}
	auto const vocabulary = g::Vocabulary::make(tokens, {}, g::engine_layout);
	auto grammar = g::compile_regex("ab");
	if (!ctx.expect(grammar.has_value(), "compile two-byte language")) { return; }
	auto matcher = g::Matcher::make(*std::move(grammar), g::engine_layout);
	if (!ctx.expect(matcher.mask(vocabulary).has_value(), "mask with empty rank one")) { return; }
	auto host = std::make_unique<eng::HostControls>();
	auto rows = eng::GrammarRows{*host, matcher, 2};
	rows.append_open(1);
	if (!ctx.expect(matcher.advance(vocabulary, 0).has_value() && matcher.mask(vocabulary).has_value(), "mask with empty rank zero")) { return; }
	rows.append(*host, matcher);
	rows.append_open(model::max_verify_rows - rows.size() - 1);
	rows.append(*host, matcher);
	ctx.expect_eq(rows.size(), model::max_verify_rows);
	ctx.expect_eq(rows.mask_count(), 3UZ);
	ctx.expect_eq(rows.count(2), model::vocab_per_card);
	ctx.expect_eq(rows.count(4), 1UZ);
	ctx.expect(rows.plan().work(2) == Screened && rows.plan().work(3) == Open && rows.plan().work(4) == Sparse,
	           "logical rows determine scoring law");
	for (auto const row : {0UZ, 1UZ, 2UZ, 3UZ, 4UZ, model::max_verify_rows - 1}) {
		for (auto const token : {0U, 31U, 32U, high - 1U, high, high + 1U}) {
			auto const expected = row == 2 ? token < model::vocab_per_card : row >= 4 ? token == high : token < model::sampled_vocabulary;
			ctx.expect_eq(rows.allows(*host, row, token), expected);
		}
	}
	for (auto const& card : host->staging) {
		ctx.expect(std::ranges::all_of(card.masks[3], [](auto word) { return word == 0; }), "open rows leave DMA staging untouched");
	}
	// Equal logits rank by ID. The sole legal winner is last in the unrestricted ordering.
	constexpr auto k = engine::core::narrow<std::size_t>(engine::sampling::top_k_bound);
	auto table = std::array<engine::sampling::Candidate, 5 * k>{};
	std::ranges::fill(table, engine::qwen4_mega::padding);
	auto const read = [&](auto index, auto id) { return eng::read_row(*host, rows, engine::json::Logprobs::On, table, index, id); };
	for (auto i = 0UZ; i < k; ++i) { table[2 * k + i] = {.logit = 0.0F, .id = engine::core::narrow<int>(i)}; }
	table[4 * k] = {.logit = 0.0F, .id = engine::core::narrow<int>(high)};
	auto const broad = read(2UZ, 0U), singleton = read(4UZ, high);
	ctx.expect(broad && *broad && (*broad)->emitted.id == 0 && (*broad)->emitted.logprob < 0, "broad tie order");
	ctx.expect(singleton && *singleton && (*singleton)->count == 1 && (*singleton)->emitted.logprob == 0, "one legal candidate plus padding");
	ctx.expect(!read(4UZ, 0U), "unrestricted winner is illegal");
	table[2 * k + k - 1] = engine::qwen4_mega::padding;
	ctx.expect(!read(2UZ, 0U), "missing legal candidate refused");
	table[4 * k + 1] = {.logit = -1.0F, .id = 0};
	ctx.expect(!read(4UZ, high), "illegal losing candidate refused");
}

auto coalescing(t::Context& ctx) -> void {
	using Layout = eng::KvPoolLayout;
	using Result = engine::core::Result<void, eng::EngineError>;
	struct Copy {
		std::size_t device, host, bytes;
		auto operator==(Copy const&) const -> bool = default;
	};
	auto copies = std::vector<Copy>{};
	auto const record = [&](auto device, auto host, auto bytes) -> Result {
		copies.push_back(Copy{.device = device, .host = host, .bytes = bytes});
		return {};
	};
	auto gpu = std::vector<kv::BlockIndex>(model::kv_table_blocks);
	auto host = std::vector<kv::HostBlockIndex>(gpu.size());
	std::ranges::iota(gpu, 0U);
	std::ranges::iota(host, engine::core::narrow<kv::HostBlockIndex>(kv::host_dma_blocks - host.size()));
	for (auto card = 0UZ; card < model::cards; ++card) {
		copies.clear();
		auto const moved = eng::transfer_prefix(card, gpu, host, model::max_positions, record);
		if (!ctx.expect(moved.has_value() && copies.size() == 2, "one run per device pool for a full context")) { return; }
		auto const end = (card + 1) * (kv::host_dma_bytes / model::cards);
		ctx.expect_eq(copies[0].device, 0UZ);
		ctx.expect_eq(copies[1].device, Layout::idx_pool_offset);
		ctx.expect_eq(copies[0].bytes + copies[1].bytes, gpu.size() * model::kv_block_bytes);
		ctx.expect_eq(copies[0].host + copies[0].bytes, end - kv::host_dma_blocks * Layout::kv_block_idx_bytes);
		ctx.expect_eq(copies[1].host + copies[1].bytes, end);
	}
	// The middle two boundaries are gaps at opposite ends. The final partial page is adjacent at both.
	auto const device = std::array<kv::BlockIndex, 6>{5, 6, 7, 2, 3, 4};
	auto const pinned = std::array<kv::HostBlockIndex, 6>{8, 9, 3, 4, 5, 6};
	auto const positions = 5 * model::kv_block_tokens + model::idx_compress_ratio + 1;
	copies.clear();
	auto const moved = eng::transfer_prefix(1, device, pinned, positions, record);
	if (!ctx.expect(moved.has_value() && copies.size() == 6 + 3 * model::qsa_layers, "split at either discontinuity and the tail")) { return; }
	auto const expect = [&](std::size_t i, std::size_t j, std::size_t count) {
		auto const from = Layout::page(device[j]), to = Layout::host(1, pinned[j]);
		ctx.expect(copies[i] == Copy{.device = from.kv, .host = to.kv, .bytes = count * Layout::kv_block_kv_bytes}, "KV extent");
		ctx.expect(copies[i + 1] == Copy{.device = from.index, .host = to.index, .bytes = count * Layout::kv_block_idx_bytes}, "index extent");
	};
	expect(0, 0, 2UZ);
	expect(2, 2, 1UZ);
	expect(4, 3, 2UZ);
	auto const from = Layout::page(device.back()), to = Layout::host(1, pinned.back());
	auto const tail = std::span{copies}.subspan(6);
	auto const vec = model::qsa_head_dim * sizeof(std::uint16_t), key = model::idx_head_dim * sizeof(std::uint16_t);
	for (auto i = 0UZ; i < model::qsa_layers; ++i) {
		for (auto p = 0UZ; p < 2; ++p) {
			auto const offset = (2 * i + p) * model::kv_block_tokens * vec;
			ctx.expect(tail[3 * i + p] == Copy{.device = from.kv + offset, .host = to.kv + offset, .bytes = (model::idx_compress_ratio + 1) * vec},
			           "tail stops at the first speculative KV row");
		}
		auto const offset = i * (model::kv_block_tokens / model::idx_compress_ratio) * key;
		ctx.expect(tail[3 * i + 2] == Copy{.device = from.index + offset, .host = to.index + offset, .bytes = key},
		           "tail contains one complete index group per layer");
	}
	auto calls = 0;
	auto const fail = eng::transfer_prefix(1, device, pinned, positions, [&](auto, auto, auto) -> Result {
		if (++calls == 2) { return std::unexpected(eng::EngineError{.fault = eng::EngineFault::RuntimeFailed, .detail = "failed DMA"}); }
		return {};
	});
	ctx.expect(!fail && calls == 2, "first failed copy stops further submissions");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "score_stage", {t::test("compact_mixed_shards", compact), t::test("paired_snapshot_runs", coalescing)});
}
