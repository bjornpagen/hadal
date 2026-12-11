// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.exec;
import engine.ple;
import engine.testing;
import engine.thread_pool;

namespace {

namespace core = engine::core;
namespace ex = engine::exec;
namespace ple = engine::ple;
namespace t = engine::testing;

[[nodiscard]] auto reference_is_prime(std::uint64_t n) -> bool {
	if (n < 2) { return false; }
	for (auto d = std::uint64_t{2}; d * d <= n; ++d) {
		if (n % d == 0) { return false; }
	}
	return true;
}

auto primes_offsets_and_multipliers_match_spec(t::Context& ctx) -> void {
	auto constexpr expected_primes = std::array<std::uint32_t, 16>{
	    10'000'019, 10'000'079, 10'000'103, 10'000'121, 10'000'139, 10'000'141, 10'000'169, 10'000'189,
	    10'000'223, 10'000'229, 10'000'247, 10'000'253, 10'000'261, 10'000'271, 10'000'303, 10'000'339,
	};
	ctx.expect_eq(ple::primes, expected_primes);
	auto found = std::vector<std::uint32_t>{};
	for (auto v = std::uint64_t{10'000'000}; v <= expected_primes.back(); ++v) {
		if (reference_is_prime(v)) { found.push_back(core::narrow<std::uint32_t>(v)); }
	}
	ctx.expect(std::ranges::equal(found, ple::primes), "independent prime scan matches ple::primes");
	auto running = std::uint64_t{0};
	for (auto h = std::size_t{0}; h < ple::num_heads; ++h) {
		ctx.expect_eq(ple::head_offsets.at(h), running);
		running += ple::primes.at(h);
	}
	ctx.expect(running == ple::unpadded_rows && ((running + 511ULL) / 512ULL) * 512ULL == ple::padded_rows && ple::padded_rows == 160'003'584,
	           "row counts and 512-alignment match spec");
	auto constexpr expected_mults = std::array<std::int64_t, 3>{23'703'573'157'769LL, 20'109'073'645'365LL, 8'052'911'324'071LL};
	auto constexpr half_bound = (((std::uint64_t{1} << 63U) - 1ULL) / std::uint64_t{ple::vocab_size}) / 2ULL;
	auto state = std::uint64_t{1234} + 0x9e37'79b9'7f4a'7c15ULL;
	for (auto pos = std::size_t{0}; pos < 3; ++pos) {
		state += 0x9e37'79b9'7f4a'7c15ULL;
		auto const got = ple::multipliers.at(pos);
		ctx.expect(got == core::narrow<std::int64_t>((2ULL * (core::splitmix64(state) % half_bound)) + 1ULL) && got == expected_mults.at(pos) &&
		               got > 0 && got % 2 == 1 && static_cast<std::uint64_t>(got) * std::uint64_t{ple::vocab_size - 1} <= ((std::uint64_t{1} << 63U) - 1ULL),
		           "multiplier matches splitmix64 and is odd overflow-free");
	}
}

[[nodiscard]] auto reference_sequence_hashes(std::span<std::uint32_t const> tokens) -> std::vector<ple::RowIds> {
	auto out = std::vector<ple::RowIds>{};
	out.reserve(tokens.size());
	for (auto i = std::size_t{0}; i < tokens.size(); ++i) {
		auto const s1 = i >= 1 ? tokens[i - 1] : ple::eos_id;
		auto const s2 = (s1 == ple::eos_id || i < 2) ? ple::eos_id : tokens[i - 2];
		auto const mix2 = (std::uint64_t{tokens[i]} * static_cast<std::uint64_t>(ple::multipliers[0])) ^
		                  (std::uint64_t{s1} * static_cast<std::uint64_t>(ple::multipliers[1]));
		auto const mix3 = mix2 ^ (std::uint64_t{s2} * static_cast<std::uint64_t>(ple::multipliers[2]));
		auto rows = ple::RowIds{};
		for (auto h = std::size_t{0}; h < ple::num_heads; ++h) {
			rows.at(h) = core::narrow<std::uint32_t>((((h < 8) ? mix2 : mix3) % ple::primes.at(h)) + ple::head_offsets.at(h));
		}
		out.push_back(rows);
	}
	return out;
}

auto eos_reset_edge_cases_match_oracle(t::Context& ctx) -> void {
	auto constexpr e = ple::eos_id;
	for (auto const& seq : std::array<std::vector<std::uint32_t>, 6>{{
	         {10, 20, e, 30, 40, 50}, {e, 10, 20, 30}, {10, e, e, 20, e, 30}, {e, e, e}, {0, ple::vocab_size - 1, e, ple::vocab_size - 1, 0}, {42},
	     }}) {
		auto const expected = reference_sequence_hashes(seq);
		auto hist = ple::PleHistory{};
		auto seq_out = std::vector<ple::RowIds>{};
		for (auto const tok : seq) { seq_out.push_back(ple::hash_token(hist, tok)); }
		auto batch_hist = ple::PleHistory{};
		auto const batched = ple::hash_batch(batch_hist, seq);
		ctx.expect(batched.has_value() && seq_out == expected && *batched == expected && batch_hist == hist, "batch and sequential match oracle");
	}
	auto hist = ple::PleHistory{.prev1 = 100, .prev2 = 200};
	ctx.expect_eq(ple::hash_token(hist, e), reference_sequence_hashes(std::array<std::uint32_t, 3>{200, 100, e}).back());
	ctx.expect(hist == ple::PleHistory{.prev1 = e, .prev2 = e}, "EOS resets both history slots");
	auto dirty = ple::PleHistory{.prev1 = e, .prev2 = 777};
	auto clean = ple::PleHistory{.prev1 = e, .prev2 = e};
	ctx.expect(ple::hash_token(dirty, 55) == ple::hash_token(clean, 55) && dirty == clean, "dirty history normalizes to clean");
}

auto randomized_batch_matches_sequential_and_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto tok_dist = std::uniform_int_distribution<std::uint32_t>{0, ple::vocab_size - 1};
	auto eos_coin = std::bernoulli_distribution{0.2};
	auto len_dist = std::uniform_int_distribution<std::size_t>{1, 128};
	for (auto round = 0; round < 200; ++round) {
		auto tokens = std::vector<std::uint32_t>(len_dist(rng));
		for (auto& tok : tokens) { tok = eos_coin(rng) ? ple::eos_id : tok_dist(rng); }
		auto split_hist = ple::PleHistory{};
		auto split_out = std::vector<ple::RowIds>{};
		for (auto cur = std::size_t{0}; cur < tokens.size();) {
			auto const chunk = std::min(tokens.size() - cur, std::uniform_int_distribution<std::size_t>{1, 17}(rng));
			auto const piece = ple::hash_batch(split_hist, std::span{tokens}.subspan(cur, chunk));
			if (!ctx.expect(piece.has_value(), "hash_batch chunk succeeds")) { return; }
			split_out.insert(split_out.end(), piece->begin(), piece->end());
			cur += chunk;
		}
		for (auto const& rows : split_out) {
			for (auto h = std::size_t{0}; h < ple::num_heads; ++h) {
				auto const lo = ple::head_offsets.at(h);
				if (!ctx.expect(rows.at(h) >= lo && rows.at(h) < lo + ple::primes.at(h) && rows.at(h) < ple::padded_rows, "row in head band")) {
					return;
				}
			}
		}
		if (!ctx.expect_eq(split_out, reference_sequence_hashes(tokens))) { return; }
	}
}

auto gather_round_trips_for_format(t::Context& ctx, ple::PleFormat format, std::uint64_t seed) -> void {
	auto constexpr table_rows = std::size_t{2048};
	auto constexpr batch_size = std::size_t{64};
	auto const stride = ple::row_bytes(format);
	auto const per_token = ple::token_bytes(format);
	auto table = std::vector<std::byte>(table_rows * stride);
	auto rng = t::generator(seed);
	for (auto& b : table) { b = static_cast<std::byte>(rng() & 0xffU); }
	auto tokens = std::vector<std::uint32_t>(batch_size);
	for (auto& tok : tokens) { tok = core::narrow<std::uint32_t>(rng() % ple::vocab_size); }
	auto history = ple::PleHistory{};
	auto const real_rows = ple::hash_batch(history, tokens);
	if (!ctx.expect(real_rows.has_value(), "hash_batch succeeds")) { return; }
	auto mapped_rows = std::vector<ple::RowIds>{};
	mapped_rows.reserve(batch_size);
	for (auto const& rows : *real_rows) {
		auto mapped = ple::RowIds{};
		for (auto h = std::size_t{0}; h < ple::num_heads; ++h) { mapped.at(h) = core::narrow<std::uint32_t>(rows.at(h) % table_rows); }
		mapped_rows.push_back(mapped);
	}
	auto const prefetcher = ple::Prefetcher{format};
	auto serial_out = std::vector<std::byte>(batch_size * per_token, std::byte{0});
	auto parallel_out = std::vector<std::byte>(batch_size * per_token, std::byte{0});
	auto pool = engine::thread_pool::Pool{3};
	auto const s_bytes = prefetcher.gather_rows(table, mapped_rows, serial_out);
	auto const p_bytes = prefetcher.gather_rows_parallel(pool, table, mapped_rows, parallel_out);
	if (!ctx.expect(s_bytes.has_value() && p_bytes.has_value() && *s_bytes == batch_size * per_token && *p_bytes == *s_bytes &&
	                    serial_out == parallel_out,
	                "serial and parallel gather match")) { return; }
	for (auto tok = std::size_t{0}; tok < batch_size; ++tok) {
		for (auto h = std::size_t{0}; h < ple::num_heads; ++h) {
			auto const src = std::span{table}.subspan(std::size_t{mapped_rows.at(tok).at(h)} * stride, stride);
			auto const dst = std::span{serial_out}.subspan((tok * per_token) + (h * stride), stride);
			if (!ctx.expect(std::ranges::equal(src, dst), "gathered head row matches source")) { return; }
		}
	}
	auto waited = ex::wait<ple::PleError>(
	    ex::when_all(ple::hash_batch_sender(ple::PleHistory{}, tokens), ple::gather_owned_sender(format, table, mapped_rows)));
	if (!waited || !waited->has_value()) { ctx.expect(false, "stdexec when_all succeeds"); return; }
	auto const& [hashed, gathered_bytes] = **waited;
	ctx.expect(hashed.rows == *real_rows && hashed.next_history == history && gathered_bytes == serial_out, "sender matches serial");
	auto empty_out = std::vector<std::byte>{};
	auto const empty_res = prefetcher.gather_rows(table, std::span<ple::RowIds const>{}, empty_out);
	ctx.expect(empty_res.has_value() && *empty_res == 0, "empty batch succeeds with zero bytes");
	auto max_row = ple::RowIds{};
	max_row.fill(core::narrow<std::uint32_t>(table_rows - 1));
	auto one_out = std::vector<std::byte>(per_token, std::byte{0});
	auto const max_res = prefetcher.gather_rows(table, std::array<ple::RowIds, 1>{max_row}, one_out);
	ctx.expect(max_res.has_value() && *max_res == per_token &&
	               std::ranges::equal(std::span{table}.subspan((table_rows - 1) * stride, stride), std::span{one_out}.first(stride)),
	           "max valid row index gathers cleanly");
}

static_assert(!std::is_copy_constructible_v<ple::WriteLease> && !std::is_copy_assignable_v<ple::WriteLease>);
static_assert(!std::is_copy_constructible_v<ple::InFlightLease> && !std::is_copy_assignable_v<ple::InFlightLease>);
static_assert(std::is_nothrow_move_constructible_v<ple::WriteLease> && std::is_nothrow_move_constructible_v<ple::InFlightLease>);
static_assert(!std::same_as<ple::WriteLease, ple::InFlightLease>);
static_assert(!std::is_copy_constructible_v<ple::StagingRing<4>> && std::is_nothrow_move_constructible_v<ple::StagingRing<4>>);

static_assert([] consteval {
	auto ring = ple::StagingRing<2>{4096};
	if (ring.total_bytes() != 8192 || ring.count(ple::SlotState::Free) != 2) { return false; }
	auto w0 = ring.acquire_write();
	auto w1 = ring.acquire_write();
	if (!w0 || !w1 || ring.acquire_write().has_value()) { return false; }
	if (w0->slot() != 0 || w0->byte_offset() != 0 || w1->slot() != 1 || w1->byte_offset() != 4096) { return false; }
	auto moved_w = std::move(*w0);
	if (w0->active() || !moved_w.active()) { return false; }
	auto dma0 = ring.commit_for_dma(std::move(moved_w), 2048);
	ring.abort_write(std::move(*w1));
	if (ring.state(0) != ple::SlotState::InFlight || ring.state(1) != ple::SlotState::Free || dma0.bytes() != 2048) { return false; }
	auto moved_ring = std::move(ring);
	moved_ring.complete_dma(std::move(dma0));
	return moved_ring.count(ple::SlotState::Free) == 2;
}());

auto staging_ring_linear_lifecycle_oracle(t::Context& ctx, ple::PleFormat format, std::uint64_t seed) -> void {
	auto constexpr slots = std::size_t{4};
	auto constexpr tokens_per_slot = std::size_t{8};
	auto constexpr table_rows = std::size_t{256};
	auto const stride = ple::row_bytes(format);
	auto const per_token = ple::token_bytes(format);
	auto const slot_bytes = tokens_per_slot * per_token;
	auto ring = ple::StagingRing<slots>{slot_bytes};
	auto backing = std::vector<std::byte>(ring.total_bytes(), std::byte{0});
	auto table = std::vector<std::byte>(table_rows * stride);
	auto rng = t::generator(seed);
	for (auto& b : table) { b = static_cast<std::byte>(rng() & 0xffU); }
	auto const prefetcher = ple::Prefetcher{format};

	auto model = std::array<ple::SlotState, slots>{};
	model.fill(ple::SlotState::Free);
	auto expected_payloads = std::array<std::vector<std::byte>, slots>{};
	auto writes = std::vector<ple::WriteLease>{};
	auto inflights = std::vector<ple::InFlightLease>{};

	auto const verify_ring = [&] {
		for (auto s = std::size_t{0}; s < slots; ++s) {
			if (!ctx.expect_eq(ring.state(s), model.at(s))) { return false; }
		}
		return ctx.expect_eq(ring.count(ple::SlotState::Free), static_cast<std::size_t>(std::ranges::count(model, ple::SlotState::Free))) &&
		       ctx.expect_eq(ring.count(ple::SlotState::Writing), static_cast<std::size_t>(std::ranges::count(model, ple::SlotState::Writing))) &&
		       ctx.expect_eq(ring.count(ple::SlotState::InFlight), static_cast<std::size_t>(std::ranges::count(model, ple::SlotState::InFlight)));
	};

	auto op_dist = std::uniform_int_distribution<int>{0, 3};
	auto batch_dist = std::uniform_int_distribution<std::size_t>{1, tokens_per_slot};
	for (auto step = 0; step < 300; ++step) {
		auto const op = op_dist(rng);
		if (op == 0) {
			auto acquired = ring.acquire_write();
			auto const had_free = std::ranges::any_of(model, [](ple::SlotState s) { return s == ple::SlotState::Free; });
			if (!ctx.expect_eq(acquired.has_value(), had_free)) { break; }
			if (acquired) {
				auto const slot = acquired->slot();
				ctx.expect(model.at(slot) == ple::SlotState::Free && acquired->byte_offset() == slot * slot_bytes &&
				               acquired->bytes() == slot_bytes,
				           "acquired slot matches free oracle entry");
				model.at(slot) = ple::SlotState::Writing;
				writes.push_back(std::move(*acquired));
			}
		} else if (op == 1 && !writes.empty()) {
			auto const pick = rng() % writes.size();
			auto lease = std::move(writes.at(pick));
			writes.erase(writes.begin() + static_cast<std::ptrdiff_t>(pick));
			auto const slot = lease.slot();
			auto const n = batch_dist(rng);
			auto rows = std::vector<ple::RowIds>(n);
			for (auto& r : rows) {
				for (auto& h : r) { h = core::narrow<std::uint32_t>(rng() % table_rows); }
			}
			auto const written = prefetcher.gather_rows(table, rows, lease.view(backing));
			if (!ctx.expect(written.has_value() && *written == n * per_token, "gather into WriteLease view succeeds")) {
				ring.abort_write(std::move(lease));
				model.at(slot) = ple::SlotState::Free;
				break;
			}
			auto ref = std::vector<std::byte>(*written);
			auto const ref_ok = prefetcher.gather_rows(table, rows, ref);
			ctx.expect(ref_ok.has_value() && *ref_ok == *written, "reference gather succeeds");
			expected_payloads.at(slot) = std::move(ref);
			auto dma = ring.commit_for_dma(std::move(lease), *written);
			ctx.expect(dma.slot() == slot && dma.byte_offset() == slot * slot_bytes && dma.bytes() == *written &&
			               std::ranges::equal(dma.view(backing), expected_payloads.at(slot)),
			           "committed InFlightLease exposes exact gathered payload");
			model.at(slot) = ple::SlotState::InFlight;
			inflights.push_back(std::move(dma));
		} else if (op == 2 && !writes.empty()) {
			auto const pick = rng() % writes.size();
			auto lease = std::move(writes.at(pick));
			writes.erase(writes.begin() + static_cast<std::ptrdiff_t>(pick));
			auto const slot = lease.slot();
			ring.abort_write(std::move(lease));
			model.at(slot) = ple::SlotState::Free;
		} else if (op == 3 && !inflights.empty()) {
			auto const pick = rng() % inflights.size();
			auto dma = std::move(inflights.at(pick));
			inflights.erase(inflights.begin() + static_cast<std::ptrdiff_t>(pick));
			auto const slot = dma.slot();
			ctx.expect(std::ranges::equal(dma.view(backing), expected_payloads.at(slot)), "in-flight slot uncorrupted until complete_dma");
			ring.complete_dma(std::move(dma));
			model.at(slot) = ple::SlotState::Free;
		}
		if (!verify_ring()) { break; }
	}
	for (auto& w : writes) { ring.abort_write(std::move(w)); }
	for (auto& dma : inflights) { ring.complete_dma(std::move(dma)); }
	ctx.expect_eq(ring.count(ple::SlotState::Free), slots);
}

auto errors_are_refused_cleanly_and_transparently(t::Context& ctx) -> void {
	auto history = ple::PleHistory{.prev1 = 11, .prev2 = 22};
	auto const bad_hash = ple::hash_batch(history, std::array<std::uint32_t, 3>{1, ple::vocab_size, 2});
	ctx.expect(!bad_hash.has_value() && bad_hash.error().failure == ple::Failure::TokenOutOfRange &&
	               history == ple::PleHistory{.prev1 = 11, .prev2 = 22},
	           "out-of-range token refused transparently");
	auto const prefetcher = ple::Prefetcher{ple::PleFormat::Bf16};
	auto const one_row = std::array<ple::RowIds, 1>{{{}}};
	auto staging = std::vector<std::byte>(ple::token_bytes(ple::PleFormat::Bf16));
	auto const small_table = std::vector<std::byte>(ple::row_bytes(ple::PleFormat::Bf16) * 4);
	auto tiny_staging = std::vector<std::byte>(ple::token_bytes(ple::PleFormat::Bf16) - 1);
	auto pool = engine::thread_pool::Pool{2};
	ctx.expect_eq(prefetcher.gather_rows(std::vector<std::byte>(257), one_row, staging).error().failure, ple::Failure::TableSizeMismatch);
	ctx.expect_eq(prefetcher.gather_rows(small_table, std::array<ple::RowIds, 1>{{{0, 1, 2, 3, 4}}}, staging).error().failure, ple::Failure::RowOutOfRange);
	ctx.expect_eq(prefetcher.gather_rows(small_table, one_row, tiny_staging).error().failure, ple::Failure::DestinationTooSmall);
	ctx.expect_eq(prefetcher.gather(small_table, std::array<std::uint32_t, 1>{1}, history, staging).error().failure, ple::Failure::TableSizeMismatch);
	ctx.expect_eq(prefetcher.gather_parallel(pool, small_table, std::array<std::uint32_t, 1>{1}, history, staging).error().failure,
	              ple::Failure::TableSizeMismatch);
	auto const err = ex::wait<ple::PleError>(ple::hash_batch_sender(ple::PleHistory{}, std::vector<std::uint32_t>{ple::vocab_size}));
	ctx.expect(err.has_value() && !err->has_value() && err->error().failure == ple::Failure::TokenOutOfRange, "sender propagates error");
	for (auto const f : {ple::Failure::TokenOutOfRange, ple::Failure::TableSizeMismatch, ple::Failure::RowOutOfRange, ple::Failure::DestinationTooSmall}) {
		ctx.expect_eq(ple::PleError{.failure = f}.retry(), core::Retry::Permanent);
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "ple", {
	    t::test("primes_offsets_and_multipliers_match_spec", primes_offsets_and_multipliers_match_spec),
	    t::test("eos_reset_edge_cases_match_oracle", eos_reset_edge_cases_match_oracle),
	    t::test("randomized_batch_seed_101", [](t::Context& ctx) { randomized_batch_matches_sequential_and_oracle(ctx, 101); }),
	    t::test("randomized_batch_seed_202", [](t::Context& ctx) { randomized_batch_matches_sequential_and_oracle(ctx, 202); }),
	    t::test("gather_round_trip_bf16", [](t::Context& ctx) { gather_round_trips_for_format(ctx, ple::PleFormat::Bf16, 303); }),
	    t::test("gather_round_trip_fp8", [](t::Context& ctx) { gather_round_trips_for_format(ctx, ple::PleFormat::Fp8E4m3, 404); }),
	    t::test("staging_ring_lifecycle_bf16", [](t::Context& ctx) { staging_ring_linear_lifecycle_oracle(ctx, ple::PleFormat::Bf16, 505); }),
	    t::test("staging_ring_lifecycle_fp8", [](t::Context& ctx) { staging_ring_linear_lifecycle_oracle(ctx, ple::PleFormat::Fp8E4m3, 606); }),
	    t::test("errors_refused_transparently", errors_are_refused_cleanly_and_transparently),
	});
}
