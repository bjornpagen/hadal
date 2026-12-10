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

/** Independent primality checker used as the oracle for the compile-time PLE prime table. */
[[nodiscard]] auto reference_is_prime(std::uint64_t n) -> bool {
	if (n < 2) {
		return false;
	}
	for (auto d = std::uint64_t{2}; d * d <= n; ++d) {
		if (n % d == 0) {
			return false;
		}
	}
	return true;
}

auto primes_and_offsets_match_spec(t::Context& ctx) -> void {
	auto constexpr expected_primes = std::array<std::uint32_t, 16>{
	    10'000'019, 10'000'079, 10'000'103, 10'000'121, 10'000'139, 10'000'141, 10'000'169, 10'000'189,
	    10'000'223, 10'000'229, 10'000'247, 10'000'253, 10'000'261, 10'000'271, 10'000'303, 10'000'339,
	};
	ctx.expect_eq(ple::primes, expected_primes);
	// Independently verify no prime strictly greater than 9,999,999 up through primes[15] was skipped.
	auto found = std::vector<std::uint32_t>{};
	for (auto value = std::uint64_t{10'000'000}; value <= expected_primes.back(); ++value) {
		if (reference_is_prime(value)) {
			found.push_back(core::narrow<std::uint32_t>(value));
		}
	}
	ctx.expect(std::ranges::equal(found, ple::primes), "independent prime scan matches ple::primes");
	auto running = std::uint64_t{0};
	for (auto head = std::size_t{0}; head < ple::num_heads; ++head) {
		ctx.expect_eq(ple::head_offsets.at(head), running);
		running += ple::primes.at(head);
	}
	auto const padded = ((running + 511ULL) / 512ULL) * 512ULL;
	ctx.expect_eq(running, ple::unpadded_rows);
	ctx.expect_eq(padded, ple::padded_rows);
	ctx.expect_eq(ple::padded_rows, std::uint64_t{160'003'584});
}

auto splitmix64_multipliers_match_reference(t::Context& ctx) -> void {
	auto const ref_splitmix = [](std::uint64_t x) {
		x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
		x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
		return x ^ (x >> 31U);
	};
	auto const ref_half_bound = (((std::uint64_t{1} << 63U) - 1ULL) / 248'320ULL) / 2ULL;
	ctx.expect_eq(ple::half_bound, ref_half_bound);
	auto state = std::uint64_t{1234} + (std::uint64_t{10'007} * std::uint64_t{0});
	for (auto pos = std::size_t{0}; pos < 3; ++pos) {
		state += 0x9E3779B97F4A7C15ULL;
		auto const expected = core::narrow<std::int64_t>((2ULL * (ref_splitmix(state) % ref_half_bound)) + 1ULL);
		auto const got = ple::multipliers.at(pos);
		ctx.expect_eq(got, expected);
		ctx.expect_gt(got, std::int64_t{0});
		ctx.expect_eq(got % 2, std::int64_t{1});
		auto const max_prod = static_cast<std::uint64_t>(got) * std::uint64_t{ple::vocab_size - 1};
		ctx.expect_le(max_prod, (std::uint64_t{1} << 63U) - 1ULL);
	}
}

/** Independent Hugging Face vectorized right-shift + EOS-reset oracle over a whole token sequence. */
[[nodiscard]] auto reference_sequence_hashes(std::span<std::uint32_t const> tokens) -> std::vector<ple::RowIds> {
	auto const n = tokens.size();
	auto shift1 = std::vector<std::uint32_t>(n, ple::eos_id);
	auto shift2 = std::vector<std::uint32_t>(n, ple::eos_id);
	for (auto index = std::size_t{0}; index < n; ++index) {
		if (index >= 1) {
			shift1.at(index) = tokens[index - 1];
		}
		if (index >= 2) {
			shift2.at(index) = tokens[index - 2];
		}
		// HF EOS-reset right shift: any token prior to an EOS boundary is masked to EOS.
		if (shift1.at(index) == ple::eos_id) {
			shift2.at(index) = ple::eos_id;
		}
	}
	auto out = std::vector<ple::RowIds>{};
	out.reserve(n);
	for (auto index = std::size_t{0}; index < n; ++index) {
		auto const m0 = static_cast<std::uint64_t>(ple::multipliers[0]);
		auto const m1 = static_cast<std::uint64_t>(ple::multipliers[1]);
		auto const m2 = static_cast<std::uint64_t>(ple::multipliers[2]);
		auto const mix2 = (std::uint64_t{tokens[index]} * m0) ^ (std::uint64_t{shift1.at(index)} * m1);
		auto const mix3 = mix2 ^ (std::uint64_t{shift2.at(index)} * m2);
		auto rows = ple::RowIds{};
		for (auto head = std::size_t{0}; head < 8; ++head) {
			rows.at(head) = core::narrow<std::uint32_t>((mix2 % ple::primes.at(head)) + ple::head_offsets.at(head));
		}
		for (auto head = std::size_t{8}; head < 16; ++head) {
			rows.at(head) = core::narrow<std::uint32_t>((mix3 % ple::primes.at(head)) + ple::head_offsets.at(head));
		}
		out.push_back(rows);
	}
	return out;
}

/** Checks EOS at t, t-1, t-2, at index 0, consecutive EOS, and unnormalized history input. */
auto eos_reset_edge_cases_match_oracle(t::Context& ctx) -> void {
	auto constexpr e = ple::eos_id;
	auto const sequences = std::array<std::vector<std::uint32_t>, 6>{{
	    {10, 20, e, 30, 40, 50},
	    {e, 10, 20, 30},
	    {10, e, e, 20, e, 30},
	    {e, e, e},
	    {0, ple::vocab_size - 1, e, ple::vocab_size - 1, 0},
	    {42},
	}};
	for (auto const& sequence : sequences) {
		auto const expected = reference_sequence_hashes(sequence);
		auto history = ple::PleHistory{};
		auto sequential = std::vector<ple::RowIds>{};
		sequential.reserve(sequence.size());
		for (auto const tok : sequence) {
			sequential.push_back(ple::hash_token(history, tok));
		}
		auto batch_history = ple::PleHistory{};
		auto const batched = ple::hash_batch(batch_history, sequence);
		if (ctx.expect(batched.has_value(), "hash_batch succeeds")) {
			ctx.expect_eq(sequential, expected);
			ctx.expect_eq(*batched, expected);
			ctx.expect(batch_history == history, "batch history matches sequential history");
		}
	}
	// Specifically check EOS at t resets history for t+1, while t itself sees (EOS, prev1, prev2).
	auto hist = ple::PleHistory{.prev1 = 100, .prev2 = 200};
	auto const at_eos = ple::hash_token(hist, e);
	auto const expected_at_eos = reference_sequence_hashes(std::array<std::uint32_t, 3>{200, 100, e}).back();
	ctx.expect_eq(at_eos, expected_at_eos);
	ctx.expect(hist == ple::PleHistory{.prev1 = e, .prev2 = e}, "EOS resets both history slots");
	// Manually constructed history with prev1 == EOS and stale prev2 must still mask t2 to EOS.
	auto dirty = ple::PleHistory{.prev1 = e, .prev2 = 777};
	auto clean = ple::PleHistory{.prev1 = e, .prev2 = e};
	ctx.expect_eq(ple::hash_token(dirty, 55), ple::hash_token(clean, 55));
	ctx.expect(dirty == clean, "dirty history normalizes to clean history");
}

/** Randomized sequences with frequent EOS boundaries: batch vs sequential vs vectorized HF oracle. */
auto randomized_batch_matches_sequential_and_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto token_dist = std::uniform_int_distribution<std::uint32_t>{0, ple::vocab_size - 1};
	auto eos_coin = std::bernoulli_distribution{0.2};
	auto len_dist = std::uniform_int_distribution<std::size_t>{1, 128};
	for (auto round = 0; round < 200; ++round) {
		auto const length = len_dist(rng);
		auto tokens = std::vector<std::uint32_t>{};
		tokens.reserve(length);
		for (auto index = std::size_t{0}; index < length; ++index) {
			tokens.push_back(eos_coin(rng) ? ple::eos_id : token_dist(rng));
		}
		auto const expected = reference_sequence_hashes(tokens);
		// Verify split-chunk equivalence: cutting a sequence at arbitrary points must match whole-sequence hashing.
		auto split_hist = ple::PleHistory{};
		auto split_out = std::vector<ple::RowIds>{};
		auto cursor = std::size_t{0};
		while (cursor < length) {
			auto const chunk = std::min(length - cursor, std::uniform_int_distribution<std::size_t>{1, 17}(rng));
			auto const piece = ple::hash_batch(split_hist, std::span{tokens}.subspan(cursor, chunk));
			if (!ctx.expect(piece.has_value(), "hash_batch chunk succeeds")) {
				return;
			}
			split_out.insert(split_out.end(), piece->begin(), piece->end());
			cursor += chunk;
		}
		// Every produced row must lie within its head's exact [offset, offset + prime) band.
		for (auto const& rows : split_out) {
			for (auto head = std::size_t{0}; head < ple::num_heads; ++head) {
				auto const lo = ple::head_offsets.at(head);
				auto const hi = lo + ple::primes.at(head);
				if (!ctx.expect_ge(rows.at(head), lo) || !ctx.expect_lt(rows.at(head), hi) ||
				    !ctx.expect_lt(rows.at(head), ple::padded_rows)) {
					return;
				}
			}
		}
		if (!ctx.expect_eq(split_out, expected)) {
			return;
		}
	}
}

/** Gather round-trip for BF16 and FP8 (serial, parallel on thread pool, and stdexec owning sender). */
auto gather_round_trips_for_format(t::Context& ctx, ple::PleFormat format, std::uint64_t seed) -> void {
	auto constexpr table_rows = std::size_t{2048};
	auto const stride = ple::row_bytes(format);
	auto const per_token = ple::token_bytes(format);
	auto table = std::vector<std::byte>(table_rows * stride);
	auto rng = t::generator(seed);
	for (auto index = std::size_t{0}; index < table.size(); ++index) {
		table.at(index) = static_cast<std::byte>(rng() & 0xffU);
	}
	// Hash a real token batch, then project real row IDs into our test table window so every gather hits real hashes.
	auto tokens = std::vector<std::uint32_t>{};
	auto constexpr batch_size = std::size_t{64};
	tokens.reserve(batch_size);
	for (auto index = std::size_t{0}; index < batch_size; ++index) {
		tokens.push_back(core::narrow<std::uint32_t>(rng() % ple::vocab_size));
	}
	auto history = ple::PleHistory{};
	auto const real_rows = ple::hash_batch(history, tokens);
	if (!ctx.expect(real_rows.has_value(), "hash_batch succeeds")) {
		return;
	}
	auto mapped_rows = std::vector<ple::RowIds>{};
	mapped_rows.reserve(batch_size);
	for (auto const& rows : *real_rows) {
		auto mapped = ple::RowIds{};
		for (auto head = std::size_t{0}; head < ple::num_heads; ++head) {
			mapped.at(head) = core::narrow<std::uint32_t>(rows.at(head) % table_rows);
		}
		mapped_rows.push_back(mapped);
	}
	auto const prefetcher = ple::Prefetcher{format};
	auto serial_out = std::vector<std::byte>(batch_size * per_token, std::byte{0});
	auto parallel_out = std::vector<std::byte>(batch_size * per_token, std::byte{0});
	auto const serial_bytes = prefetcher.gather_rows(table, mapped_rows, serial_out);
	if (!ctx.expect(serial_bytes.has_value(), "serial gather_rows succeeds")) {
		return;
	}
	ctx.expect_eq(*serial_bytes, batch_size * per_token);
	auto pool = engine::thread_pool::Pool{3};
	auto const parallel_bytes = prefetcher.gather_rows_parallel(pool, table, mapped_rows, parallel_out);
	if (!ctx.expect(parallel_bytes.has_value(), "parallel gather_rows succeeds")) {
		return;
	}
	ctx.expect_eq(*parallel_bytes, *serial_bytes);
	ctx.expect(serial_out == parallel_out, "parallel gather matches serial byte-for-byte");
	// Check every single head row byte-for-byte against the source table.
	for (auto tok = std::size_t{0}; tok < batch_size; ++tok) {
		for (auto head = std::size_t{0}; head < ple::num_heads; ++head) {
			auto const src = std::span{table}.subspan(std::size_t{mapped_rows.at(tok).at(head)} * stride, stride);
			auto const dst = std::span{serial_out}.subspan((tok * per_token) + (head * stride), stride);
			if (!ctx.expect(std::ranges::equal(src, dst), "gathered head row matches source table")) {
				return;
			}
		}
	}
	// Verify composable stdexec sender path produces the exact same bytes and history.
	auto waited = ex::wait<ple::PleError>(
	    ex::when_all(ple::hash_batch_sender(ple::PleHistory{}, tokens), ple::gather_owned_sender(format, table, mapped_rows)));
	if (!waited || !*waited) {
		ctx.fail("stdexec when_all succeeds");
		return;
	}
	auto const& [hashed, gathered_bytes] = **waited;
	ctx.expect_eq(hashed.rows, *real_rows);
	ctx.expect(hashed.next_history == history, "sender next_history matches sequential history");
	ctx.expect(gathered_bytes == serial_out, "sender gathered bytes match serial output");
}

auto errors_are_refused_cleanly_and_transparently(t::Context& ctx) -> void {
	auto history = ple::PleHistory{.prev1 = 11, .prev2 = 22};
	auto const bad_tokens = std::array<std::uint32_t, 3>{1, ple::vocab_size, 2};
	auto const bad_hash = ple::hash_batch(history, bad_tokens);
	if (ctx.expect(!bad_hash.has_value(), "out-of-range token is refused")) {
		ctx.expect_eq(bad_hash.error().failure, ple::Failure::TokenOutOfRange);
	}
	// Failure transparency: history must remain untouched when batch validation fails.
	ctx.expect(history == ple::PleHistory{.prev1 = 11, .prev2 = 22}, "failed batch leaves history untouched");
	auto const prefetcher = ple::Prefetcher{ple::PleFormat::Bf16};
	auto const unaligned_table = std::vector<std::byte>(257);
	auto staging = std::vector<std::byte>(ple::token_bytes(ple::PleFormat::Bf16));
	auto const one_row = std::array<ple::RowIds, 1>{{{}}};
	auto const unaligned_res = prefetcher.gather_rows(unaligned_table, one_row, staging);
	if (ctx.expect(!unaligned_res.has_value(), "unaligned table refused")) {
		ctx.expect_eq(unaligned_res.error().failure, ple::Failure::TableSizeMismatch);
	}
	auto const small_table = std::vector<std::byte>(ple::row_bytes(ple::PleFormat::Bf16) * 4);
	auto const oob_row = std::array<ple::RowIds, 1>{{{0, 1, 2, 3, 4}}};
	auto const oob_res = prefetcher.gather_rows(small_table, oob_row, staging);
	if (ctx.expect(!oob_res.has_value(), "out-of-range row refused")) {
		ctx.expect_eq(oob_res.error().failure, ple::Failure::RowOutOfRange);
	}
	auto tiny_staging = std::vector<std::byte>(ple::token_bytes(ple::PleFormat::Bf16) - 1);
	auto const tiny_res = prefetcher.gather_rows(small_table, one_row, tiny_staging);
	if (ctx.expect(!tiny_res.has_value(), "undersized staging buffer refused")) {
		ctx.expect_eq(tiny_res.error().failure, ple::Failure::DestinationTooSmall);
	}
	auto const small_full = prefetcher.gather(small_table, std::array<std::uint32_t, 1>{1}, history, staging);
	if (ctx.expect(!small_full.has_value(), "undersized full table refused")) {
		ctx.expect_eq(small_full.error().failure, ple::Failure::TableSizeMismatch);
	}
	auto const sender_err = ex::wait<ple::PleError>(ple::hash_batch_sender(ple::PleHistory{}, std::vector<std::uint32_t>{ple::vocab_size}));
	ctx.expect(sender_err.has_value() && !sender_err->has_value(), "sender propagates TokenOutOfRange");
	if (sender_err && !sender_err->has_value()) {
		ctx.expect_eq(sender_err->error().failure, ple::Failure::TokenOutOfRange);
	}
	auto constexpr failures = std::array{
	    ple::Failure::TokenOutOfRange,
	    ple::Failure::TableSizeMismatch,
	    ple::Failure::RowOutOfRange,
	    ple::Failure::DestinationTooSmall,
	};
	for (auto const failure : failures) {
		ctx.expect_eq(ple::PleError{.failure = failure}.retry(), core::Retry::Permanent);
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "ple",
	              {
	                  t::test("primes_and_offsets_match_spec", primes_and_offsets_match_spec),
	                  t::test("splitmix64_multipliers_match_reference", splitmix64_multipliers_match_reference),
	                  t::test("eos_reset_edge_cases_match_oracle", eos_reset_edge_cases_match_oracle),
	                  t::test("randomized_batch_seed_101",
	                          [](t::Context& ctx) { randomized_batch_matches_sequential_and_oracle(ctx, 101); }),
	                  t::test("randomized_batch_seed_202",
	                          [](t::Context& ctx) { randomized_batch_matches_sequential_and_oracle(ctx, 202); }),
	                  t::test("gather_round_trip_bf16",
	                          [](t::Context& ctx) { gather_round_trips_for_format(ctx, ple::PleFormat::Bf16, 303); }),
	                  t::test("gather_round_trip_fp8",
	                          [](t::Context& ctx) { gather_round_trips_for_format(ctx, ple::PleFormat::Fp8E4m3, 404); }),
	                  t::test("errors_refused_transparently", errors_are_refused_cleanly_and_transparently),
	              });
}
