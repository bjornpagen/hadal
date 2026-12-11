// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace prims = engine::device::prims;
namespace t = engine::testing;

// Model mbarrier: phase advances on `expected` arrivals; `test(p)` holds iff current phase parity != p.
struct ModelBarrier {
	unsigned expected;
	unsigned pending;
	unsigned phase;

	constexpr auto arrive() -> void {
		if (--pending == 0) { ++phase; pending = expected; }
	}
	[[nodiscard]] constexpr auto test(unsigned parity) const -> bool { return phase % 2 != parity; }
};

template<int stages>
[[nodiscard]] constexpr auto cursor_wraps_exact() -> bool {
	auto cursor = prims::StageCursor<stages>::start();
	for (auto n = 0U; n < 1000; ++n) {
		if (cursor.stage != n % stages || cursor.parity != (n / stages) % 2) { return false; }
		cursor = cursor.next();
	}
	return true;
}

static_assert(cursor_wraps_exact<2>() && cursor_wraps_exact<5>() &&
              !ModelBarrier{.expected = 1, .pending = 1, .phase = 0}.test(prims::StageCursor<4>::start().full_parity()) &&
              ModelBarrier{.expected = 1, .pending = 1, .phase = 0}.test(prims::StageCursor<4>::start().empty_parity()));

static_assert(sizeof(prims::ProducerCursor<3>) == 8U && sizeof(prims::WriteTicket<3>) == 8U &&
              sizeof(prims::ConsumerCursor<3>) == 8U && sizeof(prims::ReadTicket<3>) == 8U &&
              !std::is_copy_constructible_v<prims::ProducerCursor<3>> && !std::is_copy_assignable_v<prims::ProducerCursor<3>> &&
              !std::is_copy_constructible_v<prims::WriteTicket<3>> && !std::is_copy_constructible_v<prims::ConsumerCursor<3>> &&
              !std::is_copy_constructible_v<prims::ReadTicket<3>> && std::is_move_constructible_v<prims::ProducerCursor<3>> &&
              std::is_move_constructible_v<prims::ConsumerCursor<3>> && !std::is_default_constructible_v<prims::PeerArrived> &&
              !std::is_default_constructible_v<prims::PeerDrained> && std::is_empty_v<prims::PeerArrived> &&
              std::is_empty_v<prims::PeerDrained>);

template<int stages>
auto ring_protocol_is_safe_and_live(t::Context& ctx, unsigned consumers, std::uint64_t seed) -> void {
	using Cursor = prims::StageCursor<stages>;
	constexpr auto items = 20'000U;
	auto full = std::vector<ModelBarrier>(stages, {.expected = 1, .pending = 1, .phase = 0});
	auto empty = std::vector<ModelBarrier>(stages, {.expected = consumers, .pending = consumers, .phase = 0});
	auto slot = std::vector<unsigned>(stages, 0);
	auto unread = std::vector<unsigned>(stages, 0);
	auto producer = Cursor::start();
	auto produced = 0U;
	auto readers = std::vector<Cursor>(consumers, Cursor::start());
	auto consumed = std::vector<unsigned>(consumers, 0);
	auto rng = t::generator(seed);
	while (std::ranges::any_of(consumed, [](unsigned count) { return count < items; })) {
		auto ready = std::vector<unsigned>{};
		if (produced < items && empty[producer.stage].test(producer.empty_parity())) { ready.push_back(consumers); }
		for (auto c = 0U; c < consumers; ++c) {
			if (consumed[c] < items && full[readers[c].stage].test(readers[c].full_parity())) { ready.push_back(c); }
		}
		if (!ctx.expect(!ready.empty(), "ring protocol must not deadlock")) { return; }
		auto const actor = ready[static_cast<std::size_t>(rng() % ready.size())];
		if (actor == consumers) {
			if (!ctx.expect_eq(unread[producer.stage], 0U)) { return; }
			slot[producer.stage] = produced++;
			unread[producer.stage] = consumers;
			full[producer.stage].arrive();
			producer = producer.next();
		} else {
			auto& at = readers[actor];
			if (!ctx.expect(slot[at.stage] == consumed[actor] && unread[at.stage] > 0U, "consumer reads in order")) { return; }
			unread[at.stage] -= 1;
			empty[at.stage].arrive();
			at = at.next();
			consumed[actor] += 1;
		}
	}
	ctx.expect_eq(produced, items);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.stage_ring",
	              {t::test("ring_2_stages_1_consumer_seed_21", [](t::Context& ctx) { ring_protocol_is_safe_and_live<2>(ctx, 1, 21); }),
	               t::test("ring_4_stages_4_consumers_seed_22", [](t::Context& ctx) { ring_protocol_is_safe_and_live<4>(ctx, 4, 22); }),
	               t::test("ring_7_stages_3_consumers_seed_23", [](t::Context& ctx) { ring_protocol_is_safe_and_live<7>(ctx, 3, 23); })});
}
