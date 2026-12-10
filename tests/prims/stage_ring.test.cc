// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace prims = engine::device::prims;
namespace t = engine::testing;

/**
 * An mbarrier as the isa defines it: phase k completes when its expected arrivals are in, then the next phase begins
 * with the same count; `test_wait.parity p` holds exactly when the current phase's parity is not p.
 */
struct ModelBarrier {
	unsigned expected;
	unsigned pending;
	unsigned phase;

	auto arrive() -> void {
		pending -= 1;
		if (pending == 0) {
			phase += 1;
			pending = expected;
		}
	}

	[[nodiscard]] auto test(unsigned parity) const -> bool {
		return phase % 2 != parity;
	}
};

template<int stages>
auto cursor_counts_stages_and_wraps(t::Context& ctx) -> void {
	using Cursor = prims::StageCursor<stages>;
	auto cursor = Cursor::start();
	for (auto n = 0U; n < 1000; ++n) {
		if (!ctx.expect_eq(cursor.stage, n % stages) || !ctx.expect_eq(cursor.parity, (n / stages) % 2)) {
			return;
		}
		cursor = cursor.next();
	}
}

/**
 * One producer and `consumers` consumers pass `items` items through the ring under a random interleaving, every
 * wait a parity test on the model barrier and every move as the device ring makes it. The consumers must read each
 * item exactly once and in order, the producer must never refill a stage a consumer has yet to read, and the run
 * must never deadlock.
 */
template<int stages>
auto ring_protocol_is_safe_and_live(t::Context& ctx, unsigned consumers, std::uint64_t seed) -> void {
	using Cursor = prims::StageCursor<stages>;
	constexpr auto items = 20'000U;
	auto full = std::vector<ModelBarrier>(stages, ModelBarrier{.expected = 1, .pending = 1, .phase = 0});
	auto empty = std::vector<ModelBarrier>(stages, ModelBarrier{.expected = consumers, .pending = consumers, .phase = 0});
	auto slot = std::vector<unsigned>(stages, 0);
	auto unread = std::vector<unsigned>(stages, 0);
	auto producer = Cursor::start();
	auto produced = 0U;
	auto readers = std::vector<Cursor>(consumers, Cursor::start());
	auto consumed = std::vector<unsigned>(consumers, 0);
	auto random = t::generator(seed);
	while (std::ranges::any_of(consumed, [](unsigned count) { return count < items; })) {
		auto ready = std::vector<unsigned>{};
		if (produced < items && empty.at(producer.stage).test(producer.empty_parity())) {
			ready.push_back(consumers);
		}
		for (auto consumer = 0U; consumer < consumers; ++consumer) {
			auto const at = readers.at(consumer);
			if (consumed.at(consumer) < items && full.at(at.stage).test(at.full_parity())) {
				ready.push_back(consumer);
			}
		}
		if (!ctx.expect(!ready.empty(), "ring protocol must not deadlock")) {
			return;
		}
		auto const actor = ready.at(static_cast<std::size_t>(random() % ready.size()));
		if (actor == consumers) {
			if (!ctx.expect_eq(unread.at(producer.stage), 0U)) {
				return;
			}
			slot.at(producer.stage) = produced;
			unread.at(producer.stage) = consumers;
			full.at(producer.stage).arrive();
			producer = producer.next();
			produced += 1;
		} else {
			auto& at = readers.at(actor);
			if (!ctx.expect_eq(slot.at(at.stage), consumed.at(actor)) || !ctx.expect_gt(unread.at(at.stage), 0U)) {
				return;
			}
			unread.at(at.stage) -= 1;
			empty.at(at.stage).arrive();
			at = at.next();
			consumed.at(actor) += 1;
		}
	}
	ctx.expect_eq(produced, items);
}

/** Waiting on the stage's current parity for the empty barrier, the slip the cursor exists to prevent, deadlocks. */
auto waiting_on_the_wrong_parity_deadlocks(t::Context& ctx) -> void {
	auto const empty = ModelBarrier{.expected = 1, .pending = 1, .phase = 0};
	auto const cursor = prims::StageCursor<4>::start();
	ctx.expect(!empty.test(cursor.full_parity()), "full_parity blocks on fresh barrier");
	ctx.expect(empty.test(cursor.empty_parity()), "empty_parity passes on fresh barrier");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.stage_ring",
	              {
	                  t::test("cursor_wraps_2_stages", cursor_counts_stages_and_wraps<2>),
	                  t::test("cursor_wraps_5_stages", cursor_counts_stages_and_wraps<5>),
	                  t::test("wrong_parity_deadlocks", waiting_on_the_wrong_parity_deadlocks),
	                  t::test("ring_2_stages_1_consumer_seed_21",
	                          [](t::Context& ctx) { ring_protocol_is_safe_and_live<2>(ctx, 1, 21); }),
	                  t::test("ring_4_stages_4_consumers_seed_22",
	                          [](t::Context& ctx) { ring_protocol_is_safe_and_live<4>(ctx, 4, 22); }),
	                  t::test("ring_7_stages_3_consumers_seed_23",
	                          [](t::Context& ctx) { ring_protocol_is_safe_and_live<7>(ctx, 3, 23); }),
	              });
}
