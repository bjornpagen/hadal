// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.handle;
import engine.testing;

namespace {

namespace t = engine::testing;

struct ProbeHandle {
	std::uint64_t bits;
	[[nodiscard]] constexpr auto operator==(ProbeHandle const&) const -> bool = default;
};

static_assert(engine::handle::Handle<ProbeHandle> && !engine::handle::Handle<std::uint64_t>);

struct Model {
	std::map<std::uint64_t, int> live;
	std::set<std::uint64_t> dead;
	std::size_t capacity;
	std::size_t retired;
};

template<class Table>
[[nodiscard]] auto handles_match(Table const& table, Model const& model) -> bool {
	auto listed = std::vector<std::uint64_t>{};
	for (auto const handle : table.handles()) { listed.push_back(handle.bits); }
	auto const live = model.live | std::views::keys | std::ranges::to<std::set>();
	auto const indices =
	    listed | std::views::transform([](std::uint64_t bits) { return Table::index(ProbeHandle{bits}); }) | std::ranges::to<std::vector>();
	return listed.size() == live.size() && std::ranges::to<std::set>(listed) == live && std::ranges::is_sorted(indices) &&
	       std::ranges::all_of(indices, [&](std::size_t slot) { return slot < model.capacity; }) &&
	       std::ranges::adjacent_find(indices) == indices.end();
}

template<std::size_t Capacity, std::uint8_t GenerationBits>
auto agrees_with_model(t::Context& ctx, std::uint64_t seed, std::size_t steps) -> void {
	using Table = engine::handle::Table<int, ProbeHandle, Capacity, GenerationBits>;
	auto table = std::make_unique<Table>();
	auto model = Model{.live = {}, .dead = {}, .capacity = Capacity, .retired = 0};
	auto rng = t::generator(seed);
	for (auto step = std::size_t{0}; step < steps; ++step) {
		auto const choice = rng() % 3;
		if (choice == 0) {
			auto const value = static_cast<int>(rng() % 1000);
			auto const handle = table->insert(value);
			if (!ctx.expect_eq(handle.has_value(), model.live.size() + model.retired < model.capacity)) { return; }
			if (handle) {
				if (!ctx.expect(!model.live.contains(handle->bits) && !model.dead.contains(handle->bits), "fresh handle")) { return; }
				model.live.emplace(handle->bits, value);
			}
		} else if (choice == 1 && !model.live.empty()) {
			auto const victim = std::next(model.live.begin(), static_cast<std::ptrdiff_t>(rng() % model.live.size()));
			auto const bits = victim->first;
			table->release(ProbeHandle{bits});
			model.live.erase(victim);
			model.dead.insert(bits);
			model.retired += (bits >> Table::index_bits) == Table::generation_limit ? 1 : 0;
		} else if (!model.dead.empty()) {
			auto const stale = std::next(model.dead.begin(), static_cast<std::ptrdiff_t>(rng() % model.dead.size()));
			if (!ctx.expect(!table->try_get(ProbeHandle{*stale}).has_value(), "dead handle stays dead")) { return; }
		}
		for (auto const& [bits, value] : model.live) {
			auto const found = std::as_const(*table).try_get(ProbeHandle{bits});
			if (!ctx.expect(found.has_value() && *found == value, "live handle resolves to value")) { return; }
		}
		if (!ctx.expect(table->live_count() == model.live.size() && table->retired_count() == model.retired &&
		                    handles_match(*table, model),
		                "table counts and handles match model")) {
			return;
		}
	}
}

auto exhausted_slot_retires(t::Context& ctx) -> void {
	auto table = engine::handle::Table<int, ProbeHandle, 1, 2>{};
	auto handles = std::vector<ProbeHandle>{};
	while (auto const h = table.insert(7)) {
		handles.push_back(*h);
		table.release(*h);
	}
	ctx.expect(handles.size() == 3 && std::ranges::none_of(handles, [&](ProbeHandle h) { return table.try_get(h).has_value(); }) &&
	               table.retired_count() == 1 && !table.insert(8).has_value(),
	           "exhausted slot retires cleanly");
}

auto refilled_slot_keeps_index(t::Context& ctx) -> void {
	using Table = engine::handle::Table<int, ProbeHandle, 4, engine::handle::generation_bits_for(4)>;
	for (auto victim = std::size_t{0}; victim < 4; ++victim) {
		auto table = Table{};
		auto handles = std::vector<ProbeHandle>{};
		while (auto const h = table.insert(0)) { handles.push_back(*h); }
		table.release(handles[victim]);
		auto const refilled = table.insert(1);
		ctx.expect(refilled && *refilled != handles[victim] && Table::index(*refilled) == Table::index(handles[victim]),
		           "refilled slot keeps index with new generation");
	}
}

auto forged_index_past_capacity_rejected(t::Context& ctx) -> void {
	auto table = engine::handle::Table<int, ProbeHandle, 3, 8>{};
	std::ignore = table.insert(1);
	std::ignore = table.insert(2);
	std::ignore = table.insert(3);
	ctx.expect(!table.try_get(ProbeHandle{(std::uint64_t{1} << std::uint64_t{2}) | std::uint64_t{3}}).has_value(),
	           "forged out-of-range index returns nullopt");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "handle",
	              {
	                  t::test("full_width_table_agrees_with_model_seed_1", [](t::Context& ctx) { agrees_with_model<5, 40>(ctx, 1, 20000); }),
	                  t::test("three_bit_generation_table_agrees_with_model_seed_2", [](t::Context& ctx) { agrees_with_model<4, 3>(ctx, 2, 20000); }),
	                  t::test("two_bit_generation_table_agrees_through_retirement_seed_3", [](t::Context& ctx) { agrees_with_model<8, 2>(ctx, 3, 5000); }),
	                  t::test("power_of_two_table_agrees_with_model_seed_4", [](t::Context& ctx) { agrees_with_model<16, 4>(ctx, 4, 20000); }),
	                  t::test("exhausted_slot_retires", exhausted_slot_retires),
	                  t::test("refilled_slot_keeps_index", refilled_slot_keeps_index),
	                  t::test("forged_index_past_capacity_rejected", forged_index_past_capacity_rejected),
	              });
}
