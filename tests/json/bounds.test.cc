// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.json_model;
import engine.testing;

namespace {

namespace json = engine::json;
namespace model = engine::json_model;
namespace t = engine::testing;
using json::ParseFault;

constexpr auto small = json::Bounds{.document_bytes = 160, .depth = 3, .string_bytes = 6, .members = 4, .number_chars = 8};
constexpr auto bounds = json::request_bounds;

auto bounds_decide_reads(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader_with<small>();
	auto exceeded_each = std::array<std::size_t, 5>{};
	for (auto count = std::size_t{0}; count < documents; ++count) {
		auto const value = model::generate(rng, {.depth = rng() % 5, .width = 1 + (rng() % 6), .text = rng() % 8});
		auto const text = model::serialize(value, model::random_style(rng), rng);
		auto const m = model::measure(value);
		auto exceeded = std::vector<ParseFault>{};
		auto const checks = std::array{
		    std::pair{text.size() > small.document_bytes, ParseFault::TooLarge},
		    std::pair{m.depth > small.depth, ParseFault::TooDeep},
		    std::pair{m.string_bytes > small.string_bytes, ParseFault::StringTooLong},
		    std::pair{m.members > small.members, ParseFault::TooManyMembers},
		    std::pair{m.number_chars > small.number_chars, ParseFault::NumberTooLong},
		};
		for (auto const [idx, entry] : std::views::enumerate(checks)) {
			if (entry.first) {
				exceeded.push_back(entry.second);
				++exceeded_each[engine::core::narrow<std::size_t>(idx)];
			}
		}
		auto const read = model::read_model(*reader, text);
		if (exceeded.empty()) {
			if (!read || !model::same(value, *read)) {
				ctx.fail(std::format("within bounds but not read back: {:?}", text));
				return;
			}
		} else if (auto const fault = read ? std::nullopt : model::fault_of(read.error()); !fault || !std::ranges::contains(exceeded, *fault)) {
			ctx.fail(std::format("past {} bounds but read gave {}: {:?}", exceeded.size(), fault ? json::describe(*fault) : "success", text));
			return;
		}
	}
	for (auto const times : exceeded_each) {
		ctx.expect_gt(times, std::size_t{0});
	}
}

auto check_edge(t::Context& ctx, json::Reader<bounds>& reader, std::string_view ok_text, std::string_view over_text, ParseFault fault) -> void {
	auto const over = model::read_model(reader, over_text);
	ctx.expect(model::read_model(reader, ok_text).has_value(), "at bound reads");
	ctx.expect(!over && model::fault_of(over.error()) == fault, "past bound names fault");
}

auto document_bound(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const padded = [](std::size_t n) { return "[" + std::string(n - 2, ' ') + "]"; };
	check_edge(ctx, *reader, padded(bounds.document_bytes), padded(bounds.document_bytes + 1), ParseFault::TooLarge);
}

auto depth_bound(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const nested = [](std::size_t d, std::string_view open, std::string_view close) {
		auto s = std::string{};
		for (auto i = std::size_t{0}; i < d; ++i) {
			s += open;
		}
		s += '0';
		for (auto i = std::size_t{0}; i < d; ++i) {
			s += close;
		}
		return s;
	};
	check_edge(ctx, *reader, nested(bounds.depth, "[", "]"), nested(bounds.depth + 1, "[", "]"), ParseFault::TooDeep);
	check_edge(ctx, *reader, nested(bounds.depth, "{\"k\":", "}"), nested(bounds.depth + 1, "{\"k\":", "}"), ParseFault::TooDeep);
}

auto string_bound(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const escaped = [](std::size_t n) {
		auto s = std::string{"[\""};
		for (auto i = std::size_t{0}; i < n / 2; ++i) {
			s += "\\u00e9";
		}
		return s + "\"]";
	};
	check_edge(ctx, *reader, "\"" + std::string(bounds.string_bytes, 'x') + "\"", "\"" + std::string(bounds.string_bytes + 1, 'x') + "\"", ParseFault::StringTooLong);
	check_edge(ctx, *reader, escaped(bounds.string_bytes), escaped(bounds.string_bytes + 2), ParseFault::StringTooLong);
	check_edge(ctx, *reader, "{\"" + std::string(bounds.string_bytes, 'n') + "\":1}", "{\"" + std::string(bounds.string_bytes + 1, 'n') + "\":1}", ParseFault::StringTooLong);
}

auto member_bound(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const array = [](std::size_t n) {
		auto s = std::string{"["};
		for (auto i = std::size_t{0}; i < n; ++i) {
			s += i == 0 ? "0" : ",0";
		}
		return s + "]";
	};
	auto const object = [](std::size_t n) {
		auto s = std::string{"{"};
		for (auto i = std::size_t{0}; i < n; ++i) {
			s += std::format("{}\"k{}\":0", i == 0 ? "" : ",", i);
		}
		return s + "}";
	};
	check_edge(ctx, *reader, array(bounds.members), array(bounds.members + 1), ParseFault::TooManyMembers);
	check_edge(ctx, *reader, object(bounds.members), object(bounds.members + 1), ParseFault::TooManyMembers);
	auto const counted = [&reader](std::string const& text) { return reader->read_copy(text)->as_array()->size(); };
	auto const over = counted(array(bounds.members + 1));
	ctx.expect_eq(counted(array(bounds.members)).value_or(0), bounds.members);
	ctx.expect(!over.has_value() && model::fault_of(over.error()) == ParseFault::TooManyMembers, "array::size enforces member bound");
}

auto number_bound(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	check_edge(ctx, *reader, "[1" + std::string(bounds.number_chars - 1, '0') + "]", "[1" + std::string(bounds.number_chars, '0') + "]", ParseFault::NumberTooLong);
	check_edge(ctx, *reader, "[0." + std::string(bounds.number_chars - 2, '5') + "]", "[0." + std::string(bounds.number_chars - 1, '5') + "]", ParseFault::NumberTooLong);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "json.bounds",
	              {
	                  t::test("bounds_decide_reads_seed_1", [](t::Context& ctx) { bounds_decide_reads(ctx, 1, 30000); }),
	                  t::test("bounds_decide_reads_seed_2", [](t::Context& ctx) { bounds_decide_reads(ctx, 2, 30000); }),
	                  t::test("document_bound", document_bound),
	                  t::test("depth_bound", depth_bound),
	                  t::test("string_bound", string_bound),
	                  t::test("member_bound", member_bound),
	                  t::test("number_bound", number_bound),
	              });
}
