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

template<json::Bounds B>
[[nodiscard]] auto make_reader() -> std::unique_ptr<json::Reader<B>> {
	auto reader = json::Reader<B>::make();
	engine::core::invariant(reader.has_value());
	return std::make_unique<json::Reader<B>>(std::move(*reader));
}

/** Bounds small enough that generated documents cross every one of them often. */
auto constexpr small = json::Bounds{.document_bytes = 160, .depth = 3, .string_bytes = 6, .members = 4, .number_chars = 8};

/**
 * Under small bounds, a generated document reads whole exactly when it is within every bound; past one bound it
 * fails with that bound's fault; past several, with one of theirs. The oracle measures the model, not the text the
 * reader saw.
 */
auto bounds_decide_reads(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	auto rng = t::generator(seed);
	auto reader = make_reader<small>();
	auto exceeded_each = std::array<std::size_t, 5>{};
	for (auto count = std::size_t{0}; count < documents; ++count) {
		auto const shape = model::Shape{.depth = rng() % 5, .width = 1 + rng() % 6, .text = rng() % 8};
		auto const value = model::generate(rng, shape);
		auto const style = model::Style{
		    .spelling = (rng() % 2) == 0 ? model::Spelling::Raw : model::Spelling::Escaped,
		    .spacing = (rng() % 2) == 0 ? model::Spacing::Compact : model::Spacing::Random,
		};
		auto const text = model::serialize(value, style, rng);
		auto const measured = model::measure(value);
		auto exceeded = std::vector<ParseFault>{};
		auto const note = [&](bool past, ParseFault fault, std::size_t index) {
			if (past) {
				exceeded.push_back(fault);
				++exceeded_each[index];
			}
		};
		note(text.size() > small.document_bytes, ParseFault::TooLarge, 0);
		note(measured.depth > small.depth, ParseFault::TooDeep, 1);
		note(measured.string_bytes > small.string_bytes, ParseFault::StringTooLong, 2);
		note(measured.members > small.members, ParseFault::TooManyMembers, 3);
		note(measured.number_chars > small.number_chars, ParseFault::NumberTooLong, 4);
		auto const read = model::read_model(*reader, text);
		if (exceeded.empty()) {
			if (!read || !model::same(value, *read)) {
				ctx.fail(std::format("within bounds but not read back: {:?}", text));
				return;
			}
			continue;
		}
		auto const fault = read ? std::nullopt : model::fault_of(read.error());
		if (!fault || std::ranges::find(exceeded, *fault) == exceeded.end()) {
			ctx.fail(std::format("past {} bounds but read gave {}: {:?}", exceeded.size(), fault ? json::describe(*fault) : "success", text));
			return;
		}
	}
	// The search is only evidence if it crossed every bound.
	for (auto const times : exceeded_each) {
		ctx.expect_gt(times, std::size_t{0});
	}
}

auto constexpr bounds = json::request_bounds;

[[nodiscard]] auto reads_whole(json::Reader<bounds>& reader, std::string_view text) -> bool {
	return model::read_model(reader, text).has_value();
}

[[nodiscard]] auto fails_with(json::Reader<bounds>& reader, std::string_view text, ParseFault fault) -> bool {
	auto const read = model::read_model(reader, text);
	return !read && model::fault_of(read.error()) == fault;
}

auto document_bound(t::Context& ctx) -> void {
	auto reader = make_reader<bounds>();
	auto const padded = [](std::size_t length) { return "[" + std::string(length - 2, ' ') + "]"; };
	ctx.expect(reads_whole(*reader, padded(bounds.document_bytes)), "document at byte bound reads");
	ctx.expect(fails_with(*reader, padded(bounds.document_bytes + 1), ParseFault::TooLarge), "document past byte bound is TooLarge");
}

auto depth_bound(t::Context& ctx) -> void {
	auto reader = make_reader<bounds>();
	auto const nested = [](std::size_t depth, std::string_view open, std::string_view close) {
		auto text = std::string{};
		for (auto level = std::size_t{0}; level < depth; ++level) {
			text += open;
		}
		text += '0';
		for (auto level = std::size_t{0}; level < depth; ++level) {
			text += close;
		}
		return text;
	};
	ctx.expect(reads_whole(*reader, nested(bounds.depth, "[", "]")), "array at depth bound reads");
	ctx.expect(fails_with(*reader, nested(bounds.depth + 1, "[", "]"), ParseFault::TooDeep), "array past depth bound is TooDeep");
	ctx.expect(reads_whole(*reader, nested(bounds.depth, "{\"k\":", "}")), "object at depth bound reads");
	ctx.expect(fails_with(*reader, nested(bounds.depth + 1, "{\"k\":", "}"), ParseFault::TooDeep), "object past depth bound is TooDeep");
}

auto string_bound(t::Context& ctx) -> void {
	auto reader = make_reader<bounds>();
	auto const quoted = [](std::size_t length) { return "\"" + std::string(length, 'x') + "\""; };
	// An escape is counted by the bytes it unescapes to, not by its spelling.
	auto const escaped = [](std::size_t length) {
		auto text = std::string{"[\""};
		for (auto index = std::size_t{0}; index < length / 2; ++index) {
			text += "\\u00e9";
		}
		return text + "\"]";
	};
	auto const named = [](std::size_t length) { return "{\"" + std::string(length, 'n') + "\":1}"; };
	ctx.expect(reads_whole(*reader, quoted(bounds.string_bytes)), "string at byte bound reads");
	ctx.expect(fails_with(*reader, quoted(bounds.string_bytes + 1), ParseFault::StringTooLong), "string past bound is StringTooLong");
	ctx.expect(reads_whole(*reader, escaped(bounds.string_bytes)), "escaped string at byte bound reads");
	ctx.expect(fails_with(*reader, escaped(bounds.string_bytes + 2), ParseFault::StringTooLong),
	           "escaped string past bound is StringTooLong");
	ctx.expect(reads_whole(*reader, named(bounds.string_bytes)), "key at byte bound reads");
	ctx.expect(fails_with(*reader, named(bounds.string_bytes + 1), ParseFault::StringTooLong), "key past bound is StringTooLong");
}

auto member_bound(t::Context& ctx) -> void {
	auto reader = make_reader<bounds>();
	auto const array = [](std::size_t count) {
		auto text = std::string{"["};
		for (auto index = std::size_t{0}; index < count; ++index) {
			text += index == 0 ? "0" : ",0";
		}
		return text + "]";
	};
	auto const object = [](std::size_t count) {
		auto text = std::string{"{"};
		for (auto index = std::size_t{0}; index < count; ++index) {
			text += std::format("{}\"k{}\":0", index == 0 ? "" : ",", index);
		}
		return text + "}";
	};
	auto const counted = [&reader](std::string const& text) { return reader->read_copy(text)->as_array()->size(); };
	auto const over = counted(array(bounds.members + 1));
	ctx.expect(reads_whole(*reader, array(bounds.members)), "array at member bound reads");
	ctx.expect(fails_with(*reader, array(bounds.members + 1), ParseFault::TooManyMembers), "array past bound is TooManyMembers");
	ctx.expect(reads_whole(*reader, object(bounds.members)), "object at member bound reads");
	ctx.expect(fails_with(*reader, object(bounds.members + 1), ParseFault::TooManyMembers), "object past bound is TooManyMembers");
	ctx.expect_eq(counted(array(bounds.members)).value_or(0), bounds.members);
	ctx.expect(!over.has_value() && model::fault_of(over.error()) == ParseFault::TooManyMembers, "array::size enforces member bound");
}

auto number_bound(t::Context& ctx) -> void {
	auto reader = make_reader<bounds>();
	auto const integer = [](std::size_t length) { return "[1" + std::string(length - 1, '0') + "]"; };
	auto const fraction = [](std::size_t length) { return "[0." + std::string(length - 2, '5') + "]"; };
	ctx.expect(reads_whole(*reader, integer(bounds.number_chars)), "integer at literal bound reads");
	ctx.expect(fails_with(*reader, integer(bounds.number_chars + 1), ParseFault::NumberTooLong),
	           "integer past literal bound is NumberTooLong");
	ctx.expect(reads_whole(*reader, fraction(bounds.number_chars)), "fraction at literal bound reads");
	ctx.expect(fails_with(*reader, fraction(bounds.number_chars + 1), ParseFault::NumberTooLong),
	           "fraction past literal bound is NumberTooLong");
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
