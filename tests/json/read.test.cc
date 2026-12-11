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

template<class Check>
auto sweep(std::uint64_t seed, std::size_t count, Check const& check) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		if (!check(rng, *reader)) {
			return;
		}
	}
}

auto round_trips(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto const value = model::generate(rng, model::random_shape(rng));
		auto const text = model::serialize(value, model::random_style(rng), rng);
		auto const read = model::read_model(reader, text);
		if (!read || !model::same(value, *read)) {
			ctx.fail(std::format("round trip failed for {:?}", text));
			return false;
		}
		return true;
	});
}

auto prefixes_fail(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto text = model::serialize(model::generate_container(rng, model::random_shape(rng)), model::random_style(rng), rng);
		text.erase(text.find_last_not_of(" \t\n\r") + 1);
		auto const view = std::string_view{text};
		for (auto len = std::size_t{0}; len < view.size(); ++len) {
			if (model::read_model(reader, view.substr(0, len)).has_value()) {
				ctx.fail(std::format("prefix {} of {:?} must fail", len, text));
				return false;
			}
		}
		return true;
	});
}

enum class Mutation : std::uint8_t { Flip, Insert, Erase, Truncate };

[[nodiscard]] auto mutate(std::string text, std::mt19937_64& rng) -> std::string {
	auto constexpr interesting = std::string_view{"{}[],:\"\\-+.0123456789eEtfnu \x7F\x80\xBF\xC0\xED\xF4\xFF"};
	for (auto count = 1 + (rng() % 4); count > 0; --count) {
		auto const at = text.empty() ? 0 : rng() % text.size();
		auto const byte = model::coin(rng) ? interesting[rng() % interesting.size()] : std::bit_cast<char>(static_cast<std::uint8_t>(rng()));
		switch (static_cast<Mutation>(rng() % 4)) {
		case Mutation::Flip: if (!text.empty()) { text[at] = byte; } break;
		case Mutation::Insert: text.insert(at, 1, byte); break;
		case Mutation::Erase: if (!text.empty()) { text.erase(at, 1); } break;
		case Mutation::Truncate: text.resize(at); break;
		}
	}
	return text;
}

auto mutations_fail_cleanly(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto const text = mutate(model::serialize(model::generate(rng, model::random_shape(rng)), model::random_style(rng), rng), rng);
		auto const read = model::read_model(reader, text);
		if (!read) {
			return ctx.expect(model::fault_of(read.error()).has_value(), "failed mutation carries a named ParseFault");
		}
		auto const again = model::read_model(reader, model::serialize(*read, model::compact_style, rng));
		return ctx.expect(again.has_value() && model::same(*read, *again), "accepted mutation round-trips identically");
	});
}

auto closers_of(model::Model const& value, std::size_t at, std::vector<std::size_t>& closers, std::mt19937_64& rng) -> std::size_t {
	auto const length = model::serialize(value, model::compact_style, rng).size();
	if (auto const elems = engine::core::alternative<model::Elements>(value.value)) {
		auto inner = at + 1;
		for (auto const& elem : *elems) {
			inner = closers_of(elem, inner, closers, rng) + 1;
		}
		closers.push_back(at + length - 1);
	} else if (auto const members = engine::core::alternative<model::Members>(value.value)) {
		auto inner = at + 1;
		for (auto const& [name, member] : *members) {
			auto key = std::string{};
			model::put_string(key, name, model::Spelling::Raw);
			inner = closers_of(member, inner + key.size() + 1, closers, rng) + 1;
		}
		closers.push_back(at + length - 1);
	}
	return at + length;
}

auto trailing_commas_refused(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto const value = model::generate_container(rng, model::random_shape(rng));
		auto broken = model::serialize(value, model::compact_style, rng);
		auto closers = std::vector<std::size_t>{};
		std::ignore = closers_of(value, 0, closers, rng);
		broken.insert(closers[rng() % closers.size()], ",");
		auto const read = model::read_model(reader, broken);
		if (read || model::fault_of(read.error()) != ParseFault::Malformed) {
			ctx.fail(std::format("trailing comma: {:?}", broken));
			return false;
		}
		return true;
	});
}

auto duplicate_names_refused(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto members = model::Members{};
		for (auto size = 1 + (rng() % 6); size > 0; --size) {
			members.emplace_back(model::random_text(rng, 3) + std::to_string(size), model::generate(rng, model::random_shape(rng)));
		}
		auto repeated = members[rng() % members.size()];
		repeated.second = model::generate(rng, model::random_shape(rng));
		members.insert(members.begin() + static_cast<std::ptrdiff_t>(rng() % (members.size() + 1)), std::move(repeated));
		auto const doc = model::coin(rng) ? model::array({model::object(std::move(members))}) : model::object(std::move(members));
		auto const read = model::read_model(reader, model::serialize(doc, model::random_style(rng), rng));
		return ctx.expect(!read.has_value() && model::fault_of(read.error()) == ParseFault::DuplicateKey, "duplicate member name refused");
	});
}

auto trailing_content_named(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	auto constexpr junk = std::array<std::string_view, 12>{"x", "1", "]", "}", "[", "{", "{}", "[1]", "\"", "\"s\"", "tru", ","};
	sweep(seed, documents, [&ctx, &junk](auto& rng, auto& reader) {
		auto const text = model::serialize(model::generate(rng, model::random_shape(rng)), model::random_style(rng), rng) + " " + std::string{junk[rng() % junk.size()]};
		auto const read = model::read_model(reader, text);
		if (read || model::fault_of(read.error()) != ParseFault::TrailingContent) {
			ctx.fail(std::format("not trailing content: {:?}", text));
			return false;
		}
		return true;
	});
}

auto strict_grammar(t::Context& ctx) -> void {
	auto constexpr refusals = std::array<std::pair<std::string_view, ParseFault>, 40>{{
	    {"", ParseFault::Empty},                  {"  ", ParseFault::Empty},
	    {"[1,]", ParseFault::Malformed},          {R"({"a":1,})", ParseFault::Malformed},
	    {"[1 2]", ParseFault::Malformed},         {"{a:1}", ParseFault::Malformed},
	    {"{\"a\" 1}", ParseFault::Malformed},     {"[Infinity]", ParseFault::Malformed},
	    {"[1/*c*/]", ParseFault::InvalidNumber},  {"[-Infinity]", ParseFault::InvalidNumber},
	    {"01", ParseFault::InvalidNumber},        {"[1.]", ParseFault::InvalidNumber},
	    {"[-]", ParseFault::InvalidNumber},       {"1e400", ParseFault::InvalidNumber},
	    {"[tru]", ParseFault::InvalidLiteral},    {"[fals]", ParseFault::InvalidLiteral},
	    {"1 2", ParseFault::TrailingContent},     {"{}}", ParseFault::TrailingContent},
	    {R"({"a":[]} x)", ParseFault::TrailingContent}, {"[] x", ParseFault::TrailingContent},
	    {"[1] 2", ParseFault::TrailingContent},   {R"({} ")", ParseFault::TrailingContent},
	    {R"({"a":"]"} ])", ParseFault::TrailingContent}, {R"({"a":"\"}"} [)", ParseFault::TrailingContent},
	    {R"({"a":"}")", ParseFault::Truncated},   {"[1", ParseFault::Truncated},
	    {"{\"a\":", ParseFault::Truncated},       {"\"abc", ParseFault::Truncated},
	    {"\"a\tb\"", ParseFault::ControlCharacter}, {R"("\x41")", ParseFault::InvalidString},
	    {R"("\u12G4")", ParseFault::InvalidString}, {R"("\uD800")", ParseFault::InvalidString},
	    {R"("\uDC00\uD800")", ParseFault::InvalidString}, {R"("\uD83D\n")", ParseFault::InvalidString},
	    {R"("\uD83D\u0041")", ParseFault::InvalidString}, {"\"\xC0\x80\"", ParseFault::InvalidUtf8},
	    {"\"\xED\xA0\x80\"", ParseFault::InvalidUtf8}, {"\"\xF4\x90\x80\x80\"", ParseFault::InvalidUtf8},
	    {R"({"a":1,"a":1})", ParseFault::DuplicateKey}, {R"({"\u0061":1,"a":2})", ParseFault::DuplicateKey},
	}};
	auto reader = model::make_reader();
	for (auto const& [text, fault] : refusals) {
		auto const read = model::read_model(*reader, text);
		ctx.expect(!read.has_value() && model::fault_of(read.error()) == fault, std::format("not refused as {}: {:?}", json::describe(fault), text));
	}
}

auto non_json_words_refused(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	for (auto const word : std::array<std::string_view, 9>{"NaN", "nan", "nul", "[nulL]", "True", "'a'", "// c\n1", ".5", "\x01"}) {
		ctx.expect(!model::read_model(*reader, word).has_value(), std::format("non-JSON word refused: {:?}", word));
	}
}

auto names_compare_unescaped(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const read = model::read_model(*reader, R"({"a":1,"A":2,"a ":3,"\u00e9":4,"é ":5})");
	if (ctx.expect(read.has_value(), "distinct escaped/unescaped names accepted")) {
		ctx.expect_eq(std::get<model::Members>(read->value).size(), std::size_t{5});
	}
}

auto accessors_match_kinds(t::Context& ctx) -> void {
	auto constexpr samples = std::array<std::pair<std::string_view, json::Kind>, 7>{{
	    {"null", json::Kind::Null},     {"true", json::Kind::Boolean}, {"-7", json::Kind::Integer},
	    {"2.5", json::Kind::Real},      {"\"s\"", json::Kind::String}, {"[1]", json::Kind::Array},
	    {"{\"k\":1}", json::Kind::Object},
	}};
	auto reader = model::make_reader();
	for (auto const& [text, kind] : samples) {
		auto const agrees = [&](auto read, json::Kind expected, bool succeeds) {
			auto const result = read(*reader->read_copy(text));
			ctx.expect(succeeds ? result.has_value()
			                    : (!result.has_value() && result.error() == json::ReadError{.cause = json::KindMismatch{.expected = expected, .found = kind}}),
			           "typed accessor matches kind contract");
		};
		ctx.expect_eq(reader->read_copy(text)->kind().value_or(json::Kind::Null), kind);
		agrees([](auto v) { return v.as_null(); }, json::Kind::Null, kind == json::Kind::Null);
		agrees([](auto v) { return v.as_boolean(); }, json::Kind::Boolean, kind == json::Kind::Boolean);
		agrees([](auto v) { return v.as_integer(); }, json::Kind::Integer, kind == json::Kind::Integer);
		agrees([](auto v) { return v.as_real(); }, json::Kind::Real, kind == json::Kind::Real || kind == json::Kind::Integer);
		agrees([](auto v) { return v.as_string(); }, json::Kind::String, kind == json::Kind::String);
		agrees([](auto v) { return v.as_array(); }, json::Kind::Array, kind == json::Kind::Array);
		agrees([](auto v) { return v.as_object(); }, json::Kind::Object, kind == json::Kind::Object);
	}
}

auto integers_read_as_reals_exactly(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	sweep(seed, count, [&ctx](auto& rng, auto& reader) {
		auto const integer = std::bit_cast<std::int64_t>(rng()) / static_cast<std::int64_t>(std::uint64_t{1} << (rng() % 63));
		auto const real = reader.read_copy(std::to_string(integer))->as_real();
		auto const mag = integer == std::numeric_limits<std::int64_t>::min() ? std::uint64_t{1} << 63U : static_cast<std::uint64_t>(integer < 0 ? -integer : integer);
		auto const exact = mag == 0 || std::bit_width(mag >> static_cast<unsigned>(std::countr_zero(mag))) <= 53;
		return ctx.expect_eq(real.has_value(), exact) && (!exact || ctx.expect_eq(*real, static_cast<double>(integer)));
	});
}

auto members_found_by_name(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto members = model::Members{};
		for (auto size = rng() % 8; size > 0; --size) {
			auto name = model::random_text(rng, 3);
			if (!std::ranges::contains(members, name, &std::pair<std::string, model::Model>::first)) {
				members.emplace_back(std::move(name), model::generate(rng, model::random_shape(rng)));
			}
		}
		auto const text = model::serialize(model::object(members), model::random_style(rng), rng);
		auto order = members;
		std::ranges::shuffle(order, rng);
		auto object = reader.read_copy(text)->as_object();
		for (auto const& [name, value] : order) {
			auto found = object->member(name);
			auto const read = found ? model::model_of(std::move(*found)) : std::unexpected(found.error());
			if (!read || !model::same(value, *read)) {
				ctx.fail(std::format("lookup of {:?} failed", name));
				return false;
			}
		}
		auto absent = model::random_text(rng, 3);
		while (std::ranges::contains(members, absent, &std::pair<std::string, model::Model>::first)) {
			absent += '\x01';
		}
		auto const missing = object->member(absent);
		return ctx.expect(!missing.has_value() && missing.error() == json::ReadError{.cause = json::MissingMember{.name = absent}}, "absent member names itself");
	});
}

auto array_sizes_count_elements(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto const elems = model::random_vec(rng, 11, [&] { return model::generate(rng, model::random_shape(rng)); });
		auto array = reader.read_copy(model::serialize(model::array(elems), model::random_style(rng), rng))->as_array();
		return ctx.expect_eq(array->size(), engine::core::Result<std::size_t, json::ReadError>{elems.size()});
	});
}

auto in_place_reads_agree(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	sweep(seed, documents, [&ctx](auto& rng, auto& reader) {
		auto const value = model::generate(rng, model::random_shape(rng));
		auto storage = model::serialize(value, model::random_style(rng), rng);
		auto const length = storage.size();
		for (auto pad = std::size_t{0}; pad < json::padding; ++pad) {
			storage.push_back("]}\"0 x"[rng() % 6]);
		}
		auto root = reader.read(json::PaddedView::over(storage, length));
		auto const read = model::model_of(std::move(*root));
		return ctx.expect(read.has_value() && model::same(value, *read) && reader.finish().has_value(), "in-place padded read matches");
	});
}

auto path_helpers_and_model_accessors(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const doc = std::string_view{R"({"choices":[{"delta":{"content":"hi","ok":true,"n":7,"x":1.5}}],"usage":null})"};
	auto const has_eq = [](auto const& res, auto const& want) { return res.has_value() && *res == want; };
	if (auto root = reader->read_copy(doc); ctx.expect(root.has_value(), "root parses")) {
		if (auto obj = root->as_object(); ctx.expect(obj.has_value(), "root is object")) {
			ctx.expect(has_eq(json::string_at(*obj, {"choices", std::size_t{0}, "delta", "content"}), std::optional<std::string>{"hi"}), "string_at");
			ctx.expect(has_eq(json::boolean_at(*obj, {"choices", std::size_t{0}, "delta", "ok"}), std::optional<bool>{true}), "boolean_at");
			ctx.expect(has_eq(json::integer_at(*obj, {"choices", std::size_t{0}, "delta", "n"}), std::optional<std::int64_t>{7}), "integer_at");
			ctx.expect(has_eq(json::real_at(*obj, {"choices", std::size_t{0}, "delta", "x"}), std::optional<double>{1.5}), "real_at");
			ctx.expect(has_eq(json::string_at(*obj, {"usage", "prompt_tokens"}), std::optional<std::string>{}), "null intermediate");
			ctx.expect(has_eq(json::string_at(*obj, {"choices", std::size_t{9}, "delta", "content"}), std::optional<std::string>{}), "oob index");
			ctx.expect(has_eq(json::kind_at(*obj, {"usage"}), std::optional<json::Kind>{json::Kind::Null}), "kind_at");
		}
	}
	if (auto const m = model::read_model(*reader, doc); ctx.expect(m.has_value(), "model reads")) {
		ctx.expect_eq(m->string_at({"choices", std::size_t{0}, "delta", "content"}), std::optional<std::string_view>{"hi"});
		ctx.expect_eq(m->bool_at({"choices", std::size_t{0}, "delta", "ok"}), std::optional<bool>{true});
		ctx.expect_eq(m->int_at({"choices", std::size_t{0}, "delta", "n"}), std::optional<std::int64_t>{7});
		ctx.expect_eq(m->real_at({"choices", std::size_t{0}, "delta", "x"}), std::optional<double>{1.5});
		ctx.expect(m->array_at("choices").has_value() && m->object_at({"choices", std::size_t{0}, "delta"}).has_value(), "array_at/object_at");
		ctx.expect(m->is_null_at({"usage"}) && !m->string_at({"choices", std::size_t{9}}).has_value(), "null and missing paths");
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "json.read",
	              {
	                  t::test("round_trips_seed_1", [](t::Context& ctx) { round_trips(ctx, 1, 4000); }),
	                  t::test("round_trips_seed_2", [](t::Context& ctx) { round_trips(ctx, 2, 4000); }),
	                  t::test("prefixes_fail_seed_3", [](t::Context& ctx) { prefixes_fail(ctx, 3, 100); }),
	                  t::test("prefixes_fail_seed_13", [](t::Context& ctx) { prefixes_fail(ctx, 13, 100); }),
	                  t::test("prefixes_fail_seed_14", [](t::Context& ctx) { prefixes_fail(ctx, 14, 100); }),
	                  t::test("mutations_fail_cleanly_seed_4", [](t::Context& ctx) { mutations_fail_cleanly(ctx, 4, 20000); }),
	                  t::test("mutations_fail_cleanly_seed_5", [](t::Context& ctx) { mutations_fail_cleanly(ctx, 5, 20000); }),
	                  t::test("trailing_commas_refused_seed_6", [](t::Context& ctx) { trailing_commas_refused(ctx, 6, 2000); }),
	                  t::test("duplicate_names_refused_seed_7", [](t::Context& ctx) { duplicate_names_refused(ctx, 7, 2000); }),
	                  t::test("strict_grammar", strict_grammar),
	                  t::test("trailing_content_named_seed_12", [](t::Context& ctx) { trailing_content_named(ctx, 12, 20000); }),
	                  t::test("non_json_words_refused", non_json_words_refused),
	                  t::test("names_compare_unescaped", names_compare_unescaped),
	                  t::test("accessors_match_kinds", accessors_match_kinds),
	                  t::test("integers_read_as_reals_exactly_seed_8", [](t::Context& ctx) { integers_read_as_reals_exactly(ctx, 8, 100000); }),
	                  t::test("members_found_by_name_seed_9", [](t::Context& ctx) { members_found_by_name(ctx, 9, 2000); }),
	                  t::test("array_sizes_count_elements_seed_10", [](t::Context& ctx) { array_sizes_count_elements(ctx, 10, 2000); }),
	                  t::test("in_place_reads_agree_seed_11", [](t::Context& ctx) { in_place_reads_agree(ctx, 11, 2000); }),
	                  t::test("path_helpers_and_model_accessors", path_helpers_and_model_accessors),
	              });
}
