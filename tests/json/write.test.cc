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

using Reader = json::Reader<json::request_bounds>;

[[nodiscard]] auto make_reader() -> std::unique_ptr<Reader> {
	auto reader = Reader::make();
	engine::core::invariant(reader.has_value());
	return std::make_unique<Reader>(std::move(*reader));
}

template<json::Sink O>
auto emit_element(json::Elements<O>& elements, model::Model const& value) -> void;

template<json::Sink O>
auto emit_member(json::Members<O>& members, std::string const& name, model::Model const& value) -> void {
	auto const& held = value.value;
	if (std::holds_alternative<std::nullptr_t>(held)) {
		members.null(name);
	} else if (std::holds_alternative<bool>(held)) {
		members.boolean(name, std::get<bool>(held));
	} else if (std::holds_alternative<std::int64_t>(held)) {
		members.integer(name, std::get<std::int64_t>(held));
	} else if (std::holds_alternative<double>(held)) {
		members.real(name, std::get<double>(held));
	} else if (std::holds_alternative<std::string>(held)) {
		members.string(name, std::get<std::string>(held));
	} else if (std::holds_alternative<model::Elements>(held)) {
		members.array(name, [&held](json::Elements<O>& inner) {
			for (auto const& element : std::get<model::Elements>(held)) {
				emit_element(inner, element);
			}
		});
	} else {
		members.object(name, [&held](json::Members<O>& inner) {
			for (auto const& [key, member] : std::get<model::Members>(held)) {
				emit_member(inner, key, member);
			}
		});
	}
}

template<json::Sink O>
auto emit_element(json::Elements<O>& elements, model::Model const& value) -> void {
	auto const& held = value.value;
	if (std::holds_alternative<std::nullptr_t>(held)) {
		elements.null();
	} else if (std::holds_alternative<bool>(held)) {
		elements.boolean(std::get<bool>(held));
	} else if (std::holds_alternative<std::int64_t>(held)) {
		elements.integer(std::get<std::int64_t>(held));
	} else if (std::holds_alternative<double>(held)) {
		elements.real(std::get<double>(held));
	} else if (std::holds_alternative<std::string>(held)) {
		elements.string(std::get<std::string>(held));
	} else if (std::holds_alternative<model::Elements>(held)) {
		elements.array([&held](json::Elements<O>& inner) {
			for (auto const& element : std::get<model::Elements>(held)) {
				emit_element(inner, element);
			}
		});
	} else {
		elements.object([&held](json::Members<O>& inner) {
			for (auto const& [key, member] : std::get<model::Members>(held)) {
				emit_member(inner, key, member);
			}
		});
	}
}

/** The engine's writer, writing a model wrapped in a one-element array (the writer writes containers). */
[[nodiscard]] auto written(model::Model const& value) -> std::string {
	return json::encode([&value](auto& out) {
		using Out = std::remove_cvref_t<decltype(out)>;
		json::write_array(out, [&value](json::Elements<Out>& elements) { emit_element(elements, value); });
	});
}

/** Every generated value, written by the engine's writer, reads back as exactly itself. */
auto writes_read_back(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	auto rng = t::generator(seed);
	auto reader = make_reader();
	for (auto count = std::size_t{0}; count < documents; ++count) {
		auto const value = model::generate(rng, model::random_shape(rng));
		auto const text = written(value);
		auto const read = model::read_model(*reader, text);
		auto const expected = model::Model{.value = model::Elements{value}};
		if (!read || !model::same(expected, *read)) {
			ctx.fail(std::format("written value did not read back: {:?}", text));
			return;
		}
	}
}

/**
 * Every Unicode scalar value, alone in a string, is written so that it reads back as itself, and is escaped
 * exactly when JSON requires it: the quote, the backslash and the controls below U+0020, nothing else.
 */
auto every_scalar_round_trips(t::Context& ctx) -> void {
	auto reader = make_reader();
	auto constexpr batch = std::uint32_t{4096};
	for (auto first = std::uint32_t{0}; first <= 0x10FFFF; first += batch) {
		auto scalars = std::vector<char32_t>{};
		for (auto value = first; value < first + batch && value <= 0x10FFFF; ++value) {
			if (value < 0xD800 || value > 0xDFFF) {
				scalars.push_back(char32_t{value});
			}
		}
		auto texts = model::Elements{};
		for (auto const scalar : scalars) {
			texts.push_back(model::Model{.value = model::utf8(scalar)});
		}
		auto const text = written(model::Model{.value = texts});
		auto const read = model::read_model(*reader, text);
		if (!ctx.expect(read.has_value() && model::same(model::Model{.value = model::Elements{model::Model{.value = texts}}}, *read),
		                "scalar batch round-trips")) {
			return;
		}
		for (auto const scalar : scalars) {
			auto const alone = json::encode([scalar](auto& out) {
				using Out = std::remove_cvref_t<decltype(out)>;
				json::write_array(out, [scalar](json::Elements<Out>& elements) { elements.string(model::utf8(scalar)); });
			});
			auto const value = std::uint32_t{scalar};
			auto const must_escape = value < 0x20 || value == '"' || value == '\\';
			auto const literal = "[\"" + model::utf8(scalar) + "\"]";
			if (!ctx.expect_ne(alone == literal, must_escape)) {
				return;
			}
		}
	}
}

/** Every finite double is written as text that reads back as a real with exactly its bits. */
auto doubles_read_back_exactly(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	auto reader = make_reader();
	for (auto index = std::size_t{0}; index < count; ++index) {
		auto const value = model::random_finite(rng);
		auto const read = model::read_model(*reader, written(model::Model{.value = value}));
		if (!read || !model::same(model::Model{.value = model::Elements{model::Model{.value = value}}}, *read)) {
			ctx.fail(std::format("double {} did not read back", value));
			return;
		}
	}
}

/**
 * An append fits exactly when the bytes it writes fit what remains; one that does not fit writes nothing and says
 * how much it needed; one that fits writes what `encode` writes.
 */
auto appends_whole_or_not_at_all(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	for (auto index = std::size_t{0}; index < count; ++index) {
		auto const value = model::generate(rng, model::random_shape(rng));
		auto const whole = written(value);
		auto const prefix = model::random_text(rng, 4);
		auto buffer = json::Buffer{prefix.size() + rng() % (2 * whole.size() + 1)};
		buffer.put(prefix);
		auto const appended = buffer.append([&value](auto& out) {
			using Out = std::remove_cvref_t<decltype(out)>;
			json::write_array(out, [&value](json::Elements<Out>& elements) { emit_element(elements, value); });
		});
		auto const fits = whole.size() <= buffer.available() + (appended ? whole.size() : 0);
		if (!ctx.expect_eq(appended.has_value(), fits)) {
			return;
		}
		if (appended) {
			if (!ctx.expect_eq(buffer.text(), prefix + whole)) {
				return;
			}
		} else {
			if (!ctx.expect_eq(buffer.text(), prefix) ||
			    !ctx.expect(appended.error() == json::Overflow{.needed = whole.size(), .available = buffer.available()},
			                "overflow reports exact needed and available bytes")) {
				return;
			}
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "json.write",
	              {
	                  t::test("writes_read_back_seed_1", [](t::Context& ctx) { writes_read_back(ctx, 1, 5000); }),
	                  t::test("every_scalar_round_trips", every_scalar_round_trips),
	                  t::test("doubles_read_back_exactly_seed_2", [](t::Context& ctx) { doubles_read_back_exactly(ctx, 2, 200000); }),
	                  t::test("appends_whole_or_not_at_all_seed_3", [](t::Context& ctx) { appends_whole_or_not_at_all(ctx, 3, 5000); }),
	              });
}
