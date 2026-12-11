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

template<json::Sink O>
auto emit_into(auto& target, model::Model const& value, auto const&... prefix) -> void {
	engine::core::match(
	    value.value,
	    [&](std::same_as<std::nullptr_t> auto) { target.null(prefix...); },
	    [&](std::same_as<bool> auto b) { target.boolean(prefix..., b); },
	    [&](std::same_as<std::int64_t> auto n) { target.integer(prefix..., n); },
	    [&](std::same_as<double> auto d) { target.real(prefix..., d); },
	    [&](std::string const& s) { target.string(prefix..., s); },
	    [&](model::Elements const& elems) {
		    target.array(prefix..., [&](json::Elements<O>& inner) {
			    for (auto const& elem : elems) {
				    emit_into<O>(inner, elem);
			    }
		    });
	    },
	    [&](model::Members const& members) {
		    target.object(prefix..., [&](json::Members<O>& inner) {
			    for (auto const& [key, member] : members) {
				    emit_into<O>(inner, member, key);
			    }
		    });
	    });
}

[[nodiscard]] auto written(model::Model const& value) -> std::string {
	return json::encode([&value](auto& out) {
		using Out = std::remove_cvref_t<decltype(out)>;
		json::write_array(out, [&value](json::Elements<Out>& elements) { emit_into<Out>(elements, value); });
	});
}

auto writes_read_back(t::Context& ctx, std::uint64_t seed, std::size_t documents) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	for (auto i = std::size_t{0}; i < documents; ++i) {
		auto const value = model::generate(rng, model::random_shape(rng));
		auto const text = written(value);
		auto const read = model::read_model(*reader, text);
		if (!read || !model::same(model::array({value}), *read)) {
			ctx.fail(std::format("written value did not read back: {:?}", text));
			return;
		}
	}
}

auto every_scalar_round_trips(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	for (auto first = std::uint32_t{0}; first <= 0x10FFFFU; first += 4096U) {
		auto scalars = std::vector<char32_t>{};
		auto texts = model::Elements{};
		for (auto v = first; v < first + 4096U && v <= 0x10FFFFU; ++v) {
			if (v < 0xD800U || v > 0xDFFFU) {
				scalars.push_back(char32_t{v});
				texts.push_back(model::text(model::utf8(char32_t{v})));
			}
		}
		auto const read = model::read_model(*reader, written(model::array(texts)));
		if (!ctx.expect(read.has_value() && model::same(model::array({model::array(texts)}), *read), "scalar batch round-trips")) {
			return;
		}
		for (auto const scalar : scalars) {
			auto escaped = std::string{};
			json::put_string_body(escaped, model::utf8(scalar));
			auto const v = std::uint32_t{scalar};
			if (!ctx.expect_ne(escaped == model::utf8(scalar), v < 0x20U || v == '"' || v == '\\')) {
				return;
			}
		}
	}
}

auto doubles_read_back_exactly(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const v = model::random_finite(rng);
		auto const read = model::read_model(*reader, written(model::real(v)));
		if (!read || !model::same(model::array({model::real(v)}), *read)) {
			ctx.fail(std::format("double {} did not read back", v));
			return;
		}
	}
}

auto appends_whole_or_not_at_all(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const value = model::generate(rng, model::random_shape(rng));
		auto const whole = written(value);
		auto const prefix = model::random_text(rng, 4);
		auto buffer = json::Buffer{prefix.size() + (rng() % ((2 * whole.size()) + 1))};
		buffer.put(prefix);
		auto const appended = buffer.append([&value](auto& out) {
			using Out = std::remove_cvref_t<decltype(out)>;
			json::write_array(out, [&value](json::Elements<Out>& elements) { emit_into<Out>(elements, value); });
		});
		auto const fits = whole.size() <= buffer.available() + (appended ? whole.size() : 0);
		if (!ctx.expect_eq(appended.has_value(), fits)) {
			return;
		}
		if (appended ? !ctx.expect_eq(buffer.text(), prefix + whole)
		             : (!ctx.expect_eq(buffer.text(), prefix) ||
		                !ctx.expect(appended.error() == json::Overflow{.needed = whole.size(), .available = buffer.available()}, "overflow counts"))) {
			return;
		}
	}
}

auto nullable_and_dom_write(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto const encoded = json::encode([](auto& out) {
		json::write_object(out, [](auto& m) {
			m.nullable("a", std::optional<std::string>{"ok"});
			m.nullable("b", std::optional<std::string>{});
			m.nullable("c", std::optional<std::int64_t>{42});
			m.nullable("d", std::optional<std::int64_t>{});
		});
	});
	ctx.expect_eq(encoded, R"({"a":"ok","b":null,"c":42,"d":null})");
	if (auto const raw = json::parse_dom(*reader, R"({"n":1.500,"arr":[true,null,"hi\n"]})", json::RawNumber{}); ctx.expect(raw.has_value(), "raw DOM")) {
		ctx.expect_eq(json::encode_dom(*raw, json::DomFormat::Compact), R"({"n":1.500,"arr":[true,null,"hi\n"]})");
		ctx.expect_eq(json::encode_dom(*raw, json::DomFormat::Spaced), R"({"n": 1.500, "arr": [true, null, "hi\n"]})");
	}
	if (auto const norm = json::parse_dom(*reader, R"({"n":1.500,"k":7})", json::NormalizedNumber{}); ctx.expect(norm.has_value(), "normalized DOM")) {
		ctx.expect_eq(json::encode_dom(*norm, json::DomFormat::Compact), R"({"n":1.5,"k":7})");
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
	                  t::test("nullable_and_dom_write", nullable_and_dom_write),
	              });
}
