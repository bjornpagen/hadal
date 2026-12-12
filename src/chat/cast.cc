// SPDX-License-Identifier: AGPL-3.0-only
export module engine.chat:cast;

import std;
import engine.core;
import engine.json;
import :dumps;

namespace engine::chat {

export enum class Cast : std::uint8_t { Integer, Number, Boolean, Null, Object, Array };

inline constexpr auto cast_names = core::EnumMap<Cast, 6>{{{
    {"integer", Cast::Integer}, {"number", Cast::Number}, {"boolean", Cast::Boolean},
    {"null", Cast::Null},       {"object", Cast::Object}, {"array", Cast::Array},
}}};
static_assert(cast_names.valid_unique());

export [[nodiscard]] constexpr auto cast_named(std::string_view name) -> std::optional<Cast> { return cast_names.parse(name); }

/** Collects casts in the response template's trial order: `type`, then `anyOf`/`oneOf`, then `nullable` -> `Null`. */
auto add_casts(std::vector<Cast>& casts, json::DomValue const& schema) -> void {
	auto const object = core::alternative<json::DomObject>(schema.held);
	if (!object) {
		return;
	}
	auto const add_named = [&casts](json::DomValue const& name) {
		if (auto const text = core::alternative<std::string>(name.held)) {
			if (auto const cast = cast_named(*text)) {
				casts.push_back(*cast);
			}
		}
	};
	if (auto const declared = object->find("type")) {
		if (auto const list = core::alternative<json::DomArray>(declared->held)) {
			std::ranges::for_each(*list, add_named);
		} else {
			add_named(*declared);
		}
	}
	for (auto const union_name : {std::string_view{"anyOf"}, std::string_view{"oneOf"}}) {
		if (auto const choices = object->find(union_name)) {
			if (auto const list = core::alternative<json::DomArray>(choices->held)) {
				for (auto const& choice : *list) {
					add_casts(casts, choice);
				}
			}
		}
	}
	if (auto const nullable = object->find("nullable"); nullable && truthy(*nullable) && !std::ranges::contains(casts, Cast::Null)) {
		casts.push_back(Cast::Null);
	}
}

/** Tool schemas keep exact decimal spellings for the grammar, but must also be readable by the reply template. */
export [[nodiscard]] auto tool_number(std::string_view literal, std::size_t max_chars) -> core::Result<std::string, json::ParseError> {
	return PythonNumber{}(literal, max_chars).transform([literal](auto const&) { return std::string{literal}; });
}

/** Numeric nullable values require Python-normalized numbers. Tool grammars require nullable to be a boolean. */
export [[nodiscard]] auto casts_of(json::DomValue const& schema) -> std::vector<Cast> {
	auto casts = std::vector<Cast>{};
	add_casts(casts, schema);
	return casts;
}

export struct ParameterCasts {
	std::string name;
	std::vector<Cast> casts;
	[[nodiscard]] auto operator==(ParameterCasts const&) const -> bool = default;
};

export template<json::Bounds B>
[[nodiscard]] auto parameter_casts(json::Reader<B>& reader, std::string_view schema)
    -> core::Result<std::vector<ParameterCasts>, json::ReadError> {
	return load(reader, schema).transform([](json::DomValue const& loaded) {
		auto out = std::vector<ParameterCasts>{};
		auto const root = core::alternative<json::DomObject>(loaded.held);
		auto const props_val = root ? root->find("properties") : std::nullopt;
		auto const props = props_val ? core::alternative<json::DomObject>(props_val->held) : std::nullopt;
		if (!props) {
			return out;
		}
		for (auto const& property : props->members) {
			// A declared string has no cast, but the grammar still guarantees its key is unique.
			out.push_back(ParameterCasts{.name = property.name, .casts = casts_of(property.value)});
		}
		return out;
	});
}

/** First code point of each run of ten Unicode decimal digits past ASCII (Unicode 15.1, matching Python). */
inline constexpr auto decimal_zeros = std::to_array<char32_t>({
    0x660,   0x6f0,   0x7c0,   0x966,   0x9e6,   0xa66,   0xae6,   0xb66,   0xbe6,   0xc66,   0xce6,   0xd66,   0xde6,   0xe50,
    0xed0,   0xf20,   0x1040,  0x1090,  0x17e0,  0x1810,  0x1946,  0x19d0,  0x1a80,  0x1a90,  0x1b50,  0x1bb0,  0x1c40,  0x1c50,
    0xa620,  0xa8d0,  0xa900,  0xa9d0,  0xa9f0,  0xaa50,  0xabf0,  0xff10,  0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0,
    0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0,
});
static_assert(std::ranges::is_sorted(decimal_zeros));
static_assert(std::ranges::adjacent_find(decimal_zeros, [](char32_t a, char32_t b) { return b - a < 10; }) == decimal_zeros.end());

enum class Sign : std::uint8_t { Positive, Negative };

struct NumberText {
	Sign sign;
	std::string magnitude;
};

/** Python's int and float share the same Unicode decimal digits, whitespace, sign and digit separators. */
[[nodiscard]] auto number_text(std::string_view raw) -> std::optional<NumberText> {
	auto out = std::string{};
	out.reserve(raw.size());
	while (!raw.empty()) {
		auto const c = front(raw);
		if (!c) {
			return std::nullopt;
		}
		if (c->value < 0x7f) {
			out.push_back(static_cast<char>(c->value));
		} else if (python_space(c->value)) {
			out.push_back(' ');
		} else if (auto const after = std::ranges::upper_bound(decimal_zeros, c->value);
		           after != decimal_zeros.begin() && c->value - *std::prev(after) < 10) {
			out.push_back(static_cast<char>('0' + (c->value - *std::prev(after))));
		} else {
			return std::nullopt;
		}
		raw.remove_prefix(c->length);
	}
	// Numeric casts trim only these six ASCII spaces. Python's str.strip() accepts more.
	constexpr auto spaces = std::string_view{" \t\n\r\v\f"};
	auto begin = out.find_first_not_of(spaces);
	if (begin == std::string::npos) {
		return std::nullopt;
	}
	auto const end = out.find_last_not_of(spaces) + 1;
	auto const sign = out[begin] == '-' ? Sign::Negative : Sign::Positive;
	if (sign == Sign::Negative || out[begin] == '+') {
		++begin;
	}
	auto write = std::size_t{0};
	for (auto i = begin; i < end; ++i) {
		if (out[i] != '_') {
			out[write++] = out[i];
		} else if (i == begin || i + 1 == end || !core::ascii_digit(out[i - 1]) || !core::ascii_digit(out[i + 1])) {
			return std::nullopt;
		}
	}
	if (write == 0) {
		return std::nullopt;
	}
	out.resize(write);
	return NumberText{.sign = sign, .magnitude = std::move(out)};
}

inline constexpr std::size_t max_int_digits = 4300;

[[nodiscard]] auto python_float_of(NumberText const& number) -> std::optional<double> {
	auto const& text = number.magnitude;
	if (!valid_decimal(text, DecimalStyle::Python)) {
		return std::nullopt;
	}
	auto value = 0.0;
	auto const read = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (read.ec == std::errc::result_out_of_range) {
		if (overflows(text)) {
			return std::nullopt;
		}
		value = 0.0;
	} else {
		core::invariant(!std::make_error_code(read.ec) && read.ptr == std::to_address(text.end()));
	}
	return number.sign == Sign::Negative ? -value : value;
}

[[nodiscard]] auto integral(double value) -> bool { return std::isfinite(value) && value == std::trunc(value); }

[[nodiscard]] auto exact_integer(double value) -> std::string {
	core::invariant(integral(value));
	if (value == 0.0) {
		return "0";
	}
	auto buffer = std::array<char, 400>{};
	auto const written = std::to_chars(buffer.data(), std::to_address(buffer.end()), value, std::chars_format::fixed, 0);
	core::invariant(!std::make_error_code(written.ec));
	return std::string{buffer.data(), written.ptr};
}

[[nodiscard]] auto numeric_argument(Cast cast, std::string_view raw) -> std::optional<std::string> {
	auto number = number_text(raw);
	if (!number) {
		return std::nullopt;
	}
	auto& text = number->magnitude;
	if (cast == Cast::Integer && text.size() <= max_int_digits && std::ranges::all_of(text, core::ascii_digit)) {
		text.erase(0, std::min(text.find_first_not_of('0'), text.size() - 1));
		if (number->sign == Sign::Negative && text != "0") {
			text.insert(0, 1, '-');
		}
		return std::move(text);
	}
	auto const real = python_float_of(*number);
	if (!real) {
		return std::nullopt;
	}
	if (cast == Cast::Integer) {
		return integral(*real) ? std::optional{exact_integer(*real)} : std::nullopt;
	}
	return integral(*real) && !text.contains('.') ? exact_integer(*real) : python_float(*real);
}

/** Numeric constants in nested JSON use the template's JSON reader. Top-level values try their declared casts in order. */
export [[nodiscard]] auto readback_number(std::span<Cast const> casts, std::string_view raw) -> std::optional<std::string> {
	if (casts.empty()) { return python_number(raw); }
	for (auto const cast : casts) {
		if (cast == Cast::Integer || cast == Cast::Number) {
			if (auto value = numeric_argument(cast, raw)) { return value; }
		}
	}
	return std::nullopt;
}

template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto apply(Cast cast, std::string_view raw, json::Reader<B>& reader) -> std::optional<std::string> {
	switch (cast) {
	case Cast::Integer:
	case Cast::Number: return numeric_argument(cast, raw);
	case Cast::Boolean: {
		auto const word = strip(raw);
		if (core::equal_ascii_fold(word, "true") || word == "1") {
			return "true";
		}
		return core::equal_ascii_fold(word, "false") || word == "0" ? std::optional<std::string>{"false"} : std::nullopt;
	}
	case Cast::Null: {
		auto const word = strip(raw);
		return word == "null" || word == "None" ? std::optional<std::string>{"null"} : std::nullopt;
	}
	case Cast::Object:
	case Cast::Array: {
		auto const value = load(reader, raw);
		auto const ok = value && (cast == Cast::Object ? std::holds_alternative<json::DomObject>(value->held)
		                                               : std::holds_alternative<json::DomArray>(value->held));
		return ok ? std::optional{dumps(*value)} : std::nullopt;
	}
	}
	std::unreachable();
}

template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto cast_argument(std::string_view raw, std::span<Cast const> casts, json::Reader<B>& reader) -> std::string {
	for (auto const cast : casts) {
		if (auto encoded = apply(cast, raw, reader)) {
			return std::move(*encoded);
		}
	}
	auto out = std::string{};
	json::put_string(out, raw);
	return out;
}

}
