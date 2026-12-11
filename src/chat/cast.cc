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
			auto casts = std::vector<Cast>{};
			add_casts(casts, property.value);
			if (!casts.empty()) {
				out.push_back(ParameterCasts{.name = property.name, .casts = std::move(casts)});
			}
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

/** Normalizes text for Python's `int()` / `float()`: non-ASCII whitespace -> ' ', Unicode decimal digits -> ASCII. */
[[nodiscard]] auto number_text(std::string_view raw) -> std::optional<std::string> {
	auto out = std::string{};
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
	return out;
}

// C's `isspace` includes `\v` and `\f` in addition to `core::ascii_space`; Python's number parsers trim all six.
[[nodiscard]] constexpr auto trim_py_ascii(std::string_view text) -> std::string_view {
	auto const space = [](char c) { return core::ascii_space(c) || c == '\v' || c == '\f'; };
	while (!text.empty() && space(text.front())) {
		text.remove_prefix(1);
	}
	while (!text.empty() && space(text.back())) {
		text.remove_suffix(1);
	}
	return text;
}

[[nodiscard]] auto strip_underscores(std::string_view text) -> std::optional<std::string> {
	auto out = std::string{};
	out.reserve(text.size());
	for (auto i = std::size_t{0}; i < text.size(); ++i) {
		if (text[i] != '_') {
			out.push_back(text[i]);
		} else if (i == 0 || i + 1 == text.size() || !core::ascii_digit(text[i - 1]) || !core::ascii_digit(text[i + 1])) {
			return std::nullopt;
		}
	}
	return out;
}

inline constexpr std::size_t max_int_digits = 4300;

[[nodiscard]] auto python_int(std::string_view text) -> std::optional<std::string> {
	text = trim_py_ascii(text);
	auto const negative = text.starts_with('-');
	if (text.starts_with('-') || text.starts_with('+')) {
		text.remove_prefix(1);
	}
	auto const digits = strip_underscores(text);
	if (!digits || digits->empty() || digits->size() > max_int_digits || !std::ranges::all_of(*digits, core::ascii_digit)) {
		return std::nullopt;
	}
	auto const magnitude = std::string_view{*digits}.substr(std::min(digits->find_first_not_of('0'), digits->size() - 1));
	return negative && magnitude != "0" ? "-" + std::string{magnitude} : std::string{magnitude};
}

[[nodiscard]] auto python_float_of(std::string_view text) -> std::optional<double> {
	text = trim_py_ascii(text);
	auto plain = std::string{};
	if (text.contains('_')) {
		auto stripped = strip_underscores(text);
		if (!stripped) {
			return std::nullopt;
		}
		plain = std::move(*stripped);
		text = plain;
	}
	auto const negative = text.starts_with('-');
	if (text.starts_with('-') || text.starts_with('+')) {
		text.remove_prefix(1);
	}
	auto constexpr infinity = std::numeric_limits<double>::infinity();
	if (core::equal_ascii_fold(text, "inf") || core::equal_ascii_fold(text, "infinity")) {
		return negative ? -infinity : infinity;
	}
	if (core::equal_ascii_fold(text, "nan")) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	if (!valid_decimal(text, DecimalStyle::Python)) {
		return std::nullopt;
	}
	auto value = 0.0;
	auto const read = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (read.ec == std::errc::result_out_of_range) {
		value = overflows(text) ? infinity : 0.0;
	} else {
		core::invariant(!std::make_error_code(read.ec) && read.ptr == std::to_address(text.end()));
	}
	return negative ? -value : value;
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

template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto apply(Cast cast, std::string_view raw, json::Reader<B>& reader) -> std::optional<std::string> {
	switch (cast) {
	case Cast::Integer: {
		auto const text = number_text(raw);
		if (!text) {
			return std::nullopt;
		}
		if (auto integer = python_int(*text)) {
			return integer;
		}
		auto const real = python_float_of(*text);
		return real && integral(*real) ? std::optional{exact_integer(*real)} : std::nullopt;
	}
	case Cast::Number: {
		auto const text = number_text(raw);
		auto const real = text ? python_float_of(*text) : std::nullopt;
		if (!real || !std::isfinite(*real)) {
			return std::nullopt;
		}
		return integral(*real) && !raw.contains('.') ? exact_integer(*real) : python_float(*real);
	}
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
