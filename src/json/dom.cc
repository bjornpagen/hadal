// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:dom;

import std;
import engine.core;
import :core;
import :read;
import :write;

namespace engine::json {

export struct DomNull {
	[[nodiscard]] constexpr auto operator==(DomNull const&) const -> bool = default;
};

/** A JSON number held as text produced by the chosen `NumberPolicy` (exact raw literal or normalized spelling). */
export struct DomNumber {
	std::string text;
	[[nodiscard]] auto operator==(DomNumber const&) const -> bool = default;
};

export struct DomValue;
export struct DomMember;
export using DomArray = std::vector<DomValue>;

export struct DomObject {
	std::vector<DomMember> members;
	[[nodiscard]] auto find(std::string_view name) const -> std::optional<DomValue const&>;
	[[nodiscard]] auto operator==(DomObject const&) const -> bool;
};

/** Compact order-preserving JSON DOM shared by schema compilation and template rendering. */
export struct DomValue {
	std::variant<DomNull, bool, DomNumber, std::string, DomArray, DomObject> held;
	[[nodiscard]] auto operator==(DomValue const&) const -> bool = default;
};

export struct DomMember {
	std::string name;
	DomValue value;
	[[nodiscard]] auto operator==(DomMember const&) const -> bool = default;
};

auto DomObject::find(std::string_view name) const -> std::optional<DomValue const&> {
	auto const found = std::ranges::find(members, name, &DomMember::name);
	return found == members.end() ? std::nullopt : std::optional<DomValue const&>{found->value};
}

auto DomObject::operator==(DomObject const& other) const -> bool { return members == other.members; }

/** Transforms or validates a raw JSON number literal when materializing a `DomValue`. */
export template<class P>
concept NumberPolicy = requires(P const& policy, std::string_view literal, std::size_t max_chars) {
	{ policy(literal, max_chars) } -> std::same_as<core::Result<std::string, ParseError>>;
};

/** Preserves the exact source literal of every JSON number without conversion. */
export struct RawNumber {
	[[nodiscard]] auto operator()(std::string_view literal, std::size_t /*max_chars*/) const -> core::Result<std::string, ParseError> {
		return std::string{literal};
	}
};

/** Enforces `max_chars` and normalizes integers to exact decimal and reals to shortest binary64 round-trip text. */
export struct NormalizedNumber {
	[[nodiscard]] auto operator()(std::string_view literal, std::size_t max_chars) const -> core::Result<std::string, ParseError> {
		if (literal.size() > max_chars) {
			return std::unexpected(ParseError{.fault = ParseFault::NumberTooLong});
		}
		auto const end = std::to_address(literal.end());
		if (literal.find_first_of(".eE") == std::string_view::npos) {
			auto integer = std::int64_t{0};
			if (auto const r = std::from_chars(literal.data(), end, integer); !std::make_error_code(r.ec) && r.ptr == end) {
				return std::to_string(integer);
			}
		}
		auto real = 0.0;
		if (auto const r = std::from_chars(literal.data(), end, real); std::make_error_code(r.ec) || r.ptr != end || !std::isfinite(real)) {
			return std::unexpected(ParseError{.fault = ParseFault::InvalidNumber});
		}
		auto out = std::string{};
		auto sink = StringSink{.bytes = out};
		put_number(sink, real);
		return out;
	}
};
static_assert(NumberPolicy<RawNumber> && NumberPolicy<NormalizedNumber>);

/** Materializes one `Value<B>` into a `DomValue` using `numbers` to handle every numeric literal. */
export template<Bounds B, NumberPolicy P>
    requires Enforceable<B>
[[nodiscard]] auto parse_dom(Value<B> value, P const& numbers) -> core::Result<DomValue, ReadError> {
	return value.kind().and_then([&](Kind kind) -> core::Result<DomValue, ReadError> {
		switch (kind) {
		case Kind::Null:
			return value.as_null().transform([] { return DomValue{.held = DomNull{}}; });
		case Kind::Boolean:
			return value.as_boolean().transform([](bool read) { return DomValue{.held = read}; });
		case Kind::Integer:
		case Kind::Real:
			return value.raw().and_then([&numbers](std::string_view literal) {
				return lift_parse(numbers(literal, B.number_chars)).transform([](std::string text) {
					return DomValue{.held = DomNumber{.text = std::move(text)}};
				});
			});
		case Kind::String:
			return value.as_string().transform([](std::string_view read) { return DomValue{.held = std::string{read}}; });
		case Kind::Array: {
			auto elements = DomArray{};
			return walk_array(value, [&](Value<B>& elem) {
				return parse_dom(std::move(elem), numbers).transform([&](DomValue parsed) { elements.push_back(std::move(parsed)); });
			}).transform([&] { return DomValue{.held = std::move(elements)}; });
		}
		case Kind::Object: {
			auto members = DomObject{};
			return walk_object(value, [&](std::string_view key, Value<B>& member) {
				auto name = std::string{key};
				return parse_dom(std::move(member), numbers).transform([&](DomValue parsed) {
					members.members.push_back(DomMember{.name = std::move(name), .value = std::move(parsed)});
				});
			}).transform([&] { return DomValue{.held = std::move(members)}; });
		}
		}
		std::unreachable();
	});
}

/** Parses an entire JSON document into a `DomValue`, checking trailing content. */
export template<Bounds B, NumberPolicy P>
    requires Enforceable<B>
[[nodiscard]] auto parse_dom(Reader<B>& reader, std::string_view text, P const& numbers) -> core::Result<DomValue, ReadError> {
	return reader.read_copy(text)
	    .and_then([&numbers](Value<B> root) { return parse_dom(std::move(root), numbers); })
	    .and_then([&reader](DomValue parsed) {
		    return reader.finish().transform([out = std::move(parsed)] mutable { return std::move(out); });
	    });
}

/** Separator formatting for DOM serialization: compact (`","`/":"`) or Python `json.dumps` spaced (`", "`/`": "`). */
export enum class DomFormat : std::uint8_t { Compact, Spaced };

export template<Sink O>
auto write_dom(O& out, DomValue const& value, DomFormat format) -> void {
	auto const comma = format == DomFormat::Spaced ? std::string_view{", "} : std::string_view{","};
	auto const colon = format == DomFormat::Spaced ? std::string_view{": "} : std::string_view{":"};
	auto const put_seq = [&](std::string_view open, std::string_view close, auto const& range, auto const& emit) {
		out.put(open);
		for (auto const [index, entry] : std::views::enumerate(range)) {
			if (index > 0) {
				out.put(comma);
			}
			emit(entry);
		}
		out.put(close);
	};
	core::match(
	    value.held,
	    [&](DomNull) { out.put("null"); },
	    [&](std::same_as<bool> auto flag) { out.put(flag ? "true" : "false"); },
	    [&](DomNumber const& number) { out.put(number.text); },
	    [&](std::string const& text) { put_string(out, text); },
	    [&](DomArray const& elements) { put_seq("[", "]", elements, [&](DomValue const& elem) { write_dom(out, elem, format); }); },
	    [&](DomObject const& object) {
		    put_seq("{", "}", object.members, [&](DomMember const& m) {
			    put_string(out, m.name);
			    out.put(colon);
			    write_dom(out, m.value, format);
		    });
	    });
}

export inline auto write_dom(std::string& out, DomValue const& value, DomFormat format) -> void {
	auto sink = StringSink{.bytes = out};
	write_dom(sink, value, format);
}

export [[nodiscard]] inline auto encode_dom(DomValue const& value, DomFormat format) -> std::string {
	auto out = std::string{};
	write_dom(out, value, format);
	return out;
}

}
