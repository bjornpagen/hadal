// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:core;

import std;
import engine.core;
import engine.model;
import engine.simdjson;

namespace engine::json {

/** Compile-time limits enforced by a `Reader<B>`: each fault names the bound exceeded. */
export struct Bounds {
	std::size_t document_bytes;
	std::size_t depth;
	std::size_t string_bytes;
	std::size_t members;
	std::size_t number_chars;
};

/** Bounds a reader can enforce: every bound admits at least one unit of what it limits. */
export template<Bounds B>
concept Enforceable = B.document_bytes > 0 && B.depth > 0 && B.string_bytes > 0 && B.members > 0 && B.number_chars > 0;

inline constexpr std::size_t simdjson_default_max_depth = 1024;

/** Bounds of an OpenAI request (`POST /v1/responses` and `POST /v1/chat/completions`), derived from 1M context. */
export inline constexpr Bounds request_bounds{
    .document_bytes = model::max_positions * 64,
    .depth = 64,
    .string_bytes = model::max_positions * 16,
    .members = std::size_t{1} << 16U,
    .number_chars = 128,
};

static_assert(Enforceable<request_bounds>);
static_assert(request_bounds.document_bytes == std::size_t{64} << 20U, "64 MiB document bound for 1M context");
static_assert(request_bounds.string_bytes == std::size_t{16} << 20U, "16 MiB string bound for 1M context");
static_assert(request_bounds.document_bytes >= (3 * request_bounds.string_bytes) + 4,
              "worst-case \\uXXXX-escaped string at string_bytes fits inside document_bytes");
static_assert(request_bounds.depth <= simdjson_default_max_depth, "request depth stays within simdjson's published ceiling");

/** Bounds of a JSON fragment embedded inside a request string (e.g. tool-call arguments). */
export inline constexpr Bounds fragment_bounds{
    .document_bytes = request_bounds.string_bytes,
    .depth = request_bounds.depth,
    .string_bytes = request_bounds.string_bytes,
    .members = request_bounds.members,
    .number_chars = request_bounds.number_chars,
};
static_assert(Enforceable<fragment_bounds>);

export using simdjson::Kind;
export using simdjson::PaddedView;
export using simdjson::padding;
export using simdjson::ParseError;
export using simdjson::ParseFault;

export struct [[nodiscard]] KindMismatch {
	Kind expected;
	Kind found;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(KindMismatch const&) const -> bool = default;
};

export struct [[nodiscard]] MissingMember {
	std::string name;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] auto operator==(MissingMember const&) const -> bool = default;
};

/** Why a read failed: invalid or out-of-bounds JSON, wrong kind, or missing required member. */
export struct [[nodiscard]] ReadError {
	std::variant<ParseError, KindMismatch, MissingMember> cause;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return std::visit([](auto const& error) { return error.retry(); }, cause);
	}
	[[nodiscard]] auto operator==(ReadError const&) const -> bool = default;
};

inline constexpr auto parse_fault_names = core::EnumMap<ParseFault, 16>{{{
    {"no JSON value", ParseFault::Empty},
    {"the text ends inside a value", ParseFault::Truncated},
    {"malformed JSON", ParseFault::Malformed},
    {"content after the JSON value", ParseFault::TrailingContent},
    {"invalid literal", ParseFault::InvalidLiteral},
    {"invalid number", ParseFault::InvalidNumber},
    {"invalid string escape or unpaired surrogate", ParseFault::InvalidString},
    {"unescaped control character in a string", ParseFault::ControlCharacter},
    {"invalid UTF-8", ParseFault::InvalidUtf8},
    {"duplicate member name", ParseFault::DuplicateKey},
    {"document too large", ParseFault::TooLarge},
    {"nesting too deep", ParseFault::TooDeep},
    {"string too long", ParseFault::StringTooLong},
    {"too many array elements or object members", ParseFault::TooManyMembers},
    {"number literal too long", ParseFault::NumberTooLong},
    {"out of memory", ParseFault::OutOfMemory},
}}};

inline constexpr auto kind_names = core::EnumMap<Kind, 7>{{{
    {"null", Kind::Null},     {"a boolean", Kind::Boolean}, {"an integer", Kind::Integer}, {"a number", Kind::Real},
    {"a string", Kind::String}, {"an array", Kind::Array},  {"an object", Kind::Object},
}}};
static_assert(parse_fault_names.valid_unique() && kind_names.valid_unique());

export [[nodiscard]] constexpr auto describe(ParseFault fault) -> std::string_view { return parse_fault_names.name(fault); }
export [[nodiscard]] constexpr auto describe(Kind kind) -> std::string_view { return kind_names.name(kind); }

[[nodiscard]] inline auto refuse(ParseFault fault) -> std::unexpected<ReadError> {
	return std::unexpected(ReadError{.cause = ParseError{.fault = fault}});
}
[[nodiscard]] inline auto refuse(ParseError error) -> std::unexpected<ReadError> { return std::unexpected(ReadError{.cause = error}); }
[[nodiscard]] inline auto mismatch(Kind expected, Kind found) -> std::unexpected<ReadError> {
	return std::unexpected(ReadError{.cause = KindMismatch{.expected = expected, .found = found}});
}

export template<Bounds B> requires Enforceable<B> class Reader;
export template<Bounds B> requires Enforceable<B> class Value;
export template<Bounds B> requires Enforceable<B> class Object;
export template<Bounds B> requires Enforceable<B> class Array;

export template<Bounds B>
    requires Enforceable<B>
[[nodiscard]] auto check(Value<B> value) -> core::Result<void, ReadError>;

/** One complete JSON value kept verbatim as text, proven valid under the reader bounds that produced it. */
export class JsonText {
public:
	template<Bounds B>
	    requires Enforceable<B>
	[[nodiscard]] static auto from(Reader<B>& reader, std::string_view text) -> core::Result<JsonText, ReadError> {
		return reader.read_copy(text)
		    .and_then([](Value<B> root) { return root.capture(); })
		    .and_then([&reader](JsonText captured) {
			    return reader.finish().transform([out = std::move(captured)] mutable { return std::move(out); });
		    });
	}

	[[nodiscard]] auto text() const -> std::string_view { return text_; }
	[[nodiscard]] auto operator==(JsonText const&) const -> bool = default;

private:
	template<Bounds B> requires Enforceable<B> friend class Value;
	explicit JsonText(std::string_view text) : text_{text} {}
	std::string text_;
};

}
