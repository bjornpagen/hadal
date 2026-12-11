// SPDX-License-Identifier: AGPL-3.0-only
module;

// simdjson's one amalgamated header: the On-Demand parser, error codes and padding contract.
#include "simdjson.h"

#if SIMDJSON_EXCEPTIONS
#error "simdjson is built without exceptions: its error codes map onto engine results"
#endif
#if (SIMDJSON_IMPLEMENTATION_ICELAKE + SIMDJSON_IMPLEMENTATION_HASWELL + SIMDJSON_IMPLEMENTATION_WESTMERE +           \
     SIMDJSON_IMPLEMENTATION_ARM64 + SIMDJSON_IMPLEMENTATION_PPC64 + SIMDJSON_IMPLEMENTATION_LSX +                    \
     SIMDJSON_IMPLEMENTATION_LASX + SIMDJSON_IMPLEMENTATION_RVV_VLS + SIMDJSON_IMPLEMENTATION_FALLBACK) != 1
#error "exactly one simdjson kernel is compiled, so nothing is chosen at run time"
#endif
#if defined(SIMDJSON_IS_ARM64) && !(SIMDJSON_IMPLEMENTATION_ARM64 && SIMDJSON_CAN_ALWAYS_RUN_ARM64 && SIMDJSON_BUILTIN_IMPLEMENTATION_IS(arm64))
#error "darwin arm64 runs the NEON kernel"
#endif
#if defined(SIMDJSON_IS_X86_64) && !(SIMDJSON_IMPLEMENTATION_HASWELL && SIMDJSON_CAN_ALWAYS_RUN_HASWELL && SIMDJSON_BUILTIN_IMPLEMENTATION_IS(haswell))
#error "the linux EPYC runs the AVX2 kernel"
#endif
#if !(defined(SIMDJSON_IS_ARM64) || defined(SIMDJSON_IS_X86_64))
#error "the engine builds for darwin arm64 and linux x86_64 only"
#endif

export module engine.simdjson;

import std;
import engine.core;

namespace od = ::simdjson::ondemand;

/** Narrow, typed surface over simdjson's On-Demand parser: lazy, forward-only, document-order reads. */
namespace engine::simdjson {

/** The bytes simdjson may read past the end of an input: every input's storage extends at least this far. */
export inline constexpr std::size_t padding = 64;

static_assert(padding == ::simdjson::SIMDJSON_PADDING, "simdjson's padding contract, restated where callers can see it");

inline constexpr std::string_view whitespace = " \t\n\r";

/** Why a text is not a document the engine accepts, or could not be read. */
export enum class ParseFault : std::uint8_t {
	Empty,
	Truncated,
	Malformed,
	TrailingContent,
	InvalidLiteral,
	InvalidNumber,
	/** Invalid escape or unpaired UTF-16 surrogate: never replaced, always refused. */
	InvalidString,
	ControlCharacter,
	InvalidUtf8,
	DuplicateKey,
	TooLarge,
	TooDeep,
	StringTooLong,
	TooManyMembers,
	NumberTooLong,
	OutOfMemory,
};

/** A text could not be read. Every fault is permanent except out-of-memory, which may pass. */
export struct [[nodiscard]] ParseError {
	ParseFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case ParseFault::OutOfMemory:
			return core::Retry::Transient;
		case ParseFault::Empty:
		case ParseFault::Truncated:
		case ParseFault::Malformed:
		case ParseFault::TrailingContent:
		case ParseFault::InvalidLiteral:
		case ParseFault::InvalidNumber:
		case ParseFault::InvalidString:
		case ParseFault::ControlCharacter:
		case ParseFault::InvalidUtf8:
		case ParseFault::DuplicateKey:
		case ParseFault::TooLarge:
		case ParseFault::TooDeep:
		case ParseFault::StringTooLong:
		case ParseFault::TooManyMembers:
		case ParseFault::NumberTooLong:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(ParseError const&) const -> bool = default;
};

/** Integer literals within 64 signed bits read as `Integer`; every other number reads as `Real`. */
export enum class Kind : std::uint8_t { Null, Boolean, Integer, Real, String, Array, Object };

[[nodiscard]] constexpr auto trim_trailing(std::string_view text) -> std::string_view {
	auto const end = text.find_last_not_of(whitespace);
	return end == std::string_view::npos ? std::string_view{} : text.substr(0, end + 1);
}

[[nodiscard]] auto byte_offset(char const* location, std::string_view text) -> std::size_t {
	/* SAFETY: simdjson's location points into the text it was given, at or before its end. */
	return static_cast<std::size_t>(location - text.data());
}

[[nodiscard]] auto fault_of(::simdjson::error_code code) -> ParseFault {
	switch (code) {
	case ::simdjson::EMPTY:
		return ParseFault::Empty;
	case ::simdjson::INCOMPLETE_ARRAY_OR_OBJECT:
	case ::simdjson::UNCLOSED_STRING:
		return ParseFault::Truncated;
	case ::simdjson::TRAILING_CONTENT:
		return ParseFault::TrailingContent;
	case ::simdjson::T_ATOM_ERROR:
	case ::simdjson::F_ATOM_ERROR:
	case ::simdjson::N_ATOM_ERROR:
		return ParseFault::InvalidLiteral;
	case ::simdjson::NUMBER_ERROR:
	case ::simdjson::NUMBER_OUT_OF_RANGE:
		return ParseFault::InvalidNumber;
	case ::simdjson::STRING_ERROR:
		return ParseFault::InvalidString;
	case ::simdjson::UNESCAPED_CHARS:
		return ParseFault::ControlCharacter;
	case ::simdjson::UTF8_ERROR:
		return ParseFault::InvalidUtf8;
	case ::simdjson::CAPACITY:
		return ParseFault::TooLarge;
	case ::simdjson::DEPTH_ERROR:
		return ParseFault::TooDeep;
	case ::simdjson::MEMALLOC:
		return ParseFault::OutOfMemory;
	case ::simdjson::OUT_OF_ORDER_ITERATION:
		// Reading a value after moving past it is a bug in the reader, not a property of the text.
		core::invariant(false);
		return ParseFault::Malformed;
	default:
		return ParseFault::Malformed;
	}
}

[[nodiscard]] auto failure(::simdjson::error_code code) -> std::unexpected<ParseError> {
	return std::unexpected(ParseError{.fault = fault_of(code)});
}

[[nodiscard]] auto past_string(std::string_view text, std::size_t at) -> std::optional<std::size_t> {
	for (++at; at < text.size(); ++at) {
		if (text[at] == '\\') {
			++at;
		} else if (text[at] == '"') {
			return at + 1;
		}
	}
	return std::nullopt;
}

[[nodiscard]] auto past_root(std::string_view text, std::size_t at) -> std::optional<std::size_t> {
	if (text[at] == '"') {
		return past_string(text, at);
	}
	if (text[at] != '{' && text[at] != '[') {
		auto const end = text.find_first_of(" \t\n\r{}[],:\"", at);
		return end == std::string_view::npos ? std::nullopt : std::optional<std::size_t>{end};
	}
	auto depth = std::size_t{0};
	while (at < text.size()) {
		auto const byte = text[at];
		if (byte == '"') {
			auto const after = past_string(text, at);
			if (!after) {
				return std::nullopt;
			}
			at = *after;
			continue;
		}
		if (byte == '{' || byte == '[') {
			++depth;
		} else if ((byte == '}' || byte == ']') && --depth == 0) {
			return at + 1;
		}
		++at;
	}
	return std::nullopt;
}

// simdjson checks root containers by their last structural byte and scans strings upfront, so trailing content after a
// closed root can surface as unclosed; this walk distinguishes genuine truncation from trailing content.
[[nodiscard]] auto root_closes_early(std::string_view text) -> bool {
	auto const at = text.find_first_not_of(whitespace);
	if (at == std::string_view::npos) {
		return false;
	}
	auto const end = past_root(text, at);
	return end && text.find_first_not_of(whitespace, *end) != std::string_view::npos;
}

[[nodiscard]] auto truncated_or_trailing(std::string_view text, ParseError error) -> ParseError {
	return error.fault == ParseFault::Truncated && root_closes_early(text) ? ParseError{.fault = ParseFault::TrailingContent} : error;
}

/** Whether bytes are well-formed UTF-8, by the same kernel the parser uses. */
export [[nodiscard]] auto valid_utf8(std::string_view text) -> bool {
	return ::simdjson::validate_utf8(text.data(), text.size());
}

/** A borrowed text whose backing storage extends at least `padding` readable bytes past its end. */
export class PaddedView {
public:
	[[nodiscard]] static auto over(std::span<char const> storage, std::size_t length) -> PaddedView {
		core::invariant(length <= storage.size() && storage.size() - length >= padding);
		return PaddedView{std::string_view{storage.data(), length}};
	}

	[[nodiscard]] auto text() const -> std::string_view {
		return text_;
	}

private:
	explicit PaddedView(std::string_view text) : text_{text} {}

	std::string_view text_;
};

/** Shared lazy forward-only cursor state for simdjson object and array iteration. */
template<class Container, class Iter>
struct CursorState {
	Container container;
	std::optional<Iter> at{};
	Iter end{};

	template<class Item>
	[[nodiscard]] auto next() -> core::Result<std::optional<Item>, ParseError> {
		if (!at) {
			auto begin = Iter{};
			if (auto const code = container.begin().get(begin)) {
				return failure(code);
			}
			if (auto const code = container.end().get(end)) {
				return failure(code);
			}
			at = begin;
		} else {
			++*at;
		}
		if (!(*at != end)) {
			return std::nullopt;
		}
		auto item = Item{};
		if (auto const code = (**at).get(item)) {
			return failure(code);
		}
		return item;
	}
};

export class ObjectCursor;
export class ArrayCursor;
export struct Field;

/** Uniform surface over a root document reference or nested simdjson value, read at most once in document order. */
export class Value {
public:
	[[nodiscard]] auto kind() -> core::Result<Kind, ParseError> {
		return read_value<od::json_type>([](auto& held) { return held.type(); })
		    .and_then([this](od::json_type type) -> core::Result<Kind, ParseError> {
			    switch (type) {
			    case od::json_type::null:
				    return Kind::Null;
			    case od::json_type::boolean:
				    return Kind::Boolean;
			    case od::json_type::string:
				    return Kind::String;
			    case od::json_type::array:
				    return Kind::Array;
			    case od::json_type::object:
				    return Kind::Object;
			    case od::json_type::number:
				    return read_value<od::number_type>([](auto& held) { return held.get_number_type(); }).transform([](od::number_type number) {
					    return number == od::number_type::signed_integer ? Kind::Integer : Kind::Real;
				    });
			    case od::json_type::unknown:
				    return failure(::simdjson::TAPE_ERROR);
			    }
			    std::unreachable();
		    });
	}

	[[nodiscard]] auto null() -> core::Result<void, ParseError> {
		return read_value<bool>([](auto& held) { return held.is_null(); }).and_then([](bool is_null) -> core::Result<void, ParseError> {
			return is_null ? core::Result<void, ParseError>{} : failure(::simdjson::N_ATOM_ERROR);
		});
	}

	[[nodiscard]] auto boolean() -> core::Result<bool, ParseError> {
		return std::visit(
		    [](auto& held) -> core::Result<bool, ParseError> {
			    auto value = false;
			    if (auto const code = held.get_bool().get(value)) {
				    // A token that starts like a boolean and is not one is a misspelled literal.
				    return failure(code == ::simdjson::INCORRECT_TYPE ? ::simdjson::T_ATOM_ERROR : code);
			    }
			    return value;
		    },
		    handle_);
	}

	[[nodiscard]] auto integer() -> core::Result<std::int64_t, ParseError> {
		return read_value<std::int64_t>([](auto& held) { return held.get_int64(); });
	}

	[[nodiscard]] auto real() -> core::Result<double, ParseError> {
		return read_value<double>([](auto& held) { return held.get_double(); });
	}

	[[nodiscard]] auto token() -> std::string_view {
		return trim_trailing(std::visit(
		    [](auto& held) -> std::string_view {
			    if constexpr (requires { held.raw_json_token().value_unsafe(); }) {
				    auto text = std::string_view{};
				    std::ignore = held.raw_json_token().get(text);
				    return text;
			    } else {
				    return held.raw_json_token();
			    }
		    },
		    handle_));
	}

	[[nodiscard]] auto string() -> core::Result<std::string_view, ParseError> {
		return read_value<std::string_view>([](auto& held) { return held.get_string(false); });
	}

	[[nodiscard]] auto object() -> core::Result<ObjectCursor, ParseError>;
	[[nodiscard]] auto array() -> core::Result<ArrayCursor, ParseError>;

	[[nodiscard]] auto raw() -> core::Result<std::string_view, ParseError> {
		return read_value<std::string_view>([](auto& held) { return held.raw_json(); }).transform(trim_trailing);
	}

	[[nodiscard]] auto offset(std::string_view text) -> core::Result<std::size_t, ParseError> {
		return read_value<char const*>([](auto& held) { return held.current_location(); }).transform([text](char const* location) {
			return byte_offset(location, text);
		});
	}

private:
	friend class Parser;
	friend class ObjectCursor;
	friend class ArrayCursor;

	explicit Value(od::value value) : handle_{value} {}
	Value(od::document_reference root, std::string_view text) : handle_{root}, root_text_{text} {}

	template<class T, class Read>
	[[nodiscard]] auto read_value(Read const& read) -> core::Result<T, ParseError> {
		return std::visit(
		    [&read](auto& held) -> core::Result<T, ParseError> {
			    auto out = [] {
				    if constexpr (std::same_as<T, od::number_type>) {
					    return od::number_type::floating_point_number;
				    } else {
					    return T{};
				    }
			    }();
			    if (auto const code = read(held).get(out)) {
				    return failure(code);
			    }
			    return out;
		    },
		    handle_);
	}

	template<class Cursor, class Raw, class Read>
	[[nodiscard]] auto read_container(Read const& read) -> core::Result<Cursor, ParseError> {
		return read_value<Raw>(read)
		    .transform([](Raw&& out) { return Cursor{std::move(out)}; })
		    .transform_error([this](ParseError error) { return root_text_ ? truncated_or_trailing(*root_text_, error) : error; });
	}

	std::variant<od::value, od::document_reference> handle_;
	std::optional<std::string_view> root_text_;
};

export struct Field {
	std::string_view name;
	Value value;
};

/** Borrowed document-order cursor over one JSON object; lives no longer than its document. */
export class ObjectCursor {
public:
	[[nodiscard]] auto next() -> core::Result<std::optional<Field>, ParseError> {
		return state_.next<od::field>().and_then([](std::optional<od::field> field) -> core::Result<std::optional<Field>, ParseError> {
			if (!field) {
				return std::nullopt;
			}
			auto name = std::string_view{};
			if (auto const code = field->unescaped_key(false).get(name)) {
				return failure(code);
			}
			return Field{.name = name, .value = Value{field->value()}};
		});
	}

	/** First member named `name` (unescaped), searching from the object's start; restarts iteration. */
	[[nodiscard]] auto find(std::string_view name) -> core::Result<std::optional<Value>, ParseError> {
		// simdjson's own lookup compares raw escaped keys; resetting and scanning compares unescaped names.
		auto rewound = false;
		if (auto const code = state_.container.reset().get(rewound)) {
			return failure(code);
		}
		state_.at.reset();
		while (true) {
			auto field = next();
			if (!field || !*field) {
				return field ? core::Result<std::optional<Value>, ParseError>{std::nullopt} : std::unexpected(field.error());
			}
			auto& entry = **field;
			if (entry.name == name) {
				return std::move(entry.value);
			}
		}
	}

private:
	friend class Value;

	explicit ObjectCursor(od::object object) : state_{.container = std::move(object)} {}

	CursorState<od::object, od::object_iterator> state_;
};

/** Borrowed document-order cursor over one JSON array; lives no longer than its document. */
export class ArrayCursor {
public:
	/** Element count ahead of iteration; valid only before the first `next`. */
	[[nodiscard]] auto count() -> core::Result<std::size_t, ParseError> {
		core::invariant(!state_.at.has_value());
		auto count = std::size_t{0};
		if (auto const code = state_.container.count_elements().get(count)) {
			return failure(code);
		}
		return count;
	}

	[[nodiscard]] auto next() -> core::Result<std::optional<Value>, ParseError> {
		return state_.next<od::value>().transform([](std::optional<od::value> element) -> std::optional<Value> {
			return element ? std::optional{Value{*element}} : std::nullopt;
		});
	}

private:
	friend class Value;

	explicit ArrayCursor(od::array array) : state_{.container = std::move(array)} {}

	CursorState<od::array, od::array_iterator> state_;
};

auto Value::object() -> core::Result<ObjectCursor, ParseError> {
	return read_container<ObjectCursor, od::object>([](auto& held) { return held.get_object(); });
}

auto Value::array() -> core::Result<ArrayCursor, ParseError> {
	return read_container<ArrayCursor, od::array>([](auto& held) { return held.get_array(); });
}

/**
 * Owning On-Demand parser and its active document. Kept address-stable (behind `unique_ptr`) while values borrow from
 * it; starting a new document invalidates every value, cursor and string read from the previous one.
 */
export class Parser {
public:
	[[nodiscard]] static auto make(std::size_t capacity) -> core::Result<std::unique_ptr<Parser>, ParseError> {
		auto parser = std::unique_ptr<Parser>{new Parser{}};
		parser->parser_.set_max_capacity(capacity);
		if (auto const code = parser->parser_.allocate(capacity)) {
			return failure(code);
		}
		return parser;
	}

	[[nodiscard]] auto iterate(PaddedView text) -> core::Result<Value, ParseError> {
		auto const bytes = text.text();
		auto const view = ::simdjson::padded_string_view{bytes.data(), bytes.size(), bytes.size() + padding};
		text_ = bytes;
		if (auto const code = parser_.iterate(view).get(document_)) {
			return std::unexpected(truncated_or_trailing(bytes, ParseError{.fault = fault_of(code)}));
		}
		return Value{od::document_reference{document_}, bytes};
	}

	[[nodiscard]] auto offset() const -> std::size_t {
		auto location = static_cast<char const*>(nullptr);
		if (document_.current_location().get(location) != ::simdjson::SUCCESS) {
			return text_.size();
		}
		return byte_offset(location, text_);
	}

	[[nodiscard]] auto finish() -> core::Result<void, ParseError> {
		return document_.at_end() ? core::Result<void, ParseError>{} : failure(::simdjson::TRAILING_CONTENT);
	}

private:
	Parser() = default;

	od::parser parser_{0};
	od::document document_;
	std::string_view text_;
};

}
