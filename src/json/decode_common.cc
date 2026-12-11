// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:decode_common;

import std;
import engine.core;
import :core;
import :read;
import :schema;

/**
 * Declarative field-binding combinators, neutral-value tolerances, shared sub-decoders (arguments, effort, schemas,
 * formats, tool_choice), and the shared `BodyDecoder` template backing both API endpoints.
 */
namespace engine::json {

using Body = Value<request_bounds>;
using Fragments = Reader<fragment_bounds>;
template<class T> using Decoded = core::Result<T, DecodeError>;

[[nodiscard]] auto refuse(DecodeFault fault) -> std::unexpected<DecodeError> { return std::unexpected(DecodeError{.fault = std::move(fault), .path = {}}); }
[[nodiscard]] auto refuse_at(std::string_view name, DecodeFault fault) -> std::unexpected<DecodeError> {
	return std::unexpected(DecodeError{.fault = std::move(fault), .path = {std::string{name}}});
}
[[nodiscard]] auto refuse_nested(std::string_view outer, std::string_view inner, DecodeFault fault) -> std::unexpected<DecodeError> {
	return std::unexpected(DecodeError{.fault = std::move(fault), .path = {std::string{inner}, std::string{outer}}});
}

inline constexpr auto expected_by_kind = std::array<Expected, 7>{
    Expected::Object, Expected::Boolean, Expected::Integer, Expected::Number, Expected::String, Expected::Array, Expected::Object,
};
static_assert(std::to_underlying(Kind::Object) + 1 == expected_by_kind.size());

[[nodiscard]] auto decode_error(ReadError const& error) -> DecodeError {
	return core::match(
	    error.cause,
	    [](KindMismatch found) {
		    return DecodeError{.fault = WrongShape{.expected = expected_by_kind[std::to_underlying(found.expected)], .found = found.found}, .path = {}};
	    },
	    [](MissingMember const& missing) { return DecodeError{.fault = Violation::MissingField, .path = {missing.name}}; },
	    [](ParseError parse) { return DecodeError{.fault = parse, .path = {}}; });
}

template<class T>
[[nodiscard]] auto lift(core::Result<T, ReadError> read) -> Decoded<T> {
	return std::move(read).transform_error(decode_error);
}

template<Bounds B> [[nodiscard]] auto kind_of(Value<B>& value) -> Decoded<Kind> { return lift(value.kind()); }
template<Bounds B> [[nodiscard]] auto text(Value<B>& value) -> Decoded<std::string> {
	return lift(value.as_string()).transform([](std::string_view read) { return std::string{read}; });
}

inline constexpr auto read_text = [](Body& value) -> Decoded<std::string> { return text(value); };
inline constexpr auto read_int = [](Body& value) -> Decoded<std::int64_t> { return lift(value.as_integer()); };
inline constexpr auto read_real = [](Body& value) -> Decoded<double> { return lift(value.as_real()); };
inline constexpr auto read_bool = [](Body& value) -> Decoded<bool> { return lift(value.as_boolean()); };

template<class T, Bounds B, class Read>
[[nodiscard]] auto nullable(Value<B>& value, Read const& read) -> Decoded<std::optional<T>> {
	return kind_of(value).and_then([&](Kind kind) -> Decoded<std::optional<T>> {
		if (kind == Kind::Null) {
			return lift(value.as_null()).transform([] { return std::optional<T>{}; });
		}
		return read(value).transform([](T decoded) { return std::optional<T>{std::move(decoded)}; });
	});
}

template<Bounds B, class Visit>
[[nodiscard]] auto each_member(Value<B>& value, Visit const& visit) -> Decoded<void> {
	auto object = lift(value.as_object());
	if (!object) {
		return std::unexpected(object.error());
	}
	while (true) {
		auto member = lift(object->next());
		if (!member || !*member) {
			return member ? Decoded<void>{} : std::unexpected(member.error());
		}
		auto& [name, inner] = **member;
		if (auto visited = visit(name, inner); !visited) {
			visited.error().path.emplace_back(std::string{name});
			return visited;
		}
	}
}

template<Bounds B, class Visit>
[[nodiscard]] auto each_element(Value<B>& value, Visit const& visit) -> Decoded<void> {
	auto array = lift(value.as_array());
	if (!array) {
		return std::unexpected(array.error());
	}
	for (auto index = std::size_t{0};; ++index) {
		auto element = lift(array->next());
		if (!element || !*element) {
			return element ? Decoded<void>{} : std::unexpected(element.error());
		}
		if (auto visited = visit(index, **element); !visited) {
			visited.error().path.emplace_back(index);
			return visited;
		}
	}
}

/** `TooMany` faults belong to the container member itself, never the overflowing element or pair. */
[[nodiscard]] auto clear_too_many(Decoded<void> ok) -> Decoded<void> {
	return std::move(ok).transform_error([](DecodeError error) {
		if (std::holds_alternative<TooMany>(error.fault)) {
			error.path.clear();
		}
		return error;
	});
}

template<class T, class Read>
[[nodiscard]] auto assign(std::optional<T>& slot, Body& value, Read const& read) -> Decoded<void> {
	return read(value).transform([&slot](T decoded) { slot = std::move(decoded); });
}

template<class T, class Read>
[[nodiscard]] auto assign_list(std::vector<T>& out, Body& value, Read const& read) -> Decoded<void> {
	return each_element(value, [&](std::size_t, Body& element) {
		return read(element).transform([&out](T decoded) { out.push_back(std::move(decoded)); });
	});
}

template<class T, class Read>
[[nodiscard]] auto assign_nullable_list(std::vector<T>& out, Body& value, Read const& read) -> Decoded<void> {
	return kind_of(value).and_then([&](Kind kind) { return kind == Kind::Null ? lift(value.as_null()) : assign_list(out, value, read); });
}

template<class Action>
struct FieldRule {
	std::string_view name;
	Action action;
};

template<class T, class Read>
[[nodiscard]] auto field(std::string_view name, std::optional<T>& slot, Read const& read) {
	return FieldRule{.name = name, .action = [&slot, &read](Body& value) { return assign(slot, value, read); }};
}

template<class T, class Read>
[[nodiscard]] auto opt_field(std::string_view name, std::optional<T>& slot, Read const& read) {
	return FieldRule{.name = name, .action = [&slot, &read](Body& value) {
		                 return nullable<T>(value, read).transform([&slot](std::optional<T> decoded) { slot = std::move(decoded); });
	                 }};
}

template<class T, class Read>
[[nodiscard]] auto opt_list_field(std::string_view name, std::vector<T>& out, Read read) {
	return FieldRule{.name = name, .action = [&out, fn = std::move(read)](Body& value) { return assign_nullable_list(out, value, fn); }};
}

template<class T, class Read>
[[nodiscard]] auto list_field(std::string_view name, std::optional<std::vector<T>>& slot, Read read) {
	return FieldRule{.name = name, .action = [&slot, fn = std::move(read)](Body& value) {
		                 auto list = std::vector<T>{};
		                 return assign_list(list, value, fn).transform([&slot, &list] { slot = std::move(list); });
	                 }};
}

template<class Action>
[[nodiscard]] auto on_field(std::string_view name, Action action) {
	return FieldRule{.name = name, .action = std::move(action)};
}

inline constexpr auto reject_unknown = [](std::string_view, Body&) -> Decoded<void> { return refuse(Violation::UnknownField); };
inline constexpr auto defer_unknown = [](std::string_view, Body&) -> Decoded<void> { return {}; };

template<class Fallback, class... Rules>
[[nodiscard]] auto dispatch_member(std::string_view name, Body& member, Fallback const& fallback, Rules const&... rules) -> Decoded<void> {
	auto result = Decoded<void>{};
	auto const matched = ([&] {
		if (name == rules.name) {
			result = rules.action(member);
			return true;
		}
		return false;
	}() || ...);
	return matched ? std::move(result) : fallback(name, member);
}

template<class Fallback, class... Rules>
[[nodiscard]] auto read_object(Body& value, Fallback const& fallback, Rules const&... rules) -> Decoded<void> {
	return each_member(value, [&](std::string_view name, Body& member) { return dispatch_member(name, member, fallback, rules...); });
}

template<class Fallback, class... Rules>
[[nodiscard]] auto read_deferred(Body& value, std::vector<std::string>& seen, Fallback const& fallback, Rules const&... rules) -> Decoded<void> {
	return each_member(value, [&](std::string_view name, Body& member) {
		seen.emplace_back(name);
		return dispatch_member(name, member, fallback, rules...);
	});
}

template<class T>
[[nodiscard]] auto require(std::optional<T>& slot, std::string_view name) -> Decoded<T> {
	return slot ? Decoded<T>{std::move(*slot)} : refuse_at(name, Violation::MissingField);
}

template<class Fallback, class... Rules>
[[nodiscard]] auto read_typed(Body& value, std::vector<std::string>& seen, Fallback const& fallback, Rules const&... rules) -> Decoded<std::string> {
	auto type = std::optional<std::string>{};
	return read_deferred(value, seen, fallback, field("type", type, read_text), rules...).and_then([&] { return require(type, "type"); });
}

[[nodiscard]] auto check_allowed(std::span<std::string const> seen, std::span<std::string_view const> allowed) -> Decoded<void> {
	for (auto const& name : seen) {
		if (!std::ranges::contains(allowed, name)) {
			return refuse_at(name, Violation::UnknownField);
		}
	}
	return {};
}

[[nodiscard]] auto schema_of(Body& value) -> Decoded<std::optional<JsonText>> {
	return nullable<JsonText>(value, [](Body& inner) -> Decoded<JsonText> {
		return kind_of(inner).and_then([&inner](Kind kind) -> Decoded<JsonText> {
			return kind == Kind::Object ? lift(inner.capture()) : refuse(WrongShape{.expected = Expected::Object, .found = kind});
		});
	});
}

[[nodiscard]] auto any_boolean(Body& value) -> Decoded<void> {
	return nullable<bool>(value, read_bool).transform([](std::optional<bool>) {});
}

/** Parses a stringified JSON object (function call `arguments`) under `fragment_bounds`, kept verbatim. */
[[nodiscard]] auto parse_arguments(Body& value, Fragments& fragments) -> Decoded<JsonText> {
	return text(value)
	    .and_then([&fragments](std::string const& written) { return lift(fragments.read_copy(written)); })
	    .and_then([](Value<fragment_bounds> root) -> Decoded<JsonText> {
		    return kind_of(root).and_then([&root](Kind kind) -> Decoded<JsonText> {
			    return kind == Kind::Object ? lift(root.capture()) : refuse(WrongShape{.expected = Expected::Object, .found = kind});
		    });
	    })
	    .and_then([&fragments](JsonText held) {
		    return lift(fragments.finish()).transform([out = std::move(held)] mutable { return std::move(out); });
	    });
}

/** Neutral values accepted on unimplemented SDK fields; any non-neutral non-null value is refused. */
enum class Neutral : std::uint8_t {
	Null, AnyString, False, True, Zero, One, EmptyArray, Completed, Medium, Standard, Disabled, OrdinaryTier, AllTurns, DirectCaller,
	DirectCallers, Deprecated,
};

struct Tolerated { std::string_view name; Neutral neutral; };
struct NeutralWords { Neutral kind; std::string_view first; std::string_view second; };

inline constexpr auto neutral_words = std::array<NeutralWords, 6>{{
    {.kind = Neutral::Completed, .first = "completed", .second = ""},
    {.kind = Neutral::Medium, .first = "medium", .second = ""},
    {.kind = Neutral::Standard, .first = "standard", .second = ""},
    {.kind = Neutral::Disabled, .first = "disabled", .second = ""},
    {.kind = Neutral::OrdinaryTier, .first = "auto", .second = "default"},
    {.kind = Neutral::AllTurns, .first = "auto", .second = "all_turns"},
}};

template<Bounds B>
[[nodiscard]] auto holds_neutral(Value<B>& value, Neutral wanted) -> Decoded<bool> {
	if (auto const words = std::ranges::find(neutral_words, wanted, &NeutralWords::kind); words != neutral_words.end()) {
		return text(value).transform([words](std::string const& s) { return s == words->first || (!words->second.empty() && s == words->second); });
	}
	switch (wanted) {
	case Neutral::Null:
	case Neutral::Deprecated:
		return false;
	case Neutral::AnyString:
		return text(value).transform([](std::string const&) { return true; });
	case Neutral::False:
		return lift(value.as_boolean()).transform([](bool flag) { return !flag; });
	case Neutral::True:
		return lift(value.as_boolean());
	case Neutral::Zero:
		return lift(value.as_real()).transform([](double number) { return number == 0.0; });
	case Neutral::One:
		return lift(value.as_integer()).transform([](std::int64_t count) { return count == 1; });
	case Neutral::EmptyArray: {
		auto empty = true;
		auto const ok = each_element(value, [&empty](std::size_t, Value<B>&) -> Decoded<void> { empty = false; return {}; });
		return ok ? Decoded<bool>{empty} : std::unexpected(ok.error());
	}
	case Neutral::DirectCaller: {
		auto direct = false;
		auto other = false;
		auto const ok = each_member(value, [&](std::string_view name, Value<B>& m) -> Decoded<void> {
			if (name != "type") {
				other = true;
				return {};
			}
			auto const type = text(m);
			if (!type) {
				return std::unexpected(type.error());
			}
			direct = *type == "direct";
			return {};
		});
		return ok ? Decoded<bool>{direct && !other} : std::unexpected(ok.error());
	}
	case Neutral::DirectCallers: {
		auto direct = std::size_t{0};
		auto other = false;
		auto const ok = each_element(value, [&](std::size_t, Value<B>& elem) -> Decoded<void> {
			auto const caller = text(elem);
			if (!caller) {
				return std::unexpected(caller.error());
			}
			direct += *caller == "direct" ? 1 : 0;
			other = other || *caller != "direct";
			return {};
		});
		return ok ? Decoded<bool>{direct > 0 && !other} : std::unexpected(ok.error());
	}
	case Neutral::Completed:
	case Neutral::Medium:
	case Neutral::Standard:
	case Neutral::Disabled:
	case Neutral::OrdinaryTier:
	case Neutral::AllTurns:
		std::unreachable();
	}
	std::unreachable();
}

template<Bounds B>
[[nodiscard]] auto neutral(Value<B>& value, Neutral wanted) -> Decoded<void> {
	auto const kind = kind_of(value);
	if (!kind) {
		return std::unexpected(kind.error());
	}
	if (*kind == Kind::Null) {
		return lift(value.as_null());
	}
	auto const holds = holds_neutral(value, wanted);
	if (!holds) {
		return std::unexpected(holds.error());
	}
	return *holds ? Decoded<void>{} : refuse(wanted == Neutral::Deprecated ? Violation::Deprecated : Violation::Unsupported);
}

enum class UnknownPolicy : std::uint8_t { Reject, Defer };

template<UnknownPolicy Policy, std::size_t N>
[[nodiscard]] auto tolerated_fallback(std::array<Tolerated, N> const& table) {
	return [&table](std::string_view name, Body& member) -> Decoded<void> {
		if (auto const found = std::ranges::find(table, name, &Tolerated::name); found != table.end()) {
			return neutral(member, found->neutral);
		}
		return Policy == UnknownPolicy::Reject ? refuse(Violation::UnknownField) : Decoded<void>{};
	};
}

template<std::size_t N>
[[nodiscard]] auto refuse_type(std::array<std::string_view, N> const& defined, std::string_view type) -> std::unexpected<DecodeError> {
	return refuse_at("type", std::ranges::contains(defined, type) ? Violation::Unsupported : Violation::UnknownValue);
}

inline constexpr auto unserved_efforts = std::to_array<std::string_view>({"minimal", "medium", "max"});
inline constexpr auto unsupported_tool_types = std::to_array<std::string_view>({
    "file_search", "computer", "computer_use_preview", "web_search", "web_search_2025_08_26", "web_search_preview",
    "web_search_preview_2025_03_11", "mcp", "code_interpreter", "programmatic_tool_calling", "image_generation", "local_shell", "shell",
    "namespace", "tool_search", "apply_patch",
});
inline constexpr auto unsupported_choice_types = std::to_array<std::string_view>({
    "allowed_tools", "file_search", "web_search_preview", "computer", "computer_use_preview", "computer_use",
    "web_search_preview_2025_03_11", "image_generation", "code_interpreter", "mcp", "apply_patch", "shell", "programmatic_tool_calling",
});

enum class ApiDialect : std::uint8_t { Responses, Chat };

[[nodiscard]] auto decode_effort(Body& value, ApiDialect dialect) -> Decoded<Effort> {
	return text(value).and_then([dialect](std::string const& read) -> Decoded<Effort> {
		if (dialect == ApiDialect::Chat && read == "off") {
			return Effort::None;
		}
		if (auto const parsed = effort_names.parse(read)) {
			return *parsed;
		}
		if (!std::ranges::contains(unserved_efforts, read)) {
			return refuse(Violation::UnknownValue);
		}
		auto supported = std::vector<std::string>{};
		if (dialect == ApiDialect::Chat) {
			supported.emplace_back("off");
		}
		for (auto const& [label, unused] : effort_names.entries) {
			supported.emplace_back(label);
		}
		return refuse(UnsupportedValue{.supported = std::move(supported)});
	});
}

struct NamedSchemaDraft {
	std::optional<std::string> name;
	std::optional<std::string> description;
	std::optional<JsonText> schema;
};

[[nodiscard]] auto decode_named_schema(Body& value, std::string_view schema_key) -> Decoded<NamedSchemaDraft> {
	auto draft = NamedSchemaDraft{};
	return read_object(
	           value, reject_unknown, field("name", draft.name, read_text), opt_field("description", draft.description, read_text),
	           on_field(schema_key, [&](Body& m) { return schema_of(m).transform([&](std::optional<JsonText> s) { draft.schema = std::move(s); }); }),
	           on_field("strict", any_boolean))
	    .transform([&draft] { return std::move(draft); });
}

[[nodiscard]] auto decode_tool_choice(Body& value, ApiDialect dialect) -> Decoded<ToolChoice> {
	return kind_of(value).and_then([&](Kind kind) -> Decoded<ToolChoice> {
		if (kind == Kind::String) {
			return text(value).and_then([](std::string const& mode) -> Decoded<ToolChoice> {
				auto const parsed = tool_choice_names.parse(mode);
				return parsed ? Decoded<ToolChoice>{*parsed} : refuse(Violation::UnknownValue);
			});
		}
		if (kind != Kind::Object) {
			return refuse(WrongShape{.expected = Expected::ToolChoice, .found = kind});
		}
		auto name = std::optional<std::string>{};
		auto nested_fn = std::optional<std::optional<std::string>>{};
		auto seen = std::vector<std::string>{};
		auto const read_nested = [&](Body& m) -> Decoded<void> {
			auto inner = std::optional<std::string>{};
			return read_object(m, reject_unknown, field("name", inner, read_text)).transform([&] { nested_fn = std::move(inner); });
		};
		auto const typed = dialect == ApiDialect::Responses ? read_typed(value, seen, defer_unknown, field("name", name, read_text))
		                                                    : read_typed(value, seen, defer_unknown, on_field("function", read_nested));
		return typed.and_then([&](std::string const& checked_type) -> Decoded<ToolChoice> {
			auto const is_fn = checked_type == "function";
			if (!is_fn && (dialect != ApiDialect::Responses || checked_type != "custom")) {
				return refuse_type(unsupported_choice_types, checked_type);
			}
			auto constexpr resp_fields = std::to_array<std::string_view>({"type", "name"});
			auto constexpr chat_fields = std::to_array<std::string_view>({"type", "function"});
			if (auto const ok = check_allowed(seen, dialect == ApiDialect::Responses ? std::span<std::string_view const>{resp_fields}
			                                                                         : std::span<std::string_view const>{chat_fields});
			    !ok) {
				return std::unexpected(ok.error());
			}
			if (dialect == ApiDialect::Chat) {
				return require(nested_fn, "function").and_then([](std::optional<std::string> fn) -> Decoded<ToolChoice> {
					return fn ? Decoded<ToolChoice>{ForcedFunction{.name = std::move(*fn)}} : refuse_nested("function", "name", Violation::MissingField);
				});
			}
			return require(name, "name").transform([is_fn](std::string req_name) -> ToolChoice {
				return is_fn ? ToolChoice{ForcedFunction{.name = std::move(req_name)}} : ToolChoice{ForcedCustom{.name = std::move(req_name)}};
			});
		});
	});
}

[[nodiscard]] auto decode_text_format(Body& value, ApiDialect dialect) -> Decoded<TextFormat> {
	auto flat = NamedSchemaDraft{};
	auto nested = std::optional<NamedSchemaDraft>{};
	auto seen = std::vector<std::string>{};
	auto const read_nested = [](Body& inner) { return decode_named_schema(inner, "schema"); };
	auto const typed =
	    dialect == ApiDialect::Responses
	        ? read_typed(value, seen, defer_unknown, field("name", flat.name, read_text), opt_field("description", flat.description, read_text),
	                     on_field("schema", [&](Body& m) { return schema_of(m).transform([&](std::optional<JsonText> s) { flat.schema = std::move(s); }); }),
	                     on_field("strict", any_boolean))
	        : read_typed(value, seen, defer_unknown, field("json_schema", nested, read_nested));
	return typed.and_then([&](std::string const& checked_type) -> Decoded<TextFormat> {
		auto const mode = text_format_names.parse(checked_type);
		if (!mode && checked_type != "json_schema") {
			return refuse_at("type", Violation::UnknownValue);
		}
		auto constexpr mode_fields = std::to_array<std::string_view>({"type"});
		auto constexpr resp_fields = std::to_array<std::string_view>({"type", "name", "description", "schema", "strict"});
		auto constexpr chat_fields = std::to_array<std::string_view>({"type", "json_schema"});
		auto const allowed = mode ? std::span<std::string_view const>{mode_fields}
		                          : (dialect == ApiDialect::Responses ? std::span<std::string_view const>{resp_fields}
		                                                              : std::span<std::string_view const>{chat_fields});
		if (auto const ok = check_allowed(seen, allowed); !ok) {
			return std::unexpected(ok.error());
		}
		if (mode) {
			return *mode;
		}
		auto schema = dialect == ApiDialect::Chat ? require(nested, "json_schema") : Decoded<NamedSchemaDraft>{std::move(flat)};
		return std::move(schema).and_then([dialect](NamedSchemaDraft draft) -> Decoded<TextFormat> {
			auto const missing = [dialect](std::string_view key) {
				return dialect == ApiDialect::Chat ? refuse_nested("json_schema", key, Violation::MissingField)
				                                   : refuse_at(key, Violation::MissingField);
			};
			if (!draft.name) {
				return missing("name");
			}
			if (!draft.schema) {
				return missing("schema");
			}
			return JsonSchemaFormat{.name = std::move(*draft.name), .description = std::move(draft.description), .schema = std::move(*draft.schema)};
		});
	});
}

/** Shared owning body + fragment reader backing both `RequestDecoder` and `ChatRequestDecoder`. */
export template<class Request, class Parse>
class BodyDecoder {
public:
	[[nodiscard]] static auto make() -> core::Result<BodyDecoder, ReadError> {
		return Reader<request_bounds>::make().and_then([](Reader<request_bounds> body) {
			return Reader<fragment_bounds>::make().transform([req_body = std::move(body)](Fragments fragments) mutable {
				return BodyDecoder{std::make_unique<Reader<request_bounds>>(std::move(req_body)), std::make_unique<Fragments>(std::move(fragments))};
			});
		});
	}

	[[nodiscard]] auto decode(PaddedView text) -> core::Result<Request, DecodeError> { return run(lift(body_->read(text))); }
	[[nodiscard]] auto decode_copy(std::string_view text) -> core::Result<Request, DecodeError> { return run(lift(body_->read_copy(text))); }

private:
	BodyDecoder(std::unique_ptr<Reader<request_bounds>> body, std::unique_ptr<Fragments> fragments)
	    : body_{std::move(body)}, fragments_{std::move(fragments)} {}

	[[nodiscard]] auto run(Decoded<Body> root) -> core::Result<Request, DecodeError> {
		return std::move(root)
		    .and_then([this](Body body) {
			    return Parse{}(body, *fragments_).transform_error([](DecodeError error) {
				    std::ranges::reverse(error.path);
				    return error;
			    });
		    })
		    .and_then([this](Request decoded) {
			    return lift(body_->finish()).transform([out = std::move(decoded)] mutable { return std::move(out); });
		    });
	}

	std::unique_ptr<Reader<request_bounds>> body_;
	std::unique_ptr<Fragments> fragments_;
};

}
