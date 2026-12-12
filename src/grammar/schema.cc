// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:schema;

import std;
import engine.chat;
import engine.core;
import engine.json;
import engine.regex;
import :error;
import :builder;
import :literals;

namespace engine::grammar {

enum class Type : std::uint8_t { Null, Boolean, Integer, Number, String, Array, Object };

inline constexpr auto all_types = std::to_array<Type>({Type::Null, Type::Boolean, Type::Integer, Type::Number, Type::String, Type::Array, Type::Object});
inline constexpr auto type_names = core::EnumMap<Type, 7>{{{
    {"null", Type::Null}, {"boolean", Type::Boolean}, {"integer", Type::Integer}, {"number", Type::Number},
    {"string", Type::String}, {"array", Type::Array}, {"object", Type::Object},
}}};
static_assert(type_names.valid_unique());

struct Types {
	std::uint8_t bits;

	[[nodiscard]] static constexpr auto none() -> Types { return {.bits = 0}; }
	[[nodiscard]] static constexpr auto all() -> Types { return {.bits = 0x7f}; }
	[[nodiscard]] static constexpr auto only(Type t) -> Types { return {.bits = static_cast<std::uint8_t>(1U << std::to_underlying(t))}; }
	[[nodiscard]] constexpr auto contains(Type t) const -> bool { return ((unsigned{bits} >> std::to_underlying(t)) & 1U) != 0; }
	[[nodiscard]] constexpr auto with(Type t) const -> Types { return {.bits = static_cast<std::uint8_t>(bits | only(t).bits)}; }
	[[nodiscard]] constexpr auto joined(Types o) const -> Types { return {.bits = static_cast<std::uint8_t>(bits | o.bits)}; }
	[[nodiscard]] constexpr auto meet(Types o) const -> Types { return {.bits = static_cast<std::uint8_t>(bits & o.bits)}; }
	[[nodiscard]] constexpr auto empty() const -> bool { return bits == 0; }
	[[nodiscard]] constexpr auto operator==(Types const&) const -> bool = default;
};

[[nodiscard]] auto type_of(json::DomValue const& value) -> Type {
	return core::match(
	    value.held, [](json::DomNull) { return Type::Null; }, [](std::same_as<bool> auto) { return Type::Boolean; },
	    [](json::DomNumber const& n) { auto const d = read_decimal(n.text); return d && d->exponent >= 0 ? Type::Integer : Type::Number; },
	    [](std::string const&) { return Type::String; }, [](json::DomArray const&) { return Type::Array; },
	    [](json::DomObject const&) { return Type::Object; });
}

[[nodiscard]] constexpr auto admits(Types types, Type type) -> bool {
	return types.contains(type) || (type == Type::Integer && types.contains(Type::Number));
}

enum class Readback : std::uint8_t { Client, ChatFormat };
struct Place {
	std::span<std::string_view const> markers;
	Readback readback;
	regex::Expr top_numbers_excluded;
	std::span<chat::Cast const> top_casts;
};
enum class Extra : std::uint8_t { Unspecified, Closed, Schema };
enum class Union : std::uint8_t { AnyOf, OneOf };

struct Facets {
	std::optional<Types> types;
	bool nullable = false;
	std::optional<std::vector<json::DomValue>> values;
	std::optional<std::span<json::DomValue const>> choices;
	Union choice_kind = Union::AnyOf;
	std::optional<std::string> ref;
	std::optional<std::uint32_t> min_length;
	std::optional<std::uint32_t> max_length;
	std::optional<std::string> pattern;
	std::optional<Format> format;
	std::optional<Bound> minimum;
	std::optional<Bound> maximum;
	std::optional<json::DomValue const&> items;
	std::optional<std::uint32_t> min_items;
	std::optional<std::uint32_t> max_items;
	std::optional<std::span<json::DomMember const>> properties;
	std::vector<std::string> required;
	Extra extra = Extra::Unspecified;
	std::optional<json::DomValue const&> extra_schema;
	std::vector<std::string_view> constraints;

	[[nodiscard]] constexpr auto effective_types() const -> Types {
		auto const base = types.value_or(Types::all());
		return nullable ? base.with(Type::Null) : base;
	}
};

enum class Keyword : std::uint8_t {
	Type, Nullable, Enum, Const, AnyOf, OneOf, Format, Minimum, Maximum, ExclusiveMinimum, ExclusiveMaximum,
	MultipleOf, Items, Properties, Required, AdditionalProperties,
};

inline constexpr auto keyword_names = core::EnumMap<Keyword, 16>{{{
    {"type", Keyword::Type}, {"nullable", Keyword::Nullable}, {"enum", Keyword::Enum}, {"const", Keyword::Const},
    {"anyOf", Keyword::AnyOf}, {"oneOf", Keyword::OneOf}, {"format", Keyword::Format}, {"minimum", Keyword::Minimum},
    {"maximum", Keyword::Maximum}, {"exclusiveMinimum", Keyword::ExclusiveMinimum}, {"exclusiveMaximum", Keyword::ExclusiveMaximum},
    {"multipleOf", Keyword::MultipleOf}, {"items", Keyword::Items}, {"properties", Keyword::Properties},
    {"required", Keyword::Required}, {"additionalProperties", Keyword::AdditionalProperties},
}}};
static_assert(keyword_names.valid_unique());

[[nodiscard]] auto exact_readback(json::DomValue const& value, std::span<chat::Cast const> casts) -> bool {
	if (auto const number = core::alternative<json::DomNumber>(value.held)) {
		auto const result = chat::readback_number(casts, number->text);
		return result && read_decimal(*result) == read_decimal(number->text);
	}
	if (auto const list = core::alternative<json::DomArray>(value.held)) {
		return std::ranges::all_of(*list, [](auto const& item) { return exact_readback(item, {}); });
	}
	if (auto const obj = core::alternative<json::DomObject>(value.held)) {
		return std::ranges::all_of(obj->members, [](auto const& item) { return exact_readback(item.value, {}); });
	}
	return true;
}

// Normalization removed leading and trailing zeroes. Equal decimal-point positions can use plain digit order.
[[nodiscard]] auto less(Decimal const& a, Decimal const& b) -> bool {
	auto const magnitude = [](Decimal const& x, Decimal const& y) {
		if (x.digits.empty() || y.digits.empty()) { return !y.digits.empty(); }
		auto const left = core::narrow<std::int64_t>(x.digits.size()) + x.exponent;
		auto const right = core::narrow<std::int64_t>(y.digits.size()) + y.exponent;
		return left == right ? x.digits < y.digits : left < right;
	};
	return a.negative != b.negative ? a.negative : (a.negative ? magnitude(b, a) : magnitude(a, b));
}

[[nodiscard]] auto safe_bounds(Facets const& facets, Type type, std::span<chat::Cast const> casts) -> bool {
	if (casts.empty() && type == Type::Integer) { return true; }
	auto const strict = type == Type::Number && ((facets.minimum && facets.minimum->exclusive) || (facets.maximum && facets.maximum->exclusive));
	auto const endpoint = [&](std::optional<Bound> const& bound, Round side) {
		if (!bound) { return true; }
		auto const decimal = read_decimal(bound->literal).value();
		auto const safe = [&](std::string const& text) {
			auto const result = chat::readback_number(casts, text);
			auto const actual = result ? read_decimal(*result) : std::nullopt;
			if (!actual) { return false; }
			if (*actual == decimal) { return !bound->exclusive; }
			return side == Round::Up ? less(decimal, *actual) : less(*actual, decimal);
		};
		// The integer reader is monotone. Check the nearest emitted integer, including the step past a strict bound.
		if (!casts.empty()) {
			auto const n = integer_endpoint(bound, side);
			if (n && (!strict || n->magnitude.size() <= strict_number_chars) && !safe((n->negative ? "-" : "") + n->magnitude)) { return false; }
		}
		// A dot leaves at most 15 digits under the strict writer. Otherwise the dotted reader is monotone as well.
		if (type == Type::Integer || strict) { return true; }
		auto const parts = split(decimal);
		if (!parts || parts->whole.size() > max_integer_digits ||
		    core::narrow<std::int64_t>(decimal.digits.size()) + decimal.exponent < -std::int64_t{max_fraction_digits}) { return true; }
		return safe((decimal.negative ? "-" : "") + parts->whole + "." + (parts->fraction.empty() ? "0" : parts->fraction));
	};
	return endpoint(facets.minimum, Round::Up) && endpoint(facets.maximum, Round::Down);
}

inline constexpr auto count_keywords = std::to_array<std::pair<std::string_view, std::optional<std::uint32_t> Facets::*>>({
    {"minLength", &Facets::min_length}, {"maxLength", &Facets::max_length}, {"minItems", &Facets::min_items}, {"maxItems", &Facets::max_items},
});
inline constexpr auto string_keywords = std::to_array<std::pair<std::string_view, std::optional<std::string> Facets::*>>({
    {"$ref", &Facets::ref}, {"pattern", &Facets::pattern},
});
inline constexpr auto annotations = std::to_array<std::string_view>({
    "title", "description", "default", "examples", "$schema", "$id", "$comment", "deprecated", "readOnly", "writeOnly", "$defs", "definitions",
});

[[nodiscard]] auto as_count(json::DomValue const& value) -> std::optional<std::uint32_t> {
	auto const number = core::alternative<json::DomNumber>(value.held);
	auto const decimal = number ? read_decimal(number->text) : std::nullopt;
	if (!decimal || decimal->negative || decimal->exponent < 0) { return std::nullopt; }
	auto const parts = split(*decimal);
	if (!parts || parts->whole.size() > 9) { return std::nullopt; }
	auto out = std::uint32_t{0};
	auto const [ptr, ec] = std::from_chars(parts->whole.data(), std::to_address(parts->whole.end()), out);
	return !std::make_error_code(ec) && ptr == std::to_address(parts->whole.end()) ? std::optional{out} : std::nullopt;
}

[[nodiscard]] auto pointer(std::string const& path, std::string_view key) -> std::string {
	auto out = path + "/";
	for (auto const c : key) { out.append(c == '~' ? "~0" : c == '/' ? "~1" : std::string(1, c)); }
	return out;
}

[[nodiscard]] auto read_facets(json::DomObject const& schema, std::string const& path) -> Result<Facets> {
	auto facets = Facets{};
	auto const bad = [&path](std::string_view key) { return refuse(Refusal::SchemaValue, pointer(path, key)); };
	auto plain_bound = std::array<std::optional<json::DomValue const&>, 2>{};
	auto excl_bound = std::array<std::optional<json::DomValue const&>, 2>{};

	for (auto const& [key, value] : schema.members) {
		if (std::ranges::contains(annotations, key)) { continue; }
		if (auto const it = std::ranges::find(count_keywords, key, &std::pair<std::string_view, std::optional<std::uint32_t> Facets::*>::first);
		    it != count_keywords.end()) {
			auto const count = as_count(value);
			if (!count) { return bad(key); }
			facets.*it->second = *count;
			facets.constraints.push_back(key);
			continue;
		}
		if (auto const it = std::ranges::find(string_keywords, key, &std::pair<std::string_view, std::optional<std::string> Facets::*>::first);
		    it != string_keywords.end()) {
			auto const text = core::alternative<std::string>(value.held);
			if (!text) { return bad(key); }
			facets.*it->second = *text;
			facets.constraints.push_back(key);
			continue;
		}
		auto const kw = keyword_names.parse(key);
		if (!kw) { return refuse(Refusal::SchemaKeyword, pointer(path, key)); }
		switch (*kw) {
		case Keyword::Type: {
			auto types = Types::none();
			auto const add = [&types](json::DomValue const& name) -> bool {
				auto const text = core::alternative<std::string>(name.held);
				auto const type = text ? type_names.parse(*text) : std::nullopt;
				if (!type) { return false; }
				types = types.with(*type);
				return true;
			};
			if (auto const list = core::alternative<json::DomArray>(value.held)) {
				if (list->empty() || !std::ranges::all_of(*list, add)) { return refuse(Refusal::SchemaType, pointer(path, key)); }
			} else if (!add(value)) {
				return refuse(Refusal::SchemaType, pointer(path, key));
			}
			facets.types = types;
			continue;
		}
		case Keyword::Nullable: {
			auto const flag = core::alternative<bool>(value.held);
			if (!flag) { return bad(key); }
			facets.nullable = *flag;
			continue;
		}
		case Keyword::Enum:
		case Keyword::Const: {
			auto members = std::vector<json::DomValue>{};
			if (*kw == Keyword::Const) { members.push_back(value); }
			else if (auto const list = core::alternative<json::DomArray>(value.held)) { members = *list; }
			else { return bad(key); }
			if (facets.values) { std::erase_if(members, [&facets](json::DomValue const& m) { return !std::ranges::contains(*facets.values, m); }); }
			facets.values = std::move(members);
			break;
		}
		case Keyword::AnyOf:
		case Keyword::OneOf: {
			auto const list = core::alternative<json::DomArray>(value.held);
			if (!list || list->empty() || facets.choices) { return bad(key); }
			facets.choices = std::span<json::DomValue const>{*list};
			facets.choice_kind = *kw == Keyword::AnyOf ? Union::AnyOf : Union::OneOf;
			break;
		}
		case Keyword::Format: {
			auto const text = core::alternative<std::string>(value.held);
			if (!text) { return bad(key); }
			auto const fmt = format_named(*text);
			if (!fmt) { return refuse(Refusal::SchemaFormat, pointer(path, key)); }
			facets.format = *fmt;
			break;
		}
		case Keyword::Minimum:
		case Keyword::Maximum:
			if (!core::alternative<json::DomNumber>(value.held)) { return bad(key); }
			plain_bound.at(*kw == Keyword::Maximum ? 1U : 0U) = value;
			break;
		case Keyword::ExclusiveMinimum:
		case Keyword::ExclusiveMaximum:
			if (!core::alternative<json::DomNumber>(value.held) && !core::alternative<bool>(value.held)) { return bad(key); }
			excl_bound.at(*kw == Keyword::ExclusiveMaximum ? 1U : 0U) = value;
			break;
		case Keyword::MultipleOf: return refuse(Refusal::SchemaMultipleOf, pointer(path, key));
		case Keyword::Items:
			if (!core::alternative<json::DomObject>(value.held) && !core::alternative<bool>(value.held)) { return bad(key); }
			facets.items = value;
			break;
		case Keyword::Properties: {
			auto const members = core::alternative<json::DomObject>(value.held);
			if (!members) { return bad(key); }
			facets.properties = std::span<json::DomMember const>{members->members};
			break;
		}
		case Keyword::Required: {
			auto const list = core::alternative<json::DomArray>(value.held);
			if (!list) { return bad(key); }
			for (auto const& name : *list) {
				auto const text = core::alternative<std::string>(name.held);
				if (!text) { return bad(key); }
				facets.required.push_back(*text);
			}
			break;
		}
		case Keyword::AdditionalProperties:
			if (auto const flag = core::alternative<bool>(value.held)) { facets.extra = *flag ? Extra::Unspecified : Extra::Closed; }
			else if (core::alternative<json::DomObject>(value.held)) { facets.extra = Extra::Schema; facets.extra_schema = value; }
			else { return bad(key); }
			break;
		}
		facets.constraints.push_back(key);
	}

	auto const merge_bound = [&](std::size_t idx, std::string_view key) -> Result<std::optional<Bound>> {
		auto out = plain_bound.at(idx) ? std::optional{Bound{.literal = std::get<json::DomNumber>(plain_bound.at(idx)->held).text, .exclusive = false}} : std::nullopt;
		if (!excl_bound.at(idx)) { return out; }
		if (auto const flag = core::alternative<bool>(excl_bound.at(idx)->held)) {
			if (!out) { return bad(key); }
			out->exclusive = *flag;
			return out;
		}
		return out ? Result<std::optional<Bound>>{bad(key)}
		           : Result<std::optional<Bound>>{Bound{.literal = std::get<json::DomNumber>(excl_bound.at(idx)->held).text, .exclusive = true}};
	};
	auto low = merge_bound(0, "exclusiveMinimum");
	auto high = low ? merge_bound(1, "exclusiveMaximum") : std::unexpected(low.error());
	if (!high) { return std::unexpected(high.error()); }
	facets.minimum = std::move(*low);
	facets.maximum = std::move(*high);
	return facets;
}

struct Alternative { Symbol symbol; Types types; };
struct Usage { std::size_t properties = 0; std::size_t enum_values = 0; };
struct AnyString {};
struct SomeStrings { regex::Expr values; };
struct BoundedStrings { std::uint32_t min; std::uint32_t max; };
using StringLanguage = std::variant<AnyString, SomeStrings, BoundedStrings>;

[[nodiscard]] auto values_of(regex::Store& store, StringLanguage const& language) -> regex::Expr {
	return core::match(language, [&](AnyString) { return regex::any_text(store); }, [](SomeStrings const& s) { return s.values; },
	                   [&](BoundedStrings const& b) { return store.repeat(regex::any_character(store), b.min, b.max); });
}

[[nodiscard]] auto check_properties(std::span<json::DomMember const> properties, std::span<std::string const> required,
                                    Usage& usage, Bounds const& bounds, std::string const& props_at, std::string const& req_at) -> Result<void> {
	usage.properties += properties.size();
	if (usage.properties > bounds.properties) { return refuse(Refusal::SchemaTooMany, props_at); }
	for (auto const& name : required) {
		if (!std::ranges::contains(properties, name, &json::DomMember::name)) { return refuse(Refusal::SchemaKeyword, req_at); }
	}
	return {};
}

[[nodiscard]] auto exclude_names(regex::Store& store, regex::Expr allowed, std::span<json::DomMember const> properties) -> regex::Expr {
	auto names = std::vector<regex::Expr>{};
	names.reserve(properties.size());
	for (auto const& prop : properties) { names.push_back(store.literal(prop.name)); }
	return store.both(allowed, store.complement(store.any_of(names)));
}

/** Compiles JSON Schemas into grammar nonterminals matching exact JSON texts under `Place` constraints. */
class SchemaCompiler {
public:
	SchemaCompiler(Builder& builder, json::DomValue const& root, std::string root_path, Place place, Usage& usage)
	    : builder_{builder}, store_{builder.store()}, root_{root}, root_path_{std::move(root_path)}, place_{place},
	      forbidden_{any_literal(builder.store(), place.markers)}, usage_{usage} {}

	// oneOf checks unfiltered schema types, even when the reply template can read back only a subset.
	[[nodiscard]] auto branch(json::DomValue const& schema, std::string const& path, Types filter, std::size_t depth) -> Result<Alternative> {
		auto opened = open_schema(schema, path, depth);
		if (!opened) { return std::unexpected(opened.error()); }
		if (auto const flag = core::alternative<bool>(*opened)) {
			if (!*flag) { return Alternative{.symbol = builder_.nonterminal(), .types = Types::none()}; }
			return any(filter, path).transform([](Symbol s) { return Alternative{.symbol = s, .types = Types::all()}; });
		}
		auto const& facets = std::get<Facets>(*opened);
		if (facets.ref) { return reference(facets, path, filter, depth); }
		if (facets.choices) { return choices(facets, path, filter, depth); }
		auto const types = facets.effective_types().meet(filter);
		if (facets.values) { return enumeration(facets, path, types); }
		auto const out = builder_.nonterminal();
		for (auto const type : all_types) {
			if (!types.contains(type) || (type == Type::Integer && types.contains(Type::Number))) { continue; }
			auto alt = typed(facets, path, type, depth);
			if (!alt) { return std::unexpected(alt.error()); }
			if (*alt) { builder_.rule(out, {**alt}); }
		}
		return Alternative{.symbol = out, .types = facets.effective_types()};
	}

	[[nodiscard]] auto value(json::DomValue const& schema, std::string const& path, Types filter, std::size_t depth) -> Result<Symbol> {
		return branch(schema, path, filter, depth).transform([](Alternative alt) { return alt.symbol; });
	}

	/** A single lazy terminal owns the parameter delimiter even when many alternatives match the same text. */
	[[nodiscard]] auto strings() -> std::optional<StringLanguage> {
		if (raw_.empty()) { return std::nullopt; }
		if (raw_.size() == 1) { return raw_.front(); }
		auto languages = std::vector<regex::Expr>{};
		for (auto const& lang : raw_) {
			if (std::holds_alternative<AnyString>(lang)) { return AnyString{}; }
			languages.push_back(values_of(store_, lang));
		}
		return SomeStrings{.values = store_.any_of(languages)};
	}

	[[nodiscard]] auto any(Types filter, std::string const& path) -> Result<Symbol> {
		if (auto const cached = std::ranges::find(any_, filter, &std::pair<Types, Nonterminal>::first); cached != any_.end()) { return cached->second; }
		if (place_.readback == Readback::ChatFormat && (filter.contains(Type::Object) || filter.contains(Type::Array))) {
			return refuse(Refusal::SchemaOpenArgument, path);
		}
		auto const out = builder_.nonterminal();
		any_.emplace_back(filter, out);
		for (auto const type : all_types) {
			if (!filter.contains(type) || (type == Type::Integer && filter.contains(Type::Number))) { continue; }
			if (type == Type::Array || type == Type::Object) {
				auto const nest = Nest{nested_};
				auto inner = any(Types::all(), path);
				if (!inner) { return inner; }
				builder_.rule(out, {type == Type::Array ? list(*inner, 0, regex::unbounded) : open_object(*inner)});
			} else {
				auto alt = typed(Facets{}, path, type, 0);
				if (!alt) { return std::unexpected(alt.error()); }
				if (*alt) { builder_.rule(out, {**alt}); }
			}
		}
		return out;
	}

	[[nodiscard]] auto guarded(regex::Expr language) -> Symbol {
		return builder_.lexeme(store_.both(language, avoiding(store_, forbidden_)), Mode::Greedy, std::nullopt);
	}

	[[nodiscard]] auto guarded_literal(std::string_view text, regex::Expr after) -> Symbol {
		return std::ranges::any_of(place_.markers, [text](std::string_view m) { return text.contains(m); })
		           ? Symbol{builder_.nonterminal()}
		           : builder_.lexeme(store_.concat(store_.literal(text), after), Mode::Greedy, std::nullopt);
	}

private:
	class Nest {
	public:
		explicit Nest(std::size_t& depth) : depth_{depth} { ++depth_; }
		~Nest() { --depth_; }
		Nest(Nest const&) = delete;
		auto operator=(Nest const&) -> Nest& = delete;
		Nest(Nest&&) = delete;
		auto operator=(Nest&&) -> Nest& = delete;
	private:
		std::size_t& depth_;
	};

	[[nodiscard]] auto raw_top() const -> bool { return nested_ == 0 && place_.readback == Readback::ChatFormat; }

	[[nodiscard]] auto open_schema(json::DomValue const& schema, std::string const& path, std::size_t depth) -> Result<std::variant<bool, Facets>> {
		if (depth > builder_.bounds().schema_depth) { return refuse(Refusal::SchemaTooLarge, path); }
		if (auto const flag = core::alternative<bool>(schema.held)) { return std::variant<bool, Facets>{*flag}; }
		auto const obj = core::alternative<json::DomObject>(schema.held);
		if (!obj) { return refuse(Refusal::SchemaShape, path); }
		return read_facets(*obj, path).transform([](Facets f) -> std::variant<bool, Facets> { return std::move(f); });
	}

	[[nodiscard]] auto numeric(regex::Expr lang) -> regex::Expr { return nested_ == 0 ? store_.both(lang, store_.complement(place_.top_numbers_excluded)) : lang; }

	[[nodiscard]] static auto constrains_besides(Facets const& facets, std::initializer_list<std::string_view> allowed) -> std::optional<std::string_view> {
		for (auto const kw : facets.constraints) {
			if (!std::ranges::contains(allowed, kw)) { return kw; }
		}
		return (facets.types || facets.nullable) && !std::ranges::contains(allowed, std::string_view{"type"}) ? std::optional<std::string_view>{"type"} : std::nullopt;
	}

	[[nodiscard]] auto resolve(Facets const& facets, std::string const& path) const -> Result<std::pair<json::DomValue const&, std::string>> {
		auto const& ref = facets.ref.value();
		auto const at = pointer(path, "$ref");
		if (ref == "#") { return std::pair<json::DomValue const&, std::string>{root_, root_path_}; }
		for (auto const prefix : {std::string_view{"#/$defs/"}, std::string_view{"#/definitions/"}}) {
			if (!ref.starts_with(prefix)) { continue; }
			auto name = std::string{};
			for (auto i = prefix.size(); i < ref.size(); ++i) {
				if (ref[i] == '/') { return refuse(Refusal::SchemaReference, at); }
				if (ref[i] == '~' && i + 1 < ref.size() && (ref[i + 1] == '0' || ref[i + 1] == '1')) { name.push_back(ref[++i] == '0' ? '~' : '/'); }
				else { name.push_back(ref[i]); }
			}
			auto const root_obj = core::alternative<json::DomObject>(root_.held);
			auto const container = root_obj ? root_obj->find(prefix.substr(2, prefix.size() - 3)) : std::nullopt;
			auto const defs = container ? core::alternative<json::DomObject>(container->held) : std::nullopt;
			auto const target = defs ? defs->find(name) : std::nullopt;
			if (!target) { return refuse(Refusal::SchemaReference, at); }
			return std::pair<json::DomValue const&, std::string>{*target, pointer(root_path_ + std::string{prefix.substr(1, prefix.size() - 2)}, name)};
		}
		return refuse(Refusal::SchemaReference, at);
	}

	[[nodiscard]] auto reference(Facets const& facets, std::string const& path, Types filter, std::size_t depth) -> Result<Alternative> {
		if (auto const extra = constrains_besides(facets, {"$ref"})) { return refuse(Refusal::SchemaKeyword, pointer(path, *extra)); }
		auto target = resolve(facets, path);
		if (!target) { return std::unexpected(target.error()); }
		auto const key = std::tuple{target->second, filter.bits, nested_ == 0};
		if (auto const found = references_.find(key); found != references_.end()) {
			return place_.readback == Readback::ChatFormat && compiling_.contains(target->second)
			           ? Result<Alternative>{refuse(Refusal::SchemaRecursiveArgument, pointer(path, "$ref"))}
			           : Result<Alternative>{found->second};
		}
		auto const out = builder_.nonterminal();
		auto& cached = references_.emplace(key, Alternative{.symbol = out, .types = Types::all()}).first->second;
		compiling_.insert(target->second);
		auto body = branch(target->first, target->second, filter, depth + 1);
		compiling_.erase(target->second);
		if (!body) { return body; }
		builder_.rule(out, {body->symbol});
		cached.types = body->types;
		return cached;
	}

	[[nodiscard]] auto choices(Facets const& facets, std::string const& path, Types filter, std::size_t depth) -> Result<Alternative> {
		if (auto const extra = constrains_besides(facets, {"anyOf", "oneOf"})) { return refuse(Refusal::SchemaKeyword, pointer(path, *extra)); }
		auto const keyword = facets.choice_kind == Union::AnyOf ? "anyOf" : "oneOf";
		auto const out = builder_.nonterminal();
		auto seen = Types::none();
		auto constexpr numbers = Types::only(Type::Integer).with(Type::Number);
		for (auto const [i, choice] : std::views::enumerate(facets.choices.value())) {
			auto alt = branch(choice, std::format("{}/{}/{}", path, keyword, i), filter, depth + 1);
			if (!alt) { return alt; }
			if (facets.choice_kind == Union::OneOf &&
			    (!seen.meet(alt->types).empty() || (!seen.meet(numbers).empty() && !alt->types.meet(numbers).empty()))) {
				return refuse(Refusal::SchemaOneOf, pointer(path, keyword));
			}
			seen = seen.joined(alt->types);
			builder_.rule(out, {alt->symbol});
		}
		return Alternative{.symbol = out, .types = seen};
	}

	[[nodiscard]] auto enumeration(Facets const& facets, std::string const& path, Types types) -> Result<Alternative> {
		if (auto const extra = constrains_besides(facets, {"enum", "const", "type"})) { return refuse(Refusal::SchemaKeyword, pointer(path, *extra)); }
		usage_.enum_values += facets.values.value().size();
		if (usage_.enum_values > builder_.bounds().enum_values) { return refuse(Refusal::SchemaTooMany, pointer(path, "enum")); }
		auto const out = builder_.nonterminal();
		auto seen = Types::none();
		for (auto const& member : facets.values.value()) {
			auto const type = type_of(member);
			if (admits(facets.effective_types(), type)) { seen = seen.with(type); }
			if (!admits(types, type)) { continue; }
			if (type == Type::String && raw_top()) {
				raw_.emplace_back(SomeStrings{.values = store_.literal(std::get<std::string>(member.held))});
				continue;
			}
			if (place_.readback == Readback::ChatFormat && !exact_readback(member, raw_top() ? place_.top_casts : std::span<chat::Cast const>{})) {
				return refuse(Refusal::SchemaBound, pointer(path, "enum"));
			}
			auto const text = json::encode_dom(member, json::DomFormat::Spaced);
			auto const num = type == Type::Integer || type == Type::Number;
			builder_.rule(out, {num ? builder_.lexeme(numeric(store_.literal(text)), Mode::Greedy, std::nullopt) : guarded_literal(text, regex::empty)});
		}
		return Alternative{.symbol = out, .types = seen};
	}

	[[nodiscard]] auto string_lexeme(StringLanguage const& language) -> Symbol {
		return core::match(
		    language,
		    [this](AnyString) { return guarded(builder_.memo("json string", [this] { return any_json_string(store_); })); },
		    [this](BoundedStrings const& b) {
			    auto const avoid = avoiding(store_, forbidden_);
			    auto const text = store_.both(builder_.memo("json string", [this] { return any_json_string(store_); }), avoid);
			    return builder_.counted(text, Mode::Greedy, {.unit = Unit::JsonCharacter, .min = widened(b.min, 2), .max = widened(b.max, 2),
			                                                 .fallback = store_.both(json_strings(store_, b.min, b.max), avoid)});
		    },
		    [this](SomeStrings const& s) { return guarded(plain_json_string(store_, s.values)); });
	}

	[[nodiscard]] auto string_facets(Facets const& facets, std::string const& path) -> Result<StringLanguage> {
		if (!facets.min_length && !facets.max_length && !facets.pattern && !facets.format) { return AnyString{}; }
		auto parts = std::vector<regex::Expr>{regex::any_text(store_)};
		if (facets.min_length || facets.max_length) {
			auto const low = facets.min_length.value_or(0);
			auto const high = facets.max_length.value_or(regex::unbounded);
			if (low > high) { return SomeStrings{.values = regex::nothing}; }
			if (low > regex::max_repetition || (high != regex::unbounded && high > regex::max_repetition)) {
				return refuse(Refusal::SchemaTooLarge, pointer(path, "maxLength"));
			}
			if (!facets.pattern && !facets.format) { return BoundedStrings{.min = low, .max = high}; }
			parts.push_back(store_.repeat(regex::any_character(store_), low, high));
		}
		if (facets.pattern) {
			if (facets.pattern->size() > builder_.bounds().regex_bytes) { return refuse(Refusal::SchemaTooLarge, pointer(path, "pattern")); }
			auto parsed = regex::parse(store_, *facets.pattern, regex::Matching::Search);
			if (!parsed) { return refuse_regex(parsed.error(), pointer(path, "pattern")); }
			parts.push_back(*parsed);
		}
		if (facets.format) { parts.push_back(format_language(store_, *facets.format)); }
		return SomeStrings{.values = store_.all_of(parts)};
	}

	[[nodiscard]] auto typed(Facets const& facets, std::string const& path, Type type, std::size_t depth) -> Result<std::optional<Symbol>> {
		if (place_.readback == Readback::ChatFormat && (type == Type::Integer || type == Type::Number)) {
			auto const casts = raw_top() ? place_.top_casts : std::span<chat::Cast const>{};
			if (!safe_bounds(facets, type, casts)) {
				return refuse(Refusal::SchemaBound, path);
			}
		}
		switch (type) {
		case Type::Null: return std::optional<Symbol>{builder_.literal("null")};
		case Type::Boolean: {
			auto const out = builder_.nonterminal();
			builder_.rule(out, {builder_.literal("true")});
			builder_.rule(out, {builder_.literal("false")});
			return std::optional<Symbol>{out};
		}
		case Type::Integer: {
			auto const tag = [](std::optional<Bound> const& b) { return b ? std::format("{}{}", b->exclusive ? "(" : "[", b->literal) : std::string{}; };
			auto const range = builder_.memo(std::format("integer {} {}", tag(facets.minimum), tag(facets.maximum)), [&] {
				return integer_range(store_, facets.minimum, facets.maximum).value_or(regex::nothing);
			});
			return range == regex::nothing ? std::optional<Symbol>{} : std::optional<Symbol>{builder_.lexeme(numeric(range), Mode::Greedy, std::nullopt)};
		}
		case Type::Number: {
			if (!facets.minimum && !facets.maximum) {
				return std::optional<Symbol>{builder_.lexeme(numeric(builder_.memo("number", [this] { return any_number(store_); })), Mode::Greedy, std::nullopt)};
			}
			auto const range = real_range(store_, facets.minimum, facets.maximum);
			if (!range) {
				return range.error() == RealFault::Precision ? Result<std::optional<Symbol>>{refuse(Refusal::SchemaBound, path)}
				                                             : Result<std::optional<Symbol>>{std::nullopt};
			}
			return std::optional<Symbol>{builder_.lexeme(numeric(*range), Mode::Greedy, std::nullopt)};
		}
		case Type::String:
			return string_facets(facets, path).transform([this](StringLanguage lang) -> std::optional<Symbol> {
				if (!raw_top()) { return string_lexeme(lang); }
				raw_.push_back(lang);
				return std::nullopt;
			});
		case Type::Array: {
			auto const nest = Nest{nested_};
			auto elem = facets.items ? value(*facets.items, pointer(path, "items"), Types::all(), depth + 1) : any(Types::all(), pointer(path, "items"));
			return elem.transform([&](Symbol s) -> std::optional<Symbol> {
				auto const low = facets.min_items.value_or(0);
				auto const high = facets.max_items.value_or(regex::unbounded);
				return low > high ? std::nullopt : std::optional{list(s, low, high)};
			});
		}
		case Type::Object: return object(facets, path, depth);
		}
		std::unreachable();
	}

	[[nodiscard]] auto punct(std::string_view before, std::string_view text, std::string_view after) -> Symbol {
		return builder_.lexeme(punctuation(store_, before, text, after), Mode::Greedy, std::nullopt);
	}

	[[nodiscard]] auto list(Symbol item, std::uint32_t low, std::uint32_t high) -> Symbol {
		auto const out = builder_.nonterminal();
		auto const open = punct("", "[", " ");
		auto const close = punct(" ", "]", "");
		if (high == 0) { builder_.rule(out, {open, close}); }
		else { builder_.rule(out, {open, builder_.separated(item, punct(" ", ",", " "), low, high), close}); }
		return out;
	}

	[[nodiscard]] auto open_object(Symbol member_value) -> Symbol {
		auto const out = builder_.nonterminal();
		auto const member = builder_.nonterminal();
		builder_.rule(member, {guarded(any_json_string(store_)), punct(" ", ":", " "), member_value});
		builder_.rule(out, {punct("", "{", " "), builder_.separated(member, punct(" ", ",", " "), 0, regex::unbounded), punct(" ", "}", "")});
		return out;
	}

	[[nodiscard]] auto object(Facets const& facets, std::string const& path, std::size_t depth) -> Result<std::optional<Symbol>> {
		auto const properties = facets.properties.value_or(std::span<json::DomMember const>{});
		if (auto const ok = check_properties(properties, facets.required, usage_, builder_.bounds(), pointer(path, "properties"), pointer(path, "required")); !ok) {
			return std::unexpected(ok.error());
		}
		auto const open = facets.extra != Extra::Closed;
		if (open && place_.readback == Readback::ChatFormat) { return refuse(Refusal::SchemaOpenArgument, path); }
		auto const comma = punct(" ", ",", " ");
		auto const colon = punct(" ", ":", " ");
		auto const count = properties.size();
		auto rest = std::vector<std::array<Nonterminal, 2>>(count + 1);
		rest[count] = {builder_.nonterminal(), builder_.nonterminal()};
		if (open) {
			auto const nest = Nest{nested_};
			auto extra_value = facets.extra == Extra::Schema ? value(facets.extra_schema.value(), pointer(path, "additionalProperties"), Types::all(), depth + 1)
			                                                 : any(Types::all(), pointer(path, "additionalProperties"));
			if (!extra_value) { return std::unexpected(extra_value.error()); }
			auto const member = builder_.nonterminal();
			builder_.rule(member, {guarded(plain_json_string(store_, exclude_names(store_, regex::any_text(store_), properties))), colon, *extra_value});
			auto const with_comma = builder_.nonterminal();
			builder_.rule(with_comma, {comma, member});
			auto const tail = builder_.star(with_comma);
			builder_.rule(rest[count][1], {});
			builder_.rule(rest[count][1], {member, tail});
			builder_.rule(rest[count][0], {tail});
		} else {
			builder_.rule(rest[count][0], {});
			builder_.rule(rest[count][1], {});
		}
		for (auto index = count; index > 0; --index) {
			auto const& prop = properties[index - 1];
			auto prop_value = [&] {
				auto const nest = Nest{nested_};
				return value(prop.value, pointer(pointer(path, "properties"), prop.name), Types::all(), depth + 1);
			}();
			if (!prop_value) { return std::unexpected(prop_value.error()); }
			auto name = std::string{};
			json::put_string(name, prop.name);
			auto const member = builder_.nonterminal();
			builder_.rule(member, {guarded_literal(name, regex::empty), colon, *prop_value});
			auto const required = std::ranges::contains(facets.required, prop.name);
			rest[index - 1] = {builder_.nonterminal(), builder_.nonterminal()};
			for (auto const first : {std::size_t{0}, std::size_t{1}}) {
				auto const self = rest[index - 1][first];
				builder_.rule(self, first == 1 ? std::vector<Symbol>{member, rest[index][0]} : std::vector<Symbol>{comma, member, rest[index][0]});
				if (!required) { builder_.rule(self, {rest[index][first]}); }
			}
		}
		auto const out = builder_.nonterminal();
		builder_.rule(out, {punct("", "{", " "), rest[0][1], punct(" ", "}", "")});
		return std::optional<Symbol>{out};
	}

	Builder& builder_;
	regex::Store& store_;
	json::DomValue const& root_;
	std::string root_path_;
	Place place_;
	regex::Expr forbidden_;
	Usage& usage_;
	std::vector<std::pair<Types, Nonterminal>> any_;
	std::map<std::tuple<std::string, std::uint8_t, bool>, Alternative> references_;
	std::vector<StringLanguage> raw_;
	std::set<std::string> compiling_;
	std::size_t nested_ = 0;
};

inline constexpr auto call_markers = std::to_array<std::string_view>({"<parameter=", "</parameter>", "</function>"});
inline constexpr std::string_view parameter_close = "\n</parameter>\n";
static_assert(std::ranges::none_of(parameter_close, [](char c) { return (static_cast<unsigned char>(c) & 0x80U) != 0; }));

[[nodiscard]] auto captured_words(Builder& builder, std::span<chat::Cast const> casts) -> regex::Expr {
	auto& store = builder.store();
	auto words = std::vector<regex::Expr>{};
	if (std::ranges::contains(casts, chat::Cast::Null)) { words.push_back(store.literal("null")); words.push_back(store.literal("None")); }
	if (std::ranges::contains(casts, chat::Cast::Boolean)) { words.push_back(regex_of(store, "(?i:true|false)|1|0")); }
	auto const space = builder.memo("cast spaces", [&store] { return regex_of(store, R"([\x09-\x0d\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*)"); });
	return store.sequence(std::array{space, store.any_of(words), space});
}

[[nodiscard]] constexpr auto reads_back(chat::Cast cast) -> Types {
	switch (cast) {
	case chat::Cast::Null: return Types::only(Type::Null);
	case chat::Cast::Boolean: return Types::only(Type::Boolean);
	case chat::Cast::Integer: return Types::only(Type::Integer);
	case chat::Cast::Number: return Types::only(Type::Number).with(Type::Integer);
	case chat::Cast::Object: return Types::only(Type::Object);
	case chat::Cast::Array: return Types::only(Type::Array);
	}
	std::unreachable();
}

[[nodiscard]] auto parameter_text(Builder& builder) -> regex::Expr {
	return builder.memo("raw argument", [&store = builder.store()] {
		// The reserved control byte is invalid UTF-8. The reader consumes a final CR with the delimiter.
		auto const text = regex::any_text(store);
		auto const final_cr = store.concat(text, store.literal("\r"));
		return store.all_of(std::array{text, avoiding(store, any_literal(store, call_markers)), store.complement(final_cr)});
	});
}

[[nodiscard]] auto raw_value(Builder& builder, StringLanguage const& language, regex::Expr excluded) -> Symbol {
	auto& store = builder.store();
	auto const readable = store.both(parameter_text(builder), store.complement(excluded));
	auto const shape = [&](regex::Expr values) { return store.concat(store.both(values, readable), store.literal(parameter_close)); };
	if (auto const b = core::alternative<BoundedStrings>(language)) {
		auto const closing = core::narrow<std::uint32_t>(parameter_close.size());
		return builder.counted(shape(regex::everything), Mode::Lazy, {.unit = Unit::Character, .min = widened(b->min, closing), .max = widened(b->max, closing), .fallback = shape(values_of(store, language))});
	}
	return builder.lexeme(shape(values_of(store, language)), Mode::Lazy, std::nullopt);
}

[[nodiscard]] auto argument(Builder& builder, json::DomValue const& root, json::DomValue const& schema,
                            std::string const& path, Usage& usage) -> Result<Symbol> {
	auto& store = builder.store();
	auto const casts = chat::casts_of(schema);
	auto json_types = Types::none();
	for (auto const cast : casts) { json_types = json_types.joined(reads_back(cast)); }
	auto const boolean = std::ranges::find(casts, chat::Cast::Boolean);
	auto const numeric = std::ranges::find_if(casts, [](chat::Cast c) { return c == chat::Cast::Integer || c == chat::Cast::Number; });
	auto const excluded = boolean != casts.end() && boolean < numeric ? store.either(store.literal("0"), store.literal("1")) : regex::nothing;
	auto compiler = SchemaCompiler{builder, root, "", {.markers = call_markers, .readback = Readback::ChatFormat, .top_numbers_excluded = excluded, .top_casts = casts}, usage};
	auto value = compiler.branch(schema, path, json_types.with(Type::String), 0);
	if (!value) { return std::unexpected(value.error()); }
	auto const strings = compiler.strings();
	if (strings && std::ranges::any_of(casts, [](chat::Cast c) { return c != chat::Cast::Null && c != chat::Cast::Boolean; })) {
		return refuse(Refusal::SchemaStringUnion, path);
	}
	auto const out = builder.nonterminal();
	if (strings) { builder.rule(out, {raw_value(builder, *strings, casts.empty() ? regex::nothing : captured_words(builder, casts))}); }
	if (!json_types.empty()) { builder.rule(out, {value->symbol, builder.literal(parameter_close)}); }
	// A false schema can only be omitted. The enclosing object's required list decides whether that is possible.
	return !strings && json_types.empty() && !value->types.empty() ? Result<Symbol>{refuse(Refusal::Empty, path)} : Result<Symbol>{out};
}

[[nodiscard]] auto writable_name(std::string_view name) -> bool {
	return !name.empty() && !name.contains('<') && !name.contains('>') && !name.contains('\n');
}

/** Compiles a function tool's `parameters` schema into Qwen4 `<parameter=NAME>\n...\n</parameter>\n` rules. */
[[nodiscard]] auto parameters(Builder& builder, json::DomValue const& root, std::string const& path, Usage& usage) -> Result<Symbol> {
	auto const obj = core::alternative<json::DomObject>(root.held);
	if (!obj) { return refuse(Refusal::ToolParameters, path); }
	auto facets = read_facets(*obj, path);
	if (!facets) { return std::unexpected(facets.error()); }
	if (facets->ref || facets->choices || facets->values || (facets->types && *facets->types != Types::only(Type::Object)) || facets->nullable) {
		return refuse(Refusal::ToolParameters, path);
	}
	auto const properties = facets->properties.value_or(std::span<json::DomMember const>{});
	if (auto const ok = check_properties(properties, facets->required, usage, builder.bounds(), path, pointer(path, "required")); !ok) {
		return std::unexpected(ok.error());
	}
	auto& store = builder.store();
	auto const count = properties.size();
	auto rest = std::vector<Nonterminal>(count + 1);
	rest[count] = builder.nonterminal();
	if (facets->extra == Extra::Closed) {
		builder.rule(rest[count], {});
	} else {
		auto values = std::optional<StringLanguage>{AnyString{}};
		if (facets->extra == Extra::Schema) {
			auto compiler = SchemaCompiler{builder, root, "", {.markers = call_markers, .readback = Readback::ChatFormat, .top_numbers_excluded = regex::nothing, .top_casts = {}}, usage};
			auto read = compiler.value(facets->extra_schema.value(), pointer(path, "additionalProperties"), Types::only(Type::String), 0);
			if (!read) { return std::unexpected(read.error()); }
			values = compiler.strings();
		}
		auto const other_names = exclude_names(store, regex_of(store, R"([^\n<>]+)"), properties);
		auto const extra = builder.nonterminal();
		if (values) {
			auto const open = builder.lexeme(store.sequence(std::array{store.literal("<parameter="), other_names, store.literal(">\n")}), Mode::Greedy, std::nullopt);
			builder.rule(extra, {open, raw_value(builder, *values, regex::nothing)});
		}
		builder.rule(rest[count], {builder.star(extra)});
	}
	for (auto index = count; index > 0; --index) {
		auto const& prop = properties[index - 1];
		auto const at = pointer(pointer(path, "properties"), prop.name);
		if (!writable_name(prop.name)) { return refuse(Refusal::ToolName, at); }
		auto value = argument(builder, root, prop.value, at, usage);
		if (!value) { return value; }
		rest[index - 1] = builder.nonterminal();
		builder.rule(rest[index - 1], {builder.literal(std::format("<parameter={}>\n", prop.name)), *value, rest[index]});
		if (!std::ranges::contains(facets->required, prop.name)) { builder.rule(rest[index - 1], {rest[index]}); }
	}
	return rest[0];
}

}
