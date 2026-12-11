// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json_model;

import std;
import engine.core;
import engine.json;

/**
 * Oracle model for JSON tests: plain recursive DOM with path accessors, independent UTF-8 and JSON serializer,
 * seeded generators (including OpenAI request/response shapes), and bound measures.
 */
namespace engine::json_model {

export struct Model;
export using Elements = std::vector<Model>;
export using Members = std::vector<std::pair<std::string, Model>>;
export using json::Step;

export struct Model {
	std::variant<std::nullptr_t, bool, std::int64_t, double, std::string, Elements, Members> value;

	[[nodiscard]] auto at(std::span<Step const> path) const -> std::optional<Model const&>;
	[[nodiscard]] auto at(std::initializer_list<Step> path) const -> std::optional<Model const&> { return at({path.begin(), path.size()}); }
	[[nodiscard]] auto at(std::string_view key) const -> std::optional<Model const&> { return at({Step{key}}); }
	[[nodiscard]] auto at(std::size_t index) const -> std::optional<Model const&> { return at({Step{index}}); }

	template<class T> [[nodiscard]] auto get_at(std::initializer_list<Step> path) const -> std::optional<T const&> {
		auto const node = at(path);
		return node ? core::alternative<T>(node->value) : std::nullopt;
	}
	template<class Out, class Held> [[nodiscard]] auto copy_at(std::initializer_list<Step> path) const -> std::optional<Out> {
		auto const held = get_at<Held>(path);
		return held ? std::optional<Out>{*held} : std::nullopt;
	}

	[[nodiscard]] auto string_at(std::initializer_list<Step> path) const -> std::optional<std::string_view> { return copy_at<std::string_view, std::string>(path); }
	[[nodiscard]] auto string_at(std::string_view key) const -> std::optional<std::string_view> { return string_at({Step{key}}); }
	[[nodiscard]] auto int_at(std::initializer_list<Step> path) const -> std::optional<std::int64_t> { return copy_at<std::int64_t, std::int64_t>(path); }
	[[nodiscard]] auto int_at(std::string_view key) const -> std::optional<std::int64_t> { return int_at({Step{key}}); }
	[[nodiscard]] auto real_at(std::initializer_list<Step> path) const -> std::optional<double> { return copy_at<double, double>(path); }
	[[nodiscard]] auto real_at(std::string_view key) const -> std::optional<double> { return real_at({Step{key}}); }
	[[nodiscard]] auto bool_at(std::initializer_list<Step> path) const -> std::optional<bool> { return copy_at<bool, bool>(path); }
	[[nodiscard]] auto bool_at(std::string_view key) const -> std::optional<bool> { return bool_at({Step{key}}); }
	[[nodiscard]] auto array_at(std::initializer_list<Step> path) const -> std::optional<Elements const&> { return get_at<Elements>(path); }
	[[nodiscard]] auto array_at(std::string_view key) const -> std::optional<Elements const&> { return array_at({Step{key}}); }
	[[nodiscard]] auto object_at(std::initializer_list<Step> path) const -> std::optional<Members const&> { return get_at<Members>(path); }
	[[nodiscard]] auto object_at(std::string_view key) const -> std::optional<Members const&> { return object_at({Step{key}}); }
	[[nodiscard]] auto is_null_at(std::initializer_list<Step> path) const -> bool { return get_at<std::nullptr_t>(path).has_value(); }
};

auto Model::at(std::span<Step const> path) const -> std::optional<Model const&> {
	if (path.empty()) {
		return *this;
	}
	if (auto const key = core::alternative<std::string_view>(path.front())) {
		auto const members = core::alternative<Members>(value);
		if (!members) {
			return std::nullopt;
		}
		auto const found = std::ranges::find(*members, *key, &std::pair<std::string, Model>::first);
		return found == members->end() ? std::nullopt : found->second.at(path.subspan(1));
	}
	auto const elements = core::alternative<Elements>(value);
	auto const index = std::get<std::size_t>(path.front());
	return elements && index < elements->size() ? (*elements)[index].at(path.subspan(1)) : std::nullopt;
}

export [[nodiscard]] auto object(Members members) -> Model { return Model{.value = std::move(members)}; }
export [[nodiscard]] auto array(Elements elements) -> Model { return Model{.value = std::move(elements)}; }
export [[nodiscard]] auto text(std::string_view value) -> Model { return Model{.value = std::string{value}}; }
export [[nodiscard]] auto integer(std::uint64_t value) -> Model { return Model{.value = static_cast<std::int64_t>(value)}; }
export [[nodiscard]] auto signed_integer(std::int64_t value) -> Model { return Model{.value = value}; }
export [[nodiscard]] auto real(double value) -> Model { return Model{.value = value}; }
export [[nodiscard]] auto boolean(bool value) -> Model { return Model{.value = value}; }
export [[nodiscard]] auto null() -> Model { return Model{.value = nullptr}; }

/** Sorts every object's members by key so fixtures compare independent of emission order. */
export [[nodiscard]] auto canonical(Model value) -> Model {
	if (auto const elements = core::alternative<Elements>(value.value)) {
		for (auto& element : *elements) {
			element = canonical(std::move(element));
		}
	} else if (auto const members = core::alternative<Members>(value.value)) {
		for (auto& [name, inner] : *members) {
			inner = canonical(std::move(inner));
		}
		std::ranges::sort(*members, {}, &std::pair<std::string, Model>::first);
	}
	return value;
}

export enum class Spelling : std::uint8_t { Raw, Escaped };
export enum class Spacing : std::uint8_t { Compact, Random };
export struct Style { Spelling spelling; Spacing spacing; };
export inline constexpr Style compact_style{.spelling = Spelling::Raw, .spacing = Spacing::Compact};

export template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto make_reader_with() -> std::unique_ptr<json::Reader<B>> {
	auto reader = json::Reader<B>::make();
	core::invariant(reader.has_value());
	return std::make_unique<json::Reader<B>>(std::move(*reader));
}
export [[nodiscard]] auto make_reader() -> std::unique_ptr<json::Reader<json::request_bounds>> { return make_reader_with<json::request_bounds>(); }

export [[nodiscard]] auto coin(std::mt19937_64& rng) -> bool { return (rng() % 2) == 0; }
export template<class T> [[nodiscard]] auto maybe(std::mt19937_64& rng, T value) -> std::optional<T> {
	return coin(rng) ? std::optional<T>{std::move(value)} : std::nullopt;
}
export template<class F> [[nodiscard]] auto random_vec(std::mt19937_64& rng, std::size_t max_count, F const& make) {
	using T = std::invoke_result_t<F const&>;
	auto out = std::vector<T>{};
	for (auto n = rng() % (max_count + 1); n > 0; --n) {
		out.push_back(make());
	}
	return out;
}
export [[nodiscard]] auto random_style(std::mt19937_64& rng) -> Style {
	return Style{.spelling = coin(rng) ? Spelling::Raw : Spelling::Escaped, .spacing = coin(rng) ? Spacing::Compact : Spacing::Random};
}
export [[nodiscard]] auto random_id(std::mt19937_64& rng, std::string_view prefix) -> std::string {
	return std::format("{}{}", prefix, rng() % 100000);
}
export [[nodiscard]] auto random_effort(std::mt19937_64& rng) -> json::Effort {
	auto constexpr efforts = std::array{json::Effort::None, json::Effort::Low, json::Effort::High, json::Effort::XHigh};
	return efforts[rng() % efforts.size()];
}

/** Independent UTF-8 encoder for oracle tests (arithmetic on scalar values). */
export [[nodiscard]] auto utf8(char32_t scalar) -> std::string {
	auto const v = std::uint32_t{scalar};
	auto bytes = std::string{};
	auto const put = [&bytes](std::uint32_t b) { bytes.push_back(std::bit_cast<char>(static_cast<std::uint8_t>(b))); };
	if (v < 0x80U) {
		put(v);
		return bytes;
	}
	auto const shift = v < 0x800U ? 6U : (v < 0x10000U ? 12U : 18U);
	auto const lead = v < 0x800U ? 0xC0U : (v < 0x10000U ? 0xE0U : 0xF0U);
	put(lead + (v >> shift));
	for (auto s = shift; s > 0; s -= 6U) {
		put(0x80U + ((v >> (s - 6U)) & 0x3FU));
	}
	return bytes;
}

/** Independent UTF-8 decoder rejecting overlong forms, surrogates, and >U+10FFFF. */
export [[nodiscard]] auto decode_utf8(std::string_view text) -> std::optional<std::vector<char32_t>> {
	auto scalars = std::vector<char32_t>{};
	for (auto at = std::size_t{0}; at < text.size();) {
		auto const lead = std::uint32_t{std::bit_cast<std::uint8_t>(text[at])};
		auto const len = lead < 0x80U ? 1U : lead >= 0xF0U && lead < 0xF8U ? 4U : lead >= 0xE0U && lead < 0xF0U ? 3U : lead >= 0xC0U && lead < 0xE0U ? 2U : 0U;
		if (len == 0 || at + len > text.size()) {
			return std::nullopt;
		}
		auto value = len == 1 ? lead : len == 2 ? lead & 0x1FU : len == 3 ? lead & 0x0FU : lead & 0x07U;
		for (auto i = std::size_t{1}; i < len; ++i) {
			auto const byte = std::uint32_t{std::bit_cast<std::uint8_t>(text[at + i])};
			if ((byte & 0xC0U) != 0x80U) {
				return std::nullopt;
			}
			value = (value << 6U) | (byte & 0x3FU);
		}
		if (value > 0x10FFFFU || (value >= 0xD800U && value <= 0xDFFFU) || utf8(char32_t{value}).size() != len) {
			return std::nullopt;
		}
		scalars.push_back(char32_t{value});
		at += len;
	}
	return scalars;
}

export [[nodiscard]] auto number_text(Model const& model) -> std::string {
	auto digits = std::array<char, 40>{};
	auto const is_real = std::holds_alternative<double>(model.value);
	auto const written = is_real ? std::to_chars(digits.data(), std::to_address(digits.end()), std::get<double>(model.value))
	                             : std::to_chars(digits.data(), std::to_address(digits.end()), std::get<std::int64_t>(model.value));
	auto out = std::string{digits.data(), written.ptr};
	if (is_real && out.find_first_of(".e") == std::string::npos) {
		out += ".0";
	}
	return out;
}

auto put_space(std::string& out, Style style, std::mt19937_64& rng) -> void {
	if (style.spacing == Spacing::Compact) {
		return;
	}
	auto constexpr spaces = std::string_view{" \t\n\r"};
	for (auto n = rng() % 3; n > 0; --n) {
		out.push_back(spaces[rng() % spaces.size()]);
	}
}

export auto put_string(std::string& out, std::string_view text, Spelling spelling) -> void {
	auto const put_unit = [&out](std::uint32_t unit) { out += std::format("\\u{:04X}", unit); };
	out.push_back('"');
	for (auto const scalar : decode_utf8(text).value()) {
		auto const v = std::uint32_t{scalar};
		if (v == '"' || v == '\\') {
			out += std::string{'\\', static_cast<char>(v)};
		} else if (v == '\n' || v == '\t') {
			out += v == '\n' ? "\\n" : "\\t";
		} else if (v < 0x20U || (v >= 0x80U && v < 0x10000U && spelling == Spelling::Escaped)) {
			put_unit(v);
		} else if (v < 0x80U || spelling == Spelling::Raw) {
			out += utf8(scalar);
		} else {
			put_unit(0xD800U + ((v - 0x10000U) >> 10U));
			put_unit(0xDC00U + ((v - 0x10000U) & 0x3FFU));
		}
	}
	out.push_back('"');
}

export auto serialize_into(std::string& out, Model const& model, Style style, std::mt19937_64& rng) -> void {
	put_space(out, style, rng);
	auto const put_seq = [&](char open, char close, auto const& range, auto const& emit) {
		out.push_back(open);
		for (auto const [i, item] : std::views::enumerate(range)) {
			if (i > 0) {
				out.push_back(',');
			}
			emit(item);
		}
		put_space(out, style, rng);
		out.push_back(close);
	};
	core::match(
	    model.value,
	    [&](std::same_as<std::nullptr_t> auto) { out += "null"; },
	    [&](std::same_as<bool> auto b) { out += b ? "true" : "false"; },
	    [&](std::string const& s) { put_string(out, s, style.spelling); },
	    [&](Elements const& elems) { put_seq('[', ']', elems, [&](Model const& e) { serialize_into(out, e, style, rng); }); },
	    [&](Members const& members) {
		    put_seq('{', '}', members, [&](auto const& entry) {
			    put_space(out, style, rng);
			    put_string(out, entry.first, style.spelling);
			    put_space(out, style, rng);
			    out.push_back(':');
			    serialize_into(out, entry.second, style, rng);
		    });
	    },
	    [&](auto const&) { out += number_text(model); });
	put_space(out, style, rng);
}

export [[nodiscard]] auto serialize(Model const& model, Style style, std::mt19937_64& rng) -> std::string {
	auto out = std::string{};
	serialize_into(out, model, style, rng);
	return out;
}

/** Structural equality with bitwise double comparison (distinguishing `-0.0` from `+0.0`). */
export [[nodiscard]] auto same(Model const& left, Model const& right) -> bool {
	if (left.value.index() != right.value.index()) {
		return false;
	}
	return core::match(
	    left.value,
	    [](std::same_as<std::nullptr_t> auto) { return true; },
	    [&](std::same_as<double> auto d) { return std::bit_cast<std::uint64_t>(d) == std::bit_cast<std::uint64_t>(std::get<double>(right.value)); },
	    [&](Elements const& elems) { return std::ranges::equal(elems, std::get<Elements>(right.value), same); },
	    [&](Members const& members) {
		    return std::ranges::equal(members, std::get<Members>(right.value), [](auto const& a, auto const& b) { return a.first == b.first && same(a.second, b.second); });
	    },
	    [&](auto const& scalar) { return scalar == std::get<std::remove_cvref_t<decltype(scalar)>>(right.value); });
}

export template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto model_of(json::Value<B> value) -> core::Result<Model, json::ReadError> {
	auto const wrap = [](auto read) { return read.transform([](auto v) { return Model{.value = v}; }); };
	auto const read_all = [](auto container, auto& out, auto const& push) -> core::Result<void, json::ReadError> {
		while (true) {
			auto next = container.next();
			if (!next || !*next) {
				return next ? core::Result<void, json::ReadError>{} : std::unexpected(next.error());
			}
			if (auto const ok = push(out, std::move(**next)); !ok) {
				return ok;
			}
		}
	};
	return value.kind().and_then([&](json::Kind kind) -> core::Result<Model, json::ReadError> {
		switch (kind) {
		case json::Kind::Null: return value.as_null().transform([] { return null(); });
		case json::Kind::Boolean: return wrap(value.as_boolean());
		case json::Kind::Integer: return wrap(value.as_integer());
		case json::Kind::Real: return wrap(value.as_real());
		case json::Kind::String: return value.as_string().transform([](std::string_view s) { return text(s); });
		case json::Kind::Array:
			return value.as_array().and_then([&](json::Array<B> arr) {
				auto elems = Elements{};
				return read_all(std::move(arr), elems, [](Elements& out, json::Value<B> elem) {
					return model_of(std::move(elem)).transform([&out](Model m) { out.push_back(std::move(m)); });
				}).transform([&elems] { return array(std::move(elems)); });
			});
		case json::Kind::Object:
			return value.as_object().and_then([&](json::Object<B> obj) {
				auto members = Members{};
				return read_all(std::move(obj), members, [](Members& out, json::Member<B> member) {
					auto key = std::string{member.name};
					return model_of(std::move(member.value)).transform([&out, &key](Model m) { out.emplace_back(std::move(key), std::move(m)); });
				}).transform([&members] { return object(std::move(members)); });
			});
		}
		std::unreachable();
	});
}

export template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto read_model(json::Reader<B>& reader, std::string_view input) -> core::Result<Model, json::ReadError> {
	return reader.read_copy(input)
	    .and_then([](json::Value<B> root) { return model_of(std::move(root)); })
	    .and_then([&reader](Model parsed) { return reader.finish().transform([out = std::move(parsed)] mutable { return std::move(out); }); });
}

export [[nodiscard]] auto fault_of(json::ReadError const& error) -> std::optional<json::ParseFault> {
	auto const parse = core::alternative<json::ParseError>(error.cause);
	return parse ? std::optional<json::ParseFault>{parse->fault} : std::nullopt;
}

constexpr auto edge_points = std::array<char32_t, 24>{
    U'"',      U'\\',     U'/',      U'\0',     U'\x01',     U'\b',         U'\f',         U'\n',
    U'\r',     U'\t',     U'\x1F',   U'\x7F',   U'\u0080',   U'\u07FF',     U'\u0800',     U'\uD7FF',
    U'\uE000', U'\uFFFD', U'\uFFFF', U'\u2028', U'\U00010000', U'\U0001F600', U'\U0010FFFF', U' ',
};
constexpr auto edge_integers = std::array<std::int64_t, 8>{
    0, -1, 1, std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max(),
    std::numeric_limits<std::int64_t>::min() + 1, std::numeric_limits<std::int64_t>::max() - 1, 9007199254740993,
};
constexpr auto edge_doubles = std::array<double, 9>{
    0.0, -0.0, 0.1, 1.0, -1.5, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 9007199254740993.0,
};

export [[nodiscard]] auto random_scalar(std::mt19937_64& rng) -> char32_t {
	switch (rng() % 4) {
	case 0: return edge_points[rng() % edge_points.size()];
	case 1: return char32_t{static_cast<std::uint32_t>(0x20U + (rng() % 0x5FU))};
	case 2: { auto const v = static_cast<std::uint32_t>(rng() % 0xF800U); return char32_t{v < 0xD800U ? v : v + 0x800U}; }
	default: return char32_t{static_cast<std::uint32_t>(0x10000U + (rng() % 0x100000U))};
	}
}

export [[nodiscard]] auto random_text(std::mt19937_64& rng, std::size_t max_scalars) -> std::string {
	auto out = std::string{};
	for (auto n = rng() % (max_scalars + 1); n > 0; --n) {
		out += utf8(random_scalar(rng));
	}
	return out;
}

export [[nodiscard]] auto random_finite(std::mt19937_64& rng) -> double {
	while (true) {
		if (auto const v = std::bit_cast<double>(rng()); std::isfinite(v)) {
			return v;
		}
	}
}

export struct Shape { std::size_t depth; std::size_t width; std::size_t text; };
export [[nodiscard]] auto random_shape(std::mt19937_64& rng) -> Shape {
	return Shape{.depth = 1 + (rng() % 6), .width = 1 + (rng() % 8), .text = rng() % 12};
}

export [[nodiscard]] auto generate(std::mt19937_64& rng, Shape shape) -> Model {
	if (shape.depth > 0 && rng() % 3 < 2) {
		auto const inner = Shape{.depth = shape.depth - 1, .width = shape.width, .text = shape.text};
		if (coin(rng)) {
			return array(random_vec(rng, shape.width, [&] { return generate(rng, inner); }));
		}
		auto members = Members{};
		for (auto n = rng() % (shape.width + 1); n > 0; --n) {
			auto name = random_text(rng, 4);
			if (!std::ranges::contains(members, name, &std::pair<std::string, Model>::first)) {
				members.emplace_back(std::move(name), generate(rng, inner));
			}
		}
		return object(std::move(members));
	}
	switch (rng() % 9) {
	case 0: return null();
	case 1: return boolean(coin(rng));
	case 2: return signed_integer(edge_integers[rng() % edge_integers.size()]);
	case 3: return signed_integer(std::bit_cast<std::int64_t>(rng()) / static_cast<std::int64_t>(std::uint64_t{1} << (rng() % 63)));
	case 4: return real(edge_doubles[rng() % edge_doubles.size()]);
	case 5: return real(random_finite(rng));
	default: return text(random_text(rng, shape.text));
	}
}

export [[nodiscard]] auto generate_container(std::mt19937_64& rng, Shape shape) -> Model {
	while (true) {
		auto model = generate(rng, Shape{.depth = std::max<std::size_t>(shape.depth, 1), .width = shape.width, .text = shape.text});
		if (std::holds_alternative<Elements>(model.value) || std::holds_alternative<Members>(model.value)) {
			return model;
		}
	}
}

/** Shared OpenAI JSON test generators deduplicated across request and response oracle suites. */
export [[nodiscard]] auto random_json_object(std::mt19937_64& rng, json::Reader<json::request_bounds>& scratch) -> json::JsonText {
	auto members = Members{};
	for (auto n = rng() % 4; n > 0; --n) {
		members.emplace_back(random_text(rng, 4) + std::to_string(n), generate(rng, random_shape(rng)));
	}
	auto held = json::JsonText::from(scratch, serialize(object(std::move(members)), compact_style, rng));
	core::invariant(held.has_value());
	return *std::move(held);
}

export [[nodiscard]] auto random_input_item(std::mt19937_64& rng, json::Reader<json::request_bounds>& scratch) -> json::InputItem {
	auto constexpr roles = std::array{json::Role::User, json::Role::Assistant, json::Role::System, json::Role::Developer};
	switch (rng() % 6) {
	case 0: return json::MessageItem{.role = roles[rng() % roles.size()], .text = random_text(rng, 20)};
	case 1: return json::FunctionCallItem{.call_id = random_id(rng, "call_"), .name = random_id(rng, "fn_"), .arguments = random_json_object(rng, scratch)};
	case 2: return json::FunctionOutputItem{.call_id = random_id(rng, "call_"), .output = random_text(rng, 20)};
	case 3: return json::CustomCallItem{.call_id = random_id(rng, "call_"), .name = random_id(rng, "custom_"), .input = random_text(rng, 20)};
	case 4: return json::CustomOutputItem{.call_id = random_id(rng, "call_"), .output = random_text(rng, 20)};
	default: return json::ReasoningItem{.text = random_text(rng, 20)};
	}
}

export [[nodiscard]] auto random_tool(std::mt19937_64& rng, json::Reader<json::request_bounds>& scratch) -> json::Tool {
	auto desc = maybe(rng, random_text(rng, 10));
	if (coin(rng)) {
		return json::Tool{.name = random_id(rng, "fn_"), .description = std::move(desc),
		                  .input = json::FunctionTool{.parameters = coin(rng) ? std::optional{random_json_object(rng, scratch)} : std::nullopt}};
	}
	auto constexpr syntaxes = std::array{json::GrammarSyntax::Lark, json::GrammarSyntax::HadalLark, json::GrammarSyntax::Regex};
	auto grammar = coin(rng) ? std::optional{json::Grammar{.syntax = syntaxes[rng() % syntaxes.size()], .definition = random_text(rng, 25)}}
	                         : std::nullopt;
	return json::Tool{.name = random_id(rng, "custom_"), .description = std::move(desc), .input = json::CustomTool{.grammar = std::move(grammar)}};
}

export [[nodiscard]] auto random_choice(std::mt19937_64& rng) -> json::ToolChoice {
	switch (rng() % 5) {
	case 0: return json::ToolChoiceMode::None;
	case 1: return json::ToolChoiceMode::Auto;
	case 2: return json::ToolChoiceMode::Required;
	case 3: return json::ForcedFunction{.name = random_id(rng, "fn_")};
	default: return json::ForcedCustom{.name = random_id(rng, "custom_")};
	}
}

export [[nodiscard]] auto random_format(std::mt19937_64& rng, json::Reader<json::request_bounds>& scratch) -> json::TextFormat {
	switch (rng() % 3) {
	case 0: return json::TextFormatMode::Text;
	case 1: return json::TextFormatMode::JsonObject;
	default: return json::JsonSchemaFormat{.name = random_id(rng, "schema_"), .description = maybe(rng, random_text(rng, 10)), .schema = random_json_object(rng, scratch)};
	}
}

export struct Measured { std::size_t depth; std::size_t string_bytes; std::size_t members; std::size_t number_chars; };

export [[nodiscard]] auto measure(Model const& model) -> Measured {
	auto m = Measured{.depth = 0, .string_bytes = 0, .members = 0, .number_chars = 0};
	auto const merge = [&m](Measured const& in) {
		m = {.depth = std::max(m.depth, in.depth + 1), .string_bytes = std::max(m.string_bytes, in.string_bytes),
		     .members = std::max(m.members, in.members), .number_chars = std::max(m.number_chars, in.number_chars)};
	};
	core::match(
	    model.value,
	    [&](std::string const& s) { m.string_bytes = s.size(); },
	    [&](std::same_as<std::int64_t> auto) { m.number_chars = number_text(model).size(); },
	    [&](std::same_as<double> auto) { m.number_chars = number_text(model).size(); },
	    [&](Elements const& elems) { m.depth = 1; m.members = elems.size(); for (auto const& e : elems) { merge(measure(e)); } },
	    [&](Members const& members) {
		    m.depth = 1;
		    m.members = members.size();
		    for (auto const& [k, v] : members) {
			    merge(measure(v));
			    m.string_bytes = std::max(m.string_bytes, k.size());
		    }
	    },
	    [](auto const&) {});
	return m;
}

}
