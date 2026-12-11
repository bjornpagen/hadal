// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar_support;

import std;
import engine.core;
import engine.grammar;
import engine.json;
import engine.json_model;
import engine.sha256;
import engine.testing;
import engine.tokenizer;

namespace engine::grammar_support {

namespace core = engine::core;
namespace grammar = engine::grammar;
namespace json = engine::json;
namespace json_model = engine::json_model;
namespace sha256 = engine::sha256;

export inline constexpr grammar::Token byte_end = 256;
export inline constexpr grammar::Layout byte_layout{.tokens = 257, .rows = 257};

export [[nodiscard]] auto byte_vocabulary() -> grammar::Vocabulary {
	auto tokens = std::vector<grammar::TokenBytes>{};
	tokens.reserve(256);
	for (auto byte = 0U; byte < 256U; ++byte) {
		tokens.push_back(grammar::TokenBytes{.token = byte, .bytes = std::string(1, std::bit_cast<char>(static_cast<std::uint8_t>(byte))), .row = byte});
	}
	return grammar::Vocabulary::make(tokens, std::array{grammar::EndToken{.token = byte_end, .row = byte_end}}, byte_layout);
}

export enum class Verdict : std::uint8_t { Accepted, Prefix, Refused };

export [[nodiscard]] auto judge(grammar::Grammar grammar, grammar::Vocabulary const& bytes, std::string_view text) -> Verdict {
	auto matcher = grammar::Matcher::make(std::move(grammar), byte_layout);
	for (auto const letter : text) {
		if (!matcher.advance(bytes, std::bit_cast<std::uint8_t>(letter))) { return Verdict::Refused; }
	}
	return matcher.accepting() ? Verdict::Accepted : Verdict::Prefix;
}

/** llguidance test form: `FINAL_REJECT:` prefixes must be taken whole and rejected at end. */
export [[nodiscard]] auto agrees(grammar::Grammar const& grammar, grammar::Vocabulary const& bytes,
                                 std::span<std::string_view const> accepted, std::span<std::string_view const> rejected) -> bool {
	auto holds = true;
	for (auto const text : accepted) {
		if (judge(grammar, bytes, text) != Verdict::Accepted) { std::println("  expected accepted: {:?}", text); holds = false; }
	}
	constexpr auto final_reject = std::string_view{"FINAL_REJECT:"};
	for (auto const text : rejected) {
		auto const at_end = text.starts_with(final_reject);
		auto const body = at_end ? text.substr(final_reject.size()) : text;
		if (judge(grammar, bytes, body) != (at_end ? Verdict::Prefix : Verdict::Refused)) {
			std::println("  expected {}: {:?}", at_end ? "prefix only" : "refused", body);
			holds = false;
		}
	}
	return holds;
}

export [[nodiscard]] auto check_behaves(core::Result<grammar::Grammar, grammar::GrammarError> const& compiled, grammar::Vocabulary const& bytes,
                                        std::span<std::string_view const> accepted, std::span<std::string_view const> rejected) -> bool {
	if (!compiled) {
		std::println("  refused: {} at {:?}", std::to_underlying(compiled.error().refusal), compiled.error().at);
		return false;
	}
	return agrees(*compiled, bytes, accepted, rejected);
}

export template<class T>
[[nodiscard]] auto check_refusal(core::Result<T, grammar::GrammarError> const& compiled, grammar::Refusal expected) -> bool {
	if (compiled || compiled.error().refusal != expected) {
		std::println("  expected refusal {}, got {}", std::to_underlying(expected), compiled ? -1 : std::to_underlying(compiled.error().refusal));
		return false;
	}
	return true;
}

export [[nodiscard]] auto sha256_bytes(std::string_view text) -> std::array<std::uint8_t, 32> {
	auto const digest = sha256::digest(text);
	auto out = std::array<std::uint8_t, 32>{};
	std::ranges::transform(digest.bytes, out.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
	return out;
}

export [[nodiscard]] auto sha256_hex(std::string_view text) -> std::string {
	auto const chars = sha256::hex(sha256::digest(text).bytes);
	return std::string{chars.data(), chars.size()};
}

export struct DecodedEvent {
	std::uint32_t tag; std::uint32_t id; std::uint32_t branch; std::uint32_t start; std::uint32_t end;
	[[nodiscard]] constexpr auto operator==(DecodedEvent const&) const -> bool = default;
};

export struct DecodedTape {
	std::uint32_t flags; std::array<std::uint8_t, 32> sha256; std::vector<DecodedEvent> events; std::string text;
};

export [[nodiscard]] auto decode_tape(std::span<std::uint8_t const> bytes) -> std::optional<DecodedTape> {
	if (bytes.size() < grammar::tape_header_bytes || !std::ranges::equal(bytes.first(4), grammar::tape_magic)) { return std::nullopt; }
	auto const u32 = [bytes](std::size_t off) {
		return std::uint32_t{bytes[off]} | (std::uint32_t{bytes[off + 1]} << 8U) | (std::uint32_t{bytes[off + 2]} << 16U) |
		       (std::uint32_t{bytes[off + 3]} << 24U);
	};
	auto const count = u32(40);
	auto const text_len = u32(44);
	auto const events_end = grammar::tape_header_bytes + (std::size_t{count} * grammar::tape_record_bytes);
	if (bytes.size() != events_end + std::size_t{text_len}) { return std::nullopt; }
	auto out = DecodedTape{.flags = u32(4), .sha256 = {}, .events = {}, .text = {}};
	std::ranges::copy(bytes.subspan(8, 32), out.sha256.begin());
	out.events.reserve(count);
	for (auto index = std::size_t{0}; index < count; ++index) {
		auto const base = grammar::tape_header_bytes + (index * grammar::tape_record_bytes);
		auto const w0 = u32(base);
		out.events.push_back({.tag = w0 >> 31U, .id = w0 & 0x7fff'ffffU, .branch = u32(base + 4), .start = u32(base + 8), .end = u32(base + 12)});
	}
	out.text.reserve(text_len);
	for (auto const byte : bytes.subspan(events_end, text_len)) { out.text.push_back(std::bit_cast<char>(byte)); }
	return out;
}

export using Json = json_model::Model;

inline constexpr json::Bounds oracle_bounds{
    .document_bytes = std::size_t{1} << 22U, .depth = 64, .string_bytes = std::size_t{1} << 22U, .members = std::size_t{1} << 16U, .number_chars = 128};

export [[nodiscard]] auto parse_json(std::string_view text) -> std::optional<Json> {
	auto reader = json::Reader<oracle_bounds>::make();
	if (!reader) { return std::nullopt; }
	auto model = json_model::read_model(*reader, text);
	return model ? std::optional<Json>{std::move(*model)} : std::nullopt;
}

[[nodiscard]] auto as_number(Json const& node) -> std::optional<double> {
	if (auto const i = core::alternative<std::int64_t>(node.value)) { return static_cast<double>(*i); }
	if (auto const d = core::alternative<double>(node.value)) { return *d; }
	return std::nullopt;
}

[[nodiscard]] auto json_equal(Json const& a, Json const& b) -> bool {
	if (auto const ai = core::alternative<std::int64_t>(a.value)) {
		if (auto const bi = core::alternative<std::int64_t>(b.value)) { return *ai == *bi; }
	}
	if (auto const na = as_number(a), nb = as_number(b); na && nb) { return *na == *nb; }
	if (a.value.index() != b.value.index()) { return false; }
	return core::match(
	    a.value,
	    [](std::same_as<std::nullptr_t> auto) { return true; },
	    [&b](std::same_as<bool> auto flag) { return flag == std::get<bool>(b.value); },
	    [&b](std::string const& text) { return text == std::get<std::string>(b.value); },
	    [&b](json_model::Elements const& elems) { return std::ranges::equal(elems, std::get<json_model::Elements>(b.value), json_equal); },
	    [&b](json_model::Members const& members) {
		    auto const& other = std::get<json_model::Members>(b.value);
		    return members.size() == other.size() && std::ranges::all_of(members, [&b](auto const& m) {
			           auto const found = b.at(m.first);
			           return found && json_equal(m.second, *found);
		           });
	    },
	    [](auto const&) { return false; });
}

[[nodiscard]] auto digits_at(std::string_view text, std::size_t at, std::size_t count) -> std::optional<int> {
	if (count == 0 || at + count > text.size()) { return std::nullopt; }
	auto value = 0;
	for (auto const c : text.substr(at, count)) {
		if (!core::ascii_digit(c)) { return std::nullopt; }
		value = (value * 10) + (c - '0');
	}
	return value;
}

[[nodiscard]] auto valid_date(std::string_view text) -> bool {
	auto const y = digits_at(text, 0, 4), m = digits_at(text, 5, 2), d = digits_at(text, 8, 2);
	return text.size() == 10 && text[4] == '-' && text[7] == '-' && y && m && d &&
	       std::chrono::year_month_day{std::chrono::year{*y}, std::chrono::month{static_cast<unsigned>(*m)}, std::chrono::day{static_cast<unsigned>(*d)}}.ok();
}

[[nodiscard]] auto valid_time(std::string_view text) -> bool {
	auto const h = digits_at(text, 0, 2), m = digits_at(text, 3, 2), s = digits_at(text, 6, 2);
	if (text.size() < 9 || text[2] != ':' || text[5] != ':' || !h || !m || !s || *h > 23 || *m > 59 || *s > 59) { return false; }
	auto rest = text.substr(8);
	if (rest.starts_with('.')) {
		auto const end = rest.find_first_not_of("0123456789", 1);
		if (end == 1 || end == std::string_view::npos) { return false; }
		rest = rest.substr(end);
	}
	if (rest == "Z") { return true; }
	auto const oh = digits_at(rest, 1, 2), om = digits_at(rest, 4, 2);
	return rest.size() == 6 && (rest[0] == '+' || rest[0] == '-') && rest[3] == ':' && oh && om && *oh <= 23 && *om <= 59;
}

[[nodiscard]] auto valid_format(std::string_view format, std::string_view text) -> bool {
	if (format == "date") { return valid_date(text); }
	if (format == "time") { return valid_time(text); }
	if (format == "date-time") { return text.find('T') == 10 && valid_date(text.substr(0, 10)) && valid_time(text.substr(11)); }
	if (format == "uuid") {
		return std::regex_match(std::string{text}, std::regex{"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"});
	}
	if (format == "ipv4") {
		auto count = 0;
		for (auto start = std::size_t{0};; ++count) {
			auto const dot = text.find('.', start);
			auto const p = dot == std::string_view::npos ? text.substr(start) : text.substr(start, dot - start);
			auto const v = p.size() <= 3 ? digits_at(p, 0, p.size()) : std::nullopt;
			if (!v || (p.size() > 1 && p[0] == '0') || *v > 255) { return false; }
			if (dot == std::string_view::npos) { return count == 3; }
			start = dot + 1;
		}
	}
	if (format == "email") {
		auto const at = text.find('@');
		return at != 0 && at != std::string_view::npos && text.find('@', at + 1) == std::string_view::npos &&
		       text.substr(at + 1).contains('.') && !text.contains("..") && !text.starts_with('.') && !text.substr(0, at).ends_with('.');
	}
	if (format == "hostname") {
		return !text.empty() && text.size() <= 253 &&
		       std::regex_match(std::string{text}, std::regex{"[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?(\\.[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?)*"});
	}
	return false;
}

/** Independent JSON-schema validator for the subset the engine compiles. */
export [[nodiscard]] auto validates(Json const& root, Json const& schema, Json const& instance) -> bool {
	if (auto const flag = core::alternative<bool>(schema.value)) { return *flag; }
	if (auto const ref = schema.string_at("$ref")) {
		if (*ref == "#") { return validates(root, root, instance); }
		for (auto const prefix : {std::string_view{"#/$defs/"}, std::string_view{"#/definitions/"}}) {
			if (ref->starts_with(prefix)) {
				auto const target = root.at({prefix.substr(2, prefix.size() - 3), ref->substr(prefix.size())});
				return target && validates(root, *target, instance);
			}
		}
		return false;
	}
	if (schema.bool_at("nullable").value_or(false) && std::holds_alternative<std::nullptr_t>(instance.value)) { return true; }
	if (auto const type = schema.at("type")) {
		auto const matches = [&instance](Json const& name) {
			auto const& text = std::get<std::string>(name.value);
			auto const number = as_number(instance);
			return (text == "null" && std::holds_alternative<std::nullptr_t>(instance.value)) ||
			       (text == "boolean" && std::holds_alternative<bool>(instance.value)) || (text == "number" && number.has_value()) ||
			       (text == "integer" && (std::holds_alternative<std::int64_t>(instance.value) || (number && *number == std::trunc(*number)))) ||
			       (text == "string" && std::holds_alternative<std::string>(instance.value)) ||
			       (text == "array" && std::holds_alternative<json_model::Elements>(instance.value)) ||
			       (text == "object" && std::holds_alternative<json_model::Members>(instance.value));
		};
		auto const list = core::alternative<json_model::Elements>(type->value);
		if (list ? std::ranges::none_of(*list, matches) : !matches(*type)) { return false; }
	}
	if (auto const values = schema.array_at("enum"); values && std::ranges::none_of(*values, [&](Json const& v) { return json_equal(v, instance); })) { return false; }
	if (auto const value = schema.at("const"); value && !json_equal(*value, instance)) { return false; }
	if (auto const choices = schema.array_at("anyOf"); choices && std::ranges::none_of(*choices, [&](Json const& c) { return validates(root, c, instance); })) { return false; }
	if (auto const choices = schema.array_at("oneOf"); choices && std::ranges::count_if(*choices, [&](Json const& c) { return validates(root, c, instance); }) != 1) { return false; }
	auto const num_at = [&schema](std::string_view key) { auto const n = schema.at(key); return n ? as_number(*n) : std::nullopt; };
	if (auto const text = core::alternative<std::string>(instance.value)) {
		auto const len = static_cast<std::size_t>(std::ranges::count_if(*text, [](char c) { return (std::bit_cast<std::uint8_t>(c) & 0xc0U) != 0x80U; }));
		if (auto const low = num_at("minLength"); low && len < static_cast<std::size_t>(*low)) { return false; }
		if (auto const high = num_at("maxLength"); high && len > static_cast<std::size_t>(*high)) { return false; }
		if (auto const pat = schema.string_at("pattern"); pat && !std::regex_search(*text, std::regex{std::string{*pat}})) { return false; }
		if (auto const fmt = schema.string_at("format"); fmt && !valid_format(*fmt, *text)) { return false; }
	}
	if (auto const number = as_number(instance)) {
		auto constexpr inf = std::numeric_limits<double>::infinity();
		if (*number < num_at("minimum").value_or(-inf) || *number > num_at("maximum").value_or(inf) ||
		    *number <= num_at("exclusiveMinimum").value_or(-inf) || *number >= num_at("exclusiveMaximum").value_or(inf)) {
			return false;
		}
	}
	if (auto const elems = core::alternative<json_model::Elements>(instance.value)) {
		if (auto const low = num_at("minItems"); low && elems->size() < static_cast<std::size_t>(*low)) { return false; }
		if (auto const high = num_at("maxItems"); high && elems->size() > static_cast<std::size_t>(*high)) { return false; }
		if (auto const items = schema.at("items"); items && !std::ranges::all_of(*elems, [&](Json const& e) { return validates(root, *items, e); })) { return false; }
	}
	if (auto const members = core::alternative<json_model::Members>(instance.value)) {
		if (auto const req = schema.array_at("required");
		    req && !std::ranges::all_of(*req, [&instance](Json const& n) { return instance.at(std::get<std::string>(n.value)).has_value(); })) {
			return false;
		}
		auto const props = schema.at("properties");
		auto const extra = schema.at("additionalProperties");
		for (auto const& [name, val] : *members) {
			if (auto const declared = props ? props->at(name) : std::nullopt) {
				if (!validates(root, *declared, val)) { return false; }
			} else if (extra && !validates(root, *extra, val)) {
				return false;
			}
		}
	}
	return true;
}

export struct Walker { std::vector<std::string> bytes; std::vector<bool> closer; std::vector<bool> structural; };
export struct Walk { std::string text; bool ended; std::size_t tokens; std::vector<std::chrono::nanoseconds> masks; };

export [[nodiscard]] auto make_walker(engine::tokenizer::Tokenizer const& tokenizer) -> Walker {
	auto walker = Walker{.bytes = {}, .closer = {}, .structural = {}};
	for (auto id = engine::tokenizer::Id{0}; id < engine::tokenizer::vocabulary; ++id) {
		auto const text = std::string{tokenizer.token(id).value_or("")};
		auto const trimmed = std::string_view{text}.substr(std::min(text.size(), text.find_first_not_of(" \n")));
		auto const closes = trimmed.starts_with("</") || trimmed.starts_with("<tool_call>") || trimmed.starts_with("<parameter=") ||
		                    trimmed == "\"" || trimmed == "}" || trimmed == "]" || trimmed == "," || trimmed == ">\n" || trimmed == ">";
		walker.closer.push_back(closes && text.size() <= 16);
		walker.structural.push_back(text.size() <= 8 && text.find_first_of("<>{}[]\":,=/\n0123456789") != std::string::npos);
		walker.bytes.push_back(text);
	}
	return walker;
}

inline constexpr auto finishers = std::to_array<std::string_view>(
    {"\n</parameter>\n", "</function>\n</tool_call>", "</think>", "<tool_call>", "\"", "}", "]", "1", "0", "a", ":", "\n"});

export [[nodiscard]] auto walk(grammar::Grammar const& compiled, grammar::Vocabulary const& vocabulary, Walker const& walker,
                               std::uint64_t seed, std::size_t explore, std::size_t limit) -> std::optional<Walk> {
	auto random = engine::testing::generator(seed);
	auto matcher = grammar::Matcher::make(compiled, grammar::engine_layout);
	auto out = Walk{.text = {}, .ended = false, .tokens = 0, .masks = {}};
	auto const chance = [&random](double p) { return std::bernoulli_distribution{p}(random); };
	auto const byte_token = [&walker](char byte) {
		return static_cast<grammar::Token>(std::ranges::find(walker.bytes, std::string(1, byte)) - walker.bytes.begin());
	};
	for (auto step = std::size_t{0}; step < limit; ++step) {
		auto const began = std::chrono::steady_clock::now();
		auto const mask = matcher.mask(vocabulary);
		out.masks.push_back(std::chrono::steady_clock::now() - began);
		if (!mask) { return std::nullopt; }
		auto allowed = std::vector<grammar::Token>{};
		auto closers = std::vector<grammar::Token>{};
		auto structural = std::vector<grammar::Token>{};
		auto ends = std::vector<grammar::Token>{};
		for (auto const [index, word] : std::views::enumerate(mask->tokens)) {
			for (auto bits = word; bits != 0; bits &= bits - 1) {
				auto const token = static_cast<grammar::Token>((static_cast<std::size_t>(index) * 64) + static_cast<std::size_t>(std::countr_zero(bits)));
				if (vocabulary.ends_with(token)) { ends.push_back(token); continue; }
				allowed.push_back(token);
				if (walker.closer[token]) { closers.push_back(token); }
				if (walker.structural[token]) { structural.push_back(token); }
			}
		}
		if (allowed.empty() && ends.empty()) { std::println("  stuck after {:?}", out.text); return std::nullopt; }
		auto const pick = [&random](std::vector<grammar::Token> const& from) {
			return from[std::uniform_int_distribution<std::size_t>{0, from.size() - 1}(random)];
		};
		auto const finishing = step >= explore;
		if (!ends.empty() && (allowed.empty() || finishing || chance(0.02))) {
			if (!matcher.advance(vocabulary, ends.front())) { return std::nullopt; }
			out.ended = true;
			return out;
		}
		if (finishing) {
			// Fresh shuffle each step: in free text every finisher is accepted and a fixed first one would loop.
			auto order = std::vector<std::string_view>{finishers.begin(), finishers.end()};
			std::ranges::shuffle(order, random);
			auto const written = std::ranges::find_if(order, [&](std::string_view text) {
				for (auto const [count, byte] : std::views::enumerate(text)) {
					if (!matcher.advance(vocabulary, byte_token(byte))) { matcher.rollback(static_cast<std::size_t>(count)); return false; }
				}
				return true;
			});
			if (written != order.end()) { out.text.append(*written); out.tokens += written->size(); continue; }
		}
		auto const forced = allowed.size() <= 64 && (finishing || allowed.size() <= 16);
		auto const chosen = !forced && !closers.empty() && chance(finishing ? 0.5 : 0.15) ? pick(closers)
		                  : !forced && !structural.empty() && chance(finishing ? 0.9 : 0.5) ? pick(structural)
		                                                                                    : pick(allowed);
		if (!matcher.advance(vocabulary, chosen)) { std::println("  a masked token was refused"); return std::nullopt; }
		++out.tokens;
		out.text.append(walker.bytes[chosen]);
	}
	return out;
}

}
