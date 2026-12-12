// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:lark;

import std;
import engine.core;
import engine.json;
import engine.regex;
import :error;
import :builder;
import :literals;
import :schema;

namespace engine::grammar::lark {

enum class Kind : std::uint8_t {
	Rule, Terminal, String, Regexp, Number, Operator, Colon, Pipe, OpenParen, CloseParen, OpenBracket, CloseBracket,
	OpenBrace, CloseBrace, Comma, Dot, DotDot, Arrow, Tilde, Ampersand, Equals, Directive, Special, Reference, Newline, End,
};

struct Token { Kind kind; std::string text; std::size_t line; std::string extra; };

[[nodiscard]] auto syntax_error(std::size_t line) -> std::unexpected<GrammarError> {
	return refuse(Refusal::LarkSyntax, std::format("line {}", line));
}

[[nodiscard]] constexpr auto identifier_char(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || core::ascii_digit(c) || c == '_' || c == '-';
}

inline constexpr auto string_escapes = std::to_array<std::pair<char, char>>({
    {'"', '"'}, {'\\', '\\'}, {'/', '/'}, {'b', '\b'}, {'f', '\f'}, {'n', '\n'}, {'r', '\r'}, {'t', '\t'},
});
inline constexpr auto single_tokens = std::to_array<std::pair<char, Kind>>({
    {':', Kind::Colon}, {'|', Kind::Pipe}, {'(', Kind::OpenParen}, {')', Kind::CloseParen}, {'[', Kind::OpenBracket},
    {']', Kind::CloseBracket}, {'{', Kind::OpenBrace}, {'}', Kind::CloseBrace}, {',', Kind::Comma}, {'.', Kind::Dot},
    {'~', Kind::Tilde}, {'&', Kind::Ampersand}, {'=', Kind::Equals}, {'+', Kind::Operator}, {'*', Kind::Operator},
});

template<class T, std::size_t N>
[[nodiscard]] constexpr auto lookup(std::array<std::pair<char, T>, N> const& table, char code) -> std::optional<T> {
	for (auto const& [k, v] : table) { if (k == code) { return v; } }
	return std::nullopt;
}

[[nodiscard]] auto tokenize(std::string_view text) -> Result<std::vector<Token>> {
	auto out = std::vector<Token>{};
	auto line = std::size_t{1};
	auto at = std::size_t{0};
	auto const push = [&](Kind kind, std::string body) { out.push_back({.kind = kind, .text = std::move(body), .line = line, .extra = {}}); };
	while (at < text.size()) {
		auto const c = text[at];
		if (c == ' ' || c == '\t' || c == '\r') { ++at; }
		else if (c == '\n') {
			if (out.empty() || out.back().kind != Kind::Newline) { push(Kind::Newline, ""); }
			++line; ++at;
		} else if (c == '#' || text.substr(at).starts_with("//")) {
			while (at < text.size() && text[at] != '\n') { ++at; }
		} else if (c == '"') {
			auto body = std::string{};
			for (++at;;) {
				if (at >= text.size() || text[at] == '\n') { return syntax_error(line); }
				auto const d = text[at++];
				if (d == '"') { break; }
				if (std::bit_cast<std::uint8_t>(d) < 0x20U) { return syntax_error(line); }
				if (d != '\\') { body.push_back(d); continue; }
				if (at >= text.size()) { return syntax_error(line); }
				auto const e = text[at++];
				if (auto const esc = lookup(string_escapes, e)) { body.push_back(*esc); }
				else if (e == 'x' || e == 'u') {
					auto const digits = e == 'x' ? std::size_t{2} : std::size_t{4};
					auto const val = at + digits <= text.size() ? core::parse_hex<std::uint32_t>(text.substr(at, digits)) : std::nullopt;
					if (!val || !core::utf8::is_scalar(char32_t{*val})) { return syntax_error(line); }
					body.append(core::utf8::encode(char32_t{*val}).view());
					at += digits;
				} else { return syntax_error(line); }
			}
			push(Kind::String, std::move(body));
			if (at < text.size() && text[at] == 'i') { out.back().extra = "i"; ++at; }
		} else if (c == '/') {
			auto body = std::string{};
			for (++at;;) {
				if (at >= text.size() || text[at] == '\n') { return syntax_error(line); }
				if (text[at] == '/') { ++at; break; }
				if (text[at] == '\\' && at + 1 < text.size()) {
					body.append(text[at + 1] == '/' ? std::string_view{"/"} : text.substr(at, 2));
					at += 2;
				} else { body.push_back(text[at++]); }
			}
			push(Kind::Regexp, std::move(body));
			while (at < text.size() && std::string_view{"imslux"}.contains(text[at])) { out.back().extra.push_back(text[at++]); }
		} else if (c == '<') {
			auto const close = text.find('>', at);
			if (close == std::string_view::npos) { return syntax_error(line); }
			push(Kind::Special, std::string{text.substr(at, close + 1 - at)});
			at = close + 1;
		} else if (c == '%' || c == '@') {
			auto const begin = at++;
			while (at < text.size() && identifier_char(text[at])) { ++at; }
			push(c == '%' ? Kind::Directive : Kind::Reference, std::string{text.substr(begin, at - begin)});
			if (auto const& dir = out.back().text; dir == "%json" || dir == "%regex" || dir == "%llguidance" || dir == "%int_ranges") {
				while (at < text.size() && (text[at] == ' ' || text[at] == '\t')) { ++at; }
				if (at >= text.size() || text[at] != '{') { return syntax_error(line); }
				auto const begin_json = at;
				auto depth = std::size_t{0};
				auto in_string = false;
				for (; at < text.size(); ++at) {
					auto const d = text[at];
					line += d == '\n' ? 1U : 0U;
					if (in_string) { if (d == '\\') { ++at; } else if (d == '"') { in_string = false; } }
					else if (d == '"') { in_string = true; }
					else if (d == '{') { ++depth; }
					else if (d == '}' && --depth == 0) { ++at; break; }
				}
				if (depth != 0) { return syntax_error(line); }
				out.back().extra = std::string{text.substr(begin_json, at - begin_json)};
			}
		} else if (core::ascii_digit(c)) {
			auto const begin = at;
			while (at < text.size() && core::ascii_digit(text[at])) { ++at; }
			push(Kind::Number, std::string{text.substr(begin, at - begin)});
		} else if (auto const prefixed = (c == '!' || c == '?') && at + 1 < text.size() && identifier_char(text[at + 1]); c == '?' && !prefixed) {
			push(Kind::Operator, "?"); ++at;
		} else if ((identifier_char(c) && c != '-') || prefixed) {
			auto const begin = at++;
			while (at < text.size() && identifier_char(text[at])) { ++at; }
			auto name = std::string{text.substr(begin, at - begin)};
			auto const letters = name.find_first_not_of("!?_");
			if (letters == std::string::npos) { return syntax_error(line); }
			auto const bare = std::string_view{name}.substr(letters);
			if (bare.front() == '-' || core::ascii_digit(bare.front())) { return syntax_error(line); }
			auto const upper = std::ranges::none_of(bare, [](char ch) { return ch >= 'a' && ch <= 'z'; });
			if (upper && (name.front() == '!' || name.front() == '?')) { return syntax_error(line); }
			push(upper ? Kind::Terminal : Kind::Rule, std::move(name));
		} else if (text.substr(at).starts_with("..")) { push(Kind::DotDot, ".."); at += 2; }
		else if (text.substr(at).starts_with("->")) { push(Kind::Arrow, "->"); at += 2; }
		else if (auto const kind = lookup(single_tokens, c)) { push(*kind, std::string(1, c)); ++at; }
		else { return syntax_error(line); }
	}
	if (out.empty() || out.back().kind != Kind::Newline) { push(Kind::Newline, ""); }
	push(Kind::End, "");
	return out;
}

struct ExpansionsRef { std::uint32_t index; };
struct AtomRef { std::uint32_t index; };
enum class Letters : std::uint8_t { Exact, AnyCase };

struct Literal { std::string text; Letters letters; };
struct Pattern { std::string text; std::string flags; };
struct Name { std::string name; Kind kind; std::size_t line; };
struct CharRange { std::string low; std::string high; std::size_t line; };
struct Group { ExpansionsRef inner; };
struct Maybe { ExpansionsRef inner; };
struct Negated { AtomRef inner; std::size_t line; };
struct Embedded { std::string schema; std::size_t line; };
using Atom = std::variant<Literal, Pattern, Name, CharRange, Group, Maybe, Negated, Embedded>;

struct Item { AtomRef atom; std::uint32_t min; std::uint32_t max; };
struct Sequence { std::vector<Item> items; };
struct Alternative { std::vector<Sequence> conjuncts; std::size_t line; };
struct Expansions { std::vector<Alternative> alternatives; };
struct Options { Mode mode; std::optional<AtomRef> suffix; };
struct Definition { std::string name; ExpansionsRef body; std::size_t line; std::optional<Options> options; };

struct Ast {
	std::vector<Atom> atoms;
	std::vector<Expansions> expansions;
	std::vector<Definition> rules;
	std::vector<Definition> terminals;
	std::vector<ExpansionsRef> ignores;
	std::vector<std::pair<std::string, std::string>> imports;
};

inline constexpr auto common_terminals = std::to_array<std::pair<std::string_view, std::string_view>>({
    {"DIGIT", "[0-9]"}, {"HEXDIGIT", "[a-fA-F0-9]"}, {"INT", "[0-9]+"}, {"SIGNED_INT", R"((\+|-)?[0-9]+)"},
    {"DECIMAL", R"(([0-9]+\.[0-9]*)|(\.[0-9]+))"}, {"_EXP", R"([eE](\+|-)?[0-9]+)"},
    {"FLOAT", R"(([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+)"},
    {"SIGNED_FLOAT", R"((\+|-)?(([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+))"},
    {"NUMBER", R"(([0-9]+)|([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+)"},
    {"SIGNED_NUMBER", R"((\+|-)?(([0-9]+)|([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+))"},
    {"ESCAPED_STRING", R"("([^"\\]|\\.)*")"}, {"LCASE_LETTER", "[a-z]"}, {"UCASE_LETTER", "[A-Z]"}, {"LETTER", "[A-Za-z]"},
    {"WORD", "[A-Za-z]+"}, {"CNAME", "[_A-Za-z][_A-Za-z0-9]*"}, {"WS_INLINE", "[ \\t]+"}, {"WS", R"([ \t\f\r\n]+)"},
    {"CR", "\\r"}, {"LF", "\\n"}, {"NEWLINE", "(\\r?\\n)+"}, {"SH_COMMENT", "#[^\\n]*"}, {"CPP_COMMENT", "//[^\\n]*"},
    {"C_COMMENT", R"(\/\*[^*]*\*+(?:[^/*][^*]*\*+)*\/)"}, {"SQL_COMMENT", "--[^\\n]*"},
});

class Reader {
public:
	explicit Reader(std::vector<Token> tokens) : tokens_{std::move(tokens)} {}

	[[nodiscard]] auto file(std::size_t max_definitions) -> Result<Ast> {
		while (true) {
			skip_newlines();
			auto const& token = peek();
			if (token.kind == Kind::End) { return std::move(ast_); }
			if (auto const read = token.kind == Kind::Directive ? statement() : definition(); !read) { return std::unexpected(read.error()); }
			if (ast_.rules.size() + ast_.terminals.size() > max_definitions) { return refuse(Refusal::LarkTooLarge, std::format("line {}", token.line)); }
		}
	}

private:
	[[nodiscard]] auto peek() const -> Token const& { return tokens_[at_]; }
	[[nodiscard]] auto next() -> Token const& { return tokens_[tokens_[at_].kind != Kind::End ? at_++ : at_]; }
	auto skip_newlines() -> void { while (peek().kind == Kind::Newline) { ++at_; } }
	[[nodiscard]] auto fail() const -> std::unexpected<GrammarError> { return syntax_error(peek().line); }
	[[nodiscard]] auto expect(Kind k) -> Result<Token> { return peek().kind == k ? Result<Token>{next()} : Result<Token>{fail()}; }
	[[nodiscard]] auto end_of_line() -> Result<void> { return peek().kind == Kind::Newline || peek().kind == Kind::End ? Result<void>{} : fail(); }

	[[nodiscard]] auto statement() -> Result<void> {
		auto const directive = next();
		if (directive.text == "%ignore") { return expansions(0).and_then([this](ExpansionsRef body) { ast_.ignores.push_back(body); return end_of_line(); }); }
		if (directive.text == "%import") { return import(); }
		return refuse(Refusal::LarkDirective, std::format("line {}: {}", directive.line, directive.text));
	}

	[[nodiscard]] auto import() -> Result<void> {
		auto const module = next();
		if (module.kind != Kind::Rule || module.text != "common") { return refuse(Refusal::LarkDirective, std::format("line {}: %import", module.line)); }
		if (peek().kind == Kind::OpenParen) {
			std::ignore = next();
			while (true) {
				auto const name = expect(Kind::Terminal);
				if (!name) { return std::unexpected(name.error()); }
				ast_.imports.emplace_back(name->text, name->text);
				if (peek().kind == Kind::Comma) { std::ignore = next(); continue; }
				return expect(Kind::CloseParen).and_then([this](Token const&) { return end_of_line(); });
			}
		}
		auto const name = expect(Kind::Dot).and_then([this](Token const&) { return expect(Kind::Terminal); });
		if (!name) { return std::unexpected(name.error()); }
		auto alias = name->text;
		if (peek().kind == Kind::Arrow) {
			std::ignore = next();
			auto const renamed = expect(Kind::Terminal);
			if (!renamed) { return std::unexpected(renamed.error()); }
			alias = renamed->text;
		}
		ast_.imports.emplace_back(std::move(alias), name->text);
		return end_of_line();
	}

	[[nodiscard]] auto definition() -> Result<void> {
		auto const head = next();
		if (head.kind != Kind::Rule && head.kind != Kind::Terminal) { return syntax_error(head.line); }
		if (peek().kind == Kind::Dot) { return refuse(Refusal::LarkPriority, std::format("line {}", head.line)); }
		if (peek().kind == Kind::OpenBrace) { return refuse(Refusal::LarkTemplate, std::format("line {}", head.line)); }
		auto options = std::optional<Options>{};
		if (head.kind == Kind::Rule && peek().kind == Kind::OpenBracket) {
			auto read = rule_options(head.line);
			if (!read) { return std::unexpected(read.error()); }
			options = *read;
		}
		auto body = expect(Kind::Colon).and_then([this](Token const&) { return expansions(0); });
		if (!body) { return std::unexpected(body.error()); }
		auto const name = std::string{std::string_view{head.text}.substr(head.text.find_first_not_of("!?"))};
		(head.kind == Kind::Rule ? ast_.rules : ast_.terminals).push_back({.name = name, .body = *body, .line = head.line, .options = options});
		return end_of_line();
	}

	[[nodiscard]] auto rule_options(std::size_t line) -> Result<std::optional<Options>> {
		std::ignore = next();
		auto out = std::optional<Options>{};
		while (true) {
			auto const key = next();
			if (key.kind != Kind::Rule) { return syntax_error(line); }
			auto value = std::optional<AtomRef>{};
			if (peek().kind == Kind::Equals) {
				std::ignore = next();
				if (peek().kind == Kind::Number) { std::ignore = next(); return refuse(Refusal::LarkOption, std::format("line {}: {}", line, key.text)); }
				auto read = atom();
				if (!read) { return std::unexpected(read.error()); }
				value = *read;
			}
			if (key.text == "lazy" && !value) { out = {.mode = Mode::Lazy, .suffix = out ? out->suffix : std::nullopt}; }
			else if (key.text == "suffix" && value) { out = {.mode = Mode::Lazy, .suffix = value}; }
			else if (key.text != "capture") { return refuse(Refusal::LarkOption, std::format("line {}: {}", line, key.text)); }
			if (peek().kind == Kind::Comma) { std::ignore = next(); continue; }
			return expect(Kind::CloseBracket).transform([out](Token const&) { return out; });
		}
	}

	[[nodiscard]] auto expansions(std::size_t nesting) -> Result<ExpansionsRef> {
		auto out = Expansions{};
		while (true) {
			if (nesting > 0) { skip_newlines(); }
			auto read = alternative(nesting);
			if (!read) { return std::unexpected(read.error()); }
			out.alternatives.push_back(std::move(*read));
			auto const before = at_;
			skip_newlines();
			if (peek().kind == Kind::Pipe) { std::ignore = next(); continue; }
			if (nesting == 0) { at_ = before; }
			break;
		}
		ast_.expansions.push_back(std::move(out));
		return ExpansionsRef{.index = core::narrow<std::uint32_t>(ast_.expansions.size() - 1)};
	}

	[[nodiscard]] auto alternative(std::size_t nesting) -> Result<Alternative> {
		auto out = Alternative{.conjuncts = {}, .line = peek().line};
		while (true) {
			auto read = sequence(nesting);
			if (!read) { return std::unexpected(read.error()); }
			out.conjuncts.push_back(std::move(*read));
			if (peek().kind != Kind::Ampersand) { break; }
			std::ignore = next();
		}
		if (peek().kind == Kind::Arrow) {
			std::ignore = next();
			if (auto const name = expect(Kind::Rule); !name) { return std::unexpected(name.error()); }
		}
		return out;
	}

	[[nodiscard]] auto sequence(std::size_t nesting) -> Result<Sequence> {
		auto out = Sequence{};
		while (true) {
			if (nesting > 0) { skip_newlines(); }
			if (auto const k = peek().kind; k == Kind::Pipe || k == Kind::CloseParen || k == Kind::CloseBracket || k == Kind::Newline ||
			                                k == Kind::End || k == Kind::Arrow || k == Kind::Ampersand) {
				return out;
			}
			auto quantified = atom().and_then([this](AtomRef ref) { return quantifier({.atom = ref, .min = 1, .max = 1}); });
			if (!quantified) { return std::unexpected(quantified.error()); }
			out.items.push_back(*quantified);
		}
	}

	[[nodiscard]] auto count() -> Result<std::uint32_t> {
		return expect(Kind::Number).and_then([](Token const& number) -> Result<std::uint32_t> {
			auto out = std::uint32_t{0};
			auto const [ptr, ec] = std::from_chars(number.text.data(), std::to_address(number.text.end()), out);
			if (std::make_error_code(ec) || ptr != std::to_address(number.text.end()) || out > regex::max_repetition) {
				return refuse(Refusal::LarkTooLarge, std::format("line {}", number.line));
			}
			return out;
		});
	}

	[[nodiscard]] auto quantifier(Item item) -> Result<Item> {
		if (auto const k = peek().kind; k == Kind::Operator) {
			auto const op = next().text;
			item.min = op == "+" ? 1 : 0;
			item.max = op == "?" ? 1 : regex::unbounded;
		} else if (k == Kind::Tilde) {
			std::ignore = next();
			auto const low = count();
			if (!low) { return std::unexpected(low.error()); }
			item.min = item.max = *low;
			if (peek().kind == Kind::DotDot) {
				std::ignore = next();
				auto const high = count();
				if (!high) { return std::unexpected(high.error()); }
				item.max = *high;
			}
		} else if (k == Kind::OpenBrace) {
			auto const line = next().line;
			if (peek().kind != Kind::Number && peek().kind != Kind::Comma) { return refuse(Refusal::LarkTemplate, std::format("line {}", line)); }
			auto const low = peek().kind == Kind::Number ? count() : Result<std::uint32_t>{0};
			if (!low) { return std::unexpected(low.error()); }
			auto high = Result<std::uint32_t>{*low};
			if (peek().kind == Kind::Comma) {
				std::ignore = next();
				high = peek().kind == Kind::Number ? count() : Result<std::uint32_t>{regex::unbounded};
				if (!high) { return std::unexpected(high.error()); }
			}
			if (auto const close = expect(Kind::CloseBrace); !close) { return std::unexpected(close.error()); }
			item.min = *low;
			item.max = *high;
		} else { return item; }
		return item.min > item.max ? Result<Item>{fail()} : Result<Item>{item};
	}

	[[nodiscard]] auto add(Atom atom) -> AtomRef {
		ast_.atoms.push_back(std::move(atom));
		return {.index = core::narrow<std::uint32_t>(ast_.atoms.size() - 1)};
	}

	[[nodiscard]] auto atom() -> Result<AtomRef> {
		auto const token = next();
		switch (token.kind) {
		case Kind::OpenParen:
		case Kind::OpenBracket: {
			auto const close_kind = token.kind == Kind::OpenParen ? Kind::CloseParen : Kind::CloseBracket;
			return expansions(1).and_then([&](ExpansionsRef inner) -> Result<AtomRef> {
				skip_newlines();
				return expect(close_kind).transform([&](Token const&) {
					return token.kind == Kind::OpenParen ? add(Group{.inner = inner}) : add(Maybe{.inner = inner});
				});
			});
		}
		case Kind::Tilde: return atom().transform([&](AtomRef inner) { return add(Negated{.inner = inner, .line = token.line}); });
		case Kind::String:
			if (peek().kind == Kind::DotDot) {
				std::ignore = next();
				return expect(Kind::String).transform([&](Token const& high) { return add(CharRange{.low = token.text, .high = high.text, .line = token.line}); });
			}
			return add(Literal{.text = token.text, .letters = token.extra == "i" ? Letters::AnyCase : Letters::Exact});
		case Kind::Regexp: return add(Pattern{.text = token.text, .flags = token.extra});
		case Kind::Rule:
		case Kind::Terminal: return add(Name{.name = token.text, .kind = token.kind, .line = token.line});
		case Kind::Directive:
			return token.text == "%json" ? Result<AtomRef>{add(Embedded{.schema = token.extra, .line = token.line})}
			                             : refuse(Refusal::LarkDirective, std::format("line {}: {}", token.line, token.text));
		case Kind::Special:
		case Kind::Reference: return refuse(Refusal::LarkToken, std::format("line {}: {}", token.line, token.text));
		default: return syntax_error(token.line);
		}
	}

	std::vector<Token> tokens_;
	std::size_t at_ = 0;
	Ast ast_;
};

struct Setting { std::optional<Region> region; Place json; };
struct U32Hash { [[nodiscard]] constexpr auto operator()(std::uint32_t k) const -> std::size_t { return static_cast<std::size_t>(core::splitmix64(k)); } };

class Compiler {
public:
	Compiler(Builder& builder, Ast const& ast, Setting setting, Usage& usage)
	    : builder_{builder}, store_{builder.store()}, ast_{ast}, setting_{setting}, usage_{usage} {}

	[[nodiscard]] auto start() -> Result<Symbol> {
		for (auto const& def : ast_.rules) {
			if (std::ranges::count(ast_.rules, def.name, &Definition::name) > 1) { return refuse(Refusal::LarkUndefined, at(def.line, def.name)); }
		}
		auto meta = LarkMeta{};
		meta.rules.reserve(ast_.rules.size());
		for (auto const& def : ast_.rules) {
			auto const branches = def.options ? std::uint32_t{1} : core::narrow<std::uint32_t>(ast_.expansions[def.body.index].alternatives.size());
			meta.rules.push_back({.name = def.name, .branches = branches});
		}
		auto const register_terminal = [&](std::string const& name) {
			if (!terminal_ids_.find(name)) { terminal_ids_.insert_or_assign(name, core::narrow<std::uint32_t>(meta.terminals.size())); meta.terminals.push_back(name); }
		};
		for (auto const& def : ast_.terminals) { register_terminal(def.name); }
		for (auto const& [alias, common_name] : ast_.imports) { std::ignore = common_name; register_terminal(alias); }
		if (!ast_.ignores.empty()) {
			auto patterns = std::vector<regex::Expr>{};
			for (auto const ignore : ast_.ignores) {
				auto pat = terminal_expansions(ignore);
				if (!pat) { return std::unexpected(pat.error()); }
				patterns.push_back(*pat);
			}
			ignore_ = builder_.star(builder_.lexeme(store_.any_of(patterns), Mode::Greedy, setting_.region));
			builder_.set_ignore_nonterminal(*ignore_);
		}
		auto const found = std::ranges::find(ast_.rules, std::string_view{"start"}, &Definition::name);
		if (found == ast_.rules.end()) { return refuse(Refusal::LarkNoStart, ""); }
		return rule("start", found->line).transform([&](Symbol body) -> Symbol {
			builder_.set_lark_meta(std::move(meta));
			if (!ignore_) { return body; }
			auto const out = builder_.nonterminal();
			builder_.rule(out, {*ignore_, body});
			return out;
		});
	}

private:
	[[nodiscard]] static auto at(std::size_t line, std::string_view what) -> std::string { return std::format("line {}: {}", line, what); }

	[[nodiscard]] auto terminal(std::string const& name, std::size_t line) -> Result<regex::Expr> {
		if (auto const found = terminals_.find(name)) {
			return *found ? Result<regex::Expr>{**found} : refuse(Refusal::LarkRecursiveTerminal, at(line, name));
		}
		auto out = regex::nothing;
		if (auto const def = std::ranges::find(ast_.terminals, name, &Definition::name); def != ast_.terminals.end()) {
			if (std::ranges::count(ast_.terminals, name, &Definition::name) > 1) { return refuse(Refusal::LarkUndefined, at(line, name)); }
			terminals_.insert_or_assign(name, std::nullopt);
			auto read = terminal_expansions(def->body);
			if (!read) { return read; }
			out = *read;
		} else {
			auto const imp = std::ranges::find(ast_.imports, name, &std::pair<std::string, std::string>::first);
			auto const common = imp == ast_.imports.end() ? common_terminals.end()
			                                              : std::ranges::find(common_terminals, imp->second, &std::pair<std::string_view, std::string_view>::first);
			if (common == common_terminals.end()) { return refuse(Refusal::LarkUndefined, at(line, name)); }
			out = regex_of(store_, common->second);
		}
		terminals_.insert_or_assign(name, out);
		return out;
	}

	[[nodiscard]] auto terminal_expansions(ExpansionsRef ref) -> Result<regex::Expr> {
		auto choices = std::vector<regex::Expr>{};
		for (auto const& alt : ast_.expansions[ref.index].alternatives) {
			auto conjuncts = std::vector<regex::Expr>{};
			for (auto const& seq : alt.conjuncts) {
				auto parts = std::vector<regex::Expr>{};
				for (auto const& item : seq.items) {
					auto part = terminal_atom(item.atom);
					if (!part) { return part; }
					parts.push_back(store_.repeat(*part, item.min, item.max));
				}
				conjuncts.push_back(store_.sequence(parts));
			}
			choices.push_back(store_.all_of(conjuncts));
		}
		return store_.any_of(choices);
	}

	[[nodiscard]] auto literal(Literal const& lit) -> regex::Expr {
		if (lit.letters == Letters::Exact) { return store_.literal(lit.text); }
		auto parts = std::vector<regex::Expr>{};
		parts.reserve(lit.text.size());
		for (auto const c : lit.text) {
			auto set = regex::ByteSet::none();
			set.add(std::bit_cast<std::uint8_t>(c));
			if (auto const lo = core::ascii_lower(c); lo >= 'a' && lo <= 'z') {
				set.add(static_cast<std::uint8_t>(lo));
				set.add(static_cast<std::uint8_t>(lo - 'a' + 'A'));
			}
			parts.push_back(store_.bytes(set));
		}
		return store_.sequence(parts);
	}

	[[nodiscard]] auto pattern(Pattern const& pat, std::size_t line) -> Result<regex::Expr> {
		if (pat.text.size() > builder_.bounds().regex_bytes) { return refuse(Refusal::LarkTooLarge, at(line, "regex")); }
		// A wrapper group lets a stray ')' in the pattern end the flag scope.
		auto const text = pat.flags.empty() ? pat.text : std::format("(?{}){}", pat.flags, pat.text);
		auto const parsed = regex::parse(store_, text, regex::Matching::Whole);
		if (parsed) { return *parsed; }
		auto const prefix = text.size() - pat.text.size();
		auto const [fault, offset] = parsed.error();
		return offset < prefix ? refuse_regex({.fault = fault, .offset = 0}, at(line, "regex flags"))
		                       : refuse_regex({.fault = fault, .offset = offset - prefix}, at(line, "regex"));
	}

	[[nodiscard]] static auto single_scalar(std::string_view text) -> std::optional<char32_t> {
		if (text.empty()) { return std::nullopt; }
		auto const step = core::utf8::step(text);
		auto const scalar = core::alternative<core::utf8::Scalar>(step);
		return scalar && scalar->length == text.size() ? std::optional{scalar->value} : std::nullopt;
	}

	[[nodiscard]] auto terminal_atom(AtomRef ref) -> Result<regex::Expr> {
		return core::match(
		    ast_.atoms[ref.index],
		    [this](Literal const& held) -> Result<regex::Expr> {
			    if (held.letters == Letters::AnyCase && std::ranges::any_of(held.text, [](char c) { return std::bit_cast<std::uint8_t>(c) >= 0x80U; })) {
				    return refuse_regex({.fault = regex::Fault::UnicodeCase, .offset = 0}, "case-insensitive literal");
			    }
			    return literal(held);
		    },
		    [this](Pattern const& held) { return pattern(held, 0); },
		    [this](Name const& held) -> Result<regex::Expr> {
			    return held.kind == Kind::Terminal ? terminal(held.name, held.line) : refuse(Refusal::LarkSyntax, at(held.line, held.name));
		    },
		    [this](CharRange const& held) -> Result<regex::Expr> {
			    auto const low = single_scalar(held.low);
			    auto const high = single_scalar(held.high);
			    return !low || !high || *low > *high ? Result<regex::Expr>{refuse(Refusal::LarkSyntax, at(held.line, "range"))}
			                                         : regex::characters(store_, regex::CharClass::of(std::array{regex::Range{.low = *low, .high = *high}}));
		    },
		    [this](Group const& held) { return terminal_expansions(held.inner); },
		    [this](Maybe const& held) { return terminal_expansions(held.inner).transform([this](regex::Expr e) { return store_.optional(e); }); },
		    [this](Negated const& held) { return terminal_atom(held.inner).transform([this](regex::Expr e) { return store_.complement(e); }); },
		    [](Embedded const& held) -> Result<regex::Expr> { return refuse(Refusal::LarkSyntax, at(held.line, "%json in a terminal")); });
	}

	[[nodiscard]] auto with_ignore(Symbol symbol) -> Symbol {
		if (!ignore_) { return symbol; }
		if (auto const lex = core::alternative<Lexeme>(symbol)) {
			if (auto const found = ignored_lexemes_.find(lex->index)) { return *found; }
			auto const out = builder_.nonterminal();
			builder_.rule(out, {symbol, *ignore_});
			ignored_lexemes_.insert_or_assign(lex->index, out);
			return out;
		}
		auto const out = builder_.nonterminal();
		builder_.rule(out, {symbol, *ignore_});
		return out;
	}

	[[nodiscard]] auto lexeme_symbol(regex::Expr expr, Mode mode, std::optional<std::uint32_t> tid) -> Symbol {
		if (expr == regex::nothing) { return builder_.nonterminal(); }
		if (!store_.nullable(expr)) {
			return with_ignore(tid ? builder_.tagged_lexeme(expr, mode, setting_.region, *tid) : builder_.lexeme(expr, mode, setting_.region));
		}
		auto const nonempty = store_.both(expr, store_.concat(store_.bytes(regex::ByteSet::range(0, 255)), regex::everything));
		auto const out = builder_.nonterminal();
		if (tid) { builder_.tag_nonterminal_terminal(out, *tid); }
		builder_.rule(out, {});
		if (nonempty != regex::nothing) {
			auto const lex = builder_.lexeme(nonempty, mode, setting_.region);
			builder_.rule(out, ignore_ ? std::vector<Symbol>{lex, *ignore_} : std::vector<Symbol>{lex});
		}
		return out;
	}

	[[nodiscard]] auto rule(std::string const& name, std::size_t line) -> Result<Symbol> {
		if (auto const found = rules_.find(name)) { return *found; }
		auto const def = std::ranges::find(ast_.rules, name, &Definition::name);
		if (def == ast_.rules.end()) { return refuse(Refusal::LarkUndefined, at(line, name)); }
		auto const rule_id = core::narrow<std::uint32_t>(def - ast_.rules.begin());
		if (def->options) {
			auto body = terminal_expansions(def->body);
			if (!body) { return refuse(Refusal::LarkOption, at(def->line, name)); }
			auto lang = *body;
			if (def->options->suffix) {
				auto suffix = terminal_atom(*def->options->suffix);
				if (!suffix) { return std::unexpected(suffix.error()); }
				lang = store_.concat(lang, *suffix);
			}
			auto const out = builder_.nonterminal();
			builder_.tagged_rule(out, {lexeme_symbol(lang, def->options->mode, std::nullopt)}, {.rule_id = rule_id, .branch_idx = 0});
			rules_.insert_or_assign(name, out);
			return out;
		}
		auto const out = builder_.nonterminal();
		rules_.insert_or_assign(name, out);
		return rule_body(out, def->body, rule_id).transform([out] { return Symbol{out}; });
	}

	[[nodiscard]] auto rule_body(Nonterminal out, ExpansionsRef ref, std::optional<std::uint32_t> rule_id) -> Result<void> {
		for (auto const [branch, alt] : std::views::enumerate(ast_.expansions[ref.index].alternatives)) {
			if (alt.conjuncts.size() > 1) { return refuse(Refusal::LarkOperator, at(alt.line, "&")); }
			auto rhs = std::vector<Symbol>{};
			for (auto const& item : alt.conjuncts.front().items) {
				auto sym = rule_item(item);
				if (!sym) { return std::unexpected(sym.error()); }
				rhs.push_back(*sym);
			}
			if (rule_id) { builder_.tagged_rule(out, std::move(rhs), {.rule_id = *rule_id, .branch_idx = core::narrow<std::uint32_t>(branch)}); }
			else { builder_.rule(out, std::move(rhs)); }
		}
		return {};
	}

	[[nodiscard]] auto rule_item(Item const& item) -> Result<Symbol> {
		return rule_atom(item.atom).transform([&](Symbol base) -> Symbol {
			if (item.min == 1 && item.max == 1) { return base; }
			if (item.max == 0) { auto const out = builder_.nonterminal(); builder_.rule(out, {}); return out; }
			return builder_.separated(base, std::nullopt, item.min, item.max);
		});
	}

	[[nodiscard]] auto rule_atom(AtomRef ref) -> Result<Symbol> {
		return core::match(
		    ast_.atoms[ref.index],
		    [this](Name const& held) -> Result<Symbol> {
			    if (held.kind == Kind::Rule) { return rule(held.name, held.line); }
			    if (auto const found = terminal_symbols_.find(held.name)) { return *found; }
			    return terminal(held.name, held.line).transform([&](regex::Expr lang) {
				    auto const sym = lexeme_symbol(lang, Mode::Greedy, terminal_ids_.find(held.name).value());
				    terminal_symbols_.insert_or_assign(held.name, sym);
				    return sym;
			    });
		    },
		    [this](Group const& held) -> Result<Symbol> {
			    auto const out = builder_.nonterminal();
			    return rule_body(out, held.inner, std::nullopt).transform([out] { return Symbol{out}; });
		    },
		    [this](Maybe const& held) -> Result<Symbol> {
			    auto const out = builder_.nonterminal();
			    return rule_body(out, held.inner, std::nullopt).transform([this, out] { builder_.rule(out, {}); return Symbol{out}; });
		    },
		    [](Negated const& held) -> Result<Symbol> { return refuse(Refusal::LarkOperator, at(held.line, "~")); },
		    [this](Embedded const& held) -> Result<Symbol> {
			    return read_document(held.schema, at(held.line, "%json"), json::RawNumber{}).and_then([&](json::DomValue doc) -> Result<Symbol> {
				    documents_.push_back(std::make_unique<json::DomValue>(std::move(doc)));
				    auto compiler = SchemaCompiler{builder_, *documents_.back(), "", setting_.json, usage_};
				    return compiler.value(*documents_.back(), at(held.line, "%json"), Types::all(), 0).transform([this](Symbol s) { return with_ignore(s); });
			    });
		    },
		    [this, ref](auto const&) -> Result<Symbol> {
			    return terminal_atom(ref).transform([this](regex::Expr lang) { return lexeme_symbol(lang, Mode::Greedy, std::nullopt); });
		    });
	}

	Builder& builder_;
	regex::Store& store_;
	Ast const& ast_;
	Setting setting_;
	Usage& usage_;
	std::optional<Nonterminal> ignore_;
	core::FlatMap<std::string, std::optional<regex::Expr>, StringHash> terminals_;
	core::FlatMap<std::string, std::uint32_t, StringHash> terminal_ids_;
	core::FlatMap<std::string, Symbol, StringHash> terminal_symbols_;
	core::FlatMap<std::uint32_t, Nonterminal, U32Hash> ignored_lexemes_;
	core::FlatMap<std::string, Symbol, StringHash> rules_;
	std::vector<std::unique_ptr<json::DomValue>> documents_;
};

[[nodiscard]] auto compile(Builder& builder, std::string_view text, Setting setting, Usage& usage) -> Result<Nonterminal> {
	if (text.size() > builder.bounds().lark_bytes) { return refuse(Refusal::LarkTooLarge, ""); }
	return tokenize(text)
	    .and_then([&](std::vector<Token> tokens) { return Reader{std::move(tokens)}.file(builder.bounds().lark_rules); })
	    .and_then([&](Ast const& ast) { return Compiler{builder, ast, setting, usage}.start(); })
	    .transform([&](Symbol sym) {
		    if (auto const nt = core::alternative<Nonterminal>(sym)) { return *nt; }
		    auto const out = builder.nonterminal();
		    builder.rule(out, {sym});
		    return out;
	    });
}

}
