// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.testing;

namespace {

namespace g = engine::grammar;
namespace support = engine::grammar_support;
namespace t = engine::testing;

constexpr auto epsilon = std::string_view{"54434231 01000000 01000000 00000000 00000000 01000000 00000000"};
constexpr auto any_bytes = std::string_view{
    "54434231 01000000 02000000 02000000 01000000 02000000 00000000 02000000 00000080 00000000 "
    "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"};

[[nodiscard]] auto vector_bytes(std::string_view hex) -> std::string {
	return support::unhex(hex | std::views::filter([](char c) { return c != ' '; }) | std::ranges::to<std::string>());
}

auto rejects_invalid_images(t::Context& ctx) -> void {
	auto const wire = support::unhex(support::balanced_hex);
	for (auto n = 0UZ; n < wire.size(); ++n) {
		ctx.expect(!g::read_typecomb(std::string_view{wire}.substr(0, n)), "every truncated prefix refused");
	}
	ctx.expect(!g::read_typecomb(wire + "x"), "trailing byte refused");
	for (auto const [at, octet] : std::to_array<std::pair<std::size_t, char>>({
	         {3, '0'}, {4, 0}, {8, 0}, {15, 1}, {16, 0}, {20, 3}, {24, 4}, {28, 2}, {32, 2}, {36, 1}, {43, 0}, {56, 0}, {88, 2}})) {
		auto bad = wire;
		bad[at] = octet;
		ctx.expect(!g::read_typecomb(bad), "malformed count, bound, reference or byte set refused");
	}
	for (auto const hex : std::to_array<std::string_view>({
	         "54434231 01000000 01000000 01000000 00000000 01000000 01000000 00000000",
	         "54434231 01000000 02000000 01000000 00000000 02000000 00000000 01000000 00000000",
	         "54434231 02000000 03000000 02000000 00000000 02000000 03000000 00000000 02000000 02000000 00000000 01000000",
	         "54434231 02000000 02000000 00000000 00000000 01000000 02000000 00000000 00000000"})) {
		ctx.expect(support::check_refusal(g::read_typecomb(vector_bytes(hex)), g::Refusal::Typecomb), "dead, cyclic or unreachable graph refused");
	}
}

auto recursive_prefix_oracle(t::Context& ctx) -> void {
	auto const wire = support::unhex(support::balanced_hex);
	auto const artifact = g::read_typecomb(wire);
	if (!ctx.expect(artifact.has_value(), "checked artifact") || !artifact) { return; }
	ctx.expect_eq(artifact->wire_bytes(), wire.size());
	auto compiled = g::compile_typecomb(*artifact);
	if (!ctx.expect(compiled.has_value(), "compiled artifact") || !compiled) { return; }
	auto const vocab = support::byte_vocabulary();
	auto matcher = g::Matcher::make(*std::move(compiled), support::byte_layout);
	for (auto length = 0U; length <= 8; ++length) {
		for (auto bits = 0U; bits < (1U << length); ++bits) {
			matcher.rollback(matcher.committed());
			auto opens = 0U;
			auto closes = 0U;
			for (auto i = 0U; i <= length; ++i) {
				auto const mask = matcher.mask(vocab);
				if (!ctx.expect(mask.has_value(), "byte mask") || !mask) { return; }
				auto const allowed = [&](g::Token token) {
					return (token == 'a' && closes == 0) || (token == 'b' && closes < opens) || (token == support::byte_end && opens == closes);
				};
				for (auto token = 0U; token <= support::byte_end; ++token) {
					if (!ctx.expect_eq(mask->allows(token), allowed(token))) { return; }
				}
				ctx.expect_eq(matcher.accepting(), opens == closes);
				if (i == length) { break; }
				auto const token = ((bits >> i) & 1U) != 0 ? g::Token{'a'} : g::Token{'b'};
				auto const step = matcher.advance(vocab, token);
				ctx.expect_eq(step.has_value(), allowed(token));
				if (!step) { break; }
				if (token == 'a') { ++opens; } else { ++closes; }
			}
		}
	}
}

auto variable_aliases(t::Context& ctx) -> void {
	// The root and an interior alias both refer forward, and the same terminal is reached twice.
	auto const wire = vector_bytes(
	    "54434231 04000000 04000000 05000000 01000000 "
	    "01000000 02000000 03000000 04000000 01000000 03000000 04000000 05000000 "
	    "01000000 03000000 02000000 03000000 00000080 "
	    "0000000000000000000000000200000000000000000000000000000000000000");
	auto const compiled = g::read_typecomb(wire).and_then(g::compile_typecomb);
	if (!ctx.expect(compiled.has_value(), "unit aliases") || !compiled) { return; }
	ctx.expect_eq(compiled->nonterminal_count(), 2UZ);
	ctx.expect(support::check_behaves(compiled, support::byte_vocabulary(), std::to_array<std::string_view>({"aa"}),
	                                  std::to_array<std::string_view>({"FINAL_REJECT:", "FINAL_REJECT:a", "aaa", "ab"})), "shared target keeps both uses");
}

auto divergent_lookahead(t::Context& ctx) -> void {
	auto const vocab = support::byte_vocabulary();
	auto const artifact = g::read_typecomb(support::unhex(support::balanced_hex)).value();
	auto matcher = g::Matcher::make(g::compile_typecomb(artifact).value(), support::byte_layout);
	auto const trial = [&](std::string_view path) {
		return matcher.probe(vocab, [&](g::Matcher& cursor) -> engine::core::Result<void, g::MatchError> {
			for (auto const byte : path) {
				if (auto step = cursor.advance(vocab, std::bit_cast<std::uint8_t>(byte)); !step) { return step; }
				if (auto mask = cursor.mask(vocab); !mask) { return std::unexpected(mask.error()); }
			}
			return {};
		});
	};
	ctx.expect(trial("aaabbb").has_value(), "proposed nested pairs");
	ctx.expect(trial("aabb").has_value(), "a new suffix diverges after two cached positions");
	ctx.expect_eq(matcher.mask_builds(), 9UZ);
	ctx.expect_eq(matcher.committed(), 0UZ);
	ctx.expect(matcher.accepting(), "probes leave epsilon at the anchor");
	ctx.expect(matcher.advance(vocab, 'a').has_value(), "one proposal accepted");
	ctx.expect(matcher.advance(vocab, 'b').has_value(), "replacement invalidates remaining tail");
	matcher.discard_tentative();
	auto const done = matcher.mask(vocab);
	ctx.expect(done && done->sole_token() == support::byte_end, "only the replacement path reaches EOS");
	matcher.rollback(2);
	ctx.expect(!trial("aabx"), "failed work discarded");
	ctx.expect(matcher.accepting() && matcher.allows('a') && !matcher.allows('b'), "failed probe restores mask and accepting state");
	ctx.expect(trial("ab").has_value(), "next trial remains valid");
	matcher.discard_tentative();
	ctx.expect(matcher.advance(vocab, support::byte_end).has_value() && matcher.ended(), "abandoned path leaves EOS legal");
}

[[nodiscard]] auto request(g::TypecombInput body) -> g::OutputRequest {
	return {.reasoning = g::Reasoning::Direct,
	        .tools = {g::CustomTool{.name = "f", .input = std::move(body)}},
	        .tool_choice = g::Calls::Required,
	        .parallel = g::Parallel::Many,
	        .format = g::PlainText{}};
}

[[nodiscard]] auto call(std::string_view name, std::string_view input) -> std::string {
	return std::format("\xfftool_call>\n<function={}>\n<parameter=input>\n{}\n</parameter>\n</function>\n\xff/tool_call>", name, input);
}

auto readable_intersection(t::Context& ctx) -> void {
	auto const vocab = support::byte_vocabulary();
	auto req = request(g::read_typecomb(vector_bytes(any_bytes)).value());
	req.tools.emplace_back(g::CustomTool{.name = "p", .input = g::read_typecomb(support::unhex(support::balanced_hex)).value()});
	auto compiled = g::compile(req);
	if (!ctx.expect(compiled && compiled->has_value(), "guarded grammars") || !compiled || !*compiled) { return; }
	auto const accepts = [&](std::string const& text) { return support::judge(**compiled, vocab, text) == support::Verdict::Accepted; };
	for (auto const raw : std::to_array<std::string_view>({"", "a", "é🧭", "\nx", "\n</paramete", "a\rb", "foo\n\n", "<tool_call>", "abc\n</paramX"})) {
		ctx.expect(accepts(call("f", raw)), "valid UTF-8 including delimiter prefixes accepted");
	}
	for (auto const raw : std::to_array<std::string_view>({"\r", "a\r", "</function>", "a</parameter>b", "<parameter=x>", "\xff", "\xc3", "\xf0\x80\x80\x80"})) {
		ctx.expect(!accepts(call("f", raw)), "unreadable argument rejected");
	}
	ctx.expect(accepts(call("p", "aabb") + call("f", "abx") + call("p", "")), "independent grammars and repeated calls");
	ctx.expect(!accepts(call("p", "abx")), "grammar selected by tool");
	ctx.expect(!accepts("<tool_call>\n<function=f>\n<parameter=input>\nx\n</parameter>\n</function>\n</tool_call>"), "control spellings are ordinary text");
}

auto empty_intersection(t::Context& ctx) -> void {
	auto const vocab = support::byte_vocabulary();
	auto const empty = g::compile_typecomb(g::read_typecomb(vector_bytes(epsilon)).value());
	ctx.expect(support::check_behaves(empty, vocab, std::array<std::string_view, 1>{""}, std::array<std::string_view, 1>{"x"}), "zero byte sets");
	auto const only_cr = vector_bytes("54434231 01000000 01000000 01000000 01000000 01000000 01000000 00000080 "
	                                 "0020000000000000000000000000000000000000000000000000000000000000");
	auto const entry = g::read_typecomb(only_cr);
	if (!ctx.expect(entry.has_value(), "standalone CR grammar") || !entry) { return; }
	ctx.expect(support::check_refusal(g::compile(request(*entry)), g::Refusal::Empty), "argument with only final CR rejected before sampling");
}

auto prune_impossible_prefix(t::Context& ctx) -> void {
	// Both alternatives begin with readable bytes. Only one can end with a readable argument.
	auto const wire = vector_bytes(
	    "54434231 01000000 02000000 03000000 03000000 02000000 02000000 03000000 00000080 02000080 01000080 "
	    "0000000000000000000000000200000000000000000000000000000000000000 "
	    "0000000000000000000000000400000000000000000000000000000000000000 "
	    "0020000000000000000000000000000000000000000000000000000000000000");
	auto const entry = g::read_typecomb(wire).value();
	auto const vocab = support::byte_vocabulary();
	ctx.expect_eq(support::judge(g::compile_typecomb(entry).value(), vocab, "a\r"), support::Verdict::Accepted);
	auto matcher = g::Matcher::make(g::compile(request(entry)).value().value(), support::byte_layout);
	for (auto const ch : std::string_view{"\xfftool_call>\n<function=f>\n<parameter=input>\n"}) {
		if (!ctx.expect(matcher.advance(vocab, std::bit_cast<std::uint8_t>(ch)).has_value(), "required tool prefix")) { return; }
	}
	ctx.expect_eq(matcher.mask(vocab).value().sole_token(), std::optional<g::Token>{'b'});
	ctx.expect(!matcher.advance(vocab, 'a'), "only a final CR could complete this prefix");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "grammar.typecomb",
	              {t::test("rejects_invalid_images", rejects_invalid_images),
	               t::test("recursive_prefix_oracle", recursive_prefix_oracle),
	               t::test("variable_aliases", variable_aliases),
	               t::test("divergent_lookahead", divergent_lookahead),
	               t::test("readable_intersection", readable_intersection),
	               t::test("prune_impossible_prefix", prune_impossible_prefix),
	               t::test("empty_intersection", empty_intersection)});
}
