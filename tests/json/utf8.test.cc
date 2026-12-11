// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.json_model;
import engine.testing;

namespace {

namespace json = engine::json;
namespace model = engine::json_model;
namespace t = engine::testing;

[[nodiscard]] auto byte(std::uint32_t v) -> char { return std::bit_cast<char>(static_cast<std::uint8_t>(v)); }
[[nodiscard]] auto unit(std::uint32_t v) -> std::string { return std::format("\\u{:04x}", v); }

[[nodiscard]] auto agrees(json::Reader<json::request_bounds>& reader, std::string_view bytes) -> bool {
	auto const special = std::ranges::any_of(bytes, [](char ch) { return ch == '"' || std::bit_cast<std::uint8_t>(ch) < 0x20U; });
	auto const well_formed = model::decode_utf8(bytes).has_value();
	auto const read = model::read_model(reader, "\"" + std::string{bytes} + "\"");
	return well_formed && !special ? (read && std::get<std::string>(read->value) == bytes)
	                               : (!read && (special || model::fault_of(read.error()) == json::ParseFault::InvalidUtf8));
}

auto short_sequences_exhaustive(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	for (auto a = std::uint32_t{0}; a < 256; ++a) {
		if (a == '\\') {
			continue;
		}
		if (!agrees(*reader, std::string{byte(a)})) {
			ctx.fail(std::format("disagreement at {:02X}", a));
			return;
		}
		for (auto b = std::uint32_t{0}; b < 256; ++b) {
			if (b != '\\' && !agrees(*reader, std::string{byte(a), byte(b)})) {
				ctx.fail(std::format("disagreement at {:02X} {:02X}", a, b));
				return;
			}
		}
	}
	for (auto a = std::uint32_t{0xC0}; a < 256; ++a) {
		for (auto b = std::uint32_t{0}; b < 256; ++b) {
			for (auto c = std::uint32_t{0}; c < 256; ++c) {
				if (b != '\\' && c != '\\' && !agrees(*reader, std::string{byte(a), byte(b), byte(c)})) {
					ctx.fail(std::format("disagreement at {:02X} {:02X} {:02X}", a, b, c));
					return;
				}
			}
		}
	}
}

auto long_sequences(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	auto constexpr edges = std::array<std::uint32_t, 6>{0x7F, 0x80, 0x8F, 0x90, 0xBF, 0xC0};
	auto const pick = [&] { return model::coin(rng) ? edges[rng() % edges.size()] : static_cast<std::uint32_t>(0x60 + (rng() % 0x80)); };
	for (auto a = std::uint32_t{0xE0}; a < 256; ++a) {
		for (auto b = std::uint32_t{0x70}; b < 0xD0; ++b) {
			for (auto draw = 0; draw < 4; ++draw) {
				auto const bytes = std::string{byte(a), byte(b), byte(pick()), byte(pick())};
				if (bytes.find('\\') == std::string::npos && !ctx.expect(agrees(*reader, bytes), "four-byte UTF-8")) {
					return;
				}
			}
		}
	}
}

auto every_escape_reads_as_its_scalar(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	for (auto v = std::uint32_t{0}; v <= 0x10FFFFU; ++v) {
		if (v >= 0xD800U && v <= 0xDFFFU) {
			continue;
		}
		auto const spelled = v < 0x10000U ? unit(v) : unit(0xD800U + ((v - 0x10000U) >> 10U)) + unit(0xDC00U + ((v - 0x10000U) & 0x3FFU));
		auto const read = model::read_model(*reader, "\"" + spelled + "\"");
		if (!read || std::get<std::string>(read->value) != model::utf8(char32_t{v})) {
			ctx.fail(std::format("escape of U+{:04X} misread", v));
			return;
		}
	}
}

auto lone_surrogates_refused(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	auto const refused = [&reader](std::string const& spelled) {
		auto const read = model::read_model(*reader, "\"" + spelled + "\"");
		return !read && model::fault_of(read.error()) == json::ParseFault::InvalidString;
	};
	for (auto v = std::uint32_t{0xD800}; v <= 0xDFFF; ++v) {
		if (!ctx.expect(refused(unit(v)) && refused(unit(v) + "x"), "lone surrogate refused")) {
			return;
		}
		auto const after = static_cast<std::uint32_t>(rng() % 0x10000U);
		if ((v > 0xDBFFU || after < 0xDC00U || after > 0xDFFFU) && !ctx.expect(refused(unit(v) + unit(after)), "invalid surrogate pair")) {
			return;
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "json.utf8",
	              {
	                  t::test("short_sequences_exhaustive", short_sequences_exhaustive),
	                  t::test("long_sequences_seed_1", [](t::Context& ctx) { long_sequences(ctx, 1); }),
	                  t::test("every_escape_reads_as_scalar", every_escape_reads_as_its_scalar),
	                  t::test("lone_surrogates_refused_seed_2", [](t::Context& ctx) { lone_surrogates_refused(ctx, 2); }),
	              });
}
