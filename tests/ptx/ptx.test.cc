// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.ptx;
import engine.testing;

namespace {

namespace t = engine::testing;

using engine::ptx::Header;
using engine::ptx::parse_header;

auto abi_image_is_one_terminated_string(t::Context& ctx) -> void {
	auto const text = engine::ptx::abi.text;
	ctx.expect(!text.empty(), "abi image is non-empty");
	if (!text.empty()) {
		ctx.expect_eq(text.back(), '\0');
	}
	ctx.expect_eq(std::ranges::count(text, '\0'), std::ptrdiff_t{1});
}

auto abi_header_matches_its_text(t::Context& ctx) -> void {
	auto const body = engine::ptx::abi.body();
	ctx.expect_eq(body.size() + 1, engine::ptx::abi.text.size());
	ctx.expect_eq(body.find('\0'), std::string_view::npos);
	ctx.expect(parse_header(body) == engine::ptx::abi.header, "parsed abi header equals embedded header");
}

auto header_reads_every_directive(t::Context& ctx) -> void {
	ctx.expect(parse_header("//\n.version 8.7\n.target sm_90\n.address_size 32\n") == Header{.isa = 87, .sm = 90, .address_bits = 32},
	           "parses version, target, and address_size");
}

auto header_refuses_missing_or_malformed_directives(t::Context& ctx) -> void {
	auto const refused = std::array<std::string_view, 6>{
	    ".target sm_86\n.address_size 64\n",
	    ".version 9.3\n.address_size 64\n",
	    ".version 9.3\n.target sm_86\n",
	    ".version 93\n.target sm_86\n.address_size 64\n",
	    ".version 9.x\n.target sm_86\n.address_size 64\n",
	    ".version 9.10\n.target sm_86\n.address_size 64\n",
	};
	for (auto const text : refused) {
		ctx.expect(!parse_header(text).has_value(), "malformed or incomplete header refused");
	}
}

// Budget records as the device compiler emits them: the longer name first, so a reader that matched a name's prefix
// would take its record for the shorter one, and one record with its trailing zero bytes omitted.
constexpr auto records_text =
    std::to_array(".version 9.0\n.target sm_86\n.address_size 64\n\n"
                  ".visible .const .align 4 .b8 engine_budget_probe_wide[16] = {64, 0, 0, 0, 40, 0, 0, 0, 0, 16, 0, 0, 2};\n"
                  ".visible .const .align 4 .b8 engine_budget_probe[16] = {32, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 1};\n"
                  ".visible .const .align 4 .b8 engine_budget_probe_short[16] = {128, 0, 0, 0, 32};\n\n"
                  ".visible .entry probe()\n{\n\tret;\n}\n");

constexpr auto records = engine::ptx::image(std::span<char const>{records_text});

auto expect_budget(t::Context& ctx, engine::device::prims::Budget got, engine::device::prims::Budget expected) -> void {
	ctx.expect_eq(got.threads, expected.threads);
	ctx.expect_eq(got.registers_per_thread, expected.registers_per_thread);
	ctx.expect_eq(got.shared_bytes, expected.shared_bytes);
	ctx.expect_eq(got.blocks_per_sm, expected.blocks_per_sm);
}

/** A record is read for exactly the entry named, never for one whose name it merely begins. */
auto records_match_whole_names(t::Context& ctx) -> void {
	constexpr auto probe = engine::ptx::recorded_budget(records, "probe");
	constexpr auto wide = engine::ptx::recorded_budget(records, "probe_wide");
	expect_budget(ctx, probe, {.threads = 32, .registers_per_thread = 255, .shared_bytes = 0, .blocks_per_sm = 1});
	expect_budget(ctx, wide, {.threads = 64, .registers_per_thread = 40, .shared_bytes = 4096, .blocks_per_sm = 2});
}

/** Each field is four little-endian bytes, and the bytes the compiler omits are zero. */
auto records_read_little_endian_fields(t::Context& ctx) -> void {
	constexpr auto short_record = engine::ptx::recorded_budget(records, "probe_short");
	expect_budget(ctx, short_record, {.threads = 128, .registers_per_thread = 32, .shared_bytes = 0, .blocks_per_sm = 0});
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "ptx",
	              {
	                  t::test("abi_image_is_one_terminated_string", abi_image_is_one_terminated_string),
	                  t::test("abi_header_matches_its_text", abi_header_matches_its_text),
	                  t::test("header_reads_every_directive", header_reads_every_directive),
	                  t::test("header_refuses_missing_or_malformed_directives", header_refuses_missing_or_malformed_directives),
	                  t::test("records_match_whole_names", records_match_whole_names),
	                  t::test("records_read_little_endian_fields", records_read_little_endian_fields),
	              });
}
