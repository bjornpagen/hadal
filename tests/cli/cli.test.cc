// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.file;
import engine.net;
import engine.testing;

namespace {

namespace cli = engine::cli;
namespace core = engine::core;
namespace net = engine::net;
namespace t = engine::testing;

enum class TierChoice : std::uint8_t {
	Alpha,
	Beta,
	Gamma,
};

constexpr auto tier_map = core::EnumMap<TierChoice, 3>{
    .entries = {{{"alpha", TierChoice::Alpha}, {"beta", TierChoice::Beta}, {"gamma", TierChoice::Gamma}}},
};
static_assert(tier_map.valid_unique());

static_assert(core::Classified<cli::CliError>);
static_assert(cli::CliError{.message = "err"}.retry() == core::Retry::Permanent);
static_assert(cli::HelpRequested{} == cli::HelpRequested{});
static_assert(cli::VersionRequested{} == cli::VersionRequested{});
static_assert(cli::is_help_flag("-h") && cli::is_help_flag("--help") && !cli::is_help_flag("-H"));
static_assert(cli::is_version_flag("-V") && cli::is_version_flag("--version") && !cli::is_version_flag("-v"));
static_assert(cli::parse_uint<std::uint16_t>("65535") == std::uint16_t{65535});
static_assert(!cli::parse_uint<std::uint16_t>("65536").has_value());
static_assert(cli::parse_int<std::int16_t>("-32768") == std::int16_t{-32768});
static_assert(!cli::parse_int<std::int16_t>("-32769").has_value());
static_assert(cli::parse_ipv4("localhost") == net::loopback);
static_assert(cli::parse_ipv4("10.20.30.40") == net::Address{10, 20, 30, 40});
static_assert(!cli::parse_ipv4("256.0.0.1").has_value());
static_assert(cli::parse_endpoint("http://127.0.0.1:8080/v1/responses") ==
              cli::ParsedEndpoint{.address = net::loopback, .port = 8080, .path = "/v1/responses"});
static_assert(cli::parse_endpoint("localhost:443")->endpoint().port == 443);

[[nodiscard]] auto scratch_dir(std::string_view name) -> std::filesystem::path {
	auto const dir = std::filesystem::current_path() / "cli.scratch" / name;
	std::filesystem::remove_all(dir);
	std::filesystem::create_directories(dir);
	return dir;
}

auto args_from_handles_empty_single_values_and_nulls(t::Context& ctx) -> void {
	auto const empty_arr = std::array<std::string_view::const_pointer, 0>{};
	ctx.expect(cli::args_from(std::span{empty_arr}).empty(), "empty argv yields empty args");

	auto const prog_only = std::array{"hadal-server"};
	ctx.expect(cli::args_from(std::span{prog_only}).empty(), "argv[0]-only yields empty args");

	auto const mixed = std::array<std::string_view::const_pointer, 4>{"hadal", "--host", nullptr, "127.0.0.1"};
	auto const parsed = cli::args_from(std::span{mixed});
	if (ctx.expect_eq(parsed.size(), std::size_t{3})) {
		ctx.expect_eq(parsed[0], "--host");
		ctx.expect_eq(parsed[1], "");
		ctx.expect_eq(parsed[2], "127.0.0.1");
	}
}

auto parse_uint_matches_oracle_exhaustively_and_randomly(t::Context& ctx) -> void {
	for (auto wide = -10; wide <= 270; ++wide) {
		auto const text = std::format("{}", wide);
		auto const parsed = cli::parse_uint<std::uint8_t>(text);
		auto const valid = wide >= 0 && wide <= 255;
		if (!ctx.expect_eq(parsed.has_value(), valid)) {
			return;
		}
		if (valid && !ctx.expect_eq(int{parsed.value()}, wide)) {
			return;
		}
	}

	auto rng = t::generator(0x1001U);
	auto dist64 = std::uniform_int_distribution<std::uint64_t>{0, std::numeric_limits<std::uint64_t>::max()};
	for (auto i = 0; i < 256; ++i) {
		auto const value = i == 0 ? std::uint64_t{0} : (i == 1 ? std::numeric_limits<std::uint64_t>::max() : dist64(rng));
		auto const parsed = cli::parse_uint<std::uint64_t>(std::format("{}", value));
		if (!ctx.expect(parsed.has_value() && *parsed == value, "uint64 decimal round-trip")) {
			return;
		}
	}

	for (auto const bad :
	     std::array<std::string_view, 9>{"", "+1", "-1", " 1", "1 ", "1a", "0x10", "18446744073709551616", "99999999999999999999999"}) {
		ctx.expect(!cli::parse_uint<std::uint64_t>(bad).has_value(), "malformed or overflowing uint64 refused");
	}
}

auto parse_int_matches_oracle_exhaustively_and_randomly(t::Context& ctx) -> void {
	for (auto wide = -140; wide <= 140; ++wide) {
		auto const text = std::format("{}", wide);
		auto const parsed = cli::parse_int<std::int8_t>(text);
		auto const valid = wide >= -128 && wide <= 127;
		if (!ctx.expect_eq(parsed.has_value(), valid)) {
			return;
		}
		if (valid && !ctx.expect_eq(int{parsed.value()}, wide)) {
			return;
		}
	}

	auto rng = t::generator(0x2002U);
	auto dist64 =
	    std::uniform_int_distribution<std::int64_t>{std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()};
	for (auto i = 0; i < 256; ++i) {
		auto const value = i == 0   ? std::numeric_limits<std::int64_t>::min()
		                   : i == 1 ? std::numeric_limits<std::int64_t>::max()
		                            : dist64(rng);
		auto const parsed = cli::parse_int<std::int64_t>(std::format("{}", value));
		if (!ctx.expect(parsed.has_value() && *parsed == value, "int64 decimal round-trip")) {
			return;
		}
	}

	for (auto const bad :
	     std::array<std::string_view, 9>{"", "+", "-", "--1", "+42", " 42", "42 ", "9223372036854775808", "-9223372036854775809"}) {
		ctx.expect(!cli::parse_int<std::int64_t>(bad).has_value(), "malformed or overflowing int64 refused");
	}
}

auto parse_double_round_trips_finite_and_refuses_non_finite(t::Context& ctx) -> void {
	auto rng = t::generator(0x3003U);
	auto dist = std::uniform_real_distribution<double>{-1.0e6, 1.0e6};
	for (auto i = 0; i < 256; ++i) {
		auto const value = i == 0 ? 0.0 : (i == 1 ? -0.0 : dist(rng));
		auto const parsed = cli::parse_double(std::format("{:.17g}", value));
		if (!ctx.expect(parsed.has_value(), "finite double parses")) {
			return;
		}
		if (!ctx.expect_near(parsed.value(), value, 1.0e-12 * std::max(1.0, std::abs(value)))) {
			return;
		}
	}

	for (auto const bad :
	     std::array<std::string_view, 12>{"", "nan", "NaN", "-nan", "inf", "infinity", "-inf", "1e500", "+1.0", " 1.0", "1.0 ", "1.0x"}) {
		ctx.expect(!cli::parse_double(bad).has_value(), "non-finite or malformed double refused");
	}
}

auto parse_ipv4_and_format_address_round_trip(t::Context& ctx) -> void {
	ctx.expect(cli::parse_ipv4("localhost") == net::loopback, "localhost resolves to loopback");
	ctx.expect_eq(cli::format_address(net::loopback), "127.0.0.1");
	ctx.expect_eq(cli::format_address(net::Address{0, 0, 0, 0}), "0.0.0.0");
	ctx.expect_eq(cli::format_address(net::Address{255, 255, 255, 255}), "255.255.255.255");

	auto rng = t::generator(0x4004U);
	auto byte_dist = std::uniform_int_distribution<int>{0, 255};
	for (auto i = 0; i < 512; ++i) {
		auto const addr = net::Address{
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		};
		auto const text = cli::format_address(addr);
		auto const parsed = cli::parse_ipv4(text);
		if (!ctx.expect(parsed.has_value() && *parsed == addr, "IPv4 format/parse round-trip")) {
			return;
		}
	}

	for (auto const bad : std::array<std::string_view, 12>{"", "1.2.3", "1.2.3.4.5", "256.0.0.1", "1.-1.0.0", "1..2.3", ".1.2.3", "1.2.3.",
	                                                       "1.2.3.4 ", " 1.2.3.4", "LOCALHOST", "example.com"}) {
		ctx.expect(!cli::parse_ipv4(bad).has_value(), "malformed IPv4 refused");
	}
}

auto parse_endpoint_and_format_endpoint_round_trip(t::Context& ctx) -> void {
	auto rng = t::generator(0x5005U);
	auto byte_dist = std::uniform_int_distribution<int>{0, 255};
	auto port_dist = std::uniform_int_distribution<std::uint16_t>{1, 65535};
	for (auto i = 0; i < 256; ++i) {
		auto const addr = net::Address{
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		    core::narrow<std::uint8_t>(byte_dist(rng)),
		};
		auto const port = i == 0 ? std::uint16_t{1} : (i == 1 ? std::uint16_t{65535} : port_dist(rng));
		auto const formatted = cli::format_endpoint(addr, port);
		ctx.expect_eq(formatted, cli::format_endpoint(net::Endpoint{.address = addr, .port = port}));

		auto const bare = cli::parse_endpoint(formatted);
		if (!ctx.expect(bare.has_value() && bare->address == addr && bare->port == port && bare->path.empty(),
		                "bare host:port round-trip")) {
			return;
		}

		auto const http_url = std::format("http://{}", formatted);
		auto const http_parsed = cli::parse_endpoint(http_url);
		if (!ctx.expect(http_parsed.has_value() && http_parsed->address == addr && http_parsed->port == port && http_parsed->path.empty(),
		                "http://host:port round-trip")) {
			return;
		}

		auto const path_url = std::format("http://{}/v1/chat:stream", formatted);
		auto const path_parsed = cli::parse_endpoint(path_url);
		if (!ctx.expect(path_parsed.has_value() && path_parsed->address == addr && path_parsed->port == port &&
		                    path_parsed->path == "/v1/chat:stream",
		                "http://host:port/path round-trip")) {
			return;
		}
	}

	auto const local_root = cli::parse_endpoint("http://localhost:8080/");
	ctx.expect(local_root.has_value() && local_root->address == net::loopback && local_root->port == 8080 && local_root->path == "/",
	           "localhost root path preserved");

	for (auto const bad : std::array<std::string_view, 14>{
	         "",
	         "http://",
	         "127.0.0.1",
	         "http://127.0.0.1",
	         "127.0.0.1:0",
	         "http://localhost:0",
	         "127.0.0.1:65536",
	         ":8080",
	         "http://:8080",
	         "localhost:",
	         "https://127.0.0.1:8080",
	         "127.0.0.1:8080/v1/responses",
	         "127.0.0.1:80:80",
	         "127.0.0.1:8080 ",
	     }) {
		ctx.expect(!cli::parse_endpoint(bad).has_value(), "invalid endpoint refused");
	}
}

auto cursor_and_declarative_flag_parsers_work(t::Context& ctx) -> void {
	auto const tokens = std::array<std::string_view, 12>{
	    "--tier", "beta", "--host", "10.0.0.9", "--port", "9090", "--name", "qwen4", "--path", "/tmp/a.qw4i", "--host", "localhost",
	};
	auto cursor = cli::ArgCursor{tokens};
	auto tier = std::optional<TierChoice>{};
	auto host = std::optional<net::Address>{};
	auto port = std::optional<std::uint16_t>{};
	auto name = std::optional<std::string>{};
	auto path = std::optional<std::filesystem::path>{};

	ctx.expect_eq(cursor.remaining(), std::size_t{12});
	ctx.expect_eq(cursor.peek(), "--tier");

	while (!cursor.done()) {
		auto const flag = cursor.next();
		auto step = core::Result<void, cli::CliError>{};
		if (flag == "--tier") {
			step = cli::parse_enum_flag(cursor, flag, tier_map, tier, cli::RepeatPolicy::Once, "alpha, beta, or gamma");
		} else if (flag == "--host") {
			step = cli::parse_flag_value(cursor, flag, host, cli::RepeatPolicy::Overwrite, cli::parse_ipv4, "IPv4 or localhost");
		} else if (flag == "--port") {
			step = cli::parse_flag_value(
			    cursor, flag, port, cli::RepeatPolicy::Once,
			    [](std::string_view raw) -> std::optional<std::uint16_t> {
				    auto const parsed = cli::parse_uint<std::uint16_t>(raw);
				    return parsed && *parsed > 0 ? parsed : std::nullopt;
			    },
			    "port in [1, 65535]");
		} else if (flag == "--name") {
			step = cli::parse_flag_value(cursor, flag, name, cli::RepeatPolicy::Once, cli::parse_non_empty_string, "non-empty string");
		} else if (flag == "--path") {
			step = cli::parse_flag_value(cursor, flag, path, cli::RepeatPolicy::Once, cli::parse_non_empty_path, "non-empty path");
		} else {
			ctx.fail("unexpected flag in test vector");
			return;
		}
		if (!ctx.expect(step.has_value(), "declarative flag parse succeeds")) {
			return;
		}
	}

	ctx.expect_eq(cursor.remaining(), std::size_t{0});
	ctx.expect(tier == TierChoice::Beta, "enum flag parsed");
	ctx.expect(host == net::loopback, "Overwrite policy updated host");
	ctx.expect(port == std::uint16_t{9090}, "uint16 port parsed");
	ctx.expect(name == std::string{"qwen4"}, "non-empty string parsed");
	ctx.expect(path == std::filesystem::path{"/tmp/a.qw4i"}, "non-empty path parsed");
}

auto flag_parser_errors_are_fail_closed_and_transparent(t::Context& ctx) -> void {
	auto tier = std::optional<TierChoice>{TierChoice::Alpha};

	auto const dup_tokens = std::array<std::string_view, 1>{"beta"};
	auto dup_cursor = cli::ArgCursor{dup_tokens};
	auto const dup_res = cli::parse_enum_flag(dup_cursor, "--tier", tier_map, tier, cli::RepeatPolicy::Once, "alpha, beta, or gamma");
	if (ctx.expect(!dup_res.has_value(), "duplicate Once option fails closed")) {
		ctx.expect_eq(dup_res.error().retry(), core::Retry::Permanent);
		ctx.expect(tier == TierChoice::Alpha, "target untouched on duplicate failure");
	}

	auto const empty_tokens = std::array<std::string_view, 0>{};
	auto empty_cursor = cli::ArgCursor{empty_tokens};
	auto const missing_res = cli::parse_enum_flag(empty_cursor, "--tier", tier_map, tier, cli::RepeatPolicy::Overwrite, "tier");
	if (ctx.expect(!missing_res.has_value(), "missing flag value fails closed")) {
		ctx.expect_eq(missing_res.error().retry(), core::Retry::Permanent);
		ctx.expect(tier == TierChoice::Alpha, "target untouched on missing value");
	}

	auto const bad_tokens = std::array<std::string_view, 1>{"delta"};
	auto bad_cursor = cli::ArgCursor{bad_tokens};
	auto const bad_res = cli::parse_enum_flag(bad_cursor, "--tier", tier_map, tier, cli::RepeatPolicy::Overwrite, "alpha, beta, or gamma");
	if (ctx.expect(!bad_res.has_value(), "unknown enum value fails closed")) {
		ctx.expect_eq(bad_res.error().retry(), core::Retry::Permanent);
		ctx.expect(tier == TierChoice::Alpha, "target untouched on invalid value");
	}

	auto const blank_tokens = std::array<std::string_view, 2>{"", ""};
	auto blank_cursor = cli::ArgCursor{blank_tokens};
	auto str_slot = std::optional<std::string>{};
	auto path_slot = std::optional<std::filesystem::path>{};
	ctx.expect(
	    !cli::parse_flag_value(blank_cursor, "--s", str_slot, cli::RepeatPolicy::Once, cli::parse_non_empty_string, "text").has_value(),
	    "empty string rejected");
	ctx.expect(
	    !cli::parse_flag_value(blank_cursor, "--p", path_slot, cli::RepeatPolicy::Once, cli::parse_non_empty_path, "path").has_value(),
	    "empty path rejected");
	ctx.expect(!str_slot.has_value() && !path_slot.has_value(), "slots remain empty after refusal");

	auto count = std::optional<std::uint32_t>{};
	ctx.expect(cli::assign_option(count, std::uint32_t{7}, "--n", cli::RepeatPolicy::Once).has_value(), "first Once succeeds");
	ctx.expect(!cli::assign_option(count, std::uint32_t{8}, "--n", cli::RepeatPolicy::Once).has_value(), "second Once fails");
	ctx.expect(count == std::uint32_t{7}, "Once failure preserves prior value");
	ctx.expect(cli::assign_option(count, std::uint32_t{9}, "--n", cli::RepeatPolicy::Overwrite).has_value(), "Overwrite succeeds");
	ctx.expect(count == std::uint32_t{9}, "Overwrite replaces value");
}

auto file_io_helpers_round_trip_and_fail_closed(t::Context& ctx) -> void {
	auto const dir = scratch_dir("io");
	auto const text_path = dir / "sample.txt";
	auto const payload = std::string_view{"line1\nline2\tutf8:\xf0\x9f\xa6\x80\n"};

	if (!ctx.expect(cli::write_text_file(text_path, payload).has_value(), "write_text_file succeeds")) {
		return;
	}
	auto const read_back = cli::read_text_file(text_path);
	if (ctx.expect(read_back.has_value(), "read_text_file succeeds")) {
		ctx.expect_eq(*read_back, payload);
	}

	auto const small_exact = cli::read_small_text_file(text_path, payload.size());
	if (ctx.expect(small_exact.has_value(), "read_small_text_file succeeds at exact max_bytes")) {
		ctx.expect_eq(*small_exact, payload);
	}
	auto const small_over = cli::read_small_text_file(text_path, payload.size() - 1);
	if (ctx.expect(!small_over.has_value(), "read_small_text_file refuses oversized file")) {
		ctx.expect_eq(small_over.error().retry(), core::Retry::Permanent);
	}

	auto const bin_path = dir / "binary.bin";
	auto const raw_bytes =
	    std::array<std::byte, 6>{std::byte{0x00}, std::byte{0x01}, std::byte{0x7f}, std::byte{0x80}, std::byte{0xfe}, std::byte{0xff}};
	if (!ctx.expect(cli::write_all_bytes(bin_path, raw_bytes).has_value(), "write_all_bytes succeeds")) {
		return;
	}
	auto const mapped = engine::file::Mapping::open(bin_path);
	if (ctx.expect(mapped.has_value(), "written binary file maps back")) {
		ctx.expect(std::ranges::equal(mapped->bytes(), raw_bytes), "binary bytes match verbatim");
	}

	auto const empty_path = dir / "empty.txt";
	ctx.expect(cli::write_text_file(empty_path, "").has_value(), "zero-byte write_text_file succeeds");
	ctx.expect(!cli::read_text_file(empty_path).has_value(), "read_text_file refuses empty file");
	ctx.expect(!cli::read_small_text_file(empty_path, 64).has_value(), "read_small_text_file refuses empty file");

	ctx.expect(!cli::read_text_file(dir / "missing.txt").has_value(), "missing file refused");
	ctx.expect(!cli::read_small_text_file(dir / "missing.txt", 64).has_value(), "missing small file refused");
	ctx.expect(!cli::write_text_file(dir / "absent_parent" / "out.txt", "x").has_value(), "missing parent dir refused");
	ctx.expect(!cli::write_text_file(dir, "x").has_value(), "directory destination refused");
}

auto format_gib_and_format_mib_match_binary_units(t::Context& ctx) -> void {
	ctx.expect_eq(cli::format_mib(0), "0.00 MiB");
	ctx.expect_eq(cli::format_mib(std::size_t{1} << 20U), "1.00 MiB");
	ctx.expect_eq(cli::format_mib(std::size_t{442} << 20U), "442.00 MiB");
	ctx.expect_eq(cli::format_mib((std::uint64_t{9} << 18U)), "2.25 MiB");

	ctx.expect_eq(cli::format_gib(0), "0.00 GiB");
	ctx.expect_eq(cli::format_gib(std::uint64_t{1} << 30U), "1.00 GiB");
	ctx.expect_eq(cli::format_gib(std::uint64_t{24} << 30U), "24.00 GiB");
	ctx.expect_eq(cli::format_gib(std::uint64_t{3} << 29U), "1.50 GiB");
}

}

auto main(int argc, char** argv) -> int {
	// Exercise args_from directly against real `char** argv` (`std::span<char*>`).
	auto const arg_count = argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0};
	auto const host_args = cli::args_from(std::span{argv, arg_count});
	core::invariant(host_args.size() == (arg_count > 1 ? arg_count - 1 : std::size_t{0}));

	return t::run(
	    argc, argv, "cli",
	    {
	        t::test("args_from_handles_empty_single_values_and_nulls", args_from_handles_empty_single_values_and_nulls),
	        t::test("parse_uint_matches_oracle_exhaustively_and_randomly", parse_uint_matches_oracle_exhaustively_and_randomly),
	        t::test("parse_int_matches_oracle_exhaustively_and_randomly", parse_int_matches_oracle_exhaustively_and_randomly),
	        t::test("parse_double_round_trips_finite_and_refuses_non_finite", parse_double_round_trips_finite_and_refuses_non_finite),
	        t::test("parse_ipv4_and_format_address_round_trip", parse_ipv4_and_format_address_round_trip),
	        t::test("parse_endpoint_and_format_endpoint_round_trip", parse_endpoint_and_format_endpoint_round_trip),
	        t::test("cursor_and_declarative_flag_parsers_work", cursor_and_declarative_flag_parsers_work),
	        t::test("flag_parser_errors_are_fail_closed_and_transparent", flag_parser_errors_are_fail_closed_and_transparent),
	        t::test("file_io_helpers_round_trip_and_fail_closed", file_io_helpers_round_trip_and_fail_closed),
	        t::test("format_gib_and_format_mib_match_binary_units", format_gib_and_format_mib_match_binary_units),
	    });
}
