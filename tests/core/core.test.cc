// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.testing;

namespace {

namespace core = engine::core;
namespace t = engine::testing;

using core::OutOfRange;
using core::Retry;

struct Unclassified {
	int code;

	[[nodiscard]] constexpr auto operator==(Unclassified const&) const -> bool = default;
};

static_assert(core::Classified<OutOfRange>);
static_assert(!core::Classified<Unclassified>);
static_assert(!core::Classified<int>);

enum class Color : std::uint8_t { Red = 0, Green = 1, Blue = 2 };

constexpr auto color_map = core::EnumMap<Color, 3>{
    .entries = {{{"red", Color::Red}, {"green", Color::Green}, {"blue", Color::Blue}}},
};
static_assert(color_map.valid_unique());
static_assert(color_map.parse("green") == Color::Green);
static_assert(!color_map.parse("yellow").has_value());
static_assert(color_map.name(Color::Blue) == "blue");
static_assert(core::decode_enum<Color, Color::Blue>(std::uint8_t{2}) == Color::Blue);
static_assert(!core::decode_enum<Color, Color::Blue>(std::uint8_t{3}).has_value());
static_assert(core::trim_ascii("  hi\r\n") == "hi");
static_assert(core::equal_ascii_fold("Content-Type", "content-type"));
static_assert(core::parse_hex<std::uint16_t>("1a2B") == std::uint16_t{0x1a2bU});
static_assert(!core::parse_hex<std::uint8_t>("1ff").has_value());
static_assert(core::utf8::valid("hello \xf0\x9f\xa6\x80"));
static_assert(!core::utf8::valid("\xc0\x80"));

template<std::integral To>
auto try_narrow_matches_range_from_every_int16(t::Context& ctx) -> void {
	for (auto wide = std::int32_t{std::numeric_limits<std::int16_t>::min()}; wide <= std::numeric_limits<std::int16_t>::max(); ++wide) {
		auto const value = static_cast<std::int16_t>(wide);
		auto const fits = wide >= std::int32_t{std::numeric_limits<To>::min()} && wide <= std::int32_t{std::numeric_limits<To>::max()};
		auto const result = core::try_narrow<To>(value);
		if (!ctx.expect_eq(result.has_value(), fits)) {
			return;
		}
		if (fits) {
			if (!ctx.expect_eq(std::int32_t{*result}, wide)) {
				return;
			}
		} else if (!ctx.expect(result.error() == OutOfRange{}, "out-of-range error value")) {
			return;
		}
	}
}

auto narrow_round_trips_every_fitting_value(t::Context& ctx) -> void {
	for (auto wide = std::int32_t{-128}; wide <= 127; ++wide) {
		if (!ctx.expect_eq(std::int32_t{core::narrow<std::int8_t>(wide)}, wide)) {
			return;
		}
	}
}

auto try_narrow_bounds_of_unsigned_64(t::Context& ctx) -> void {
	auto constexpr top = std::numeric_limits<std::uint64_t>::max();
	ctx.expect(!core::try_narrow<std::int64_t>(top).has_value(), "uint64 max does not fit int64");
	ctx.expect(!core::try_narrow<std::uint64_t>(std::int64_t{-1}).has_value(), "-1 does not fit uint64");
	auto const max_signed = core::try_narrow<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
	if (ctx.expect(max_signed.has_value(), "int64 max fits uint64")) {
		ctx.expect_eq(*max_signed, std::uint64_t{std::numeric_limits<std::int64_t>::max()});
	}
}

using Shape = std::variant<std::int32_t, std::string>;

auto alternative_and_match_work(t::Context& ctx) -> void {
	for (auto shape : {Shape{std::int32_t{7}}, Shape{std::string{"seven"}}}) {
		auto const number = core::alternative<std::int32_t>(shape);
		auto const text = core::alternative<std::string>(shape);
		ctx.expect_eq(number.has_value(), shape.index() == 0);
		ctx.expect_eq(text.has_value(), shape.index() == 1);
		auto const tag = core::match(
		    shape, [](std::int32_t n) { return n; }, [](auto const&) { return std::int32_t{-1}; });
		ctx.expect_eq(tag, shape.index() == 0 ? std::int32_t{7} : std::int32_t{-1});
	}
}

auto little_endian_round_trip(t::Context& ctx) -> void {
	auto buf = std::vector<std::byte>{};
	core::append_le<std::uint16_t>(buf, 0x1234U);
	core::append_le<std::uint32_t>(buf, 0x89ab'cdefU);
	core::append_le<std::uint64_t>(buf, 0x0102'0304'0506'0708ULL);
	core::append_le<float>(buf, -3.5F);
	ctx.expect_eq(core::read_le<std::uint16_t>(buf, 0), std::uint16_t{0x1234U});
	ctx.expect_eq(core::read_le<std::uint32_t>(buf, 2), std::uint32_t{0x89ab'cdefU});
	ctx.expect_eq(core::read_le<std::uint64_t>(buf, 6), std::uint64_t{0x0102'0304'0506'0708ULL});
	ctx.expect_eq(core::read_le<float>(buf, 14), -3.5F);
	auto const words = core::decode_le_vec<std::uint16_t>(std::span{buf}.first(6));
	ctx.expect_eq(words.size(), std::size_t{3});
	ctx.expect_eq(words[0], std::uint16_t{0x1234U});
	ctx.expect_eq(words[1], std::uint16_t{0xcdefU});
	ctx.expect_eq(words[2], std::uint16_t{0x89abU});
}

auto flat_map_and_utf8_round_trip(t::Context& ctx) -> void {
	auto const hash = [](std::uint64_t k) {
		return static_cast<std::size_t>(core::splitmix64(k));
	};
	auto map = core::FlatMap<std::uint64_t, int, decltype(hash)>{hash};
	for (auto k = std::uint64_t{0}; k < 200; ++k) {
		auto const [ref, inserted] = map.try_emplace(k, core::narrow<int>(k * 3));
		ctx.expect(inserted, "fresh key inserts");
		ctx.expect_eq(ref.get(), core::narrow<int>(k * 3));
	}
	ctx.expect_eq(map.size(), std::size_t{200});
	for (auto k = std::uint64_t{0}; k < 200; ++k) {
		auto const found = map.find(k);
		if (ctx.expect(found.has_value(), "inserted key found")) {
			ctx.expect_eq(found.value(), core::narrow<int>(k * 3));
		}
	}
	auto const scalars = std::array<char32_t, 4>{U'A', 0x00e9U, 0x4e2dU, 0x1f980U};
	auto text = std::string{};
	for (auto const cp : scalars) {
		auto const enc = core::utf8::encode(cp);
		text.append(enc.view());
	}
	auto const decoded = core::utf8::scalars(text);
	if (ctx.expect(decoded.has_value(), "utf8 round-trips all 4 byte widths")) {
		ctx.expect(std::ranges::equal(*decoded, scalars), "decoded scalars match input");
	}
}

auto out_of_range_is_permanent(t::Context& ctx) -> void {
	ctx.expect_eq(OutOfRange{}.retry(), Retry::Permanent);
}

static_assert(std::same_as<decltype(core::alternative<std::string>(std::declval<Shape const&>())), std::optional<std::string const&>>);

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "core",
	              {
	                  t::test("try_narrow_int8_matches_range", try_narrow_matches_range_from_every_int16<std::int8_t>),
	                  t::test("try_narrow_uint8_matches_range", try_narrow_matches_range_from_every_int16<std::uint8_t>),
	                  t::test("try_narrow_bounds_of_unsigned_64", try_narrow_bounds_of_unsigned_64),
	                  t::test("narrow_round_trips_every_fitting_value", narrow_round_trips_every_fitting_value),
	                  t::test("alternative_and_match_work", alternative_and_match_work),
	                  t::test("little_endian_round_trip", little_endian_round_trip),
	                  t::test("flat_map_and_utf8_round_trip", flat_map_and_utf8_round_trip),
	                  t::test("out_of_range_is_permanent", out_of_range_is_permanent),
	              });
}
