// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.testing;

namespace {

namespace t = engine::testing;

using engine::core::OutOfRange;
using engine::core::Retry;

struct Unclassified {
	int code;

	[[nodiscard]] constexpr auto operator==(Unclassified const&) const -> bool = default;
};

static_assert(engine::core::Classified<OutOfRange>);
static_assert(!engine::core::Classified<Unclassified>);
static_assert(!engine::core::Classified<int>);

template<std::integral To>
auto try_narrow_matches_range_from_every_int16(t::Context& ctx) -> void {
	for (auto wide = std::int32_t{std::numeric_limits<std::int16_t>::min()}; wide <= std::numeric_limits<std::int16_t>::max(); ++wide) {
		auto const value = static_cast<std::int16_t>(wide);
		auto const fits = wide >= std::int32_t{std::numeric_limits<To>::min()} && wide <= std::int32_t{std::numeric_limits<To>::max()};
		auto const result = engine::core::try_narrow<To>(value);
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
		if (!ctx.expect_eq(std::int32_t{engine::core::narrow<std::int8_t>(wide)}, wide)) {
			return;
		}
	}
}

auto try_narrow_bounds_of_unsigned_64(t::Context& ctx) -> void {
	auto constexpr top = std::numeric_limits<std::uint64_t>::max();
	ctx.expect(!engine::core::try_narrow<std::int64_t>(top).has_value(), "uint64 max does not fit int64");
	ctx.expect(!engine::core::try_narrow<std::uint64_t>(std::int64_t{-1}).has_value(), "-1 does not fit uint64");
	auto const max_signed = engine::core::try_narrow<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
	if (ctx.expect(max_signed.has_value(), "int64 max fits uint64")) {
		ctx.expect_eq(*max_signed, std::uint64_t{std::numeric_limits<std::int64_t>::max()});
	}
}

using Shape = std::variant<std::int32_t, std::string>;

/** Over every alternative a variant can hold: the borrow exists exactly for the held one, and it is that object. */
auto alternative_borrows_exactly_the_held_alternative(t::Context& ctx) -> void {
	for (auto shape : {Shape{std::int32_t{7}}, Shape{std::string{"seven"}}}) {
		auto const number = engine::core::alternative<std::int32_t>(shape);
		auto const text = engine::core::alternative<std::string>(shape);
		ctx.expect_eq(number.has_value(), shape.index() == 0);
		ctx.expect_eq(text.has_value(), shape.index() == 1);
		if (number) {
			*number = 8;
			ctx.expect_eq(std::get<std::int32_t>(shape), std::int32_t{8});
		}
		if (text) {
			text->append("!");
			ctx.expect_eq(std::get<std::string>(shape), std::string{"seven!"});
		}
		auto const& fixed = shape;
		auto const seen = engine::core::alternative<std::string>(fixed);
		ctx.expect_eq(seen.has_value(), text.has_value());
		if (seen) {
			ctx.expect_eq(*seen, std::string{"seven!"});
		}
	}
}

auto out_of_range_is_permanent(t::Context& ctx) -> void {
	ctx.expect_eq(OutOfRange{}.retry(), Retry::Permanent);
}

static_assert(
    std::same_as<decltype(engine::core::alternative<std::string>(std::declval<Shape const&>())), std::optional<std::string const&>>);

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "core",
	              {
	                  t::test("try_narrow_int8_matches_range", try_narrow_matches_range_from_every_int16<std::int8_t>),
	                  t::test("try_narrow_uint8_matches_range", try_narrow_matches_range_from_every_int16<std::uint8_t>),
	                  t::test("try_narrow_bounds_of_unsigned_64", try_narrow_bounds_of_unsigned_64),
	                  t::test("narrow_round_trips_every_fitting_value", narrow_round_trips_every_fitting_value),
	                  t::test("alternative_borrows_held_alternative", alternative_borrows_exactly_the_held_alternative),
	                  t::test("out_of_range_is_permanent", out_of_range_is_permanent),
	              });
}
