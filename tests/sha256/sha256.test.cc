// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.sha256;
import engine.testing;

namespace {

namespace sha256 = engine::sha256;
namespace t = engine::testing;

using sha256::Digest;

// The standard's own examples and NIST's long-message vectors.
constexpr auto empty_digest = sha256::pinned("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
constexpr auto abc_digest = sha256::pinned("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
constexpr auto two_block_text = std::string_view{"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"};
constexpr auto two_block_digest = sha256::pinned("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
constexpr auto long_text =
    std::string_view{"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"};
constexpr auto long_digest = sha256::pinned("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
constexpr auto million_a_digest = sha256::pinned("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
// 2^24 repetitions of this 64-byte pattern: one GiB.
constexpr auto gigabyte_pattern = std::string_view{"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"};
constexpr auto gigabyte_repetitions = std::size_t{1} << 24U;
constexpr auto gigabyte_digest = sha256::pinned("50e72a0e26442fe2552dc3938ac58658228c0cbfb1d2ca872ae435266fcd055e");

// The portable rounds the build runs agree with the standard.
static_assert(sha256::digest(std::string_view{}) == empty_digest);
static_assert(sha256::digest("abc") == abc_digest);
static_assert(sha256::digest(two_block_text) == two_block_digest);
static_assert(sha256::digest(long_text) == long_digest);

[[nodiscard]] auto bytes_of(std::string_view text) -> std::vector<std::byte> {
	auto bytes = std::vector<std::byte>(text.size());
	std::ranges::transform(text, bytes.begin(), [](char character) { return std::bit_cast<std::byte>(character); });
	return bytes;
}

auto text_vectors_hold(t::Context& ctx) -> void {
	ctx.expect_eq(sha256::digest(std::string_view{}), empty_digest);
	ctx.expect_eq(sha256::digest("abc"), abc_digest);
	ctx.expect_eq(sha256::digest(two_block_text), two_block_digest);
	ctx.expect_eq(sha256::digest(long_text), long_digest);
}

auto million_a_holds(t::Context& ctx) -> void {
	auto const message = std::vector<std::byte>(1'000'000, std::bit_cast<std::byte>('a'));
	ctx.expect_eq(sha256::digest(message), million_a_digest);
}

auto gigabyte_holds(t::Context& ctx) -> void {
	// Fed in 4 MiB pieces of whole patterns: the pattern is one block, so every piece is whole blocks.
	auto const pattern = bytes_of(gigabyte_pattern);
	auto piece = std::vector<std::byte>{};
	constexpr auto per_piece = std::size_t{1} << 16U;
	piece.reserve(per_piece * pattern.size());
	for (auto index = std::size_t{0}; index < per_piece; ++index) {
		piece.insert(piece.end(), pattern.begin(), pattern.end());
	}
	auto hasher = sha256::Hasher{};
	for (auto index = std::size_t{0}; index < gigabyte_repetitions / per_piece; ++index) {
		hasher.update(piece);
	}
	ctx.expect_eq(std::move(hasher).finish(), gigabyte_digest);
}

// A message the build and the run both generate, from its length alone.
[[nodiscard]] constexpr auto mix(std::uint64_t value) -> std::uint64_t {
	value += 0x9e3779b97f4a7c15U;
	value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9U;
	value = (value ^ (value >> 27U)) * 0x94d049bb133111ebU;
	return value ^ (value >> 31U);
}

template<std::size_t length>
[[nodiscard]] consteval auto message() -> std::array<std::byte, length> {
	auto bytes = std::array<std::byte, length>{};
	for (auto index = std::size_t{0}; index < length; ++index) {
		bytes.at(index) = std::byte{static_cast<std::uint8_t>(mix((length << 32U) + index) & 0xffU)};
	}
	return bytes;
}

// The digest the build computes with the portable rounds: the oracle for the machine's instructions.
template<std::size_t length>
constexpr Digest built_digest = sha256::digest(std::span<std::byte const>{message<length>()});

/** Every length up to three blocks and a half, so every padding case and block boundary occurs. */
constexpr auto oracle_lengths = std::size_t{224};

auto run_digest_matches_build_digest(t::Context& ctx) -> void {
	[&ctx]<std::size_t... length>(std::index_sequence<length...>) {
		(ctx.expect_eq(sha256::digest(std::span<std::byte const>{message<length>()}), built_digest<length>), ...);
	}(std::make_index_sequence<oracle_lengths>{});
}

[[nodiscard]] auto random_message(std::mt19937_64& random, std::size_t length) -> std::vector<std::byte> {
	auto bytes = std::vector<std::byte>(length);
	std::ranges::generate(bytes, [&random] { return std::byte{static_cast<std::uint8_t>(random() & 0xffU)}; });
	return bytes;
}

/** Hashing a message cut at any points gives the digest of the whole: cuts are drawn uniformly, so empty pieces and pieces inside one block occur. */
auto split_points_do_not_matter(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 300; ++trial) {
		auto const length = std::uniform_int_distribution<std::size_t>{0, 3000}(random);
		auto const msg = random_message(random, length);
		auto cuts = std::vector<std::size_t>(std::uniform_int_distribution<std::size_t>{0, 12}(random));
		std::ranges::generate(cuts, [&] { return std::uniform_int_distribution<std::size_t>{0, length}(random); });
		cuts.push_back(0);
		cuts.push_back(length);
		std::ranges::sort(cuts);
		auto hasher = sha256::Hasher{};
		for (auto const [begin, end] : cuts | std::views::pairwise) {
			hasher.update(std::span{msg}.subspan(begin, end - begin));
		}
		if (!ctx.expect_eq(std::move(hasher).finish(), sha256::digest(msg))) {
			return;
		}
	}
}

/** Text and its bytes hash alike. */
auto text_hashes_as_its_bytes(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 200; ++trial) {
		auto const bytes = random_message(random, std::uniform_int_distribution<std::size_t>{0, 700}(random));
		auto text = std::string(bytes.size(), '\0');
		std::ranges::transform(bytes, text.begin(), [](std::byte byte) { return std::bit_cast<char>(byte); });
		if (!ctx.expect_eq(sha256::digest(std::string_view{text}), sha256::digest(bytes))) {
			return;
		}
	}
}

auto hex_round_trips(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 500; ++trial) {
		auto digest = Digest{};
		std::ranges::generate(digest.bytes, [&random] { return std::byte{static_cast<std::uint8_t>(random() & 0xffU)}; });
		auto const lower = sha256::hex(digest.bytes);
		auto upper = std::string{lower.begin(), lower.end()};
		std::ranges::transform(upper, upper.begin(),
		                       [](char digit) { return digit >= 'a' && digit <= 'f' ? static_cast<char>(digit - 'a' + 'A') : digit; });
		auto const formatted = std::format("{}", digest);
		auto const lower_view = std::string_view{lower.data(), lower.size()};
		auto const parsed_lower = sha256::parse(lower_view);
		auto const parsed_upper = sha256::parse(upper);
		if (!ctx.expect(parsed_lower.has_value() && *parsed_lower == digest, "lowercase hex parses back") ||
		    !ctx.expect(parsed_upper.has_value() && *parsed_upper == digest, "uppercase hex parses back") ||
		    !ctx.expect_eq(formatted, lower_view)) {
			return;
		}
	}
}

auto hex_refuses_wrong_lengths(t::Context& ctx) -> void {
	for (auto length = std::size_t{0}; length <= 130; ++length) {
		auto const parsed = sha256::parse(std::string(length, '0'));
		auto const expect_ok = length == 2 * sha256::digest_bytes;
		if (!ctx.expect_eq(parsed.has_value(), expect_ok)) {
			return;
		}
		if (!expect_ok && !ctx.expect_eq(parsed.error().failure, sha256::HexFailure::WrongLength)) {
			return;
		}
	}
}

/** Every character outside the hex digits, at every position, is refused; every digit is accepted there. */
auto hex_refuses_every_non_digit(t::Context& ctx) -> void {
	constexpr auto digits = std::string_view{"0123456789abcdefABCDEF"};
	for (auto position = std::size_t{0}; position < 2 * sha256::digest_bytes; ++position) {
		for (auto code = 0; code < 256; ++code) {
			auto text = std::string(2 * sha256::digest_bytes, '7');
			text.at(position) = std::bit_cast<char>(static_cast<std::uint8_t>(code));
			auto const is_digit = digits.contains(text.at(position));
			auto const parsed = sha256::parse(text);
			if (!ctx.expect_eq(parsed.has_value(), is_digit)) {
				return;
			}
			if (!is_digit && !ctx.expect_eq(parsed.error().failure, sha256::HexFailure::NotHex)) {
				return;
			}
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sha256",
	              {
	                  t::test("text_vectors_hold", text_vectors_hold),
	                  t::test("million_a_holds", million_a_holds),
	                  t::test("gigabyte_holds", gigabyte_holds),
	                  t::test("run_digest_matches_build_digest", run_digest_matches_build_digest),
	                  t::test("split_points_seed_1", [](t::Context& ctx) { split_points_do_not_matter(ctx, 1); }),
	                  t::test("split_points_seed_2", [](t::Context& ctx) { split_points_do_not_matter(ctx, 2); }),
	                  t::test("split_points_seed_3", [](t::Context& ctx) { split_points_do_not_matter(ctx, 3); }),
	                  t::test("text_hashes_as_its_bytes_seed_4", [](t::Context& ctx) { text_hashes_as_its_bytes(ctx, 4); }),
	                  t::test("hex_round_trips_seed_5", [](t::Context& ctx) { hex_round_trips(ctx, 5); }),
	                  t::test("hex_refuses_wrong_lengths", hex_refuses_wrong_lengths),
	                  t::test("hex_refuses_every_non_digit", hex_refuses_every_non_digit),
	              });
}
