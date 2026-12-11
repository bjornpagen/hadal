// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.file;
import engine.testing;

namespace {

namespace t = engine::testing;

using engine::file::Failure;
using engine::file::FileError;
using engine::file::Mapping;
using engine::file::read_small_file;

// ctest runs the test in its build directory, where the test's CMakeLists.txt wrote these inputs.
[[nodiscard]] auto input(std::string_view name) -> std::filesystem::path {
	return std::filesystem::current_path() / name;
}

[[nodiscard]] auto text(std::span<std::byte const> bytes) -> std::string {
	auto out = std::string{};
	out.reserve(bytes.size());
	for (auto const byte : bytes) {
		out.push_back(static_cast<char>(byte));
	}
	return out;
}

auto expect_fails_with(t::Context& ctx, std::filesystem::path const& path, Failure failure) -> void {
	auto const mapped = Mapping::open(path);
	if (ctx.expect(!mapped.has_value(), "Mapping::open fails as expected")) {
		ctx.expect_eq(mapped.error().failure, failure);
	}
}

auto maps_exact_bytes(t::Context& ctx) -> void {
	auto const mapped = Mapping::open(input("known"));
	if (ctx.expect(mapped.has_value(), "Mapping::open succeeds on known file")) {
		ctx.expect_eq(text(mapped->bytes()), "mapped bytes\n\tare exactly the file");
	}
}

auto move_transfers_the_bytes(t::Context& ctx) -> void {
	auto mapped = Mapping::open(input("known"));
	if (!ctx.expect(mapped.has_value(), "first Mapping::open succeeds")) {
		return;
	}
	auto const before = text(mapped->bytes());
	auto moved = std::move(*mapped);
	auto assigned = Mapping::open(input("known"));
	if (!ctx.expect(assigned.has_value(), "second Mapping::open succeeds")) {
		return;
	}
	*assigned = std::move(moved);
	ctx.expect_eq(text(assigned->bytes()), before);
}

auto read_small_file_reads_bounded_and_refuses_errors(t::Context& ctx) -> void {
	constexpr auto expected = std::string_view{"mapped bytes\n\tare exactly the file"};
	auto const exact = read_small_file(input("known"), expected.size());
	if (ctx.expect(exact.has_value(), "read_small_file succeeds at exact max_bytes bound")) {
		ctx.expect_eq(*exact, expected);
	}
	auto const roomy = read_small_file(input("known"), 4096);
	if (ctx.expect(roomy.has_value(), "read_small_file succeeds when max_bytes exceeds size")) {
		ctx.expect_eq(*roomy, expected);
	}
	auto const over = read_small_file(input("known"), expected.size() - 1);
	if (ctx.expect(!over.has_value(), "read_small_file refuses file exceeding max_bytes")) {
		ctx.expect_eq(over.error().failure, Failure::Unreadable);
	}
	auto const zero_cap = read_small_file(input("known"), 0);
	if (ctx.expect(!zero_cap.has_value(), "read_small_file refuses non-empty file at zero cap")) {
		ctx.expect_eq(zero_cap.error().failure, Failure::Unreadable);
	}
	auto const missing = read_small_file(input("absent"), 64);
	if (ctx.expect(!missing.has_value(), "read_small_file refuses missing path")) {
		ctx.expect_eq(missing.error().failure, Failure::NotFound);
	}
	auto const empty = read_small_file(input("empty"), 64);
	if (ctx.expect(!empty.has_value(), "read_small_file refuses empty file")) {
		ctx.expect_eq(empty.error().failure, Failure::Empty);
	}
	auto const dir = read_small_file(std::filesystem::current_path(), 64);
	if (ctx.expect(!dir.has_value(), "read_small_file refuses directory")) {
		ctx.expect_eq(dir.error().failure, Failure::NotRegular);
	}
	auto const denied = read_small_file(input("unreadable"), 64);
	if (ctx.expect(!denied.has_value(), "read_small_file refuses unreadable file")) {
		ctx.expect_eq(denied.error().failure, Failure::Permission);
	}
}

auto classification_is_pinned(t::Context& ctx) -> void {
	for (auto const failure :
	     {Failure::NotFound, Failure::Permission, Failure::NotRegular, Failure::Empty, Failure::MapFailed, Failure::Unreadable}) {
		ctx.expect_eq(FileError{.failure = failure}.retry(), engine::core::Retry::Permanent);
	}
	ctx.expect_eq(FileError{.failure = Failure::Exhausted}.retry(), engine::core::Retry::Transient);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "file",
	              {
	                  t::test("maps_exact_bytes", maps_exact_bytes),
	                  t::test("move_transfers_bytes", move_transfers_the_bytes),
	                  t::test("missing_path_is_not_found", [](t::Context& ctx) { expect_fails_with(ctx, input("absent"), Failure::NotFound); }),
	                  t::test("path_through_file_is_not_found",
	                          [](t::Context& ctx) { expect_fails_with(ctx, input("known") / "below", Failure::NotFound); }),
	                  t::test("directory_is_not_regular",
	                          [](t::Context& ctx) { expect_fails_with(ctx, std::filesystem::current_path(), Failure::NotRegular); }),
	                  t::test("empty_file_is_refused", [](t::Context& ctx) { expect_fails_with(ctx, input("empty"), Failure::Empty); }),
	                  t::test("unreadable_file_is_permission",
	                          [](t::Context& ctx) { expect_fails_with(ctx, input("unreadable"), Failure::Permission); }),
	                  t::test("read_small_file_bounded_and_errors", read_small_file_reads_bounded_and_refuses_errors),
	                  t::test("only_exhaustion_is_transient", classification_is_pinned),
	              });
}
