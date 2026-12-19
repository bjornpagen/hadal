// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.file;
import engine.file_write;
import engine.testing;

namespace {

namespace t = engine::testing;

using engine::file_write::Failure;
using engine::file_write::Output;
using engine::file_write::WriteError;

/** A fresh, empty directory of the test's own under the directory ctest runs it in. */
[[nodiscard]] auto scratch(std::string_view name) -> std::filesystem::path {
	auto const directory = std::filesystem::current_path() / "file_write.scratch" / name;
	std::filesystem::remove_all(directory);
	std::filesystem::create_directories(directory);
	return directory;
}

[[nodiscard]] auto entries(std::filesystem::path const& directory) -> std::size_t {
	return static_cast<std::size_t>(std::distance(std::filesystem::directory_iterator{directory}, std::filesystem::directory_iterator{}));
}

[[nodiscard]] auto contents(std::filesystem::path const& path) -> std::optional<std::vector<std::byte>> {
	auto const mapped = engine::file::Mapping::open(path);
	if (!mapped) {
		return std::nullopt;
	}
	return std::vector<std::byte>{mapped->bytes().begin(), mapped->bytes().end()};
}

/** Writes random pieces at random offsets and checks the committed file against a model: written bytes, zeros elsewhere. */
auto committed_file_is_the_writes_over_zeros(t::Context& ctx, std::uint64_t seed) -> void {
	auto const directory = scratch(std::format("model-{}", seed));
	auto random = t::generator(seed);
	auto const size = std::uniform_int_distribution<std::size_t>{1, std::size_t{1} << 20U}(random);
	auto model = std::vector<std::byte>(size, std::byte{0});
	auto const destination = directory / "image";
	auto output = Output::create(destination, size);
	if (!ctx.expect(output.has_value(), "Output::create succeeds")) {
		return;
	}
	for (auto write = 0; write < 64; ++write) {
		auto const offset = std::uniform_int_distribution<std::size_t>{0, size - 1}(random);
		auto const length = std::uniform_int_distribution<std::size_t>{0, std::min<std::size_t>(size - offset, std::size_t{1} << 16U)}(random);
		auto piece = std::vector<std::byte>(length);
		std::ranges::generate(piece, [&random] { return std::byte{static_cast<std::uint8_t>(random() & 0xffU)}; });
		std::ranges::copy(piece, std::next(model.begin(), static_cast<std::ptrdiff_t>(offset)));
		if (!ctx.expect(output->write(offset, piece).has_value(), "write succeeds")) {
			return;
		}
	}
	ctx.expect(!std::filesystem::exists(destination), "destination absent before commit");
	if (!ctx.expect(std::move(*output).commit().has_value(), "commit succeeds")) {
		return;
	}
	auto const read_back = contents(destination);
	ctx.expect(read_back.has_value() && *read_back == model, "committed file matches written bytes over zeros");
	ctx.expect_eq(entries(directory), std::size_t{1});
}

auto dropped_output_leaves_nothing(t::Context& ctx) -> void {
	auto const directory = scratch("dropped");
	{
		auto output = Output::create(directory / "image", 4096);
		if (!ctx.expect(output.has_value(), "Output::create succeeds")) {
			return;
		}
		ctx.expect(output->write(0, std::vector<std::byte>(100, std::byte{7})).has_value(), "write succeeds");
	}
	ctx.expect_eq(entries(directory), std::size_t{0});
}

auto install_preserves_an_existing_file(t::Context& ctx) -> void {
	auto const directory = scratch("install");
	auto const path = directory / "image";
	auto const expected = std::vector<std::byte>(3, std::byte{7});
	auto first = Output::create(path, expected.size());
	auto second = Output::create(path, 5);
	if (!ctx.expect(first && second, "create both candidate files")) { return; }
	ctx.expect(first->write(0, expected).has_value(), "write first image");
	ctx.expect(std::move(*first).install().has_value(), "publish first");
	auto result = std::move(*second).install();
	ctx.expect(!result && result.error().failure == Failure::Exists, "a competing bake cannot replace an image");
	auto const bytes = contents(path);
	ctx.expect(bytes.has_value() && *bytes == expected, "the first installed bytes survive");
	ctx.expect_eq(entries(directory), std::size_t{1});
}

auto commit_replaces_an_existing_file_whole(t::Context& ctx) -> void {
	auto const directory = scratch("replace");
	auto const destination = directory / "image";
	for (auto const fill : {std::byte{1}, std::byte{2}}) {
		auto output = Output::create(destination, 3000);
		if (!ctx.expect(output.has_value(), "Output::create succeeds")) {
			return;
		}
		if (!ctx.expect(output->write(0, std::vector<std::byte>(3000, fill)).has_value(), "write succeeds") ||
		    !ctx.expect(std::move(*output).commit().has_value(), "commit succeeds")) {
			return;
		}
	}
	auto const read_back = contents(destination);
	ctx.expect(read_back.has_value() && *read_back == std::vector<std::byte>(3000, std::byte{2}),
	           "second commit replaces whole destination");
	ctx.expect_eq(entries(directory), std::size_t{1});
}

auto missing_directory_is_not_found(t::Context& ctx) -> void {
	auto const output = Output::create(scratch("missing") / "absent" / "image", 10);
	if (ctx.expect(!output.has_value(), "missing directory refused")) {
		ctx.expect_eq(output.error().failure, Failure::NotFound);
	}
}

auto directory_destination_is_refused_and_cleaned(t::Context& ctx) -> void {
	auto const directory = scratch("directory");
	std::filesystem::create_directory(directory / "image");
	auto output = Output::create(directory / "image", 10);
	if (!ctx.expect(output.has_value(), "Output::create temporary succeeds")) {
		return;
	}
	auto const committed = std::move(*output).commit();
	if (ctx.expect(!committed.has_value(), "commit onto directory refused")) {
		ctx.expect_eq(committed.error().failure, Failure::IsDirectory);
	}
	ctx.expect_eq(entries(directory), std::size_t{1});
	ctx.expect(std::filesystem::is_directory(directory / "image"), "existing directory preserved");
}

auto classification_is_pinned(t::Context& ctx) -> void {
	for (auto const failure : {Failure::NotFound, Failure::Permission, Failure::IsDirectory, Failure::Exists, Failure::Io}) {
		ctx.expect_eq(WriteError{.failure = failure}.retry(), engine::core::Retry::Permanent);
	}
	for (auto const failure : {Failure::NoSpace, Failure::Exhausted}) {
		ctx.expect_eq(WriteError{.failure = failure}.retry(), engine::core::Retry::Transient);
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "file_write",
	              {
	                  t::test("committed_file_over_zeros_seed_1", [](t::Context& ctx) { committed_file_is_the_writes_over_zeros(ctx, 1); }),
	                  t::test("committed_file_over_zeros_seed_2", [](t::Context& ctx) { committed_file_is_the_writes_over_zeros(ctx, 2); }),
	                  t::test("committed_file_over_zeros_seed_3", [](t::Context& ctx) { committed_file_is_the_writes_over_zeros(ctx, 3); }),
	                  t::test("dropped_output_leaves_nothing", dropped_output_leaves_nothing),
	                  t::test("install_preserves_existing_file", install_preserves_an_existing_file),
	                  t::test("commit_replaces_existing_file_whole", commit_replaces_an_existing_file_whole),
	                  t::test("missing_directory_is_not_found", missing_directory_is_not_found),
	                  t::test("directory_destination_refused_and_cleaned", directory_destination_is_refused_and_cleaned),
	                  t::test("classification_is_pinned", classification_is_pinned),
	              });
}
