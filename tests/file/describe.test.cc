// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.file;
import engine.testing;

namespace {

namespace file = engine::file;
namespace t = engine::testing;

constexpr auto failures = std::array{
    file::Failure::NotFound, file::Failure::Permission, file::Failure::NotRegular, file::Failure::Empty,
    file::Failure::Exhausted, file::Failure::MapFailed, file::Failure::Unreadable,
};

/** Every failure has a description, and no two share one: the text tells the operator which one happened. */
auto every_failure_reads_differently(t::Context& ctx) -> void {
	auto texts = std::set<std::string>{};
	for (auto const failure : failures) {
		auto const text = file::describe(file::FileError{.failure = failure});
		ctx.expect(!text.empty(), "description is non-empty");
		ctx.expect(texts.insert(text).second, "description is distinct");
	}
	ctx.expect_eq(texts.size(), failures.size());
	ctx.expect_eq(std::to_underlying(failures.back()) + std::size_t{1}, failures.size());
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "file.describe",
	              {
	                  t::test("every_failure_has_distinct_description", every_failure_reads_differently),
	              });
}
