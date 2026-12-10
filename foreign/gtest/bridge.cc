// SPDX-License-Identifier: AGPL-3.0-only
#include "bridge.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <string_view>
#include <tuple>

namespace engine::gtest::detail {

namespace {

// GoogleTest's RegisterTest requires a subclass of ::testing::Test; this adapter is the one inheritance site.
class RegisteredTest final : public ::testing::Test {
public:
	RegisteredTest(void (*invoke)(void*), void* context) : invoke_{invoke}, context_{context} {}

	auto TestBody() -> void override {
		/* SAFETY: context_ lives in the caller's test list for the entire duration of RUN_ALL_TESTS(). */
		invoke_(context_);
	}

private:
	void (*invoke_)(void*);
	void* context_;
};

class RegisteredFactory final : public ::testing::internal::TestFactoryBase {
public:
	RegisteredFactory(void (*invoke)(void*), void* context) : invoke_{invoke}, context_{context} {}

	auto CreateTest() -> ::testing::Test* override {
		/* SAFETY: GoogleTest takes ownership of the returned Test instance. */
		return new RegisteredTest{invoke_, context_};
	}

private:
	void (*invoke_)(void*);
	void* context_;
};

}

auto init(int& argc, char** argv) -> void {
	::testing::InitGoogleTest(&argc, argv);
}

auto register_and_run(int& argc, char** argv, char const* suite, std::size_t suite_len, RawTest const* tests, std::size_t count) -> int {
	init(argc, argv);
	auto const suite_name = std::string{suite, suite_len};
	for (auto index = std::size_t{0}; index < count; ++index) {
		/* SAFETY: tests points to a caller-owned contiguous array of `count` RawTest entries. */
		auto const& entry = tests[index];
		auto const test_name = std::string{entry.name, entry.name_len};
		auto factory = std::make_unique<RegisteredFactory>(entry.invoke, entry.context);
		/* SAFETY: GoogleTest's UnitTestImpl takes ownership of the factory and registered TestInfo. */
		auto const* const info = ::testing::internal::MakeAndRegisterTestInfo(
		    suite_name, test_name.c_str(), nullptr, nullptr, ::testing::internal::CodeLocation{entry.file, entry.line},
		    ::testing::internal::GetTypeId<::testing::Test>(),
		    ::testing::internal::SuiteApiResolver<::testing::Test>::GetSetUpCaseOrSuite(entry.file, entry.line),
		    ::testing::internal::SuiteApiResolver<::testing::Test>::GetTearDownCaseOrSuite(entry.file, entry.line), factory.release());
		std::ignore = info;
	}
	return RUN_ALL_TESTS();
}

auto record_failure(char const* file, int line, char const* message, std::size_t message_len) -> void {
	auto const file_view = file == nullptr ? std::string_view{"<unknown>"} : std::string_view{file};
	auto const msg_view = message == nullptr ? std::string_view{} : std::string_view{message, message_len};
	GTEST_MESSAGE_AT_(file_view, line, msg_view, ::testing::TestPartResult::kNonFatalFailure);
}

}
