// SPDX-License-Identifier: AGPL-3.0-only
module;

// Quarantine ABI bridge to GoogleTest; keeps <gtest/gtest.h> and its headers out of the module BMI.
#include "bridge.h"

export module engine.gtest;

import std;
import engine.core;

namespace engine::gtest {

/** Formats any value for expectation failure diagnostics, falling back gracefully for non-formattable types. */
template<class T>
[[nodiscard]] auto format_value(T const& value) -> std::string {
	using Raw = std::remove_cvref_t<T>;
	if constexpr (std::same_as<Raw, std::byte>) {
		return std::format("0x{:02x}", std::to_integer<unsigned>(value));
	} else if constexpr (std::same_as<Raw, char const*> || std::same_as<Raw, char*>) {
		return value == nullptr ? std::string{"<null>"} : std::format("{:?}", std::string_view{value});
	} else if constexpr (std::same_as<Raw, std::string> || std::same_as<Raw, std::string_view> ||
	                     (std::is_bounded_array_v<Raw> && std::same_as<std::remove_cv_t<std::remove_extent_t<Raw>>, char>)) {
		return std::format("{:?}", std::string_view{value});
	} else if constexpr (std::same_as<Raw, std::nullopt_t>) {
		return std::string{"nullopt"};
	} else if constexpr (std::same_as<Raw, bool>) {
		return value ? std::string{"true"} : std::string{"false"};
	} else if constexpr (std::formattable<Raw, char>) {
		return std::format("{}", value);
	} else if constexpr (std::is_enum_v<Raw>) {
		return std::format("enum({})", std::to_underlying(value));
	} else {
		return "<unprintable>";
	}
}

template<class T>
[[nodiscard]] auto format_value(std::optional<T> const& value) -> std::string {
	return value ? std::format("optional({})", format_value(*value)) : std::string{"nullopt"};
}

[[nodiscard]] auto valid_identifier(std::string_view name, bool allow_dots) -> bool {
	if (name.empty()) {
		return false;
	}
	return std::ranges::all_of(name, [allow_dots](char ch) {
		auto const alpha = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
		auto const digit = ch >= '0' && ch <= '9';
		return alpha || digit || ch == '_' || ch == '/' || (allow_dots && ch == '.');
	});
}

/** Records a non-fatal expectation failure at `where` with GoogleTest's native `file:line` formatting. */
export auto record_failure(std::source_location where, std::string_view message) -> void {
	detail::record_failure(where.file_name(), core::narrow<int>(where.line()), message.data(), message.size());
}

/**
 * Per-test assertion context passed into every test body. Every `expect*` records a non-fatal GoogleTest failure at
 * the caller's exact `std::source_location` and returns whether the condition held so callers may either continue
 * collecting failures or return early before dereferencing a failed precondition.
 */
export class Context {
public:
	auto expect(bool condition, std::string_view message,
	            std::source_location where = std::source_location::current()) -> bool {
		if (!condition) {
			record_failure(where, message);
		}
		return condition;
	}

	auto expect(bool condition, std::source_location where = std::source_location::current()) -> bool {
		if (!condition) {
			record_failure(where, "expect failed: condition was false");
		}
		return condition;
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a == b } -> std::convertible_to<bool>;
		}
	auto expect_eq(A const& actual, B const& expected,
	               std::source_location where = std::source_location::current()) -> bool {
		auto const holds = static_cast<bool>(actual == expected);
		if (!holds) {
			record_failure(where, std::format("expect_eq failed: actual = {}, expected = {}", format_value(actual),
			                                  format_value(expected)));
		}
		return holds;
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a != b } -> std::convertible_to<bool>;
		}
	auto expect_ne(A const& actual, B const& unexpected,
	               std::source_location where = std::source_location::current()) -> bool {
		auto const holds = static_cast<bool>(actual != unexpected);
		if (!holds) {
			record_failure(where, std::format("expect_ne failed: both equal {}", format_value(actual)));
		}
		return holds;
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a < b } -> std::convertible_to<bool>;
		}
	auto expect_lt(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		auto const holds = static_cast<bool>(lhs < rhs);
		if (!holds) {
			record_failure(where, std::format("expect_lt failed: {} is not < {}", format_value(lhs), format_value(rhs)));
		}
		return holds;
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a <= b } -> std::convertible_to<bool>;
		}
	auto expect_le(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		auto const holds = static_cast<bool>(lhs <= rhs);
		if (!holds) {
			record_failure(where, std::format("expect_le failed: {} is not <= {}", format_value(lhs), format_value(rhs)));
		}
		return holds;
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a > b } -> std::convertible_to<bool>;
		}
	auto expect_gt(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		auto const holds = static_cast<bool>(lhs > rhs);
		if (!holds) {
			record_failure(where, std::format("expect_gt failed: {} is not > {}", format_value(lhs), format_value(rhs)));
		}
		return holds;
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a >= b } -> std::convertible_to<bool>;
		}
	auto expect_ge(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		auto const holds = static_cast<bool>(lhs >= rhs);
		if (!holds) {
			record_failure(where, std::format("expect_ge failed: {} is not >= {}", format_value(lhs), format_value(rhs)));
		}
		return holds;
	}

	auto expect_near(double actual, double expected, double abs_error,
	                 std::source_location where = std::source_location::current()) -> bool {
		auto const diff = std::abs(actual - expected);
		auto const holds = std::isfinite(actual) && std::isfinite(expected) && abs_error >= 0.0 && diff <= abs_error;
		if (!holds) {
			record_failure(
			    where,
			    std::format("expect_near failed: actual = {:.17g}, expected = {:.17g}, diff = {:.17g}, abs_error = {:.17g}",
			                actual, expected, diff, abs_error));
		}
		return holds;
	}

	auto fail(std::string_view message, std::source_location where = std::source_location::current()) -> void {
		record_failure(where, message);
	}
};

/** One stateless test entry registered with GoogleTest. */
export struct Test {
	std::string_view name;
	void (*body)(Context&);
	std::source_location location;
};

/** Builds a stateless `Test` capturing its declaration site. */
export [[nodiscard]] auto test(std::string_view name, void (*body)(Context&),
                               std::source_location where = std::source_location::current()) -> Test {
	core::invariant(valid_identifier(name, false));
	core::invariant(body != nullptr);
	return Test{.name = name, .body = body, .location = where};
}

/**
 * Parses GoogleTest flags out of `argc`/`argv` and returns the remaining positional arguments (after `argv[0]`).
 * Needed only by test executables that also take positional arguments (checkpoint path, shard spec).
 */
export [[nodiscard]] auto init(int& argc, char** argv) -> std::vector<std::string_view> {
	detail::init(argc, argv);
	auto args = std::vector<std::string_view>{};
	if (argc <= 1 || argv == nullptr) {
		return args;
	}
	/* SAFETY: argv holds argc non-null C strings per the C++ runtime contract. */
	auto const raw = std::span{argv, core::narrow<std::size_t>(argc)};
	args.reserve(raw.size() - 1);
	for (auto const* arg : raw.subspan(1)) {
		args.emplace_back(arg);
	}
	return args;
}

/** Registers every stateless test under `suite` and runs GoogleTest, returning the process exit status. */
export [[nodiscard]] auto run(int argc, char** argv, std::string_view suite, std::span<Test const> tests) -> int {
	core::invariant(valid_identifier(suite, true));
	auto raw = std::vector<detail::RawTest>{};
	raw.reserve(tests.size());
	for (auto const& entry : tests) {
		core::invariant(valid_identifier(entry.name, false));
		core::invariant(entry.body != nullptr);
		raw.push_back(detail::RawTest{
		    .name = entry.name.data(),
		    .name_len = entry.name.size(),
		    .file = entry.location.file_name(),
		    .line = core::narrow<int>(entry.location.line()),
		    .invoke =
		        [](void* payload) {
			        /* SAFETY: payload points to a live Test entry in `tests` for the duration of register_and_run. */
			        auto const* item = static_cast<Test const*>(payload);
			        auto ctx = Context{};
			        item->body(ctx);
		        },
		    /* SAFETY: payload is passed read-only to the trampoline above; GoogleTest never mutates it. */
		    .context = const_cast<void*>(static_cast<void const*>(&entry)),
		});
	}
	return detail::register_and_run(argc, argv, suite.data(), suite.size(), raw.data(), raw.size());
}

export [[nodiscard]] auto run(int argc, char** argv, std::string_view suite, std::initializer_list<Test> tests) -> int {
	return run(argc, argv, suite, std::span<Test const>{tests.begin(), tests.size()});
}

/**
 * Owning test suite supporting capturing lambdas and dynamically constructed test cases without `std::function`.
 * Each added test is registered as a first-class GoogleTest test case under `suite` with its exact source location.
 */
export class Suite {
public:
	explicit Suite(std::string_view name) : name_{name} {
		core::invariant(valid_identifier(name_, true));
	}

	template<class F>
		requires std::invocable<F&, Context&> && std::move_constructible<std::decay_t<F>>
	auto add(std::string_view name, F&& body, std::source_location where = std::source_location::current()) -> void {
		core::invariant(valid_identifier(name, false));
		using Fn = std::decay_t<F>;
		auto runner = std::make_unique<Holder<Fn>>(std::forward<F>(body));
		entries_.push_back(Entry{.name = std::string{name}, .location = where, .runner = std::move(runner)});
	}

	[[nodiscard]] auto run(int argc, char** argv) -> int {
		auto raw = std::vector<detail::RawTest>{};
		raw.reserve(entries_.size());
		for (auto& entry : entries_) {
			raw.push_back(detail::RawTest{
			    .name = entry.name.data(),
			    .name_len = entry.name.size(),
			    .file = entry.location.file_name(),
			    .line = core::narrow<int>(entry.location.line()),
			    .invoke =
			        [](void* payload) {
				        /* SAFETY: payload points to a live Runner owned by entries_ for the duration of register_and_run. */
				        auto* runner = static_cast<Runner*>(payload);
				        auto ctx = Context{};
				        runner->invoke(ctx);
			        },
			    .context = entry.runner.get(),
			});
		}
		return detail::register_and_run(argc, argv, name_.data(), name_.size(), raw.data(), raw.size());
	}

private:
	struct Runner {
		virtual ~Runner() = default;
		virtual auto invoke(Context& ctx) -> void = 0;
	};

	template<class Fn>
	struct Holder final : Runner {
		explicit Holder(Fn fn) : body{std::move(fn)} {}

		auto invoke(Context& ctx) -> void override {
			body(ctx);
		}

		Fn body;
	};

	struct Entry {
		std::string name;
		std::source_location location;
		std::unique_ptr<Runner> runner;
	};

	std::string name_;
	std::vector<Entry> entries_;
};

}
