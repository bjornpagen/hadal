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
	return !name.empty() && std::ranges::all_of(name, [allow_dots](char ch) {
		auto const raw = std::uint32_t{std::bit_cast<std::uint8_t>(ch)};
		auto const alpha = ((raw | 0x20U) - std::uint32_t{'a'}) < 26U;
		return alpha || core::ascii_digit(ch) || ch == '_' || ch == '/' || (allow_dots && ch == '.');
	});
}

/** Records a non-fatal expectation failure at `where` with GoogleTest's native `file:line` formatting. */
export auto record_failure(std::source_location where, std::string_view message) -> void {
	detail::record_failure(where.file_name(), core::narrow<int>(where.line()), message.data(), message.size());
}

/** Per-test assertion context recording non-fatal GoogleTest failures at the caller's exact `std::source_location`. */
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
		return expect(condition, "expect failed: condition was false", where);
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a == b } -> std::convertible_to<bool>;
		}
	auto expect_eq(A const& actual, B const& expected,
	               std::source_location where = std::source_location::current()) -> bool {
		return expect_binop<std::equal_to<>>(actual, expected, "expect_eq failed: actual = {}, expected = {}", where);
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
		return expect_binop<std::less<>>(lhs, rhs, "expect_lt failed: {} is not < {}", where);
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a <= b } -> std::convertible_to<bool>;
		}
	auto expect_le(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		return expect_binop<std::less_equal<>>(lhs, rhs, "expect_le failed: {} is not <= {}", where);
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a > b } -> std::convertible_to<bool>;
		}
	auto expect_gt(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		return expect_binop<std::greater<>>(lhs, rhs, "expect_gt failed: {} is not > {}", where);
	}

	template<class A, class B>
		requires requires(A const& a, B const& b) {
			{ a >= b } -> std::convertible_to<bool>;
		}
	auto expect_ge(A const& lhs, B const& rhs, std::source_location where = std::source_location::current()) -> bool {
		return expect_binop<std::greater_equal<>>(lhs, rhs, "expect_ge failed: {} is not >= {}", where);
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

private:
	template<class Op, class A, class B>
	auto expect_binop(A const& lhs, B const& rhs, std::format_string<std::string, std::string> fmt,
	                  std::source_location where) -> bool {
		auto const holds = static_cast<bool>(Op{}(lhs, rhs));
		if (!holds) {
			record_failure(where, std::format(fmt, format_value(lhs), format_value(rhs)));
		}
		return holds;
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

/** Parses GoogleTest flags out of `argc`/`argv` and returns the remaining positional arguments (after `argv[0]`). */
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

template<class Entries, class MakeRaw>
[[nodiscard]] auto pack_and_run(int argc, char** argv, std::string_view suite, Entries& entries, MakeRaw make_raw)
    -> int {
	core::invariant(valid_identifier(suite, true));
	auto raw = std::vector<detail::RawTest>{};
	raw.reserve(entries.size());
	for (auto& entry : entries) {
		raw.push_back(make_raw(entry));
	}
	return detail::register_and_run(argc, argv, suite.data(), suite.size(), raw.data(), raw.size());
}

/** Registers every stateless test under `suite` and runs GoogleTest, returning the process exit status. */
export [[nodiscard]] auto run(int argc, char** argv, std::string_view suite, std::span<Test const> tests) -> int {
	return pack_and_run(argc, argv, suite, tests, [](Test const& entry) {
		core::invariant(valid_identifier(entry.name, false));
		core::invariant(entry.body != nullptr);
		return detail::RawTest{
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
		};
	});
}

export [[nodiscard]] auto run(int argc, char** argv, std::string_view suite, std::initializer_list<Test> tests) -> int {
	return run(argc, argv, suite, std::span<Test const>{tests.begin(), tests.size()});
}

/**
 * Owning test suite supporting capturing lambdas and dynamically constructed test cases without `std::function` or
 * virtual inheritance. Each added test is registered as a first-class GoogleTest test case with its source location.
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
		/* SAFETY: quarantine type-erased RAII handle owns the single Fn allocation and deletes it via typed deleter. */
		auto storage = Storage{new Fn(std::forward<F>(body)), [](void* ptr) { delete static_cast<Fn*>(ptr); }};
		auto const invoke = [](void* ptr) {
			/* SAFETY: ptr is owned by Entry::storage for the duration of register_and_run and holds an Fn. */
			auto ctx = Context{};
			(*static_cast<Fn*>(ptr))(ctx);
		};
		entries_.push_back(Entry{.name = std::string{name}, .location = where, .invoke = invoke, .storage = std::move(storage)});
	}

	[[nodiscard]] auto run(int argc, char** argv) -> int {
		return pack_and_run(argc, argv, name_, entries_, [](Entry& entry) {
			return detail::RawTest{
			    .name = entry.name.data(),
			    .name_len = entry.name.size(),
			    .file = entry.location.file_name(),
			    .line = core::narrow<int>(entry.location.line()),
			    .invoke = entry.invoke,
			    .context = entry.storage.get(),
			};
		});
	}

private:
	using Storage = std::unique_ptr<void, void (*)(void*)>;

	struct Entry {
		std::string name;
		std::source_location location;
		void (*invoke)(void*);
		Storage storage;
	};

	std::string name_;
	std::vector<Entry> entries_;
};

}
