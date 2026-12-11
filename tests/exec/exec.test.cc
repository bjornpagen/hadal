// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.exec;
import engine.testing;

namespace ex = engine::exec;

namespace {

namespace t = engine::testing;

struct ProbeError {
	std::int32_t code;

	[[nodiscard]] constexpr auto retry() const -> engine::core::Retry {
		return engine::core::Retry::Permanent;
	}

	[[nodiscard]] constexpr auto operator==(ProbeError const&) const -> bool = default;
};

enum class Channel : std::uint8_t {
	Value,
	Error,
	Stopped,
};

/** A sender declaring all three completions and taking the one chosen at run time. */
struct ProbeSender {
	using sender_concept = ex::sender_t;
	using completion_signatures =
	    ex::completion_signatures<ex::set_value_t(std::int32_t), ex::set_error_t(ProbeError), ex::set_stopped_t()>;

	Channel channel;
	std::int32_t payload;

	template<class Receiver>
	struct Operation {
		Receiver receiver;
		Channel channel;
		std::int32_t payload;

		auto start() & noexcept -> void {
			switch (channel) {
			case Channel::Value:
				ex::set_value(std::move(receiver), payload);
				return;
			case Channel::Error:
				ex::set_error(std::move(receiver), ProbeError{payload});
				return;
			case Channel::Stopped:
				ex::set_stopped(std::move(receiver));
				return;
			}
		}
	};

	template<class Receiver>
	[[nodiscard]] auto connect(Receiver receiver) const noexcept -> Operation<Receiver> {
		return Operation<Receiver>{std::move(receiver), channel, payload};
	}
};

using Waited = std::optional<std::expected<std::tuple<std::int32_t>, ProbeError>>;

[[nodiscard]] auto value(std::int32_t v) -> Waited {
	return std::expected<std::tuple<std::int32_t>, ProbeError>{std::tuple{v}};
}

[[nodiscard]] auto failure(std::int32_t code) -> Waited {
	return std::expected<std::tuple<std::int32_t>, ProbeError>{std::unexpect, ProbeError{code}};
}

auto value_chain_doubles_and_increments(t::Context& ctx) -> void {
	for (auto const seed : std::views::iota(-50, 50)) {
		auto chain = ex::just(seed) | ex::let_value([](std::int32_t v) {
			             return ex::just(v + v);
		             }) |
		             ex::then([](std::int32_t v) {
			             return v + 1;
		             });
		if (!ctx.expect(ex::wait<ProbeError>(std::move(chain)) == value(2 * seed + 1), "chain yields 2 * seed + 1")) {
			return;
		}
	}
}

auto upon_error_recovers_the_payload(t::Context& ctx) -> void {
	auto chain = ProbeSender{.channel = Channel::Error, .payload = 7} | ex::upon_error([](ProbeError error) {
		             return error.code + 1;
	             });
	ctx.expect(ex::wait<ProbeError>(std::move(chain)) == value(8), "upon_error recovers payload + 1");
}

auto let_error_reroutes_to_a_new_sender(t::Context& ctx) -> void {
	auto chain = ProbeSender{.channel = Channel::Error, .payload = 21} | ex::let_error([](ProbeError error) {
		             return ex::just(error.code + error.code);
	             });
	ctx.expect(ex::wait<ProbeError>(std::move(chain)) == value(42), "let_error reroutes to doubled value");
}

auto wait_delivers_the_typed_error(t::Context& ctx) -> void {
	ctx.expect(ex::wait<ProbeError>(ProbeSender{.channel = Channel::Error, .payload = 123}) == failure(123),
	           "wait preserves typed error payload");
}

auto wait_reports_stopped_as_absent(t::Context& ctx) -> void {
	ctx.expect(ex::wait<ProbeError>(ProbeSender{.channel = Channel::Stopped, .payload = 0}) == std::nullopt,
	           "wait maps stopped channel to nullopt");
}

auto when_all_joins_every_value(t::Context& ctx) -> void {
	auto joined =
	    ex::when_all(ex::just(std::int32_t{1}) | ex::then([](std::int32_t v) {
		                 return v + v;
	                 }),
	                 ProbeSender{.channel = Channel::Value, .payload = 4}, ex::just(std::int32_t{3}) | ex::let_value([](std::int32_t v) {
		                                                                       return ex::just(v + v);
	                                                                       })) |
	    ex::then([](std::int32_t a, std::int32_t b, std::int32_t c) {
		    return a + b + c;
	    });
	ctx.expect(ex::wait<ProbeError>(std::move(joined)) == value(12), "when_all joins three values");
}

auto when_all_fails_with_the_child_error(t::Context& ctx) -> void {
	auto joined = ex::when_all(ex::just(std::int32_t{1}), ProbeSender{.channel = Channel::Error, .payload = 5}) |
	              ex::then([](std::int32_t a, std::int32_t b) {
		              return a + b;
	              });
	ctx.expect(ex::wait<ProbeError>(std::move(joined)) == failure(5), "when_all propagates child error");
}

auto into_variant_round_trips(t::Context& ctx) -> void {
	auto chain = ex::just(std::int32_t{9}) | ex::into_variant() | ex::then([](std::variant<std::tuple<std::int32_t>> v) {
		             return std::get<0>(std::get<0>(v));
	             });
	ctx.expect(ex::wait<ProbeError>(std::move(chain)) == value(9), "into_variant round-trips value");
}

auto stopped_as_optional_materializes_both_channels(t::Context& ctx) -> void {
	auto const unwrap = [](std::optional<std::int32_t> v) {
		return v ? *v : std::int32_t{-1};
	};
	auto engaged = ProbeSender{.channel = Channel::Value, .payload = 41} | ex::stopped_as_optional() | ex::then(unwrap);
	auto stopped = ProbeSender{.channel = Channel::Stopped, .payload = 41} | ex::stopped_as_optional() | ex::then(unwrap);
	ctx.expect(ex::wait<ProbeError>(std::move(engaged)) == value(41), "value passes through stopped_as_optional");
	ctx.expect(ex::wait<ProbeError>(std::move(stopped)) == value(-1), "stopped becomes nullopt in stopped_as_optional");
}

auto from_result_value_success_and_error(t::Context& ctx) -> void {
	for (auto const seed : std::views::iota(-20, 20)) {
		auto ok_sender = ex::from_result<std::int32_t, ProbeError>([seed] -> engine::core::Result<std::int32_t, ProbeError> {
			return seed * 3;
		});
		static_assert(ex::sender<decltype(ok_sender)>, "from_result produces a sender");
		if (!ctx.expect(ex::wait<ProbeError>(std::move(ok_sender)) == value(seed * 3), "from_result delivers value")) {
			return;
		}
		auto err_sender = ex::from_result<std::int32_t, ProbeError>([seed] -> engine::core::Result<std::int32_t, ProbeError> {
			return std::unexpected(ProbeError{seed});
		});
		if (!ctx.expect(ex::wait<ProbeError>(std::move(err_sender)) == failure(seed), "from_result delivers typed error")) {
			return;
		}
	}

	auto unique_chain =
	    ex::from_result<std::unique_ptr<std::int32_t>, ProbeError>(
	        [owned = std::make_unique<std::int32_t>(19)] mutable -> engine::core::Result<std::unique_ptr<std::int32_t>, ProbeError> {
		        *owned += 23;
		        return std::move(owned);
	        }) |
	    ex::then([](std::unique_ptr<std::int32_t> ptr) {
		    return *ptr;
	    });
	ctx.expect(ex::wait<ProbeError>(std::move(unique_chain)) == value(42), "from_result owns move-only captures and values");

	auto recovered = ex::from_result<std::int32_t, ProbeError>([] -> engine::core::Result<std::int32_t, ProbeError> {
		                 return std::unexpected(ProbeError{11});
	                 }) |
	                 ex::upon_error([](ProbeError error) {
		                 return error.code * 2;
	                 });
	ctx.expect(ex::wait<ProbeError>(std::move(recovered)) == value(22), "from_result error composes with upon_error");
}

auto from_result_void_success_and_error(t::Context& ctx) -> void {
	auto ok = ex::from_result<void, ProbeError>([] -> engine::core::Result<void, ProbeError> {
		return {};
	});
	static_assert(ex::sender<decltype(ok)>, "void from_result produces a sender");
	auto const waited_ok = ex::wait<ProbeError>(std::move(ok));
	ctx.expect(waited_ok.has_value() && waited_ok->has_value(), "void from_result completes on value channel");

	auto err = ex::from_result<void, ProbeError>([] -> engine::core::Result<void, ProbeError> {
		return std::unexpected(ProbeError{17});
	});
	auto const waited_err = ex::wait<ProbeError>(std::move(err));
	ctx.expect(waited_err.has_value() && !waited_err->has_value() && waited_err->error() == ProbeError{17},
	           "void from_result completes on error channel");

	auto chained = ex::from_result<void, ProbeError>([] -> engine::core::Result<void, ProbeError> {
		               return {};
	               }) |
	               ex::then([] {
		               return std::int32_t{77};
	               });
	ctx.expect(ex::wait<ProbeError>(std::move(chained)) == value(77), "void from_result composes with then");

	auto joined = ex::when_all(ex::from_result<void, ProbeError>([] -> engine::core::Result<void, ProbeError> {
		                           return {};
	                           }),
	                           ex::from_result<std::int32_t, ProbeError>([] -> engine::core::Result<std::int32_t, ProbeError> {
		                           return std::int32_t{99};
	                           }));
	ctx.expect(ex::wait<ProbeError>(std::move(joined)) == value(99), "void from_result composes with when_all");

	auto recovered = ex::from_result<void, ProbeError>([] -> engine::core::Result<void, ProbeError> {
		                 return std::unexpected(ProbeError{31});
	                 }) |
	                 ex::then([] noexcept {
		                 return std::int32_t{0};
	                 }) |
	                 ex::upon_error([](ProbeError error) {
		                 return error.code + 1;
	                 });
	ctx.expect(ex::wait<ProbeError>(std::move(recovered)) == value(32), "void from_result error skips then and hits upon_error");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "exec",
	              {
	                  t::test("value_chain_doubles_and_increments", value_chain_doubles_and_increments),
	                  t::test("upon_error_recovers_payload", upon_error_recovers_the_payload),
	                  t::test("let_error_reroutes_to_new_sender", let_error_reroutes_to_a_new_sender),
	                  t::test("wait_delivers_typed_error", wait_delivers_the_typed_error),
	                  t::test("wait_reports_stopped_as_absent", wait_reports_stopped_as_absent),
	                  t::test("when_all_joins_every_value", when_all_joins_every_value),
	                  t::test("when_all_fails_with_child_error", when_all_fails_with_the_child_error),
	                  t::test("into_variant_round_trips", into_variant_round_trips),
	                  t::test("stopped_as_optional_materializes_both_channels", stopped_as_optional_materializes_both_channels),
	                  t::test("from_result_value_success_and_error", from_result_value_success_and_error),
	                  t::test("from_result_void_success_and_error", from_result_void_success_and_error),
	              });
}
