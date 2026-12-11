// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sampling:params;

import std;
import engine.core;
import engine.sampling_device;

namespace engine::sampling {

// Shared device/host sampling vocabulary re-exported into one namespace for callers.
export using sampling_device::Block, sampling_device::Candidate, sampling_device::Filter, sampling_device::Judgement,
    sampling_device::Key, sampling_device::Nucleus, sampling_device::Philox_key, sampling_device::Purpose, sampling_device::Rule,
    sampling_device::Settled, sampling_device::Survivors, sampling_device::Verdict;
export using sampling_device::top_k_bound, sampling_device::warp_lanes;
export using sampling_device::exp_nonpositive, sampling_device::judge, sampling_device::key, sampling_device::philox, sampling_device::pick,
    sampling_device::point_mass, sampling_device::probability_of, sampling_device::propose, sampling_device::ranks_before,
    sampling_device::residual, sampling_device::settle, sampling_device::survivors, sampling_device::uniform, sampling_device::well_formed;

/** Top of the OpenAI API temperature range. */
export inline constexpr double temperature_maximum = 2.0;

/** Why a request's sampling parameters are refused; each kind is one rejected condition. */
export enum class ParamErrorKind : std::uint8_t { TemperatureOutOfRange, TopPOutOfRange };

/** A refused request: the caller answers it with a 400 naming the kind. */
export struct [[nodiscard]] ParamError {
	ParamErrorKind kind;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (kind) {
		case ParamErrorKind::TemperatureOutOfRange:
		case ParamErrorKind::TopPOutOfRange:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(ParamError const&) const -> bool = default;
};

/** Wire sampling fields of a request; absent fields take the model's defaults. */
export struct Request {
	std::optional<double> temperature;
	std::optional<double> top_p;
};

/** Whether a turn opens Qwen4's thinking region or answers directly without thinking. */
export enum class ReplyMode : std::uint8_t { Thinking, NonThinking };

/** Model-recommended sampling defaults (absent wire fields plus top-k, min-p and presence penalty). */
export struct Defaults {
	double temperature;
	std::int64_t top_k;
	double top_p;
	double min_p;
	double presence_penalty = 0.0;

	[[nodiscard]] constexpr auto operator==(Defaults const&) const -> bool = default;
};

/** Qwen4-35B-A3B recommended sampling profile per reply mode. */
export [[nodiscard]] constexpr auto defaults_for(ReplyMode mode) noexcept -> Defaults {
	switch (mode) {
	case ReplyMode::Thinking:
		return {.temperature = 1.0, .top_k = 20, .top_p = 0.95, .min_p = 0.0, .presence_penalty = 0.0};
	case ReplyMode::NonThinking:
		return {.temperature = 0.7, .top_k = 20, .top_p = 0.80, .min_p = 0.0, .presence_penalty = 1.5};
	}
	std::unreachable();
}

export inline constexpr Defaults thinking_defaults = defaults_for(ReplyMode::Thinking);
export inline constexpr Defaults instruct_defaults = defaults_for(ReplyMode::NonThinking);

/** Always the most likely token, lowest id among equals. */
export struct Greedy {
	[[nodiscard]] constexpr auto operator==(Greedy const&) const -> bool = default;
};

export class Sample;

/** Validated sampling: point-mass settings collapse to `Greedy`, so `Sample` is always stochastic and in-range. */
export using Params = std::variant<Greedy, Sample>;

/** Validates `request` against `defaults` once at the boundary (temperature then top_p). */
export [[nodiscard]] constexpr auto parse(Request const& request, Defaults const& defaults, std::uint64_t fresh_seed)
    -> core::Result<Params, ParamError>;

/** Validated stochastic sampling parameters, constructible only through `parse`. */
export class Sample {
public:
	[[nodiscard]] constexpr auto temperature() const -> double { return temperature_; }
	[[nodiscard]] constexpr auto top_k() const -> int { return top_k_; }
	[[nodiscard]] constexpr auto top_p() const -> std::optional<double> { return top_p_; }
	[[nodiscard]] constexpr auto min_p() const -> double { return min_p_; }
	[[nodiscard]] constexpr auto presence_penalty() const -> double { return presence_penalty_; }
	[[nodiscard]] constexpr auto seed() const -> std::uint64_t { return seed_; }
	[[nodiscard]] constexpr auto operator==(Sample const&) const -> bool = default;

private:
	friend constexpr auto parse(Request const& request, Defaults const& defaults, std::uint64_t fresh_seed)
	    -> core::Result<Params, ParamError>;

	constexpr Sample(double temperature, int top_k, std::optional<double> top_p, double min_p, double presence_penalty, std::uint64_t seed)
	    : temperature_{temperature}, top_k_{top_k}, top_p_{top_p}, min_p_{min_p}, presence_penalty_{presence_penalty}, seed_{seed} {}

	double temperature_;
	int top_k_;
	std::optional<double> top_p_;
	double min_p_;
	double presence_penalty_;
	std::uint64_t seed_;
};

[[nodiscard]] constexpr auto within(double v, double lo, double hi) -> bool { return v >= lo && v <= hi; }

constexpr auto parse(Request const& request, Defaults const& defaults, std::uint64_t fresh_seed) -> core::Result<Params, ParamError> {
	// Program-constant defaults out of range are an internal bug, not wire input.
	core::invariant(defaults.top_k >= 1 && defaults.top_k <= sampling_device::top_k_bound && within(defaults.min_p, 0.0, 1.0) &&
	                within(defaults.presence_penalty, -2.0, 2.0));
	auto const temperature = request.temperature.value_or(defaults.temperature);
	auto const top_p = request.top_p.value_or(defaults.top_p);
	if (!within(temperature, 0.0, temperature_maximum)) {
		return std::unexpected(ParamError{.kind = ParamErrorKind::TemperatureOutOfRange});
	}
	if (!within(top_p, 0.0, 1.0)) {
		return std::unexpected(ParamError{.kind = ParamErrorKind::TopPOutOfRange});
	}
	if (temperature == 0.0 || defaults.top_k == 1 || top_p == 0.0) {
		return Params{Greedy{}};
	}
	auto const nucleus = top_p == 1.0 ? std::optional<double>{} : std::optional{top_p};
	return Params{Sample{temperature, core::narrow<int>(defaults.top_k), nucleus, defaults.min_p, defaults.presence_penalty, fresh_seed}};
}

/** Validated `Params` for a Qwen4 `ReplyMode` with no caller overrides and `fresh_seed`. */
export [[nodiscard]] constexpr auto params_for(ReplyMode mode, std::uint64_t fresh_seed) noexcept -> Params {
	auto const parsed = parse({}, defaults_for(mode), fresh_seed);
	core::invariant(parsed.has_value());
	return parsed.value();
}

/** Per-reply presence penalty carried by `params` (0.0 for Greedy or Thinking mode, 1.5 for NonThinking defaults). */
export [[nodiscard]] constexpr auto presence_penalty_of(Params const& params) noexcept -> double {
	return core::match(params, [](Greedy) { return 0.0; }, [](Sample const& sample) { return sample.presence_penalty(); });
}

/** Device form of a slot's sampling; `request` separates independent streams under one seed. */
export [[nodiscard]] constexpr auto rule(Params const& params, std::uint32_t request) -> sampling_device::Rule {
	return core::match(
	    params,
	    [request](Greedy) {
		    return sampling_device::Rule{
		        .seed = 0,
		        .filter = {.temperature = 1.0, .top_p = 0.0, .min_p = 0.0, .top_k = 1, .nucleus = sampling_device::Nucleus::Off},
		        .request = request};
	    },
	    [request](Sample const& s) {
		    return sampling_device::Rule{
		        .seed = s.seed(),
		        .filter = {.temperature = s.temperature(),
		                   .top_p = s.top_p().value_or(0.0),
		                   .min_p = s.min_p(),
		                   .top_k = s.top_k(),
		                   .nucleus = s.top_p() ? sampling_device::Nucleus::On : sampling_device::Nucleus::Off},
		        .request = request};
	    });
}

}
