// SPDX-License-Identifier: AGPL-3.0-only
//
// The sampling arithmetic, held once for the device and the host reference: which candidates survive a request's
// filters, their weights, how a uniform becomes a token, and how a drafted token is verified. Everything is
// `constexpr` binary64 in which every floating-point product is exact or done in fixed point, or feeds only a
// comparison, so contraction cannot change a bit and both compilers produce the same bits from the same fp32 logits
// and the same uniforms. Raw pointers here are transient borrows of caller-owned arrays.
#pragma once

#include "sampling/exp.h"
#include "sampling/philox.h"

namespace engine::device::sampling {

#if defined(__CUDA_ARCH__)
#define HADAL_SAMPLING_DRAW_INLINE [[clang::always_inline]]
#else
#define HADAL_SAMPLING_DRAW_INLINE
#endif

// @limitKind published: sm_86 hardware warp width in lanes.
inline constexpr int warp_lanes = 32;

/**
 * The most candidates a request may sample from: two warps wide (`2 * warp_lanes = 64`), so each card keeps the 64
 * best logits of its half of the vocabulary per lm_head row (`64 * 8 B = 512 B` NVLink4 merge per row, `32 KiB` per
 * card at Solo Wide-64), and one warp merges 2 x 64 sorted entries into the row's 64. It covers Qwen4's recommended
 * `top_k` of 20 and wide sampling up to 64; a wider request is refused rather than truncated.
 */
// @limitKind derived: 2 * warp_lanes = 64 candidates (512 B per row NVLink4 merge).
inline constexpr int top_k_bound = 2 * warp_lanes;

static_assert(top_k_bound == 64 && top_k_bound * static_cast<int>(sizeof(float) + sizeof(int)) == 512,
              "top_k_bound is 64 candidates = 512 B per row across NVLink4");

/** One vocabulary entry: its fp32 logit and token id. */
struct Candidate {
	float logit;
	int id;
};

/** The one total order on candidates: higher logit first, and on equal logits the lower token id first. */
[[nodiscard]] constexpr auto ranks_before(Candidate a, Candidate b) -> bool {
	return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

/** Whether the nucleus (top-p) cut applies: off is the request's top_p of 1, which keeps every candidate. */
enum class Nucleus : unsigned char { Off, On };

/**
 * A request's filters, in llama.cpp's order: top-k, then top-p and min-p on the temperature-1 distribution of the
 * top-k survivors, then temperature. Valid by construction on the host: temperature in (0, 2], top_k in
 * [1, top_k_bound], top_p in [0, 1) when the nucleus is on, min_p in [0, 1]. Greedy is top_k 1.
 */
struct Filter {
	double temperature;
	double top_p;
	double min_p;
	int top_k;
	Nucleus nucleus;
};

/** What one slot's sampling needs on the device: its filters and the fixed part of its random keys. */
struct Rule {
	unsigned long long seed;
	Filter filter;
	unsigned int request;
};

/**
 * A finite distribution over token ids in rank order: `weight[i]` is token `id[i]`'s unnormalized weight for
 * i < count, `total` their sum accumulated in index order, and the probability of `id[i]` is weight[i] / total.
 * count >= 1 and total >= 2^-1022.
 */
struct Survivors {
	double weight[top_k_bound];
	double total;
	int id[top_k_bound];
	int count;
};

[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto logit_gap(Candidate const* sorted, int index) -> double {
	return static_cast<double>(sorted[index].logit) - static_cast<double>(sorted[0].logit);
}

/**
 * In-place builder for `Survivors` in caller-owned storage (e.g. SMEM on device, avoiding 784 B `.local` stack spill):
 * applies llama.cpp filter order (top-k -> top-p -> min-p -> temperature) bit-identically on host and device.
 */
HADAL_SAMPLING_DRAW_INLINE constexpr void write_survivors(Candidate const* sorted, int available, Filter const& filter, Survivors& kept) {
	int count = filter.top_k < available ? filter.top_k : available;
	if (filter.nucleus == Nucleus::On) {
		double mass = 0.0;
		for (int index = 0; index < count; ++index) {
			mass += exp_nonpositive(logit_gap(sorted, index));
		}
		double const reach = filter.top_p * mass;
		double cumulative = 0.0;
		for (int index = 0; index < count; ++index) {
			cumulative += exp_nonpositive(logit_gap(sorted, index));
			if (cumulative >= reach) {
				count = index + 1;
				break;
			}
		}
	}
	for (int index = 1; index < count; ++index) {
		if (exp_nonpositive(logit_gap(sorted, index)) < filter.min_p) {
			count = index;
			break;
		}
	}
	kept.count = count;
	kept.total = 0.0;
	for (int index = 0; index < count; ++index) {
		kept.id[index] = sorted[index].id;
		kept.weight[index] = exp_nonpositive(logit_gap(sorted, index) / filter.temperature);
		kept.total += kept.weight[index];
	}
}

/** Value-returning survivor distribution, delegating to `write_survivors`. */
[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto survivors(Candidate const* sorted, int available, Filter const& filter)
    -> Survivors {
	Survivors kept{};
	write_survivors(sorted, available, filter, kept);
	return kept;
}

/** In-place point-mass builder in caller-owned storage (0 `.local` spill on device). */
HADAL_SAMPLING_DRAW_INLINE constexpr void write_point_mass(int id, Survivors& certain) {
	certain.count = 1;
	certain.id[0] = id;
	certain.weight[0] = 1.0;
	certain.total = 1.0;
}

/** The distribution that is certainly `id`: a greedy target or a greedy draft. */
[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto point_mass(int id) -> Survivors {
	Survivors certain{};
	write_point_mass(id, certain);
	return certain;
}

/** The probability of `id` under `distribution`: zero for an id outside its survivors. */
[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto probability_of(Survivors const& distribution, int id) -> double {
	for (int index = 0; index < distribution.count; ++index) {
		if (distribution.id[index] == id) {
			return distribution.weight[index] / distribution.total;
		}
	}
	return 0.0;
}

/**
 * The inverse cdf over the survivors in rank order: uniform u in [0, 1) selects the first index i with
 * u * total < weight[0] + ... + weight[i], the sums accumulated in the order `total` was, and the last survivor
 * otherwise. So token i owns the uniforms in [c_{i-1} / total, c_i / total): a survivor too light to move the running
 * sum owns none, and the last one's interval ends at 1 because u * total < total for every u <= 1 - 2^-53.
 */
[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto pick(Survivors const& distribution, double u) -> int {
	double const target = u * distribution.total;
	int index = 0;
	double cumulative = distribution.weight[0];
	while (index + 1 < distribution.count && !(target < cumulative)) {
		++index;
		cumulative += distribution.weight[index];
	}
	return index;
}

/** Draws a token id directly from `distribution` using uniform `u` in [0, 1). */
[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto draw_from_survivors(Survivors const& distribution, double u) -> int {
	return distribution.id[pick(distribution, u)];
}

/** In-place rejection residual `norm(max(0, p - q))` in caller-owned storage (0 `.local` spill on device). */
HADAL_SAMPLING_DRAW_INLINE constexpr void write_residual(Survivors const& target, Survivors const& draft, Survivors& rest) {
	rest.count = target.count;
	rest.total = 0.0;
	for (int index = 0; index < target.count; ++index) {
		double const excess = target.weight[index] / target.total - probability_of(draft, target.id[index]);
		rest.id[index] = target.id[index];
		rest.weight[index] = excess > 0.0 ? excess : 0.0;
		rest.total += rest.weight[index];
	}
}

/** Value-returning rejection residual `norm(max(0, p - q))`, delegating to `write_residual`. */
[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto residual(Survivors const& target, Survivors const& draft) -> Survivors {
	Survivors rest{};
	write_residual(target, draft, rest);
	return rest;
}

enum class Verdict : unsigned char { Accept, Reject };

/** A verified draft: accepted, or rejected with the token drawn from the residual in its place. */
struct Judgement {
	Verdict verdict;
	int token;
};

/**
 * Speculative verification (Leviathan et al.; Chen et al.): the draft `draft.id[index]`, drawn from q = `draft`,
 * is accepted with probability min(1, p(x) / q(x)) under the target p, tested as u_accept * q(x) < p(x); on
 * rejection the token is drawn from the residual with u_residual. The output is then distributed exactly as p. A
 * greedy target and draft are point masses, and this reduces to accepting exactly when the draft is the argmax.
 */
[[nodiscard]] constexpr auto judge(Survivors const& target, Survivors const& draft, int index, double u_accept, double u_residual)
    -> Judgement {
	int const token = draft.id[index];
	double const proposed = draft.weight[index] / draft.total;
	double const wanted = probability_of(target, token);
	// With u_accept < 1 the rounded product is below q(x) for every normal q(x), so p(x) >= q(x) always accepts.
	if (u_accept * proposed < wanted) {
		return Judgement{.verdict = Verdict::Accept, .token = token};
	}
	Survivors const rest = residual(target, draft);
	// Essential: the residual's true mass is at least q(x) - p(x), so a computed mass under the smallest normal means
	// p and q agree to rounding everywhere and the rejection itself has probability below that; accepting keeps the
	// inverse cdf on a normal total.
	if (!(rest.total >= 0x1p-1022)) {
		return Judgement{.verdict = Verdict::Accept, .token = token};
	}
	return Judgement{.verdict = Verdict::Reject, .token = rest.id[pick(rest, u_residual)]};
}

[[nodiscard]] HADAL_SAMPLING_DRAW_INLINE constexpr auto key(Rule const& rule, unsigned int position, unsigned int step, Purpose purpose)
    -> Key {
	return Key{.seed = rule.seed, .request = rule.request, .position = position, .step = step, .purpose = purpose};
}

/** The drafter's proposal for the token at `position`, row `step` of the chain: an index into `draft`. */
[[nodiscard]] constexpr auto propose(Rule const& rule, unsigned int position, unsigned int step, Survivors const& draft) -> int {
	return pick(draft, uniform(key(rule, position, step, Purpose::Draft)));
}

/** The outcome of one slot's cycle: how many drafts were accepted, and the token decided after them. */
struct Settled {
	int accepted;
	int token;
};

/**
 * Verifies a chain of `depth` drafts (`0 <= depth <= 63`, covering plain M=1, Native MTP k=1..6, DFlash2 k=2..7,
 * and Solo Wide-64 up to `depth = 63`) for the tokens at position, position + 1, ...: `targets[d]` is p and
 * `drafts[d]` is q for the token at position + d, and `chosen[d]` indexes the proposal in `drafts[d]`. Drafts are
 * accepted in order until one is rejected, whose residual token ends the cycle; when all are accepted the bonus
 * token is drawn from `targets[depth]`.
 */
[[nodiscard]] constexpr auto settle(Rule const& rule, unsigned int position, Survivors const* targets, Survivors const* drafts,
                                    int const* chosen, int depth) -> Settled {
	for (int step = 0; step < depth; ++step) {
		auto const row = static_cast<unsigned int>(step);
		Judgement const judgement =
		    judge(targets[step], drafts[step], chosen[step], uniform(key(rule, position + row, row, Purpose::Accept)),
			      uniform(key(rule, position + row, row, Purpose::Residual)));
		if (judgement.verdict == Verdict::Reject) {
			return Settled{.accepted = step, .token = judgement.token};
		}
	}
	auto const row = static_cast<unsigned int>(depth);
	Survivors const& last = targets[depth];
	return Settled{.accepted = depth, .token = last.id[pick(last, uniform(key(rule, position + row, row, Purpose::Sample)))]};
}

#undef HADAL_SAMPLING_DRAW_INLINE

}
