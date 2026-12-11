// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:sam;

import std;
import engine.core;
import engine.model;

namespace engine::spec {

export using Token = std::uint32_t;
export inline constexpr std::size_t max_wide_draft_tokens = model::max_verify_rows - 1;

/** Verify-row buckets (1 anchor + `width - 1` drafts), each a multiple of `model::df2_block_size`. */
export enum class WideWidth : std::uint8_t { W8 = 8, W16 = 16, W32 = 32, W48 = 48, W64 = 64 };

static_assert(std::to_underlying(WideWidth::W8) == model::df2_block_size &&
              std::to_underlying(WideWidth::W16) % model::df2_block_size == 0 &&
              std::to_underlying(WideWidth::W32) % model::df2_block_size == 0 &&
              std::to_underlying(WideWidth::W48) % model::df2_block_size == 0 &&
              std::to_underlying(WideWidth::W64) == model::max_verify_rows && max_wide_draft_tokens == 63);

export [[nodiscard]] constexpr auto verify_rows(WideWidth width) -> std::size_t {
	return std::size_t{std::to_underlying(width)};
}

export [[nodiscard]] constexpr auto max_drafts_for(WideWidth width) -> std::size_t {
	return verify_rows(width) - 1;
}

export [[nodiscard]] constexpr auto tightest_wide_width(std::size_t draft_tokens) -> std::optional<WideWidth> {
	if (draft_tokens == 0 || draft_tokens > max_wide_draft_tokens) {
		return std::nullopt;
	}
	for (auto const width : std::array{WideWidth::W8, WideWidth::W16, WideWidth::W32, WideWidth::W48, WideWidth::W64}) {
		if (draft_tokens < verify_rows(width)) {
			return width;
		}
	}
	std::unreachable();
}

/** Speculative tier tag (first 3 indices match `AcceptanceTracker`'s EWMA array). */
export enum class DraftSource : std::uint8_t { Dflash2, NativeMtp, SuffixWide, GrammarJumpForward, None };
export enum class SamFault : std::uint8_t { CapacityZero, CapacityExceedsContext, InvalidRetainWindow, TokenOutOfRange };

export struct [[nodiscard]] SamError {
	SamFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case SamFault::CapacityZero:
		case SamFault::CapacityExceedsContext:
		case SamFault::InvalidRetainWindow:
		case SamFault::TokenOutOfRange:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(SamError const&) const -> bool = default;
};

static_assert(core::Classified<SamError>);

template<class Err, class Fault, std::size_t N>
[[nodiscard]] constexpr auto check_all(std::array<std::pair<bool, Fault>, N> const& checks) -> core::Result<void, Err> {
	for (auto const [bad, fault] : checks) {
		if (bad) {
			return std::unexpected(Err{.fault = fault});
		}
	}
	return {};
}

export struct SamConfig {
	std::size_t max_tokens;
	std::size_t retain_tokens;

	[[nodiscard]] constexpr auto operator==(SamConfig const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto validate_sam_config(SamConfig c) -> core::Result<void, SamError> {
	return check_all<SamError>(std::array<std::pair<bool, SamFault>, 3>{{
	    {c.max_tokens == 0, SamFault::CapacityZero}, {c.max_tokens > model::max_positions, SamFault::CapacityExceedsContext},
	    {c.retain_tokens >= c.max_tokens, SamFault::InvalidRetainWindow}
	}});
}

export struct SamMatchView {
	std::size_t continuation_pos;
	std::size_t match_len;
	std::uint32_t frequency;
	std::span<Token const> continuation;
};

struct SplitMixHash {
	[[nodiscard]] constexpr auto operator()(std::uint64_t key) const -> std::size_t {
		return static_cast<std::size_t>(core::splitmix64(key));
	}
};

/** Online bounded Suffix Automaton + Link-Cut Tree over suffix links for exact `|endpos|` and latest continuation lookup. */
export class SuffixAutomaton {
public:
	[[nodiscard]] static auto make(SamConfig config) -> core::Result<SuffixAutomaton, SamError> {
		auto const valid = validate_sam_config(config);
		return valid ? core::Result<SuffixAutomaton, SamError>{SuffixAutomaton{config}} : std::unexpected(valid.error());
	}

	auto reserve() -> void {
		auto const max_edges = (config_.max_tokens * 3) + 1;
		tokens_.reserve(config_.max_tokens);
		nodes_.reserve((config_.max_tokens * 2) + 1);
		edges_.reserve(max_edges);
		edge_index_.reserve(max_edges);
	}

	auto clear() -> void {
		tokens_.clear();
		reset_graph();
	}

	[[nodiscard]] auto extend(Token token) -> core::Result<void, SamError> {
		auto const one = std::array{token};
		return extend_span(one);
	}

	[[nodiscard]] auto extend_span(std::span<Token const> batch) -> core::Result<void, SamError> {
		if (std::ranges::any_of(batch, [](Token tok) { return std::size_t{tok} >= model::vocab; })) {
			return std::unexpected(SamError{.fault = SamFault::TokenOutOfRange});
		}
		for (auto const tok : batch) {
			if (tokens_.size() == config_.max_tokens) {
				compact();
			}
			auto const pos = core::narrow<std::uint32_t>(tokens_.size());
			tokens_.push_back(tok);
			extend_state(pos, tok);
		}
		return {};
	}

	[[nodiscard]] auto query_longest_suffix(std::span<Token const> suffix, std::size_t max_continuation) -> std::optional<SamMatchView> {
		if (suffix.empty() || max_continuation == 0 || tokens_.size() < 2) {
			return std::nullopt;
		}
		auto state = std::uint32_t{0};
		auto matched = std::size_t{0};
		for (auto const tok : suffix) {
			auto edge_idx = find_edge(state, tok);
			while (state != 0 && !edge_idx) {
				state = nodes_[state].link.value();
				matched = nodes_[state].len;
				edge_idx = find_edge(state, tok);
			}
			state = edge_idx ? edges_[*edge_idx].target : 0;
			matched = edge_idx ? matched + 1 : 0;
		}
		if (state == 0 || matched == 0) {
			return std::nullopt;
		}
		auto const last_index = core::narrow<std::uint32_t>(tokens_.size() - 1);
		auto const pick_end = [&](std::uint32_t s) -> std::optional<std::uint32_t> {
			lct_access(s);
			for (auto const p : nodes_[s].pos) {
				if (p && *p < last_index) {
					return p;
				}
			}
			return std::nullopt;
		};
		auto cont_end = pick_end(state);
		// If the state only occurred at the active tail, its suffix link holds a strictly larger endpos set.
		if (auto const link = nodes_[state].link; !cont_end && link && *link != 0) {
			state = *link;
			matched = nodes_[state].len;
			cont_end = pick_end(state);
		}
		if (!cont_end) {
			return std::nullopt;
		}
		auto const start_pos = std::size_t{*cont_end} + 1;
		core::invariant(start_pos < tokens_.size());
		auto const cont = std::span<Token const>{tokens_}.subspan(start_pos, std::min(max_continuation, tokens_.size() - start_pos));
		return SamMatchView{.continuation_pos = start_pos, .match_len = matched, .frequency = nodes_[state].freq, .continuation = cont};
	}

	[[nodiscard]] auto size() const -> std::size_t {
		return tokens_.size();
	}

	[[nodiscard]] auto compactions() const -> std::uint64_t {
		return compactions_;
	}

	[[nodiscard]] auto tokens() const -> std::span<Token const> {
		return tokens_;
	}

private:
	struct Edge {
		Token token = 0;
		std::uint32_t target = 0;
		std::optional<std::uint32_t> next = std::nullopt;
	};

	/** Combined SAM state and LCT node (`child[0]`=left, `child[1]`=right; `pos[0]`=recent, `pos[1]`=prev). */
	struct Node {
		std::uint32_t len = 0;
		std::optional<std::uint32_t> link = std::nullopt;
		std::optional<std::uint32_t> first_edge = std::nullopt;
		std::array<std::optional<std::uint32_t>, 2> child{};
		std::optional<std::uint32_t> parent = std::nullopt;
		std::uint32_t freq = 0;
		std::uint32_t lazy_freq = 0;
		std::array<std::optional<std::uint32_t>, 2> pos{};
		std::array<std::optional<std::uint32_t>, 2> lazy_pos{};
	};

	explicit SuffixAutomaton(SamConfig config) : config_{config} {
		reset_graph();
	}

	[[nodiscard]] static constexpr auto edge_key(std::uint32_t state, Token token) -> std::uint64_t {
		return (std::uint64_t{state} << 32U) | std::uint64_t{token};
	}

	auto reset_graph() -> void {
		edge_index_.clear();
		edges_.clear();
		nodes_.clear();
		nodes_.push_back(Node{});
		last_ = 0;
	}

	[[nodiscard]] auto find_edge(std::uint32_t state, Token token) const -> std::optional<std::uint32_t> {
		auto const found = edge_index_.find(edge_key(state, token));
		return found ? std::optional{*found} : std::nullopt;
	}

	auto add_edge(std::uint32_t state, Token token, std::uint32_t target) -> void {
		auto const id = core::narrow<std::uint32_t>(edges_.size());
		edges_.push_back(Edge{.token = token, .target = target, .next = nodes_[state].first_edge});
		nodes_[state].first_edge = id;
		edge_index_.insert_or_assign(edge_key(state, token), id);
	}

	[[nodiscard]] auto lct_is_splay_root(std::uint32_t x) const -> bool {
		auto const p = nodes_[x].parent;
		return !p || (nodes_[*p].child[0] != x && nodes_[*p].child[1] != x);
	}

	[[nodiscard]] auto lct_side(std::uint32_t parent, std::uint32_t x) const -> std::size_t {
		return nodes_[parent].child[1] == x ? 1 : 0;
	}

	auto lct_apply_lazy(std::uint32_t x, std::uint32_t add_freq, std::array<std::optional<std::uint32_t>, 2> p) -> void {
		auto& n = nodes_[x];
		n.freq += add_freq;
		n.lazy_freq += add_freq;
		if (p[0]) {
			n.pos = p[1] ? p : std::array{p[0], n.pos[0]};
			n.lazy_pos = p[1] ? p : std::array{p[0], n.lazy_pos[0]};
		}
	}

	auto lct_push_down(std::uint32_t x) -> void {
		auto& n = nodes_[x];
		if (n.lazy_freq == 0 && !n.lazy_pos[0]) {
			return;
		}
		auto const add_freq = std::exchange(n.lazy_freq, 0);
		auto const lazy_p = std::exchange(n.lazy_pos, {});
		auto const kids = n.child;
		for (auto const kid : kids) {
			if (kid) {
				lct_apply_lazy(*kid, add_freq, lazy_p);
			}
		}
	}

	auto lct_rotate(std::uint32_t x) -> void {
		auto const p = nodes_[x].parent.value();
		auto const g = nodes_[p].parent;
		auto const p_root = lct_is_splay_root(p);
		auto const side = lct_side(p, x);
		auto const moved = nodes_[x].child[1 - side];
		nodes_[p].child[side] = moved;
		if (moved) {
			nodes_[*moved].parent = p;
		}
		nodes_[x].child[1 - side] = p;
		nodes_[p].parent = x;
		nodes_[x].parent = g;
		if (!p_root) {
			nodes_[g.value()].child[lct_side(g.value(), p)] = x;
		}
	}

	auto lct_splay(std::uint32_t x) -> void {
		splay_path_.clear();
		for (auto cursor = x;; cursor = nodes_[cursor].parent.value()) {
			splay_path_.push_back(cursor);
			if (lct_is_splay_root(cursor)) {
				break;
			}
		}
		for (auto const node_id : std::views::reverse(splay_path_)) {
			lct_push_down(node_id);
		}
		while (!lct_is_splay_root(x)) {
			auto const p = nodes_[x].parent.value();
			if (!lct_is_splay_root(p)) {
				auto const g = nodes_[p].parent.value();
				lct_rotate(lct_side(g, p) == lct_side(p, x) ? p : x);
			}
			lct_rotate(x);
		}
	}

	auto lct_access(std::uint32_t x) -> void {
		auto last_child = std::optional<std::uint32_t>{};
		for (auto current = std::optional<std::uint32_t>{x}; current; current = nodes_[*current].parent) {
			lct_splay(*current);
			nodes_[*current].child[1] = last_child;
			last_child = current;
		}
		lct_splay(x);
	}

	auto compact() -> void {
		++compactions_;
		auto const retain = config_.retain_tokens;
		if (retain > 0) {
			auto const drop = core::narrow<std::ptrdiff_t>(tokens_.size() - retain);
			std::move(tokens_.begin() + drop, tokens_.end(), tokens_.begin());
		}
		tokens_.resize(retain);
		reset_graph();
		for (auto idx = std::size_t{0}; idx < retain; ++idx) {
			extend_state(core::narrow<std::uint32_t>(idx), tokens_[idx]);
		}
	}

	auto extend_state(std::uint32_t pos, Token token) -> void {
		auto const cur = core::narrow<std::uint32_t>(nodes_.size());
		nodes_.push_back(Node{.len = nodes_[last_].len + 1, .freq = 1, .pos = {pos, std::nullopt}});
		auto walker = std::optional<std::uint32_t>{last_};
		auto found_edge = std::optional<std::uint32_t>{};
		while (walker && !(found_edge = find_edge(*walker, token))) {
			add_edge(*walker, token, cur);
			walker = nodes_[*walker].link;
		}

		auto link_target = std::uint32_t{0};
		if (walker) {
			auto const q = edges_[found_edge.value()].target;
			if (nodes_[*walker].len + 1 == nodes_[q].len) {
				link_target = q;
			} else {
				auto const clone = core::narrow<std::uint32_t>(nodes_.size());
				// Flushing lazy updates on q before detaching it from old_link preserves exact endpos history on clone.
				lct_access(q);
				auto const q_snap = nodes_[q];
				nodes_[q_snap.child[0].value()].parent = std::nullopt;
				nodes_[q].child[0] = std::nullopt;
				nodes_.push_back(Node{.len = nodes_[*walker].len + 1,
				                      .link = q_snap.link,
				                      .parent = q_snap.link,
				                      .freq = q_snap.freq,
				                      .pos = q_snap.pos});
				nodes_[q].parent = clone;
				nodes_[q].link = clone;
				for (auto ec = q_snap.first_edge; ec; ec = edges_[*ec].next) {
					auto const edge = edges_[*ec];
					add_edge(clone, edge.token, edge.target);
				}
				while (walker) {
					auto const redirect = find_edge(*walker, token);
					if (!redirect || edges_[*redirect].target != q) {
						break;
					}
					edges_[*redirect].target = clone;
					walker = nodes_[*walker].link;
				}
				link_target = clone;
			}
		}

		nodes_[cur].link = link_target;
		nodes_[cur].parent = link_target;
		lct_access(link_target);
		lct_apply_lazy(link_target, 1, {pos, std::nullopt});
		last_ = cur;
	}

	SamConfig config_;
	std::vector<Token> tokens_;
	std::vector<Node> nodes_;
	std::vector<Edge> edges_;
	core::FlatMap<std::uint64_t, std::uint32_t, SplitMixHash> edge_index_;
	std::vector<std::uint32_t> splay_path_;
	std::uint32_t last_ = 0;
	std::uint64_t compactions_ = 0;
};

}
