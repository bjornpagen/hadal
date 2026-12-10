// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:sam;

import std;
import engine.core;
import engine.model;

namespace engine::spec {

/** A token identifier in the model's vocabulary (`[0, model::vocab)`). */
export using Token = std::uint32_t;

/** Maximum draft tokens verifiable alongside one committed anchor row in a single target verify pass. */
export inline constexpr std::size_t max_wide_draft_tokens = model::max_verify_rows - 1;

/**
 * Total verify-row buckets for Solo Wide-64 and Jump-Forward dispatch. Each width is an exact multiple of
 * `model::df2_block_size` (8) up to `model::max_verify_rows` (64), holding 1 committed anchor plus `width - 1` drafts.
 */
export enum class WideWidth : std::uint8_t {
	W8 = 8,
	W16 = 16,
	W32 = 32,
	W48 = 48,
	W64 = 64,
};

static_assert(std::to_underlying(WideWidth::W8) == model::df2_block_size);
static_assert(std::to_underlying(WideWidth::W16) % model::df2_block_size == 0);
static_assert(std::to_underlying(WideWidth::W32) % model::df2_block_size == 0);
static_assert(std::to_underlying(WideWidth::W48) % model::df2_block_size == 0);
static_assert(std::to_underlying(WideWidth::W64) == model::max_verify_rows);
static_assert(max_wide_draft_tokens == 63);

/** Total target verify rows (1 anchor + drafts) allocated to a `WideWidth` bucket. */
export [[nodiscard]] constexpr auto verify_rows(WideWidth width) -> std::size_t {
	return std::size_t{std::to_underlying(width)};
}

/** Maximum drafted tokens that fit inside `width` alongside the 1 committed anchor row. */
export [[nodiscard]] constexpr auto max_drafts_for(WideWidth width) -> std::size_t {
	return verify_rows(width) - 1;
}

/**
 * Tightest `WideWidth` bucket covering `1 + draft_tokens` verify rows, or `std::nullopt` when `draft_tokens` is zero
 * or exceeds `max_wide_draft_tokens`.
 */
export [[nodiscard]] constexpr auto tightest_wide_width(std::size_t draft_tokens) -> std::optional<WideWidth> {
	if (draft_tokens == 0 || draft_tokens > max_wide_draft_tokens) {
		return std::nullopt;
	}
	auto const rows = draft_tokens + 1;
	if (rows <= verify_rows(WideWidth::W8)) {
		return WideWidth::W8;
	}
	if (rows <= verify_rows(WideWidth::W16)) {
		return WideWidth::W16;
	}
	if (rows <= verify_rows(WideWidth::W32)) {
		return WideWidth::W32;
	}
	if (rows <= verify_rows(WideWidth::W48)) {
		return WideWidth::W48;
	}
	return WideWidth::W64;
}

/** Which speculative tier produced a step's draft tokens (or plain M=1 verification). */
export enum class DraftSource : std::uint8_t {
	SuffixWide,
	GrammarJumpForward,
	Dflash2,
	NativeMtp,
	None,
};

/** Why suffix automaton construction or extension failed. */
export enum class SamFault : std::uint8_t {
	/** `max_tokens` was zero. */
	CapacityZero,
	/** `max_tokens` exceeded `model::max_positions`. */
	CapacityExceedsContext,
	/** `retain_tokens` was not strictly less than `max_tokens`, leaving no room to compact. */
	InvalidRetainWindow,
	/** A token identifier was at or above `model::vocab`. */
	TokenOutOfRange,
};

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

/** Bounded window geometry for one `SuffixAutomaton`. Every bound is supplied explicitly by the caller. */
export struct SamConfig {
	/** Hard upper bound on indexed tokens in the active window (`1 <= max_tokens <= model::max_positions`). */
	std::size_t max_tokens;
	/** Tail tokens preserved on deterministic compaction (`retain_tokens < max_tokens`; 0 performs full reset). */
	std::size_t retain_tokens;

	[[nodiscard]] constexpr auto operator==(SamConfig const&) const -> bool = default;
};

/** Validates a `SamConfig` against `model::max_positions` at the caller boundary. */
export [[nodiscard]] constexpr auto validate_sam_config(SamConfig config) -> core::Result<void, SamError> {
	if (config.max_tokens == 0) {
		return std::unexpected(SamError{.fault = SamFault::CapacityZero});
	}
	if (config.max_tokens > model::max_positions) {
		return std::unexpected(SamError{.fault = SamFault::CapacityExceedsContext});
	}
	if (config.retain_tokens >= config.max_tokens) {
		return std::unexpected(SamError{.fault = SamFault::InvalidRetainWindow});
	}
	return {};
}

/**
 * Longest-suffix continuation view returned by `SuffixAutomaton::query_longest_suffix`. Borrows the automaton's token
 * storage until the next non-const call on that automaton.
 */
export struct SamMatchView {
	/** Starting index of `continuation` inside the automaton's current window. */
	std::size_t continuation_pos;
	/** Matched suffix length in tokens (`>= 1`). */
	std::size_t match_len;
	/** Exact occurrence count (`|endpos|`) of the matched suffix inside the current window. */
	std::uint32_t frequency;
	/** Contiguous continuation slice `[continuation_pos, continuation_pos + len)`. */
	std::span<Token const> continuation;
};

[[nodiscard]] constexpr auto hash_state_token(std::uint32_t state, Token token) -> std::size_t {
	auto mixed = (std::uint64_t{state} << 32U) | std::uint64_t{token};
	mixed = (mixed ^ (mixed >> 30U)) * 0xBF58476D1CE4E5B9ULL;
	mixed = (mixed ^ (mixed >> 27U)) * 0x94D049BB133111EBULL;
	mixed = mixed ^ (mixed >> 31U);
	return static_cast<std::size_t>(mixed);
}

/**
 * Linear-time online Suffix Automaton over token IDs with a bounded sliding-window arena and a rooted Link-Cut Tree
 * over the suffix-link forest for exact occurrence counts and most-recent continuation lookup without quadratic worst
 * cases on repetitive sequences.
 */
export class SuffixAutomaton {
public:
	[[nodiscard]] static auto make(SamConfig config) -> core::Result<SuffixAutomaton, SamError> {
		if (auto const valid = validate_sam_config(config); !valid) {
			return std::unexpected(valid.error());
		}
		return SuffixAutomaton{config};
	}

	/** Pre-allocates the full worst-case arena for `config.max_tokens` so steady-state serving performs zero growth. */
	auto reserve() -> void {
		auto const max_states = (config_.max_tokens * 2) + 1;
		auto const max_edges = (config_.max_tokens * 3) + 1;
		tokens_.reserve(config_.max_tokens);
		states_.reserve(max_states);
		nodes_.reserve(max_states);
		edges_.reserve(max_edges);
		auto const target_slots = std::bit_ceil(std::max(max_edges * 2, model::df2_block_size));
		if (edge_index_.size() < target_slots) {
			rehash(target_slots);
		}
	}

	/** Clears all indexed tokens and automaton states while retaining allocated arena capacity. */
	auto clear() -> void {
		tokens_.clear();
		reset_graph();
	}

	/** Appends one token in amortized O(1) time (O(log N) Link-Cut update), compacting deterministically at capacity. */
	[[nodiscard]] auto extend(Token token) -> core::Result<void, SamError> {
		if (std::size_t{token} >= model::vocab) {
			return std::unexpected(SamError{.fault = SamFault::TokenOutOfRange});
		}
		extend_unchecked(token);
		return {};
	}

	/** Validates all tokens first (failure-transparent), then appends them in order. */
	[[nodiscard]] auto extend_span(std::span<Token const> batch) -> core::Result<void, SamError> {
		for (auto const tok : batch) {
			if (std::size_t{tok} >= model::vocab) {
				return std::unexpected(SamError{.fault = SamFault::TokenOutOfRange});
			}
		}
		for (auto const tok : batch) {
			extend_unchecked(tok);
		}
		return {};
	}

	/**
	 * Finds the longest suffix of `suffix` that has a non-empty continuation inside the current window, returning up
	 * to `max_continuation` continuation tokens together with exact match length and occurrence frequency.
	 */
	[[nodiscard]] auto query_longest_suffix(std::span<Token const> suffix, std::size_t max_continuation) -> std::optional<SamMatchView> {
		if (suffix.empty() || max_continuation == 0 || tokens_.size() < 2) {
			return std::nullopt;
		}
		auto state = std::uint32_t{0};
		auto matched = std::size_t{0};
		for (auto const tok : suffix) {
			while (state != 0 && !find_edge(state, tok).has_value()) {
				auto const link = states_[state].link;
				core::invariant(link.has_value());
				state = link.value();
				matched = states_[state].len;
			}
			if (auto const edge_idx = find_edge(state, tok)) {
				state = edges_[*edge_idx].target;
				matched += 1;
			} else {
				state = 0;
				matched = 0;
			}
		}
		if (state == 0 || matched == 0) {
			return std::nullopt;
		}
		auto const last_index = core::narrow<std::uint32_t>(tokens_.size() - 1);
		lct_access(state);
		auto cont_end = pick_continuation_end(state, last_index);
		if (!cont_end) {
			// Matched state occurred only at the active tail; its suffix link holds a strictly larger endpos set.
			auto const link = states_[state].link;
			if (!link || *link == 0) {
				return std::nullopt;
			}
			state = *link;
			matched = states_[state].len;
			lct_access(state);
			cont_end = pick_continuation_end(state, last_index);
			if (!cont_end) {
				return std::nullopt;
			}
		}
		auto const start_pos = std::size_t{*cont_end} + 1;
		core::invariant(start_pos < tokens_.size());
		auto const avail = tokens_.size() - start_pos;
		auto const count = std::min(max_continuation, avail);
		return SamMatchView{
		    .continuation_pos = start_pos,
		    .match_len = matched,
		    .frequency = nodes_[state].freq,
		    .continuation = std::span<Token const>{tokens_}.subspan(start_pos, count),
		};
	}

	[[nodiscard]] auto size() const -> std::size_t {
		return tokens_.size();
	}

	[[nodiscard]] auto capacity() const -> std::size_t {
		return config_.max_tokens;
	}

	[[nodiscard]] auto retain_tokens() const -> std::size_t {
		return config_.retain_tokens;
	}

	[[nodiscard]] auto state_count() const -> std::size_t {
		return states_.size();
	}

	[[nodiscard]] auto edge_count() const -> std::size_t {
		return edges_.size();
	}

	[[nodiscard]] auto compactions() const -> std::uint64_t {
		return compactions_;
	}

	[[nodiscard]] auto tokens() const -> std::span<Token const> {
		return tokens_;
	}

private:
	struct State {
		std::uint32_t len;
		std::optional<std::uint32_t> link;
		std::optional<std::uint32_t> first_edge;
	};

	struct Edge {
		Token token;
		std::uint32_t target;
		std::optional<std::uint32_t> next;
		std::uint32_t hash_slot;
	};

	struct HashEntry {
		std::uint32_t state;
		Token token;
		std::uint32_t edge;
	};

	/** Rooted Link-Cut Tree node carrying exact `|endpos|` frequency and the latest two end positions. */
	struct LinkNode {
		std::optional<std::uint32_t> left;
		std::optional<std::uint32_t> right;
		std::optional<std::uint32_t> parent;
		std::uint32_t freq;
		std::uint32_t lazy_freq;
		std::optional<std::uint32_t> recent_pos;
		std::optional<std::uint32_t> prev_pos;
		std::optional<std::uint32_t> lazy_pos1;
		std::optional<std::uint32_t> lazy_pos2;
	};

	explicit SuffixAutomaton(SamConfig config) : config_{config} {
		init_root();
	}

	auto init_root() -> void {
		states_.push_back(State{.len = 0, .link = std::nullopt, .first_edge = std::nullopt});
		nodes_.push_back(LinkNode{
		    .left = std::nullopt,
		    .right = std::nullopt,
		    .parent = std::nullopt,
		    .freq = 0,
		    .lazy_freq = 0,
		    .recent_pos = std::nullopt,
		    .prev_pos = std::nullopt,
		    .lazy_pos1 = std::nullopt,
		    .lazy_pos2 = std::nullopt,
		});
		last_ = 0;
	}

	auto reset_graph() -> void {
		for (auto const& edge : edges_) {
			edge_index_[edge.hash_slot] = std::nullopt;
		}
		edges_.clear();
		states_.clear();
		nodes_.clear();
		init_root();
	}

	[[nodiscard]] auto pick_continuation_end(std::uint32_t state, std::uint32_t last_index) const -> std::optional<std::uint32_t> {
		auto const& node = nodes_[state];
		if (node.recent_pos && *node.recent_pos < last_index) {
			return node.recent_pos;
		}
		if (node.prev_pos && *node.prev_pos < last_index) {
			return node.prev_pos;
		}
		return std::nullopt;
	}

	[[nodiscard]] auto find_edge(std::uint32_t state, Token token) const -> std::optional<std::uint32_t> {
		if (edge_index_.empty()) {
			return std::nullopt;
		}
		auto const mask = edge_index_.size() - 1;
		auto slot = hash_state_token(state, token) & mask;
		while (true) {
			auto const& entry = edge_index_[slot];
			if (!entry) {
				return std::nullopt;
			}
			if (entry->state == state && entry->token == token) {
				return entry->edge;
			}
			slot = (slot + 1) & mask;
		}
	}

	auto rehash(std::size_t new_slots) -> void {
		core::invariant(std::has_single_bit(new_slots));
		auto next_table = std::vector<std::optional<HashEntry>>(new_slots, std::nullopt);
		auto const mask = new_slots - 1;
		for (auto state_id = std::uint32_t{0}; state_id < states_.size(); ++state_id) {
			auto cursor = states_[state_id].first_edge;
			while (cursor) {
				auto& edge = edges_[*cursor];
				auto slot = hash_state_token(state_id, edge.token) & mask;
				while (next_table[slot].has_value()) {
					slot = (slot + 1) & mask;
				}
				next_table[slot] = HashEntry{.state = state_id, .token = edge.token, .edge = *cursor};
				edge.hash_slot = core::narrow<std::uint32_t>(slot);
				cursor = edge.next;
			}
		}
		edge_index_ = std::move(next_table);
	}

	auto add_edge(std::uint32_t state, Token token, std::uint32_t target) -> void {
		if (edge_index_.empty() || (edges_.size() + 1) * 2 > edge_index_.size()) {
			auto const next_slots = edge_index_.empty() ? model::df2_block_size : edge_index_.size() * 2;
			rehash(next_slots);
		}
		auto const mask = edge_index_.size() - 1;
		auto slot = hash_state_token(state, token) & mask;
		while (edge_index_[slot].has_value()) {
			slot = (slot + 1) & mask;
		}
		auto const edge_id = core::narrow<std::uint32_t>(edges_.size());
		edges_.push_back(Edge{
		    .token = token,
		    .target = target,
		    .next = states_[state].first_edge,
		    .hash_slot = core::narrow<std::uint32_t>(slot),
		});
		states_[state].first_edge = edge_id;
		edge_index_[slot] = HashEntry{.state = state, .token = token, .edge = edge_id};
	}

	[[nodiscard]] auto lct_is_splay_root(std::uint32_t x) const -> bool {
		auto const parent = nodes_[x].parent;
		if (!parent) {
			return true;
		}
		return nodes_[*parent].left != x && nodes_[*parent].right != x;
	}

	auto lct_apply_lazy(std::uint32_t x, std::uint32_t add_freq, std::optional<std::uint32_t> pos1, std::optional<std::uint32_t> pos2)
	    -> void {
		auto& node = nodes_[x];
		node.freq += add_freq;
		node.lazy_freq += add_freq;
		if (pos2) {
			node.recent_pos = pos1;
			node.prev_pos = pos2;
			node.lazy_pos1 = pos1;
			node.lazy_pos2 = pos2;
		} else if (pos1) {
			node.prev_pos = node.recent_pos;
			node.recent_pos = pos1;
			node.lazy_pos2 = node.lazy_pos1;
			node.lazy_pos1 = pos1;
		}
	}

	auto lct_push_down(std::uint32_t x) -> void {
		auto& node = nodes_[x];
		if (node.lazy_freq == 0 && !node.lazy_pos1) {
			return;
		}
		auto const add_freq = std::exchange(node.lazy_freq, 0);
		auto const pos1 = std::exchange(node.lazy_pos1, std::nullopt);
		auto const pos2 = std::exchange(node.lazy_pos2, std::nullopt);
		auto const left_child = node.left;
		auto const right_child = node.right;
		if (left_child) {
			lct_apply_lazy(*left_child, add_freq, pos1, pos2);
		}
		if (right_child) {
			lct_apply_lazy(*right_child, add_freq, pos1, pos2);
		}
	}

	auto lct_push_path(std::uint32_t x) -> void {
		splay_path_.clear();
		auto cursor = x;
		splay_path_.push_back(cursor);
		while (!lct_is_splay_root(cursor)) {
			auto const parent = nodes_[cursor].parent;
			core::invariant(parent.has_value());
			cursor = parent.value();
			splay_path_.push_back(cursor);
		}
		for (auto const node_id : std::views::reverse(splay_path_)) {
			lct_push_down(node_id);
		}
	}

	auto lct_rotate(std::uint32_t x) -> void {
		auto const p_opt = nodes_[x].parent;
		core::invariant(p_opt.has_value());
		auto const p = p_opt.value();
		auto const g_opt = nodes_[p].parent;
		auto const p_root = lct_is_splay_root(p);
		if (nodes_[p].left == x) {
			auto const moved = nodes_[x].right;
			nodes_[p].left = moved;
			if (moved) {
				nodes_[*moved].parent = p;
			}
			nodes_[x].right = p;
		} else {
			auto const moved = nodes_[x].left;
			nodes_[p].right = moved;
			if (moved) {
				nodes_[*moved].parent = p;
			}
			nodes_[x].left = p;
		}
		nodes_[p].parent = x;
		nodes_[x].parent = g_opt;
		if (!p_root) {
			core::invariant(g_opt.has_value());
			auto const g = g_opt.value();
			if (nodes_[g].left == p) {
				nodes_[g].left = x;
			} else {
				nodes_[g].right = x;
			}
		}
	}

	auto lct_splay(std::uint32_t x) -> void {
		lct_push_path(x);
		while (!lct_is_splay_root(x)) {
			auto const p_opt = nodes_[x].parent;
			core::invariant(p_opt.has_value());
			auto const p = p_opt.value();
			if (!lct_is_splay_root(p)) {
				auto const g_opt = nodes_[p].parent;
				core::invariant(g_opt.has_value());
				auto const g = g_opt.value();
				auto const same_side = (nodes_[g].left == p) == (nodes_[p].left == x);
				lct_rotate(same_side ? p : x);
			}
			lct_rotate(x);
		}
	}

	auto lct_access(std::uint32_t x) -> void {
		auto last_child = std::optional<std::uint32_t>{};
		auto current = std::optional<std::uint32_t>{x};
		while (current) {
			lct_splay(*current);
			nodes_[*current].right = last_child;
			last_child = current;
			current = nodes_[*current].parent;
		}
		lct_splay(x);
	}

	auto lct_attach_and_update(std::uint32_t child, std::uint32_t parent, std::uint32_t pos) -> void {
		nodes_[child].parent = parent;
		lct_access(parent);
		lct_apply_lazy(parent, 1, pos, std::nullopt);
	}

	auto compact() -> void {
		compactions_ += 1;
		auto const retain = config_.retain_tokens;
		if (retain == 0) {
			tokens_.clear();
			reset_graph();
			return;
		}
		auto const drop = tokens_.size() - retain;
		std::move(tokens_.begin() + core::narrow<std::ptrdiff_t>(drop), tokens_.end(), tokens_.begin());
		tokens_.resize(retain);
		reset_graph();
		for (auto idx = std::size_t{0}; idx < retain; ++idx) {
			extend_state(core::narrow<std::uint32_t>(idx), tokens_[idx]);
		}
	}

	auto extend_unchecked(Token token) -> void {
		if (tokens_.size() == config_.max_tokens) {
			compact();
		}
		auto const pos = core::narrow<std::uint32_t>(tokens_.size());
		tokens_.push_back(token);
		extend_state(pos, token);
	}

	auto extend_state(std::uint32_t pos, Token token) -> void {
		auto const cur = core::narrow<std::uint32_t>(states_.size());
		auto const prev_last = last_;
		auto const cur_len = states_[prev_last].len + 1;
		states_.push_back(State{.len = cur_len, .link = std::nullopt, .first_edge = std::nullopt});
		nodes_.push_back(LinkNode{
		    .left = std::nullopt,
		    .right = std::nullopt,
		    .parent = std::nullopt,
		    .freq = 1,
		    .lazy_freq = 0,
		    .recent_pos = pos,
		    .prev_pos = std::nullopt,
		    .lazy_pos1 = std::nullopt,
		    .lazy_pos2 = std::nullopt,
		});

		auto walker = std::optional<std::uint32_t>{prev_last};
		auto found_edge = std::optional<std::uint32_t>{};
		while (walker) {
			found_edge = find_edge(*walker, token);
			if (found_edge) {
				break;
			}
			add_edge(*walker, token, cur);
			walker = states_[*walker].link;
		}

		if (!walker) {
			states_[cur].link = 0;
			lct_attach_and_update(cur, 0, pos);
		} else {
			core::invariant(found_edge.has_value());
			auto const q = edges_[found_edge.value()].target;
			if (states_[*walker].len + 1 == states_[q].len) {
				states_[cur].link = q;
				lct_attach_and_update(cur, q, pos);
			} else {
				auto const clone = core::narrow<std::uint32_t>(states_.size());
				auto const old_link_opt = states_[q].link;
				core::invariant(old_link_opt.has_value());
				auto const old_link = old_link_opt.value();
				states_.push_back(State{.len = states_[*walker].len + 1, .link = old_link, .first_edge = std::nullopt});

				// Accessing q flushes all lazy path updates before cloning and detaching q from old_link.
				lct_access(q);
				auto const q_freq = nodes_[q].freq;
				auto const q_recent = nodes_[q].recent_pos;
				auto const q_prev = nodes_[q].prev_pos;
				auto const q_left = nodes_[q].left;
				core::invariant(q_left.has_value());
				nodes_[q_left.value()].parent = std::nullopt;
				nodes_[q].left = std::nullopt;

				nodes_.push_back(LinkNode{
				    .left = std::nullopt,
				    .right = std::nullopt,
				    .parent = old_link,
				    .freq = q_freq,
				    .lazy_freq = 0,
				    .recent_pos = q_recent,
				    .prev_pos = q_prev,
				    .lazy_pos1 = std::nullopt,
				    .lazy_pos2 = std::nullopt,
				});
				nodes_[q].parent = clone;

				auto edge_cursor = states_[q].first_edge;
				while (edge_cursor) {
					auto const edge_tok = edges_[*edge_cursor].token;
					auto const edge_target = edges_[*edge_cursor].target;
					auto const edge_next = edges_[*edge_cursor].next;
					add_edge(clone, edge_tok, edge_target);
					edge_cursor = edge_next;
				}

				while (walker) {
					auto const redirect = find_edge(*walker, token);
					if (!redirect || edges_[*redirect].target != q) {
						break;
					}
					edges_[*redirect].target = clone;
					walker = states_[*walker].link;
				}
				states_[q].link = clone;
				states_[cur].link = clone;
				lct_attach_and_update(cur, clone, pos);
			}
		}
		last_ = cur;
	}

	SamConfig config_;
	std::vector<Token> tokens_;
	std::vector<State> states_;
	std::vector<LinkNode> nodes_;
	std::vector<Edge> edges_;
	std::vector<std::optional<HashEntry>> edge_index_;
	std::vector<std::uint32_t> splay_path_;
	std::uint32_t last_ = 0;
	std::uint64_t compactions_ = 0;
};

}
