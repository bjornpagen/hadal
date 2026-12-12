// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:sam;

import std;
import engine.core;
import engine.model;

namespace engine::spec {

export using Token = std::uint32_t;
export inline constexpr std::size_t max_wide_draft_tokens = model::max_verify_rows - 1;

export enum class SamFault : std::uint8_t { CapacityZero, CapacityExceedsContext, InvalidRetainWindow, TokenOutOfRange };

export struct [[nodiscard]] SamError {
	SamFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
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
	std::size_t match_len;
	std::span<Token const> continuation;
};

// Pack only while hashing. A stored 64-bit key pads every index bucket.
using EdgeKey = std::pair<std::uint32_t, Token>;
static_assert(alignof(EdgeKey) == alignof(Token));
struct EdgeHash {
	[[nodiscard]] constexpr auto operator()(EdgeKey key) const -> std::size_t {
		return core::narrow<std::size_t>(core::splitmix64((std::uint64_t{key.first} << 32U) | key.second));
	}
};

/** Each state except the active prefix records the latest exclusive end with a continuation. */
export class SuffixAutomaton {
public:
	[[nodiscard]] static auto make(SamConfig config) -> core::Result<SuffixAutomaton, SamError> {
		auto const valid = validate_sam_config(config);
		return valid ? core::Result<SuffixAutomaton, SamError>{SuffixAutomaton{config}} : std::unexpected(valid.error());
	}

	[[nodiscard]] auto extend_span(std::span<Token const> batch) -> core::Result<void, SamError> {
		if (std::ranges::any_of(batch, [](Token tok) { return std::size_t{tok} >= model::vocab; })) {
			return std::unexpected(SamError{.fault = SamFault::TokenOutOfRange});
		}
		auto first = tokens_.size();
		auto const room = config_.max_tokens - first;
		// A continuation may borrow this window. Append in place only while the original elements stay put.
		if (batch.size() <= room && batch.size() <= tokens_.capacity() - first) {
			for (auto const tok : batch) { tokens_.push_back(tok); }
		} else {
			auto keep = first;
			if (batch.size() > room) {
				// Each reset drops one stride. Only the suffix after the final reset contributes to the graph.
				auto const stride = config_.max_tokens - config_.retain_tokens;
				auto const length = config_.retain_tokens + 1 + (batch.size() - room - 1) % stride;
				batch = batch.last(std::min(length, batch.size()));
				keep = length - batch.size();
				reset_graph();
				first = 0;
			}
			auto next = std::vector<Token>{};
			next.reserve(config_.max_tokens);
			next.append_range(std::span{tokens_}.last(keep));
			next.append_range(batch);
			tokens_ = std::move(next);
		}
		for (auto i = first; i < tokens_.size(); ++i) { extend_state(core::narrow<std::uint32_t>(i), tokens_[i]); }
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
		// Only the active state's end set is just the tail. Its proper suffix has a strictly larger set.
		if (state == last_) {
			state = nodes_[state].link.value();
			matched = nodes_[state].len;
		}
		if (state == 0) { return std::nullopt; }
		lct_access(state);
		auto const start_pos = std::size_t{nodes_[state].end};
		core::invariant(start_pos < tokens_.size());
		auto const cont = std::span<Token const>{tokens_}.subspan(start_pos, std::min(max_continuation, tokens_.size() - start_pos));
		return SamMatchView{.match_len = matched, .continuation = cont};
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

	enum class Update : std::uint8_t { Pushed, Pending };

	struct Node {
		std::uint32_t len = 0;
		std::optional<std::uint32_t> link = std::nullopt;
		std::optional<std::uint32_t> first_edge = std::nullopt;
		std::array<std::optional<std::uint32_t>, 2> child{};
		std::optional<std::uint32_t> parent = std::nullopt;
		std::uint32_t end = len;
		Update update = Update::Pushed;
	};
	static_assert(sizeof(Node) <= 64);

	explicit SuffixAutomaton(SamConfig config) : config_{config} {
		reset_graph();
	}

	auto reset_graph() -> void {
		edge_index_.clear();
		edges_.clear();
		nodes_.clear();
		nodes_.push_back(Node{});
		last_ = 0;
	}

	[[nodiscard]] auto find_edge(std::uint32_t state, Token token) const -> std::optional<std::uint32_t> {
		return edge_index_.find({state, token});
	}

	auto add_edge(std::uint32_t state, Token token, std::uint32_t target) -> void {
		auto const id = core::narrow<std::uint32_t>(edges_.size());
		edges_.push_back(Edge{.token = token, .target = target, .next = nodes_[state].first_edge});
		nodes_[state].first_edge = id;
		edge_index_.insert_or_assign({state, token}, id);
	}

	[[nodiscard]] auto lct_is_splay_root(std::uint32_t x) const -> bool {
		auto const p = nodes_[x].parent;
		return !p || (nodes_[*p].child[0] != x && nodes_[*p].child[1] != x);
	}

	[[nodiscard]] auto lct_side(std::uint32_t parent, std::uint32_t x) const -> std::size_t {
		return nodes_[parent].child[1] == x ? 1 : 0;
	}

	auto lct_apply_lazy(std::uint32_t x, std::uint32_t end) -> void {
		nodes_[x].end = end;
		nodes_[x].update = Update::Pending;
	}

	auto lct_push_down(std::uint32_t x) -> void {
		auto& n = nodes_[x];
		if (n.update == Update::Pushed) { return; }
		n.update = Update::Pushed;
		for (auto const kid : n.child) {
			if (kid) { lct_apply_lazy(*kid, n.end); }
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

	auto extend_state(std::uint32_t pos, Token token) -> void {
		// The previous tail now has a next token. Publish its end along the old suffix links before splitting any state.
		if (auto const link = nodes_[last_].link) {
			lct_access(*link);
			lct_apply_lazy(*link, pos);
		}
		auto const cur = core::narrow<std::uint32_t>(nodes_.size());
		nodes_.push_back(Node{.len = pos + 1});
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
				auto const left = std::exchange(nodes_[q].child[0], std::nullopt);
				nodes_[left.value()].parent.reset();
				auto const link = nodes_[q].link;
				nodes_.push_back(Node{.len = nodes_[*walker].len + 1, .link = link, .parent = link, .end = nodes_[q].end});
				nodes_[q].parent = clone;
				nodes_[q].link = clone;
				for (auto ec = nodes_[q].first_edge; ec; ec = edges_[*ec].next) {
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
		last_ = cur;
	}

	SamConfig config_;
	std::vector<Token> tokens_;
	std::vector<Node> nodes_;
	std::vector<Edge> edges_;
	core::FlatMap<EdgeKey, std::uint32_t, EdgeHash> edge_index_;
	std::vector<std::uint32_t> splay_path_;
	std::uint32_t last_ = 0;
};

}
