// SPDX-License-Identifier: AGPL-3.0-only
export module engine.prefix:tree;

import std;
import engine.core;
import engine.handle;
import engine.kv;
import :points;

namespace engine::prefix {

export struct NodeHandle {
	std::uint64_t bits;

	[[nodiscard]] constexpr auto operator==(NodeHandle const&) const -> bool = default;
};

struct Resting {
	std::uint64_t stamp;
};

struct Pinned {
	Count slots;
};

using Use = std::variant<Resting, Pinned>;

struct Snapshot {
	kv::SnapshotHandle handle;
	Mark mark;
	Use use;
};

/** One block of a cached sequence: full nodes (`size == block_tokens`) may branch; partial nodes end at a snapshot. */
template<kv::Geometry G>
struct Node {
	std::optional<NodeHandle> parent;
	Count start;
	std::array<Token, G.block_tokens> tokens;
	Count size;
	kv::BlockHandle block;
	std::vector<NodeHandle> children;
	std::optional<Snapshot> snapshot;

	[[nodiscard]] auto sequence() const -> std::span<Token const> { return std::span{tokens}.first(size); }
	[[nodiscard]] auto end() const -> Count { return start + size; }
	[[nodiscard]] auto full() const -> bool { return size == G.block_tokens; }
};

/** Radix tree over token blocks; every live node leads to a cached snapshot point. */
template<kv::Geometry G>
class Tree {
	// Full nodes hold distinct blocks; every partial node owns one of the pool's snapshots.
	static constexpr Count capacity = G.pool_blocks + G.snapshot_capacity;
	using Nodes = handle::Table<Node<G>, NodeHandle, capacity, handle::generation_bits_for(capacity)>;

public:
	[[nodiscard]] auto get(NodeHandle node) const -> Node<G> const& {
		auto const found = nodes_.try_get(node);
		core::invariant(found.has_value());
		return *found;
	}

	[[nodiscard]] auto get(NodeHandle node) -> Node<G>& { return nodes_.get(node); }
	[[nodiscard]] auto live(NodeHandle node) const -> bool { return nodes_.try_get(node).has_value(); }
	[[nodiscard]] auto size() const -> Count { return nodes_.live_count(); }
	[[nodiscard]] auto handles() const { return nodes_.handles(); }

	[[nodiscard]] auto children(std::optional<NodeHandle> parent) const -> std::span<NodeHandle const> {
		return parent ? std::span<NodeHandle const>{get(*parent).children} : std::span<NodeHandle const>{roots_};
	}

	[[nodiscard]] auto child(std::optional<NodeHandle> parent, std::span<Token const> piece) const -> std::optional<NodeHandle> {
		auto const list = children(parent);
		auto const found = std::ranges::find_if(list, [&](NodeHandle h) { return std::ranges::equal(get(h).sequence(), piece); });
		return found == list.end() ? std::nullopt : std::optional{*found};
	}

	[[nodiscard]] auto find(std::span<Token const> sequence) const -> std::optional<NodeHandle> {
		auto node = std::optional<NodeHandle>{};
		for (auto start = Count{0}; start < sequence.size(); start += G.block_tokens) {
			node = child(node, sequence.subspan(start, std::min(G.block_tokens, sequence.size() - start)));
			if (!node) {
				return std::nullopt;
			}
		}
		return node;
	}

	/** Deepest node carrying a snapshot whose whole sequence prefixes `prompt` and ends at or before `limit`. */
	[[nodiscard]] auto deepest(std::span<Token const> prompt, Count limit) const -> std::optional<NodeHandle> {
		auto best = std::optional<NodeHandle>{};
		auto best_end = Count{0};
		auto parent = std::optional<NodeHandle>{};
		for (auto start = Count{0}; start < limit; start += G.block_tokens) {
			auto next = std::optional<NodeHandle>{};
			for (auto const handle : children(parent)) {
				auto const& node = get(handle);
				if (node.end() > prompt.size() || !std::ranges::equal(node.sequence(), prompt.subspan(start, node.size))) {
					continue;
				}
				if (node.snapshot && node.end() <= limit && node.end() > best_end) {
					best = handle;
					best_end = node.end();
				}
				if (node.full()) {
					next = handle;
				}
			}
			if (!next) {
				break;
			}
			parent = next;
		}
		return best;
	}

	[[nodiscard]] auto add(std::optional<NodeHandle> parent, std::span<Token const> piece, kv::BlockHandle block) -> NodeHandle {
		core::invariant(!piece.empty() && piece.size() <= G.block_tokens && !child(parent, piece));
		core::invariant(!parent || get(*parent).full());
		auto node = Node<G>{
		    .parent = parent,
		    .start = parent ? get(*parent).end() : 0,
		    .tokens = {},
		    .size = piece.size(),
		    .block = block,
		    .children = {},
		    .snapshot = std::nullopt,
		};
		std::ranges::copy(piece, node.tokens.begin());
		auto const handle = nodes_.insert(std::move(node));
		core::invariant(handle.has_value());
		children_of(parent).push_back(*handle);
		return *handle;
	}

	[[nodiscard]] auto remove(NodeHandle handle) -> kv::BlockHandle {
		auto const& node = get(handle);
		core::invariant(node.children.empty() && !node.snapshot);
		auto const block = node.block;
		auto const erased = std::erase(children_of(node.parent), handle);
		core::invariant(erased == 1);
		nodes_.release(handle);
		return block;
	}

	[[nodiscard]] auto path(NodeHandle node) const -> std::vector<kv::BlockHandle> {
		auto blocks = std::vector<kv::BlockHandle>{};
		for (auto at = std::optional{node}; at; at = get(*at).parent) {
			blocks.push_back(get(*at).block);
		}
		std::ranges::reverse(blocks);
		return blocks;
	}

	[[nodiscard]] auto sequence(NodeHandle node) const -> std::vector<Token> {
		auto tokens = std::vector<Token>(get(node).end());
		for (auto at = std::optional{node}; at; at = get(*at).parent) {
			auto const& each = get(*at);
			std::ranges::copy(each.sequence(), tokens.begin() + core::narrow<std::ptrdiff_t>(each.start));
		}
		return tokens;
	}

private:
	[[nodiscard]] auto children_of(std::optional<NodeHandle> parent) -> std::vector<NodeHandle>& {
		return parent ? get(*parent).children : roots_;
	}

	Nodes nodes_;
	std::vector<NodeHandle> roots_;
};

}
