// SPDX-License-Identifier: AGPL-3.0-only
export module engine.prefix:points;

import std;
import engine.core;
import engine.handle;
import engine.kv;
import engine.model;
import engine.tokenizer;

namespace engine::prefix {

export using kv::Count;
export using Token = tokenizer::Id;

/** Structural prompt boundaries where the chat layer places 4-state snapshots; recurrent state resumes only here. */
export enum class PointKind : std::uint8_t {
	SystemEnd,
	LastUserStart,
	GenerationStart,
	PromptEnd,
};

inline constexpr Count point_kinds = 4;

/** A snapshot point: the 4-state session state after reading positions `[0, position)`. */
export struct Point {
	PointKind kind;
	Count position;

	[[nodiscard]] constexpr auto operator==(Point const&) const -> bool = default;
};

/** End of a finished or preempted slot's sequence, where the conversation's next turn resumes. */
export struct SequenceEnd {
	[[nodiscard]] constexpr auto operator==(SequenceEnd const&) const -> bool = default;
};

export using Mark = std::variant<PointKind, SequenceEnd>;

/** Prompt snapshot points, strictly increasing and inside `(0, prompt_length)`, parsed once at admission. */
export class Points {
public:
	[[nodiscard]] static auto of(Count prompt_length, std::span<Point const> marked) -> Points {
		core::invariant(marked.size() <= point_kinds);
		auto points = Points{};
		for (auto const point : marked) {
			core::invariant(point.position < prompt_length);
			if (point.position == 0 || std::ranges::contains(points.all(), point.position, &Point::position)) {
				continue;
			}
			points.points_[points.size_++] = point;
		}
		std::ranges::sort(std::span{points.points_}.first(points.size_), {}, &Point::position);
		return points;
	}

	[[nodiscard]] auto all() const -> std::span<Point const> { return std::span{points_}.first(size_); }

	[[nodiscard]] auto after(Count position) const -> std::span<Point const> {
		auto const passed = std::ranges::count_if(all(), [&](Point const& point) { return point.position <= position; });
		return all().subspan(core::narrow<std::size_t>(passed));
	}

private:
	Points() = default;

	std::array<Point, point_kinds> points_{};
	Count size_ = 0;
};

/** Generational reference to one slot's announced prefill; stale once it passes its points or leaves. */
export struct PrefillHandle {
	std::uint64_t bits;

	[[nodiscard]] constexpr auto operator==(PrefillHandle const&) const -> bool = default;
};

/** Another slot is prefilling a prompt sharing `[0, position)` and has not cached that point yet. */
export struct Wait {
	PrefillHandle prefill;
	Count position;

	[[nodiscard]] constexpr auto operator==(Wait const&) const -> bool = default;
};

struct Prefill {
	std::vector<Token> tokens;
	std::array<Count, point_kinds> positions;
	Count next;
	Count size;

	[[nodiscard]] auto pending() const -> std::span<Count const> {
		return std::span{positions}.subspan(next, size - next);
	}
};

/** Announced slot prefills (at most one per slot) so prompts sharing an uncached prefix prefill it once. */
class Prefills {
	using Table = handle::Table<Prefill, PrefillHandle, model::slots, handle::generation_bits_for(model::slots)>;

public:
	auto announce(kv::Slot slot, std::span<Token const> prompt, Points const& points, Count from) -> void {
		withdraw(slot);
		auto const ahead = points.after(from);
		if (ahead.empty()) {
			return;
		}
		core::invariant(ahead.back().position < prompt.size());
		auto prefill = Prefill{
		    .tokens = {prompt.begin(), prompt.begin() + core::narrow<std::ptrdiff_t>(ahead.back().position)},
		    .positions = {},
		    .next = 0,
		    .size = ahead.size(),
		};
		std::ranges::transform(ahead, prefill.positions.begin(), &Point::position);
		auto const handle = table_.insert(std::move(prefill));
		core::invariant(handle.has_value());
		slots_[slot.index()] = handle;
	}

	auto reached(kv::Slot slot, Count position) -> void {
		auto const handle = slots_[slot.index()];
		if (!handle) {
			return;
		}
		auto& prefill = table_.get(*handle);
		while (prefill.next < prefill.size && prefill.positions[prefill.next] <= position) {
			prefill.next += 1;
		}
		if (prefill.next == prefill.size) {
			withdraw(slot);
		}
	}

	auto withdraw(kv::Slot slot) -> void {
		if (auto const handle = std::exchange(slots_[slot.index()], std::nullopt)) {
			table_.release(*handle);
		}
	}

	/** Deepest pending point in `(above, limit]` whose prefix `prompt` shares. */
	[[nodiscard]] auto deepest(std::span<Token const> prompt, Count above, Count limit) const -> std::optional<Wait> {
		auto best = std::optional<Wait>{};
		for (auto const handle : table_.handles()) {
			auto const prefill = table_.try_get(handle);
			if (!prefill) {
				continue;
			}
			auto const floor = best ? best->position : above;
			for (auto const pos : prefill->pending() | std::views::reverse) {
				if (pos > floor && pos <= limit && std::ranges::equal(prompt.first(pos), std::span{prefill->tokens}.first(pos))) {
					best = Wait{.prefill = handle, .position = pos};
					break;
				}
			}
		}
		return best;
	}

	[[nodiscard]] auto pending(Wait wait) const -> bool {
		auto const prefill = table_.try_get(wait.prefill);
		return prefill.has_value() && std::ranges::contains(prefill->pending(), wait.position);
	}

private:
	Table table_;
	std::array<std::optional<PrefillHandle>, model::slots> slots_{};
};

}
