// SPDX-License-Identifier: AGPL-3.0-only
export module engine.handle;

import std;
import engine.core;

namespace engine::handle {

/** Maximum generation tag width fitting alongside `capacity` slot indices inside a 64-bit `Table` key. */
// @limitKind derived: exact remaining bits of a 64-bit generational handle after indexing `capacity` slots.
export [[nodiscard]] consteval auto generation_bits_for(std::size_t capacity) -> std::uint8_t {
	core::invariant(capacity > 0);
	auto const index_bits = std::max<std::size_t>(1, static_cast<std::size_t>(std::bit_width(capacity - 1)));
	return core::narrow<std::uint8_t>(64 - index_bits);
}

static_assert(generation_bits_for(1) == 63 && generation_bits_for(2) == 63 && generation_bits_for(8) == 61 &&
              generation_bits_for(128) == 57);

/** Generational reference into one owner's table (`{index, generation}` in 64 bits); distinct structs per table. */
export template<class H>
concept Handle = std::regular<H> && std::is_aggregate_v<H> && sizeof(H) == sizeof(std::uint64_t) && requires(H handle) {
	{ handle.bits } -> std::same_as<std::uint64_t&>;
	H{.bits = std::uint64_t{}};
};

/** Bounded generational handle table; released slots advance generation and retire on exhaustion instead of wrapping. */
export template<class T, Handle H, std::size_t Capacity, std::uint8_t GenerationBits>
class Table {
public:
	static_assert(Capacity > 0 && GenerationBits >= 2);
	static constexpr std::uint64_t index_bits = std::bit_width(Capacity - 1);
	static_assert(index_bits + GenerationBits <= 64, "a handle is one 64-bit integer");
	static constexpr std::uint64_t generation_limit = (std::uint64_t{1} << GenerationBits) - 1;

	Table() {
		for (auto idx = std::size_t{0}; idx < Capacity; ++idx) {
			free_[idx] = Capacity - 1 - idx;
		}
	}

	[[nodiscard]] static constexpr auto index(H handle) -> std::size_t {
		return core::narrow<std::size_t>(handle.bits & ((std::uint64_t{1} << index_bits) - 1));
	}

	[[nodiscard]] auto insert(T value) -> std::optional<H> {
		if (free_count_ == 0) {
			return std::nullopt;
		}
		auto const idx = free_[--free_count_];
		slots_[idx].value.emplace(std::move(value));
		return handle_of(idx);
	}

	template<class Self>
	    requires std::is_lvalue_reference_v<Self&&>
	[[nodiscard]] auto try_get(this Self&& self, H handle) -> std::optional<decltype(*self.slots_.front().value)> {
		if (auto const idx = self.index_of(handle)) {
			return *std::forward<Self>(self).slots_[*idx].value;
		}
		return std::nullopt;
	}

	template<class Self>
	    requires std::is_lvalue_reference_v<Self&&>
	[[nodiscard]] auto get(this Self&& self, H handle) -> auto& {
		auto const found = std::forward<Self>(self).try_get(handle);
		core::invariant(found.has_value());
		return *found;
	}

	auto release(H handle) -> void {
		auto const idx = index_of(handle);
		core::invariant(idx.has_value());
		auto& slot = slots_[*idx];
		slot.value.reset();
		if (++slot.generation <= generation_limit) {
			free_[free_count_++] = *idx;
		} else {
			++retired_count_;
		}
	}

	[[nodiscard]] auto handles() const {
		return std::views::iota(std::size_t{0}, Capacity) |
		       std::views::filter([this](std::size_t idx) { return slots_[idx].value.has_value(); }) |
		       std::views::transform([this](std::size_t idx) { return handle_of(idx); });
	}

	[[nodiscard]] auto free_count() const -> std::size_t { return free_count_; }
	[[nodiscard]] auto retired_count() const -> std::size_t { return retired_count_; }
	[[nodiscard]] auto live_count() const -> std::size_t { return Capacity - free_count_ - retired_count_; }

private:
	struct Slot {
		std::optional<T> value;
		std::uint64_t generation = 1;
	};

	[[nodiscard]] auto handle_of(std::size_t idx) const -> H {
		return H{.bits = (slots_[idx].generation << index_bits) | core::narrow<std::uint64_t>(idx)};
	}

	[[nodiscard]] auto index_of(H handle) const -> std::optional<std::size_t> {
		auto const idx = Table::index(handle);
		if (idx >= Capacity || !slots_[idx].value || slots_[idx].generation != handle.bits >> index_bits) {
			return std::nullopt;
		}
		return idx;
	}

	std::array<Slot, Capacity> slots_{};
	std::array<std::size_t, Capacity> free_{};
	std::size_t free_count_ = Capacity;
	std::size_t retired_count_ = 0;
};

}
