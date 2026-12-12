// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:program;

import std;
import engine.prims;
import engine.ptx;
import :abi;
import :error;
import :memory;

namespace engine::driver {

export struct Dim {
	std::uint32_t x; std::uint32_t y; std::uint32_t z;
	[[nodiscard]] constexpr auto count() const -> std::uint64_t { return std::uint64_t{x} * y * z; }
};

export [[nodiscard]] consteval auto grid_1d(std::uint32_t blocks) -> Dim { return {.x = blocks, .y = 1U, .z = 1U}; }

export enum class Residency : std::uint8_t { Ordinary, CoResident };

/** Compile-time kernel descriptor: image, `extern "C"` entry name, grid, PTX budget, residency, and by-value `Params`. */
export template<class K>
concept Kernel = requires {
	{ K::image } -> std::convertible_to<ptx::Image>;
	{ K::entry } -> std::convertible_to<std::string_view>;
	{ K::grid } -> std::convertible_to<Dim>;
	{ K::budget } -> std::convertible_to<device::prims::Budget>;
	{ K::residency } -> std::convertible_to<Residency>;
	typename K::Params;
} && Wire<typename K::Params>;

/** Declarative C++26 NTTP kernel descriptor reading its exact resource budget from `*ImagePtr` at compile time. */
export template<ptx::Image const* ImagePtr, Symbol EntryName, Dim Grid, Residency Mode, Wire ParamsType>
struct KernelSpec {
	static constexpr ptx::Image image = *ImagePtr;
	static constexpr auto entry_storage = EntryName.text;
	static constexpr std::string_view entry{entry_storage.data(), entry_storage.size() - 1};
	static constexpr Dim grid = Grid;
	static constexpr device::prims::Budget budget = ptx::recorded_budget(*ImagePtr, entry);
	static constexpr Residency residency = Mode;
	using Params = ParamsType;
};

export [[nodiscard]] consteval auto same_budget(device::prims::Budget left, device::prims::Budget right) -> bool {
	return left.threads == right.threads && left.registers_per_thread == right.registers_per_thread &&
	       left.shared_bytes == right.shared_bytes && left.blocks_per_sm == right.blocks_per_sm;
}

export template<device::prims::Budget Expected, Kernel... Ks>
[[nodiscard]] consteval auto all_same_budget() -> bool {
	return (same_budget(Ks::budget, Expected) && ...);
}

template<Kernel K>
inline constexpr Dim block_of = {.x = static_cast<std::uint32_t>(K::budget.threads), .y = 1, .z = 1};
template<Kernel K>
inline constexpr std::uint32_t shared_of = static_cast<std::uint32_t>(K::budget.shared_bytes);

template<Kernel K>
consteval auto lawful() -> bool {
	constexpr auto entry = std::string_view{K::entry};
	return !entry.empty() && entry.data()[entry.size()] == '\0' && Dim{K::grid}.count() > 0 && device::prims::fits(K::budget) &&
	       ptx::Image{K::image}.header == ptx::abi.header;
}

template<Kernel K>
consteval auto co_resident() -> bool {
	constexpr auto resident = static_cast<std::uint64_t>(device::prims::sm86.sms) * static_cast<std::uint64_t>(K::budget.blocks_per_sm);
	return K::residency == Residency::Ordinary || Dim{K::grid}.count() <= resident;
}

export class Context;

struct ModuleState {
	decltype(Api::module_unload) unload{};
	CUdevice ordinal = 0;
	CUmodule module = nullptr;
};

auto release_module(ModuleState& m) noexcept -> void {
	if (m.unload.function != nullptr) {
		std::ignore = m.unload(m.module);
	}
}

/** One loaded PTX image and every verified `CUfunction` handle declared for it under one lifetime. */
export template<Kernel... Ks>
    requires(sizeof...(Ks) > 0)
class Program {
public:
	static_assert((lawful<Ks>() && ...), "a kernel's entry is NUL-terminated, its budget fits sm_86, and its image matches engine ABI");
	static_assert((co_resident<Ks>() && ...), "a co-resident grid fits the card at its budget's occupancy");

	static constexpr std::size_t kernel_count = sizeof...(Ks);
	static constexpr ptx::Image image = Ks...[0]::image;
	static_assert(((ptx::Image{Ks::image}.text.data() == image.text.data()) && ...), "one program is one image");

	[[nodiscard]] auto ordinal() const -> CUdevice { return mod_->ordinal; }

	template<Kernel K>
	[[nodiscard]] static consteval auto position() -> std::size_t {
		constexpr auto matches = std::array{std::same_as<K, Ks>...};
		static_assert(std::ranges::count(matches, true) == 1, "the kernel is in the program exactly once");
		return static_cast<std::size_t>(std::ranges::find(matches, true) - matches.begin());
	}

private:
	friend class Context;
	Program(Api const& api, CUdevice ordinal, CUmodule module) noexcept
	    : mod_{{.unload = api.module_unload, .ordinal = ordinal, .module = module}} {}
	Owned<ModuleState, release_module> mod_;
	std::array<CUfunction, sizeof...(Ks)> functions_{};
};

}
