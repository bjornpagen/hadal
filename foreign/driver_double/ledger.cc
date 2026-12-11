// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared ledger and fault-injection guard for the CUDA driver and NVML test double (PIN(driver-double-installed-state)).
export module engine.driver_double:ledger;

import std;
import engine.core;
import engine.driver;
import :machine;

namespace engine::driver_double {

using driver::CUcontext, driver::CUdevice, driver::CUdeviceptr, driver::CUfunction, driver::CUmodule, driver::Status;

inline constexpr std::size_t fake_page_bytes = 4096;

enum class Life : std::uint8_t { Live, Released, Orphaned };

struct ContextRecord { int retains; std::map<driver::Limit, std::size_t> limits; };
struct DeviceBlock { CUdevice ordinal; std::size_t bytes; Life life; std::vector<std::byte> contents; };
struct VmmPhysical {
	CUdevice ordinal; std::size_t bytes; Life life; std::size_t mappings;
	std::map<std::size_t, std::array<std::byte, fake_page_bytes>> pages;
};
struct VmmRange {
	CUdevice ordinal; std::size_t bytes; Life life;
	std::optional<driver::CUmemGenericAllocationHandle> mapped_handle;
	std::map<CUdevice, driver::MemAccessFlags> access;
};
struct Registration { CUdevice ordinal; std::size_t bytes; unsigned int flags; Life life; };
struct Object { Kind kind; CUdevice ordinal; Life life; std::size_t pending; unsigned int flags; std::optional<float> stamp; };
struct ModuleRecord { CUdevice ordinal; Life life; };
struct FunctionRecord { ModuleRecord* module; std::string name; std::vector<std::size_t> parameters; int dynamic_shared; };
struct NvmlCard { int ordinal; };

struct State {
	Machine machine;
	std::vector<ContextRecord> contexts;
	std::vector<NvmlCard> nvml_cards;
	bool initialized = false;
	std::size_t calls = 0;
	std::optional<CUdevice> current;
	std::map<CUdeviceptr, DeviceBlock> device_blocks;
	CUdeviceptr next_address = 0x7f00'0000'0000;
	std::map<driver::CUmemGenericAllocationHandle, VmmPhysical> vmm_handles;
	driver::CUmemGenericAllocationHandle next_vmm_handle = 1;
	std::map<CUdeviceptr, VmmRange> vmm_ranges;
	CUdeviceptr next_vmm_address = 0x7f80'0000'0000;
	std::map<void const*, Registration> registrations;
	std::deque<Object> objects;
	std::deque<ModuleRecord> modules;
	std::deque<FunctionRecord> functions;
	std::set<std::pair<CUdevice, CUdevice>> peers;
	int sessions = 0;
	std::vector<Violation> violations;
	std::vector<Launch> launches;
	std::vector<TransferRecord> transfers;
	float clock = 0.0F;
};

State* installed = nullptr;

[[nodiscard]] auto state() -> State& { core::invariant(installed != nullptr); return *installed; }
[[nodiscard]] auto injected() -> bool { auto& m = state(); return m.machine.failing_call == m.calls++; }

template<auto Fn>
struct Guarded;

template<class Ret, class... Args, Ret (*Fn)(Args...)>
struct Guarded<Fn> {
	static auto call(Args... args) -> Ret { return injected() ? Ret::Unknown : Fn(args...); }
};

template<auto Fn>
inline constexpr auto guarded = &Guarded<Fn>::call;

auto violate(Violation violation) -> void { state().violations.push_back(violation); }
[[nodiscard]] auto card_exists(CUdevice ordinal) -> bool { return ordinal >= 0 && std::cmp_less(ordinal, state().machine.cards.size()); }
[[nodiscard]] auto card(CUdevice ordinal) -> CardModel const& { return state().machine.cards[static_cast<std::size_t>(ordinal)]; }
auto advance_clock() -> void { state().clock += state().machine.milliseconds_per_operation; }

[[nodiscard]] auto current() -> std::optional<CUdevice> {
	auto& m = state();
	if (!m.current) {
		violate(Violation::NoCurrentContext);
		return std::nullopt;
	}
	if (m.contexts[static_cast<std::size_t>(*m.current)].retains == 0) {
		violate(Violation::DestroyedCurrentContext);
		return std::nullopt;
	}
	return m.current;
}

template<class Record>
[[nodiscard]] auto release(Record& record) -> Status {
	switch (record.life) {
	case Life::Live: record.life = Life::Released; return Status::Success;
	case Life::Released: violate(Violation::DoubleRelease); return Status::InvalidValue;
	case Life::Orphaned: violate(Violation::ReleasedAfterContext); return Status::ContextIsDestroyed;
	}
	return Status::Unknown;
}

template<class Range>
auto orphan_all(Range&& records, CUdevice ordinal) -> void {
	for (auto& record : records) {
		if (record.ordinal == ordinal && record.life == Life::Live) {
			violate(Violation::OutlivedContext);
			record.life = Life::Orphaned;
		}
	}
}

auto destroy_context(CUdevice ordinal) -> void {
	auto& m = state();
	orphan_all(m.device_blocks | std::views::values, ordinal);
	orphan_all(m.vmm_handles | std::views::values, ordinal);
	orphan_all(m.vmm_ranges | std::views::values, ordinal);
	orphan_all(m.registrations | std::views::values, ordinal);
	orphan_all(m.objects, ordinal);
	orphan_all(m.modules, ordinal);
	std::erase_if(m.peers, [&](auto const& pair) { return pair.first == ordinal || pair.second == ordinal; });
}

template<class Handle, class Range>
[[nodiscard]] auto find_record(Range& range, Handle handle) -> decltype(&*range.begin()) {
	for (auto& item : range) {
		/* SAFETY: fake handles are record addresses compared for identity, never dereferenced as handles. */
		if (reinterpret_cast<Handle>(&item) == handle) {
			return &item;
		}
	}
	violate(Violation::UnknownHandle);
	return nullptr;
}

template<class Map, class Key>
[[nodiscard]] auto lookup(Map& map, Key const& key) -> typename Map::mapped_type* {
	if (auto const it = map.find(key); it != map.end()) {
		return &it->second;
	}
	violate(Violation::UnknownHandle);
	return nullptr;
}

[[nodiscard]] auto context_ordinal(CUcontext context) -> std::optional<CUdevice> {
	auto& contexts = state().contexts;
	auto const* const rec = find_record(contexts, context);
	if (rec == nullptr) {
		return std::nullopt;
	}
	if (rec->retains == 0) {
		violate(Violation::DestroyedCurrentContext);
		return std::nullopt;
	}
	return core::narrow<CUdevice>(rec - contexts.data());
}

template<class Handle>
[[nodiscard]] auto find_object(Handle handle, Kind kind) -> Object* {
	for (auto& object : state().objects) {
		/* SAFETY: fake handles are record addresses compared for identity, never dereferenced as handles. */
		if (reinterpret_cast<Handle>(&object) == handle && object.kind == kind) {
			return &object;
		}
	}
	violate(Violation::UnknownHandle);
	return nullptr;
}

template<class Handle>
[[nodiscard]] auto create_object(Handle* handle, Kind kind, unsigned int flags) -> Status {
	auto const ordinal = current();
	if (!ordinal) {
		return Status::InvalidContext;
	}
	auto& object = state().objects.emplace_back(
	    Object{.kind = kind, .ordinal = *ordinal, .life = Life::Live, .pending = 0, .flags = flags, .stamp = std::nullopt});
	*handle = reinterpret_cast<Handle>(&object);
	return Status::Success;
}

template<class Handle>
[[nodiscard]] auto destroy_object(Handle handle, Kind kind) -> Status {
	auto* const object = find_object(handle, kind);
	return object == nullptr ? Status::InvalidHandle : release(*object);
}

[[nodiscard]] auto live_object(Object const* object) -> bool { return object != nullptr && object->life == Life::Live; }

[[nodiscard]] auto live_function(CUfunction function) -> FunctionRecord* {
	auto* const record = find_record(state().functions, function);
	return record != nullptr && record->module->life == Life::Live ? record : nullptr;
}

}
