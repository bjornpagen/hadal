// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver_double:cuda_work;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import :machine;
import :ledger;

namespace engine::driver_double {

using driver::CUevent, driver::CUstream;

[[nodiscard]] auto parameter_size(std::string_view decl) -> std::size_t {
	if (auto const open = decl.find('['); open != std::string_view::npos) {
		auto size = std::size_t{0};
		auto const digits = decl.substr(open + 1);
		std::ignore = std::from_chars(digits.data(), digits.data() + digits.size(), size);
		return size;
	}
	return decl.find("64") != std::string_view::npos ? 8 : 4;
}

struct EntryModel { std::string name; std::vector<std::size_t> parameters; };

[[nodiscard]] auto entries_of(std::string_view text) -> std::vector<EntryModel> {
	auto entries = std::vector<EntryModel>{};
	constexpr auto keyword = std::string_view{".entry "};
	for (auto at = text.find(keyword); at != std::string_view::npos; at = text.find(keyword)) {
		text.remove_prefix(at + keyword.size());
		auto const open = text.find('(');
		auto const close = text.find(')');
		if (open == std::string_view::npos || close == std::string_view::npos || close < open) { break; }
		auto entry = EntryModel{.name = std::string{text.substr(0, open)}, .parameters = {}};
		auto list = text.substr(open + 1, close - open - 1);
		for (auto param = list.find(".param"); param != std::string_view::npos; param = list.find(".param")) {
			list.remove_prefix(param + 1);
			entry.parameters.push_back(parameter_size(list.substr(0, list.find(','))));
		}
		entries.push_back(std::move(entry));
		text.remove_prefix(close);
	}
	return entries;
}

auto fake_stream_create(CUstream* stream, unsigned int flags) -> Status {
	return flags != driver::stream_non_blocking ? Status::InvalidValue : create_object(stream, Kind::Stream, flags);
}
auto fake_stream_destroy(CUstream stream) -> Status { return destroy_object(stream, Kind::Stream); }
auto fake_stream_wait_event(CUstream stream, CUevent event, unsigned int flags) -> Status {
	auto const* const waiting = find_object(stream, Kind::Stream);
	auto const* const awaited = find_object(event, Kind::Event);
	return flags != 0 || !live_object(waiting) || !live_object(awaited) ? Status::InvalidHandle : Status::Success;
}
auto fake_event_create(CUevent* event, unsigned int flags) -> Status {
	return flags != driver::event_disable_timing && flags != 0 ? Status::InvalidValue : create_object(event, Kind::Event, flags);
}
auto fake_event_destroy(CUevent event) -> Status { return destroy_object(event, Kind::Event); }

auto fake_event_record(CUevent event, CUstream stream) -> Status {
	auto* const marker = find_object(event, Kind::Event);
	auto const* const queue = find_object(stream, Kind::Stream);
	if (!live_object(marker) || !live_object(queue)) { return Status::InvalidHandle; }
	if (marker->ordinal != queue->ordinal) { violate(Violation::WrongContext); return Status::InvalidHandle; }
	marker->pending = state().machine.pending_queries;
	marker->stamp = state().clock;
	return Status::Success;
}

auto fake_event_query(CUevent event) -> Status {
	auto* const marker = find_object(event, Kind::Event);
	if (!live_object(marker)) { return Status::InvalidHandle; }
	if (marker->pending > 0) { --marker->pending; return Status::NotReady; }
	return Status::Success;
}

auto fake_event_elapsed_time(float* milliseconds, CUevent start, CUevent end) -> Status {
	auto const* const first = find_object(start, Kind::Event);
	auto const* const last = find_object(end, Kind::Event);
	if (!live_object(first) || !live_object(last)) { return Status::InvalidHandle; }
	if ((((first->flags | last->flags) & driver::event_disable_timing) != 0) || !first->stamp || !last->stamp) {
		return Status::InvalidHandle;
	}
	if (first->pending > 0 || last->pending > 0) { return Status::NotReady; }
	*milliseconds = *last->stamp - *first->stamp;
	return Status::Success;
}

auto fake_module_load_data_ex(CUmodule* module, void const* image, unsigned int count, driver::JitOption* options, void** values)
    -> Status {
	auto const ordinal = current();
	if (!ordinal) { return Status::InvalidContext; }
	auto& m = state();
	if (auto const* const rejects = std::get_if<JitRejects>(&m.machine.jit)) {
		auto log = std::span<char>{};
		auto log_slot = std::optional<std::size_t>{};
		for (auto i = std::size_t{0}; i < count; ++i) {
			if (options[i] == driver::JitOption::ErrorLogBuffer) {
				log = std::span{static_cast<char*>(values[i]), log.size()};
			} else if (options[i] == driver::JitOption::ErrorLogBufferSizeBytes) {
				log = std::span{log.data(), std::bit_cast<std::uintptr_t>(values[i])};
				log_slot = i;
			}
		}
		if (log_slot && !log.empty()) {
			auto const written = std::min(rejects->log.size(), log.size() - 1);
			std::ranges::copy(std::string_view{rejects->log}.substr(0, written), log.begin());
			log[written] = '\0';
			values[*log_slot] = std::bit_cast<void*>(std::uintptr_t{written + 1});
		}
		return rejects->status;
	}
	auto& record = m.modules.emplace_back(ModuleRecord{.ordinal = *ordinal, .life = Life::Live});
	for (auto& entry : entries_of(std::string_view{static_cast<char const*>(image)})) {
		m.functions.push_back({.module = &record, .name = std::move(entry.name), .parameters = std::move(entry.parameters), .dynamic_shared = 0});
	}
	*module = reinterpret_cast<CUmodule>(&record);
	return Status::Success;
}

auto fake_module_unload(CUmodule module) -> Status {
	auto* const record = find_record(state().modules, module);
	return record == nullptr ? Status::InvalidHandle : release(*record);
}

auto fake_module_get_function(CUfunction* function, CUmodule module, char const* name) -> Status {
	auto* const record = find_record(state().modules, module);
	if (record == nullptr || record->life != Life::Live) { return Status::InvalidHandle; }
	for (auto& fn : state().functions) {
		if (fn.module == record && fn.name == name) { *function = reinterpret_cast<CUfunction>(&fn); return Status::Success; }
	}
	return Status::NotFound;
}

auto fake_func_get_param_info(CUfunction function, std::size_t index, std::size_t* offset, std::size_t* size) -> Status {
	auto const* const rec = live_function(function);
	if (rec == nullptr) { return Status::InvalidHandle; }
	if (index >= rec->parameters.size()) { return Status::InvalidValue; }
	auto const before = std::span{rec->parameters}.first(index);
	*offset = std::reduce(before.begin(), before.end(), std::size_t{0});
	*size = rec->parameters[index];
	return Status::Success;
}

auto fake_func_set_attribute(CUfunction function, driver::FunctionAttribute attribute, int value) -> Status {
	auto* const rec = live_function(function);
	if (rec == nullptr) { return Status::InvalidHandle; }
	if (attribute != driver::FunctionAttribute::MaxDynamicSharedSizeBytes || value < 0 ||
	    std::cmp_greater(value, device::prims::sm86.max_shared_per_block)) {
		return Status::InvalidValue;
	}
	rec->dynamic_shared = value;
	return Status::Success;
}

[[nodiscard]] auto launch(CUfunction function, driver::Dim grid, driver::Dim block, unsigned int shared, CUstream stream, void** parameters,
                          driver::Residency residency) -> Status {
	auto const ordinal = current();
	if (!ordinal) { return Status::InvalidContext; }
	auto const* const rec = live_function(function);
	auto const* const queue = find_object(stream, Kind::Stream);
	if (rec == nullptr || !live_object(queue)) { return Status::InvalidHandle; }
	if (rec->module->ordinal != *ordinal || queue->ordinal != *ordinal) { violate(Violation::WrongContext); return Status::InvalidHandle; }
	auto const threads = block.count();
	constexpr auto default_shared = 48U * 1024;
	if (grid.count() == 0 || threads == 0 || std::cmp_greater(threads, device::prims::sm86.max_threads_per_block) ||
	    shared > std::max(default_shared, static_cast<unsigned int>(rec->dynamic_shared))) {
		return Status::InvalidValue;
	}
	auto const max_co = core::narrow<std::uint64_t>(card(*ordinal).sm_count) *
	                    (core::narrow<std::uint64_t>(device::prims::sm86.max_threads_per_sm) / threads);
	if (residency == driver::Residency::CoResident && grid.count() > max_co) { return Status::CooperativeLaunchTooLarge; }
	auto bytes = std::vector<std::byte>{};
	for (auto i = std::size_t{0}; i < rec->parameters.size(); ++i) {
		auto const* const first = static_cast<std::byte const*>(parameters[i]);
		bytes.insert(bytes.end(), first, first + rec->parameters[i]);
	}
	advance_clock();
	state().launches.push_back({.ordinal = *ordinal, .entry = rec->name, .grid = grid, .block = block, .shared_bytes = shared,
	                            .residency = residency, .parameters = std::move(bytes)});
	return Status::Success;
}

auto fake_launch_kernel(CUfunction fn, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared, CUstream stream, void** params, void** extra) -> Status {
	return extra != nullptr ? Status::InvalidValue
	                        : launch(fn, {gx, gy, gz}, {bx, by, bz}, shared, stream, params, driver::Residency::Ordinary);
}

auto fake_launch_cooperative_kernel(CUfunction fn, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by,
                                    unsigned int bz, unsigned int shared, CUstream stream, void** params) -> Status {
	return launch(fn, {gx, gy, gz}, {bx, by, bz}, shared, stream, params, driver::Residency::CoResident);
}

}
