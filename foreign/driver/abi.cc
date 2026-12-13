// SPDX-License-Identifier: AGPL-3.0-only
module;

// offsetof is a macro: the module's layout checks need it.
#include <cstddef>

export module engine.driver:abi;

import std;

// CUDA driver API and NVML ABI subset resolved dynamically via `dlsym`; no vendor SDK headers exist at build time.

namespace engine::driver {

/** Exported C symbol name as a structural NTTP; keeps the trailing NUL for `dlsym` and `cuModuleGetFunction`. */
export template<std::size_t Size>
struct Symbol {
	std::array<char, Size> text{};
	consteval Symbol(char const (&name)[Size]) { std::ranges::copy(name, text.begin()); }
	[[nodiscard]] constexpr auto view() const -> std::string_view { return {text.data(), Size - 1}; }
};

export template<Symbol Name, class Signature>
struct Entry;

export template<Symbol Name, class Return, class... Parameters>
struct Entry<Name, Return(Parameters...)> {
	static constexpr std::string_view symbol = Name.view();
	Return (*function)(Parameters...) = nullptr;
	[[nodiscard]] auto operator()(Parameters... arguments) const -> Return { return function(arguments...); }
};

export struct CUctx_st;
export struct CUmod_st;
export struct CUfunc_st;
export struct CUstream_st;
export struct CUevent_st;
export struct nvmlDevice_st;

export using CUdevice = int;
export using CUdeviceptr = std::uint64_t;
export using CUmemGenericAllocationHandle = std::uint64_t;
export using CUcontext = CUctx_st*;
export using CUmodule = CUmod_st*;
export using CUfunction = CUfunc_st*;
export using CUstream = CUstream_st*;
export using CUevent = CUevent_st*;
export using nvmlDevice_t = nvmlDevice_st*;

/* PIN(driver-abi-enum-size): the vendors' C enums are int-sized; these must match that width, not their value set */
// NOLINTBEGIN(performance-enum-size)

/** `CUresult`: open to unlisted driver values via its fixed `int` underlying type. */
export enum class Status : int {
	Success = 0, InvalidValue = 1, OutOfMemory = 2, NotInitialized = 3, InsufficientDriver = 35,
	NoDevice = 100, InvalidDevice = 101, InvalidImage = 200, InvalidContext = 201, PeerAccessUnsupported = 217,
	InvalidPtx = 218, UnsupportedPtxVersion = 222, InvalidHandle = 400, NotFound = 500, NotReady = 600,
	LaunchOutOfResources = 701, PeerAccessAlreadyEnabled = 704, ContextIsDestroyed = 709,
	HostMemoryAlreadyRegistered = 712, HostMemoryNotRegistered = 713, LaunchFailed = 719,
	CooperativeLaunchTooLarge = 720, Unknown = 999,
};

export enum class Attribute : int {
	MultiprocessorCount = 16, PciBusId = 33, PciDeviceId = 34, PciDomainId = 50,
	ComputeCapabilityMajor = 75, ComputeCapabilityMinor = 76,
	MaxPersistingL2CacheSize = 108, MaxAccessPolicyWindowSize = 109, HostNumaId = 134,
};

export enum class PeerAttribute : int { PerformanceRank = 0x01, AccessSupported = 0x02, NativeAtomicSupported = 0x03 };
export enum class JitOption : int { ErrorLogBuffer = 5, ErrorLogBufferSizeBytes = 6 };
export enum class FunctionAttribute : int { MaxDynamicSharedSizeBytes = 8 };
export enum class Limit : int { StackSize = 0x00, PersistingL2CacheSize = 0x06 };
export enum class MemAllocationType : int { Invalid = 0x0, Pinned = 0x1 };
export enum class MemLocationType : int { Invalid = 0x0, Device = 0x1, Host = 0x2, HostNuma = 0x3, HostNumaCurrent = 0x4 };
export enum class MemAllocationHandleType : int { None = 0x0, PosixFileDescriptor = 0x1 };
export enum class MemAllocationGranularity : int { Minimum = 0x0, Recommended = 0x1 };
export enum class MemAccessFlags : int { None = 0x0, Read = 0x1, ReadWrite = 0x3 };

export inline constexpr unsigned int stream_non_blocking = 0x1;
export inline constexpr unsigned int event_disable_timing = 0x2;
export inline constexpr unsigned int host_register_portable = 0x1;
export inline constexpr unsigned int host_register_device_map = 0x2;
export inline constexpr unsigned int host_register_read_only = 0x8;

export enum class ManagementStatus : int {
	Success = 0, Uninitialized = 1, InvalidArgument = 2, NotSupported = 3, NoPermission = 4,
	NotFound = 6, DriverNotLoaded = 9, GpuIsLost = 15, ArgumentVersionMismatch = 25, Unknown = 999,
};

export enum class EnableState : int { Disabled = 0, Enabled = 1 };
export enum class ClockType : int { Graphics = 0, Sm = 1, Memory = 2, Video = 3 };
export enum class TemperatureSensor : int { Gpu = 0 };
export enum class ValueType : int {
	Double = 0, UnsignedInt = 1, UnsignedLong = 2, UnsignedLongLong = 3, SignedLongLong = 4, SignedInt = 5, UnsignedShort = 6,
};
export enum class NvlinkVersion : unsigned int {
	Invalid = 0, V1_0 = 1, V2_0 = 2, V2_2 = 3, V3_0 = 4, V3_1 = 5, V4_0 = 6, V5_0 = 7, V6_0 = 8,
};
export enum class Field : std::uint32_t {
	SwPowerCap = 74, SyncBoost = 76, NvlinkSpeedLink0 = 84, SwThermalSlowdown = 269, HwThermalSlowdown = 270, HwPowerBrakeSlowdown = 271,
};
export enum class ClocksEventReason : std::uint64_t {
	GpuIdle = 0x1, ApplicationsClocksSetting = 0x2, SwPowerCap = 0x4, HwSlowdown = 0x8, SyncBoost = 0x10,
	SwThermalSlowdown = 0x20, HwThermalSlowdown = 0x40, HwPowerBrakeSlowdown = 0x80,
	DisplayClockSetting = 0x100, BoardLimit = 0x200, Reliability = 0x400,
};

// NOLINTEND(performance-enum-size)

export struct MemLocation { MemLocationType type; int id; };
static_assert(sizeof(MemLocation) == 8 && offsetof(MemLocation, id) == 4);

export struct MemAllocFlags {
	std::uint8_t compression_type;
	std::uint8_t gpu_direct_rdma_capable;
	std::uint16_t usage;
	std::array<std::uint8_t, 4> reserved;
};
static_assert(sizeof(MemAllocFlags) == 8 && offsetof(MemAllocFlags, usage) == 2);

export struct MemAllocationProp {
	MemAllocationType type;
	MemAllocationHandleType requested_handle_types;
	MemLocation location;
	void* win32_handle_metadata;
	MemAllocFlags alloc_flags;
};
static_assert(sizeof(MemAllocationProp) == 32 && offsetof(MemAllocationProp, location) == 8 &&
              offsetof(MemAllocationProp, win32_handle_metadata) == 16 && offsetof(MemAllocationProp, alloc_flags) == 24);

export struct MemAccessDesc { MemLocation location; MemAccessFlags flags; };
static_assert(sizeof(MemAccessDesc) == 12 && offsetof(MemAccessDesc, flags) == 8);

export struct Temperature { unsigned int version; TemperatureSensor sensor; int celsius; };
static_assert(sizeof(Temperature) == 12 && offsetof(Temperature, sensor) == 4 && offsetof(Temperature, celsius) == 8);

export inline constexpr unsigned int temperature_v1 = static_cast<unsigned int>(sizeof(Temperature)) | (1U << 24U);
static_assert(temperature_v1 == 0x0100'000CU);

export [[nodiscard]] constexpr auto nvlink_speed_field(std::uint32_t link) -> Field {
	return static_cast<Field>(std::to_underlying(Field::NvlinkSpeedLink0) + link);
}

export struct FieldValue {
	Field field;
	std::uint32_t scope;
	std::int64_t timestamp_microseconds;
	std::int64_t latency_microseconds;
	ValueType value_type;
	ManagementStatus status;
	alignas(8) std::array<std::byte, 8> value;
};
static_assert(sizeof(FieldValue) == 40 && offsetof(FieldValue, value_type) == 24 && offsetof(FieldValue, value) == 32);

export struct PciInfo {
	std::array<char, 16> bus_id_legacy;
	std::uint32_t domain;
	std::uint32_t bus;
	std::uint32_t device;
	std::uint32_t pci_device_id;
	std::uint32_t pci_subsystem_id;
	std::array<char, 32> bus_id;
};
static_assert(sizeof(PciInfo) == 68 && offsetof(PciInfo, bus_id) == 36);

export struct PciAddress {
	std::uint32_t domain;
	std::uint32_t bus;
	std::uint32_t device;
	[[nodiscard]] constexpr auto operator==(PciAddress const&) const -> bool = default;
};

/** CUDA driver entry points resolved by `load()` or filled by `engine.driver_double`. */
export struct Api {
	Entry<"cuInit", Status(unsigned int)> init;
	Entry<"cuDriverGetVersion", Status(int*)> driver_get_version;
	Entry<"cuDeviceGetCount", Status(int*)> device_get_count;
	Entry<"cuDeviceGet", Status(CUdevice*, int)> device_get;
	Entry<"cuDeviceGetAttribute", Status(int*, Attribute, CUdevice)> device_get_attribute;
	Entry<"cuDeviceTotalMem_v2", Status(std::size_t*, CUdevice)> device_total_mem;
	Entry<"cuDeviceCanAccessPeer", Status(int*, CUdevice, CUdevice)> device_can_access_peer;
	Entry<"cuDeviceGetP2PAttribute", Status(int*, PeerAttribute, CUdevice, CUdevice)> device_get_p2p_attribute;
	Entry<"cuDevicePrimaryCtxRetain", Status(CUcontext*, CUdevice)> primary_ctx_retain;
	Entry<"cuDevicePrimaryCtxRelease_v2", Status(CUdevice)> primary_ctx_release;
	Entry<"cuCtxSetCurrent", Status(CUcontext)> ctx_set_current;
	Entry<"cuCtxSetLimit", Status(Limit, std::size_t)> ctx_set_limit;
	Entry<"cuCtxEnablePeerAccess", Status(CUcontext, unsigned int)> ctx_enable_peer_access;
	Entry<"cuMemAlloc_v2", Status(CUdeviceptr*, std::size_t)> mem_alloc;
	Entry<"cuMemFree_v2", Status(CUdeviceptr)> mem_free;
	Entry<"cuMemGetAllocationGranularity", Status(std::size_t*, MemAllocationProp const*, MemAllocationGranularity)>
	    mem_get_allocation_granularity;
	Entry<"cuMemCreate", Status(CUmemGenericAllocationHandle*, std::size_t, MemAllocationProp const*, unsigned long long)> mem_create;
	Entry<"cuMemAddressReserve", Status(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr, unsigned long long)> mem_address_reserve;
	Entry<"cuMemMap", Status(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle, unsigned long long)> mem_map;
	Entry<"cuMemSetAccess", Status(CUdeviceptr, std::size_t, MemAccessDesc const*, std::size_t)> mem_set_access;
	Entry<"cuMemUnmap", Status(CUdeviceptr, std::size_t)> mem_unmap;
	Entry<"cuMemRelease", Status(CUmemGenericAllocationHandle)> mem_release;
	Entry<"cuMemAddressFree", Status(CUdeviceptr, std::size_t)> mem_address_free;
	Entry<"cuMemHostRegister_v2", Status(void*, std::size_t, unsigned int)> mem_host_register;
	Entry<"cuMemHostUnregister", Status(void*)> mem_host_unregister;
	Entry<"cuMemHostGetDevicePointer_v2", Status(CUdeviceptr*, void*, unsigned int)> mem_host_get_device_pointer;
	Entry<"cuMemcpyHtoDAsync_v2", Status(CUdeviceptr, void const*, std::size_t, CUstream)> memcpy_htod_async;
	Entry<"cuMemcpyDtoHAsync_v2", Status(void*, CUdeviceptr, std::size_t, CUstream)> memcpy_dtoh_async;
	Entry<"cuMemcpyDtoDAsync_v2", Status(CUdeviceptr, CUdeviceptr, std::size_t, CUstream)> memcpy_dtod_async;
	Entry<"cuMemcpyPeerAsync", Status(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, std::size_t, CUstream)> memcpy_peer_async;
	Entry<"cuMemsetD8Async", Status(CUdeviceptr, unsigned char, std::size_t, CUstream)> memset_d8_async;
	Entry<"cuStreamCreate", Status(CUstream*, unsigned int)> stream_create;
	Entry<"cuStreamDestroy_v2", Status(CUstream)> stream_destroy;
	Entry<"cuStreamWaitEvent", Status(CUstream, CUevent, unsigned int)> stream_wait_event;
	Entry<"cuEventCreate", Status(CUevent*, unsigned int)> event_create;
	Entry<"cuEventDestroy_v2", Status(CUevent)> event_destroy;
	Entry<"cuEventRecord", Status(CUevent, CUstream)> event_record;
	Entry<"cuEventQuery", Status(CUevent)> event_query;
	Entry<"cuEventElapsedTime", Status(float*, CUevent, CUevent)> event_elapsed_time;
	Entry<"cuModuleLoadDataEx", Status(CUmodule*, void const*, unsigned int, JitOption*, void**)> module_load_data_ex;
	Entry<"cuModuleUnload", Status(CUmodule)> module_unload;
	Entry<"cuModuleGetFunction", Status(CUfunction*, CUmodule, char const*)> module_get_function;
	Entry<"cuFuncGetParamInfo", Status(CUfunction, std::size_t, std::size_t*, std::size_t*)> func_get_param_info;
	Entry<"cuFuncSetAttribute", Status(CUfunction, FunctionAttribute, int)> func_set_attribute;
	Entry<"cuLaunchKernel", Status(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
	                               unsigned int, CUstream, void**, void**)>
	    launch_kernel;
	Entry<"cuLaunchCooperativeKernel", Status(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
	                                          unsigned int, unsigned int, CUstream, void**)>
	    launch_cooperative_kernel;
};

/** NVML entry points for NVLink topology and card telemetry. */
export struct Management {
	Entry<"nvmlInit_v2", ManagementStatus()> init;
	Entry<"nvmlShutdown", ManagementStatus()> shutdown;
	Entry<"nvmlDeviceGetHandleByPciBusId_v2", ManagementStatus(char const*, nvmlDevice_t*)> device_by_pci_bus_id;
	Entry<"nvmlDeviceGetNvLinkState", ManagementStatus(nvmlDevice_t, unsigned int, EnableState*)> nvlink_state;
	Entry<"nvmlDeviceGetNvLinkRemotePciInfo_v2", ManagementStatus(nvmlDevice_t, unsigned int, PciInfo*)> nvlink_remote_pci_info;
	Entry<"nvmlDeviceGetClockInfo", ManagementStatus(nvmlDevice_t, ClockType, unsigned int*)> clock_info;
	Entry<"nvmlDeviceGetPerformanceState", ManagementStatus(nvmlDevice_t, int*)> performance_state;
	Entry<"nvmlDeviceGetPowerUsage", ManagementStatus(nvmlDevice_t, unsigned int*)> power_usage;
	Entry<"nvmlDeviceGetEnforcedPowerLimit", ManagementStatus(nvmlDevice_t, unsigned int*)> enforced_power_limit;
	Entry<"nvmlDeviceGetCurrentClocksEventReasons", ManagementStatus(nvmlDevice_t, unsigned long long*)> clocks_event_reasons;
	Entry<"nvmlDeviceGetFieldValues", ManagementStatus(nvmlDevice_t, int, FieldValue*)> field_values;
	Entry<"nvmlDeviceGetTemperatureV", ManagementStatus(nvmlDevice_t, Temperature*)> temperature;
	Entry<"nvmlDeviceGetNvLinkVersion", ManagementStatus(nvmlDevice_t, unsigned int, unsigned int*)> nvlink_version;
};

export struct Driver { Api cuda; Management management; };

}
