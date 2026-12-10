// SPDX-License-Identifier: AGPL-3.0-only
module;

// offsetof is a macro: the module's layout checks need it.
#include <cstddef>

export module engine.driver:abi;

import std;

// The subset of the CUDA driver API and of NVML the engine calls, declared here from the two vendors' API references:
// no CUDA SDK exists at build time and no vendor header is included. Each entry names the exact exported symbol whose
// ABI its signature matches, versioned where the vendor versions it (`cuMemAlloc_v2`, not the `cuMemAlloc` macro of
// cuda.h), and the loader resolves exactly those names. Enumerators carry the vendor's numeric values.

namespace engine::driver {

/**
 * An exported C symbol's name as a template argument, so that an entry's name and its signature are one fact. The
 * array keeps the literal's NUL, which the loader hands to `dlsym`.
 */
export template<std::size_t Size>
struct Symbol {
	std::array<char, Size> text{};

	consteval Symbol(char const (&name)[Size]) {
		std::ranges::copy(name, text.begin());
	}

	[[nodiscard]] constexpr auto view() const -> std::string_view {
		return {text.data(), Size - 1};
	}
};

/** One entry point of a vendor library: its symbol and the function it resolved to (null until resolved). */
export template<Symbol Name, class Signature>
struct Entry;

export template<Symbol Name, class Return, class... Parameters>
struct Entry<Name, Return(Parameters...)> {
	static constexpr std::string_view symbol = Name.view();

	Return (*function)(Parameters...) = nullptr;

	[[nodiscard]] auto operator()(Parameters... arguments) const -> Return {
		return function(arguments...);
	}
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

/**
 * `CUresult`: cuda.h's `CUDA_ERROR_*` values in camel case. The driver may return a value not named here; the fixed
 * underlying type holds it, and it renders as its number.
 */
export enum class Status : int {
	Success = 0,
	InvalidValue = 1,
	OutOfMemory = 2,
	NotInitialized = 3,
	InsufficientDriver = 35,
	NoDevice = 100,
	InvalidDevice = 101,
	InvalidImage = 200,
	InvalidContext = 201,
	PeerAccessUnsupported = 217,
	InvalidPtx = 218,
	UnsupportedPtxVersion = 222,
	InvalidHandle = 400,
	NotFound = 500,
	NotReady = 600,
	LaunchOutOfResources = 701,
	PeerAccessAlreadyEnabled = 704,
	HostMemoryAlreadyRegistered = 712,
	HostMemoryNotRegistered = 713,
	ContextIsDestroyed = 709,
	LaunchFailed = 719,
	CooperativeLaunchTooLarge = 720,
	Unknown = 999,
};

/** `CUdevice_attribute`, the attributes the engine reads (CUDA Driver API reference, Data types). */
export enum class Attribute : int {
	MultiprocessorCount = 16,        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
	PciBusId = 33,                   // CU_DEVICE_ATTRIBUTE_PCI_BUS_ID
	PciDeviceId = 34,                // CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID
	PciDomainId = 50,                // CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID
	ComputeCapabilityMajor = 75,     // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
	ComputeCapabilityMinor = 76,     // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
	MaxPersistingL2CacheSize = 108,  // CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE
	MaxAccessPolicyWindowSize = 109, // CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE
};

/** `CUdevice_P2PAttribute`, the peer facts the engine reads (CUDA Driver API reference, Data types). */
export enum class PeerAttribute : int {
	PerformanceRank = 0x01,       // CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK
	AccessSupported = 0x02,       // CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED
	NativeAtomicSupported = 0x03, // CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED
};

/** `CUjit_option`, the options the engine passes to the jit. */
export enum class JitOption : int {
	ErrorLogBuffer = 5,
	ErrorLogBufferSizeBytes = 6,
};

/** `CUfunction_attribute`, the attribute the engine sets. */
export enum class FunctionAttribute : int {
	MaxDynamicSharedSizeBytes = 8,
};

/** `CUlimit`, the context resource limits `cuCtxSetLimit` configures (cuda.h). */
export enum class Limit : int {
	StackSize = 0x00,             // CU_LIMIT_STACK_SIZE
	PersistingL2CacheSize = 0x06, // CU_LIMIT_PERSISTING_L2_CACHE_SIZE
};

/** `CUmemAllocationType` (cuda.h). */
export enum class MemAllocationType : int {
	Invalid = 0x0, // CU_MEM_ALLOCATION_TYPE_INVALID
	Pinned = 0x1,  // CU_MEM_ALLOCATION_TYPE_PINNED
};

/** `CUmemLocationType` (cuda.h). */
export enum class MemLocationType : int {
	Invalid = 0x0,         // CU_MEM_LOCATION_TYPE_INVALID
	Device = 0x1,          // CU_MEM_LOCATION_TYPE_DEVICE
	Host = 0x2,            // CU_MEM_LOCATION_TYPE_HOST
	HostNuma = 0x3,        // CU_MEM_LOCATION_TYPE_HOST_NUMA
	HostNumaCurrent = 0x4, // CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT
};

/** `CUmemAllocationHandleType` (cuda.h). */
export enum class MemAllocationHandleType : int {
	None = 0x0,                // CU_MEM_HANDLE_TYPE_NONE
	PosixFileDescriptor = 0x1, // CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
};

/** `CUmemAllocationGranularity_flags` (cuda.h). */
export enum class MemAllocationGranularity : int {
	Minimum = 0x0,     // CU_MEM_ALLOC_GRANULARITY_MINIMUM
	Recommended = 0x1, // CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
};

/** `CUmemAccess_flags` (cuda.h). */
export enum class MemAccessFlags : int {
	None = 0x0,      // CU_MEM_ACCESS_FLAGS_PROT_NONE
	Read = 0x1,      // CU_MEM_ACCESS_FLAGS_PROT_READ
	ReadWrite = 0x3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
};

/** Flag values of `cuStreamCreate`, `cuEventCreate` and `cuMemHostRegister_v2`. */
export inline constexpr unsigned int stream_non_blocking = 0x1;
export inline constexpr unsigned int event_disable_timing = 0x2;
export inline constexpr unsigned int host_register_portable = 0x1;
export inline constexpr unsigned int host_register_device_map = 0x2;
export inline constexpr unsigned int host_register_read_only = 0x8;

/** `nvmlReturn_t`: nvml.h's `NVML_ERROR_*` values in camel case; like `Status`, open to values not named here. */
export enum class ManagementStatus : int {
	Success = 0,
	Uninitialized = 1,
	InvalidArgument = 2,
	NotSupported = 3,
	NoPermission = 4,
	NotFound = 6,
	DriverNotLoaded = 9,
	GpuIsLost = 15,
	ArgumentVersionMismatch = 25,
	Unknown = 999,
};

/** `nvmlEnableState_t`. */
export enum class EnableState : int {
	Disabled = 0,
	Enabled = 1,
};

/** `nvmlClockType_t` (nvml.h; the NVML API reference gives every speed in MHz). */
export enum class ClockType : int {
	Graphics = 0, // NVML_CLOCK_GRAPHICS
	Sm = 1,       // NVML_CLOCK_SM
	Memory = 2,   // NVML_CLOCK_MEM
	Video = 3,    // NVML_CLOCK_VIDEO
};

/** `nvmlTemperatureSensors_t` (nvml.h): which sensor a temperature query reads. */
export enum class TemperatureSensor : int {
	Gpu = 0, // NVML_TEMPERATURE_GPU: the GPU die
};

/** `nvmlValueType_t` (nvml.h): which member of a field value's `nvmlValue_t` holds its value. */
export enum class ValueType : int {
	Double = 0,           // NVML_VALUE_TYPE_DOUBLE
	UnsignedInt = 1,      // NVML_VALUE_TYPE_UNSIGNED_INT
	UnsignedLong = 2,     // NVML_VALUE_TYPE_UNSIGNED_LONG
	UnsignedLongLong = 3, // NVML_VALUE_TYPE_UNSIGNED_LONG_LONG
	SignedLongLong = 4,   // NVML_VALUE_TYPE_SIGNED_LONG_LONG
	SignedInt = 5,        // NVML_VALUE_TYPE_SIGNED_INT
	UnsignedShort = 6,    // NVML_VALUE_TYPE_UNSIGNED_SHORT
};

/**
 * `nvmlNvlinkVersion_t` (NVML API reference, NvLink methods), the value `nvmlDeviceGetNvLinkVersion` returns. The
 * reference lists the cases in this order without numbers; the values are that order counted from zero, inferred, to
 * be confirmed against a real driver (older drivers answered with the bare major version instead).
 */
export enum class NvlinkVersion : unsigned int {
	Invalid = 0, // NVML_NVLINK_VERSION_INVALID
	V1_0 = 1,    // NVML_NVLINK_VERSION_1_0
	V2_0 = 2,    // NVML_NVLINK_VERSION_2_0
	V2_2 = 3,    // NVML_NVLINK_VERSION_2_2
	V3_0 = 4,    // NVML_NVLINK_VERSION_3_0
	V3_1 = 5,    // NVML_NVLINK_VERSION_3_1
	V4_0 = 6,    // NVML_NVLINK_VERSION_4_0
	V5_0 = 7,    // NVML_NVLINK_VERSION_5_0
	V6_0 = 8,    // NVML_NVLINK_VERSION_6_0
};

/**
 * The `NVML_FI_DEV_*` field ids the engine reads through `nvmlDeviceGetFieldValues` (nvml.h). The clocks-event counters
 * are cumulative nanoseconds the clocks were held down for that reason; the speeds are MBps per link.
 */
export enum class Field : std::uint32_t {
	SwPowerCap = 74,            // NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP = NVML_FI_DEV_PERF_POLICY_POWER
	SyncBoost = 76,             // NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST = NVML_FI_DEV_PERF_POLICY_SYNC_BOOST
	NvlinkSpeedLink0 = 84,      // NVML_FI_DEV_NVLINK_SPEED_MBPS_L0 (L1 to L5 follow as 85 to 89)
	SwThermalSlowdown = 269,    // NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN
	HwThermalSlowdown = 270,    // NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN
	HwPowerBrakeSlowdown = 271, // NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN
};

/** The bits of `nvmlDeviceGetCurrentClocksEventReasons`' answer (nvml.h `nvmlClocksEventReason*`). */
export enum class ClocksEventReason : std::uint64_t {
	GpuIdle = 0x1,                   // nvmlClocksEventReasonGpuIdle
	ApplicationsClocksSetting = 0x2, // nvmlClocksEventReasonApplicationsClocksSetting
	SwPowerCap = 0x4,                // nvmlClocksEventReasonSwPowerCap
	HwSlowdown = 0x8,                // nvmlClocksThrottleReasonHwSlowdown
	SyncBoost = 0x10,                // nvmlClocksEventReasonSyncBoost
	SwThermalSlowdown = 0x20,        // nvmlClocksEventReasonSwThermalSlowdown
	HwThermalSlowdown = 0x40,        // nvmlClocksThrottleReasonHwThermalSlowdown
	HwPowerBrakeSlowdown = 0x80,     // nvmlClocksThrottleReasonHwPowerBrakeSlowdown
	DisplayClockSetting = 0x100,     // nvmlClocksEventReasonDisplayClockSetting
	BoardLimit = 0x200,              // nvmlClocksEventReasonBoardLimit
	Reliability = 0x400,             // nvmlClocksEventReasonReliability
};

// NOLINTEND(performance-enum-size)

/** `CUmemLocation` (cuda.h): the physical device or host NUMA node a VMM allocation or access rule names. */
export struct MemLocation {
	MemLocationType type;
	int id;
};

static_assert(sizeof(MemLocation) == 8 && offsetof(MemLocation, id) == 4, "CUmemLocation's layout");

/** The nested `allocFlags` struct inside `CUmemAllocationProp` (cuda.h). */
export struct MemAllocFlags {
	std::uint8_t compression_type;
	std::uint8_t gpu_direct_rdma_capable;
	std::uint16_t usage;
	std::array<std::uint8_t, 4> reserved;
};

static_assert(sizeof(MemAllocFlags) == 8 && offsetof(MemAllocFlags, usage) == 2, "CUmemAllocationProp::allocFlags's layout");

/** `CUmemAllocationProp` (cuda.h): properties for `cuMemCreate` and `cuMemGetAllocationGranularity`. */
export struct MemAllocationProp {
	MemAllocationType type;
	MemAllocationHandleType requested_handle_types;
	MemLocation location;
	void* win32_handle_metadata;
	MemAllocFlags alloc_flags;
};

static_assert(sizeof(MemAllocationProp) == 32 && offsetof(MemAllocationProp, location) == 8 &&
                  offsetof(MemAllocationProp, win32_handle_metadata) == 16 && offsetof(MemAllocationProp, alloc_flags) == 24,
              "CUmemAllocationProp's layout");

/** `CUmemAccessDesc` (cuda.h): one location's access permissions for `cuMemSetAccess`. */
export struct MemAccessDesc {
	MemLocation location;
	MemAccessFlags flags;
};

static_assert(sizeof(MemAccessDesc) == 12 && offsetof(MemAccessDesc, flags) == 8, "CUmemAccessDesc's layout");

/**
 * `nvmlTemperature_v1_t`, aliased `nvmlTemperature_t` (NVIDIA's nvml.h, as vendored in NVIDIA/go-nvml
 * `gen/nvml/nvml.h`: `typedef { unsigned int version; nvmlTemperatureSensors_t sensorType; int temperature; }`), the
 * struct `nvmlDeviceGetTemperatureV` fills: the caller sets the version and the sensor, NVML the degrees C.
 */
export struct Temperature {
	unsigned int version;
	TemperatureSensor sensor;
	int celsius;
};

static_assert(sizeof(Temperature) == 12 && offsetof(Temperature, sensor) == 4 && offsetof(Temperature, celsius) == 8,
              "nvmlTemperature_v1_t's layout");

/**
 * `nvmlTemperature_v1`, the version the caller stamps: nvml.h's `NVML_STRUCT_VERSION(Temperature, 1)`, defined there as
 * `(unsigned int)(sizeof(nvmlTemperature_v1_t) | (1 << 24U))`.
 */
export inline constexpr unsigned int temperature_v1 = static_cast<unsigned int>(sizeof(Temperature)) | (1U << 24U);

static_assert(temperature_v1 == 0x0100'000CU);

/** The field id of link `link`'s speed; links 0 to 5 have consecutive ids. */
export [[nodiscard]] constexpr auto nvlink_speed_field(std::uint32_t link) -> Field {
	return static_cast<Field>(std::to_underlying(Field::NvlinkSpeedLink0) + link);
}

/**
 * `nvmlFieldValue_t` (nvml.h): one field of a `nvmlDeviceGetFieldValues` request, its id set by the caller and the rest
 * filled by NVML. `value` is the 8-byte `nvmlValue_t` union, read according to `value_type`.
 */
export struct FieldValue {
	Field field;
	std::uint32_t scope;
	std::int64_t timestamp_microseconds;
	std::int64_t latency_microseconds;
	ValueType value_type;
	ManagementStatus status;
	alignas(8) std::array<std::byte, 8> value;
};

static_assert(sizeof(FieldValue) == 40 && offsetof(FieldValue, value_type) == 24 && offsetof(FieldValue, value) == 32,
              "nvmlFieldValue_t's layout");

/** `nvmlPciInfo_t`, the layout `nvmlDeviceGetNvLinkRemotePciInfo_v2` fills. */
export struct PciInfo {
	std::array<char, 16> bus_id_legacy;
	std::uint32_t domain;
	std::uint32_t bus;
	std::uint32_t device;
	std::uint32_t pci_device_id;
	std::uint32_t pci_subsystem_id;
	std::array<char, 32> bus_id;
};

static_assert(sizeof(PciInfo) == 68 && offsetof(PciInfo, bus_id) == 36, "nvmlPciInfo_t's layout since nvml's v2 pci info");

/** A card's place on the pci bus: the identity both libraries agree on. GPUs are always function 0. */
export struct PciAddress {
	std::uint32_t domain;
	std::uint32_t bus;
	std::uint32_t device;

	[[nodiscard]] constexpr auto operator==(PciAddress const&) const -> bool = default;
};

/** The CUDA driver entry points, filled by the loader in the product and by the test double in tests. */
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
	Entry<"cuMemcpyPeerAsync", Status(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, std::size_t, CUstream)> memcpy_peer_async;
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

/** The NVML entry points: the only source that can tell an nvlink peer path from a pcie one. */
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

/** Both vendor tables: what the engine's device layer is built over. */
export struct Driver {
	Api cuda;
	Management management;
};

}
