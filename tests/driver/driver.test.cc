// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.driver;
import engine.driver_double;
import engine.hugepage;
import engine.model;
import engine.prims;
import engine.ptx;
import engine.qwen4_draft;
import engine.qwen4_mega;
import engine.qwen4_prefill;
import engine.testing;

namespace {

namespace core = engine::core;
namespace dd = engine::driver_double;
namespace draft = engine::qwen4_draft;
namespace driver = engine::driver;
namespace hugepage = engine::hugepage;
namespace mega = engine::qwen4_mega;
namespace model = engine::model;
namespace prefill = engine::qwen4_prefill;
namespace t = engine::testing;

static_assert(core::Classified<driver::DeviceError>);
static_assert(driver::PinnedBytes<driver::MappedSlab>);
static_assert(driver::WritablePinnedBytes<driver::MappedSlab>);
static_assert(driver::WritablePinnedBytes<driver::MappedArray<std::uint64_t, 8>>);

constexpr auto slab_policy = hugepage::AllocationPolicy{
    .page_size = hugepage::PageSize::Size2MiB,
    .numa = hugepage::NumaPolicy::Any,
    .lock = hugepage::MemoryLock::None,
};

constexpr auto vmm_granule = std::size_t{2} << 20U;

struct HeapOwner {
	std::vector<std::byte> storage;

	[[nodiscard]] auto bytes() const -> std::span<std::byte const> {
		return storage;
	}
};

static_assert(driver::HostBytes<HeapOwner>);

[[nodiscard]] auto random_bytes(std::uint64_t seed, std::size_t count) -> std::vector<std::byte> {
	auto rng = t::generator(seed);
	auto out = std::vector<std::byte>(count);
	for (auto& byte : out) {
		byte = static_cast<std::byte>(rng() & 0xffU);
	}
	return out;
}

template<class T>
auto expect_invalid_transfer(t::Context& ctx, core::Result<T, driver::DeviceError> const& res, std::string_view label) -> void {
	if (!ctx.expect(!res.has_value(), label)) {
		return;
	}
	auto const failure = core::alternative<driver::Failure>(res.error().reason);
	ctx.expect(failure.has_value(), "rejected transfer yields driver::Failure");
	if (failure) {
		ctx.expect_eq(failure->status, driver::Status::InvalidValue);
		ctx.expect_eq(res.error().retry(), core::Retry::Permanent);
	}
}

auto error_retry_policy_is_exhaustive(t::Context& ctx) -> void {
	auto const perm = std::array<driver::DeviceError, 12>{{
	    {.reason = driver::DriverUnavailable{.library = driver::Library::Cuda, .stage = driver::LoadStage::Open, .name = "libcuda.so.1"}},
	    {.reason = driver::DriverTooOld{.found = 12000, .required = 13030}},
	    {.reason = driver::CardCount{.found = 1}},
	    {.reason = driver::WrongCard{.ordinal = 0, .fact = driver::CardFact::SmCount, .found = 68}},
	    {.reason = driver::PeerUnreachable{.from = 0, .to = 1}},
	    {.reason = driver::NotNvlink{.ordinal = 0, .link = 0, .fault = driver::LinkFault::Down}},
	    {.reason = driver::Failure{.symbol = "cuMemAlloc_v2", .status = driver::Status::InvalidValue}},
	    {.reason = driver::ManagementFailure{.symbol = "nvmlInit_v2", .status = driver::ManagementStatus::NotSupported}},
	    {.reason = driver::ModuleRejected{.status = driver::Status::InvalidPtx, .log = "bad ptx"}},
	    {.reason = driver::KernelMissing{.entry = "missing"}},
	    {.reason = driver::KernelSignature{.entry = "bad", .expected = 64, .first = 32, .second = std::nullopt}},
	    {.reason = hugepage::HugepageError{.failure = hugepage::Failure::Refused}},
	}};
	for (auto const& err : perm) {
		ctx.expect_eq(err.retry(), core::Retry::Permanent);
	}
	auto const oom = driver::DeviceError{.reason = driver::Failure{.symbol = "cuMemCreate", .status = driver::Status::OutOfMemory}};
	auto const exhausted = driver::DeviceError{.reason = hugepage::HugepageError{.failure = hugepage::Failure::Exhausted}};
	ctx.expect_eq(oom.retry(), core::Retry::Transient);
	ctx.expect_eq(exhausted.retry(), core::Retry::Transient);
}

auto probe_and_management_queries(t::Context& ctx) -> void {
	{
		auto machine = dd::Machine{};
		machine.init = driver::Status::NoDevice;
		machine.cards.clear();
		auto const fake = dd::Fake{std::move(machine)};
		auto const cen = driver::census(fake.driver().cuda);
		if (ctx.expect(cen.has_value(), "NoDevice yields empty census")) {
			ctx.expect(cen->cards.empty(), "zero cards reported");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "empty census clean");
	}
	{
		auto machine = dd::Machine{};
		machine.cards[0].links = {dd::LinkModel::ToPeer, dd::LinkModel::Down, dd::LinkModel::Elsewhere, dd::LinkModel::Missing};
		auto const fake = dd::Fake{std::move(machine)};
		auto const drv = fake.driver();
		auto const cen = driver::census(drv.cuda);
		if (!ctx.expect(cen.has_value() && cen->cards.size() == model::cards, "two-card census succeeds")) {
			return;
		}
		ctx.expect_eq(cen->driver_version, 13030);
		ctx.expect_eq(cen->cards[0].sm_count, engine::device::prims::sm86.sms);
		ctx.expect_eq(cen->cards[0].pci, dd::pci_of(0));
		ctx.expect_eq(cen->cards[1].pci, dd::pci_of(1));

		auto const can = driver::can_access_peer(drv.cuda, 0, 1);
		auto const pf = driver::peer_facts(drv.cuda, 0, 1);
		auto const l2 = driver::l2_persistence(drv.cuda, 0);
		ctx.expect(can.has_value() && *can, "peer access supported");
		ctx.expect(pf.has_value() && pf->performance_rank == 0 && !pf->native_atomics, "peer facts match");
		ctx.expect(l2.has_value() && l2->max_persisting_bytes == std::uint64_t{3} * 1024U * 1024U, "L2 persistence read");

		{
			auto session = driver::ManagementSession::open(drv.management);
			if (!ctx.expect(session.has_value(), "NVML session opened")) {
				return;
			}
			auto const l0 = session->link(dd::pci_of(0), 0);
			auto const l1 = session->link(dd::pci_of(0), 1);
			auto const l2_link = session->link(dd::pci_of(0), 2);
			auto const l3 = session->link(dd::pci_of(0), 3);
			ctx.expect(l0.has_value() && *l0 == driver::LinkReading{driver::LinkUp{.remote = dd::pci_of(1)}}, "link 0 up to peer");
			ctx.expect(l1.has_value() && std::holds_alternative<driver::LinkDown>(*l1), "link 1 down");
			ctx.expect(l2_link.has_value() && *l2_link == driver::LinkReading{driver::LinkUp{.remote = dd::elsewhere}}, "link 2 elsewhere");
			ctx.expect(l3.has_value() && std::holds_alternative<driver::LinkMissing>(*l3), "link 3 missing");

			auto const mclk = session->memory_clock(dd::pci_of(0));
			auto const sclk = session->sm_clock(dd::pci_of(0));
			auto const pwr = session->power(dd::pci_of(0));
			auto const temp = session->gpu_temperature(dd::pci_of(0));
			auto const reasons = session->clocks_event_reasons(dd::pci_of(0));
			auto const counters = session->clocks_event_counters(dd::pci_of(0));
			auto const nvl = session->nvlink(dd::pci_of(0), 0);
			ctx.expect(mclk.has_value() && mclk->megahertz == 9501 && mclk->state == driver::PerformanceState::P2, "memory clock");
			ctx.expect(sclk.has_value() && sclk->megahertz == 1695, "sm clock");
			ctx.expect(pwr.has_value() && pwr->draw_milliwatts == 300'000 && pwr->limit_milliwatts == 350'000, "power");
			ctx.expect(temp.has_value() && temp->celsius == 41, "gpu temperature");
			ctx.expect(reasons.has_value() && reasons->contains(driver::ClocksEventReason::SwPowerCap), "event reasons");
			ctx.expect(counters.has_value() && counters->sw_power_cap == std::chrono::nanoseconds{1'500'000} &&
			               !counters->hw_power_brake_slowdown.has_value(),
			           "event counters");
			ctx.expect(nvl.has_value() && nvl->version == driver::NvlinkVersion::V3_0 && nvl->megabytes_per_second == 14'062U, "nvlink info");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "probe and management clean");
	}
}

auto device_array_transfers_events_and_ring(t::Context& ctx) -> void {
	auto machine = dd::Machine{};
	machine.pending_queries = 1;
	machine.milliseconds_per_operation = 2.5F;
	auto const fake = dd::Fake{std::move(machine)};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		auto ctx1 = driver::Context::retain(api, 1);
		if (!ctx.expect(ctx0.has_value() && ctx1.has_value(), "both contexts retained")) {
			return;
		}
		ctx.expect(ctx0->enable_peer_access(*ctx1).has_value() && fake.peer_access(0, 1), "peer access enabled");
		auto s0 = ctx0->create_stream();
		auto s1 = ctx1->create_stream();
		auto t0 = ctx0->create_timed_event();
		auto t1 = ctx0->create_timed_event();
		auto dev0 = ctx0->allocate<std::uint64_t, 16>();
		auto dev1 = ctx1->allocate<std::uint64_t, 16>();
		auto host = ctx0->allocate_mapped<std::uint64_t, 16>(slab_policy);
		if (!ctx.expect(s0 && s1 && t0 && t1 && dev0 && dev1 && host, "device resources allocated")) {
			return;
		}
		for (auto i = std::size_t{0}; i < 16; ++i) {
			host->host()[i] = 0x1000U + i * 7U;
		}
		ctx.expect(t0->record(*s0).has_value(), "start timed event recorded");
		auto up = ctx0->upload(*s0, std::move(*dev0), std::move(*host), 0);
		auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{2};
		ctx.expect_eq(up.poll(), driver::EventState::Pending);
		ctx.expect_eq(up.wait_until(deadline), driver::EventState::Complete);
		auto done_up = up.try_finish();
		if (!done_up || !ctx.expect(done_up->copied.has_value(), "upload finished")) {
			ctx.expect(done_up.has_value(), "upload finished");
			return;
		}
		auto p2p = ctx1->copy_from_peer(*s1, std::move(*dev1), *ctx0, std::move(done_up->destination));
		ctx.expect_eq(p2p.wait_until(deadline), driver::EventState::Complete);
		auto done_p2p = p2p.try_finish();
		if (!done_p2p || !ctx.expect(done_p2p->copied.has_value(), "peer copy finished")) {
			ctx.expect(done_p2p.has_value(), "peer copy finished");
			return;
		}
		for (auto& slot : done_up->source.host()) {
			slot = 0;
		}
		auto down = ctx1->download(*s1, std::move(done_up->source), std::move(done_p2p->destination));
		ctx.expect_eq(down.wait_until(deadline), driver::EventState::Complete);
		auto done_down = down.try_finish();
		if (!done_down || !ctx.expect(done_down->copied.has_value(), "download finished")) {
			ctx.expect(done_down.has_value(), "download finished");
			return;
		}
		for (auto i = std::size_t{0}; i < 16; ++i) {
			ctx.expect_eq(done_down->destination.host()[i], 0x1000U + i * 7U);
		}
		ctx.expect(t1->record(*s0).has_value(), "end timed event recorded");
		ctx.expect_eq(t0->wait_until(deadline), core::Result<driver::EventState, driver::DeviceError>{driver::EventState::Complete});
		ctx.expect_eq(t1->wait_until(deadline), core::Result<driver::EventState, driver::DeviceError>{driver::EventState::Complete});
		auto const elapsed = t1->since(*t0);
		ctx.expect(elapsed.has_value() && elapsed->has_value() && elapsed->value().count() > 0.0F, "elapsed time positive");

		using RingSlot = engine::device::ring::Slot<std::uint64_t, std::uint64_t>;
		auto ring = ctx0->allocate_mapped<RingSlot, 4>(slab_policy);
		if (!ctx.expect(ring.has_value(), "ring allocated")) {
			return;
		}
		auto dev_ring = dd::RingDevice<std::uint64_t, std::uint64_t, 4>{ring->device_address()};
		auto body = [](std::uint64_t x) { return x * 3U + 1U; };
		driver::publish_run(ring->host()[1], 1, std::uint64_t{13});
		ctx.expect_eq(dev_ring.step(body), dd::Served::Ran);
		ctx.expect_eq(driver::answered(ring->host()[1]), std::uint64_t{1});
		ctx.expect_eq(ring->host()[1].response.result, std::uint64_t{40});
		driver::publish_exit(ring->host()[2], 2);
		ctx.expect_eq(dev_ring.step(body), dd::Served::Exited);
		ctx.expect_eq(driver::answered(ring->host()[2]), std::uint64_t{2});
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "all device resources released cleanly");
}

auto vmm_transfers_roundtrip_overlap_peer_and_memset(t::Context& ctx) -> void {
	auto const fake = dd::Fake{dd::Machine{}};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		auto ctx1 = driver::Context::retain(api, 1);
		if (!ctx.expect(ctx0 && ctx1, "contexts retained")) {
			return;
		}
		auto s0 = ctx0->create_stream();
		auto s1 = ctx1->create_stream();
		// 16 MiB VMM slabs exercise sparse 4 KiB page backing without allocating untouched pages.
		auto vmm_a = ctx0->allocate_vmm(8 * vmm_granule);
		auto vmm_b = ctx0->allocate_vmm(8 * vmm_granule);
		auto vmm_peer = ctx0->allocate_vmm(2 * vmm_granule, *ctx1);
		auto vmm_c1 = ctx1->allocate_vmm(2 * vmm_granule);
		auto dma_slab = ctx0->allocate_mapped_slab(65'536, slab_policy);
		auto pinned = ctx0->pin(HeapOwner{.storage = random_bytes(0x52'A1'19'07ULL, 16'384)});
		if (!ctx.expect(s0 && s1 && vmm_a && vmm_b && vmm_peer && vmm_c1 && dma_slab && pinned, "VMM slabs allocated")) {
			return;
		}

		// 1. HtoD from read-only PinnedSource at non-zero offsets crossing multiple 4 KiB page boundaries.
		constexpr auto src_off = std::size_t{1'234};
		constexpr auto dst_off = std::size_t{3'000};
		constexpr auto len = std::size_t{10'000};
		ctx.expect(ctx0->copy_htod_vmm(*s0, *vmm_a, dst_off, *pinned, src_off, len).has_value(), "HtoD VMM succeeds");

		// 2. DtoH round-trip into MappedSlab at a non-zero offset + direct ledger oracle verification.
		constexpr auto host_off = std::size_t{512};
		ctx.expect(ctx0->copy_dtoh_vmm(*s0, *dma_slab, host_off, *vmm_a, dst_off, len).has_value(), "DtoH VMM succeeds");
		auto const expected = pinned->pinned().subspan(src_off, len);
		auto const got_host = dma_slab->host().subspan(host_off, len);
		ctx.expect(std::ranges::equal(got_host, expected), "DtoH matches uploaded payload byte-for-byte");
		auto const snap = fake.read_vmm(vmm_a->address() + dst_off, len);
		ctx.expect(snap.has_value() && std::ranges::equal(*snap, expected), "fake.read_vmm matches uploaded payload");

		// 3. DtoD cross-slab AND overlapping intra-slab (`memmove` semantics).
		constexpr auto copy_off = std::size_t{12'000'000};
		ctx.expect(ctx0->copy_dtod_vmm(*s0, *vmm_b, copy_off, *vmm_a, dst_off, len).has_value(), "DtoD across slabs succeeds");
		ctx.expect(ctx0->copy_dtod_vmm(*s0, *vmm_a, dst_off + 1'777, *vmm_a, dst_off, len).has_value(), "overlapping DtoD succeeds");
		auto const snap_b = fake.read_vmm(vmm_b->address() + copy_off, len);
		auto const snap_ov = fake.read_vmm(vmm_a->address() + dst_off + 1'777, len);
		ctx.expect(snap_b.has_value() && std::ranges::equal(*snap_b, expected), "cross-slab DtoD matches");
		ctx.expect(snap_ov.has_value() && std::ranges::equal(*snap_ov, expected), "overlapping intra-slab DtoD matches");

		// 4. Cross-card peer VMM access: card 0 uploads to peer-mapped slab, card 1 copies to local VMM and downloads.
		ctx.expect(ctx0->copy_htod_vmm(*s0, *vmm_peer, 4'000, *dma_slab, host_off, len).has_value(), "card 0 uploads peer VMM");
		ctx.expect(ctx1->copy_dtod_vmm(*s1, *vmm_c1, 8'192, *vmm_peer, 4'000, len).has_value(), "card 1 copies peer VMM");
		auto verify_arr = ctx1->allocate_mapped<std::uint8_t, len>(slab_policy);
		if (!ctx.expect(verify_arr.has_value(), "verify MappedArray allocated")) {
			return;
		}
		ctx.expect(ctx1->copy_dtoh_vmm(*s1, *verify_arr, 0, *vmm_c1, 8'192, len).has_value(), "card 1 downloads local VMM");
		ctx.expect(std::ranges::equal(verify_arr->pinned(), expected), "peer VMM round-trip matches byte-for-byte");

		// 5. Memset non-zero across page boundaries + guard bytes + sparse zeroing of full 16 MiB slab.
		ctx.expect(ctx0->memset_vmm(*s0, *vmm_b, 4'090, 0xA5U, 5'000).has_value(), "non-zero memset succeeds");
		auto const filled = fake.read_vmm(vmm_b->address() + 4'089, 5'002);
		ctx.expect(filled.has_value(), "memset range readable");
		if (filled) {
			ctx.expect_eq(filled->front(), std::byte{0});
			ctx.expect_eq(filled->back(), std::byte{0});
			auto const body = std::span{*filled}.subspan(1, 5'000);
			ctx.expect(std::ranges::all_of(body, [](std::byte b) { return b == std::byte{0xA5}; }), "all filled bytes equal 0xA5");
		}
		ctx.expect(ctx0->memset_vmm(*s0, *vmm_b, 4'096, 0x00U, 4'096).has_value(), "full-page zero memset succeeds");
		auto const after_zero = fake.read_vmm(vmm_b->address() + 4'090, 5'000);
		ctx.expect(after_zero.has_value(), "post-zero range readable");
		if (after_zero) {
			ctx.expect_eq((*after_zero)[0], std::byte{0xA5});
			ctx.expect_eq((*after_zero)[5], std::byte{0xA5});
			ctx.expect_eq((*after_zero)[6], std::byte{0x00});
			ctx.expect_eq((*after_zero)[4'101], std::byte{0x00});
			ctx.expect_eq((*after_zero)[4'102], std::byte{0xA5});
		}

		// 6. Zero-byte transfers succeed as legal no-ops and do not fail.
		ctx.expect(ctx0->copy_htod_vmm(*s0, *vmm_a, vmm_a->bytes(), *pinned, pinned->pinned().size(), 0).has_value(), "0-byte HtoD ok");
		ctx.expect(ctx0->copy_dtoh_vmm(*s0, *dma_slab, dma_slab->host().size(), *vmm_a, vmm_a->bytes(), 0).has_value(), "0-byte DtoH ok");
		ctx.expect(ctx0->copy_dtod_vmm(*s0, *vmm_a, vmm_a->bytes(), *vmm_b, vmm_b->bytes(), 0).has_value(), "0-byte DtoD ok");
		ctx.expect(ctx0->memset_vmm(*s0, *vmm_a, vmm_a->bytes(), 0xffU, 0).has_value(), "0-byte memset ok");

		auto const xfers = fake.transfers();
		ctx.expect_eq(xfers.size(), std::size_t{9});
		ctx.expect_eq(xfers[0].kind, dd::TransferKind::HtoD);
		ctx.expect_eq(xfers[1].kind, dd::TransferKind::DtoH);
		ctx.expect_eq(xfers[2].kind, dd::TransferKind::DtoD);
		ctx.expect_eq(xfers[7].kind, dd::TransferKind::Memset);
		ctx.expect_eq(xfers[7].fill_value, std::uint8_t{0xA5});
		ctx.expect_eq(xfers[8].kind, dd::TransferKind::Memset);
		ctx.expect_eq(xfers[8].fill_value, std::uint8_t{0x00});

		auto const owner_back = std::move(*pinned).unpin();
		ctx.expect_eq(owner_back.storage.size(), std::size_t{16'384});
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "VMM transfers leave zero leaks or violations");
}

auto vmm_transfers_refuse_out_of_bounds_and_unmapped_peer(t::Context& ctx) -> void {
	auto const fake = dd::Fake{dd::Machine{}};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		auto ctx1 = driver::Context::retain(api, 1);
		if (!ctx.expect(ctx0 && ctx1, "contexts retained")) {
			return;
		}
		auto s0 = ctx0->create_stream();
		auto s1 = ctx1->create_stream();
		auto vmm0 = ctx0->allocate_vmm(vmm_granule);
		auto slab = ctx0->allocate_mapped_slab(4'096, slab_policy);
		if (!ctx.expect(s0 && s1 && vmm0 && slab, "resources allocated")) {
			return;
		}
		constexpr auto max_sz = std::numeric_limits<std::size_t>::max();
		expect_invalid_transfer(ctx, ctx0->copy_htod_vmm(*s0, *vmm0, vmm_granule - 16, *slab, 0, 32), "HtoD dst overflow");
		expect_invalid_transfer(ctx, ctx0->copy_htod_vmm(*s0, *vmm0, 0, *slab, 4'080, 32), "HtoD src overflow");
		expect_invalid_transfer(ctx, ctx0->copy_htod_vmm(*s0, *vmm0, max_sz - 4, *slab, 0, 16), "HtoD wraparound overflow");
		expect_invalid_transfer(ctx, ctx0->copy_dtoh_vmm(*s0, *slab, 4'090, *vmm0, 0, 16), "DtoH dst overflow");
		expect_invalid_transfer(ctx, ctx0->copy_dtoh_vmm(*s0, *slab, 0, *vmm0, vmm_granule, 1), "DtoH src overflow");
		expect_invalid_transfer(ctx, ctx0->copy_dtod_vmm(*s0, *vmm0, vmm_granule - 8, *vmm0, 0, 16), "DtoD dst overflow");
		expect_invalid_transfer(ctx, ctx0->copy_dtod_vmm(*s0, *vmm0, 0, *vmm0, vmm_granule - 8, 16), "DtoD src overflow");
		expect_invalid_transfer(ctx, ctx0->memset_vmm(*s0, *vmm0, vmm_granule - 1, 0x01U, 2), "memset dst overflow");
		expect_invalid_transfer(ctx, ctx0->memset_vmm(*s0, *vmm0, max_sz - 2, 0x01U, 8), "memset wraparound overflow");

		// Card 1 must be refused on card 0's local-only VMM slab before touching the driver.
		expect_invalid_transfer(ctx, ctx1->copy_htod_vmm(*s1, *vmm0, 0, *slab, 0, 64), "HtoD foreign local VMM refused");
		expect_invalid_transfer(ctx, ctx1->copy_dtoh_vmm(*s1, *slab, 0, *vmm0, 0, 64), "DtoH foreign local VMM refused");
		expect_invalid_transfer(ctx, ctx1->copy_dtod_vmm(*s1, *vmm0, 0, *vmm0, 0, 64), "DtoD foreign local VMM refused");
		expect_invalid_transfer(ctx, ctx1->memset_vmm(*s1, *vmm0, 0, 0x00U, 64), "memset foreign local VMM refused");
		ctx.expect(fake.transfers().empty(), "refused transfers emit zero driver calls");
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "bounds checks leave zero leaks or violations");
}

auto qwen4_all_36_kernels_load_and_launch(t::Context& ctx) -> void {
	auto const fake = dd::Fake{dd::Machine{}};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		if (!ctx.expect(ctx0.has_value(), "card 0 context retained")) {
			return;
		}
		auto stream = ctx0->create_stream();
		auto mega_prog = mega::load(*ctx0);
		auto pref_prog = prefill::load(*ctx0);
		auto draft_prog = draft::load(*ctx0);
		if (!ctx.expect(stream && mega_prog && pref_prog && draft_prog, "all 3 Qwen4 PTX programs load and verify all 36 ABI signatures")) {
			return;
		}

		// Exercise all 7 mega kernels (both `launch_*` callables and generic `launch<Spec>` / `driver::launch<Spec>`).
		auto mega_params = mega::MegaParams{};
		mega_params.active_rows = 4;
		mega_params.step_epoch = 77;
		auto gdn_commit = mega::GdnCommitParams{};
		gdn_commit.accepted_rows = 3;
		ctx.expect(mega::launch_mega_step_tier_a_bf16kv(*ctx0, *mega_prog, *stream, mega_params).has_value(), "mega tier a bf16kv");
		ctx.expect(mega::launch_mega_step_tier_b_bf16kv(*ctx0, *mega_prog, *stream, mega_params).has_value(), "mega tier b bf16kv");
		ctx.expect(mega::launch_mega_step_tier_b_fp8kv(*ctx0, *mega_prog, *stream, mega_params).has_value(), "mega tier b fp8kv");
		ctx.expect(mega::launch_mega_step_tier_a_bf16dense_bf16kv(*ctx0, *mega_prog, *stream, mega_params).has_value(), "mega tier a bf16d");
		ctx.expect(mega::launch<mega::MegaStepTierBBf16DenseBf16KvKernel>(*ctx0, *mega_prog, *stream, mega_params).has_value(), "mega generic launch");
		ctx.expect(driver::launch<mega::MegaStepTierBBf16DenseFp8KvKernel>(*ctx0, *mega_prog, *stream, mega_params).has_value(), "driver::launch");
		ctx.expect(mega::launch_gdn_replay_commit(*ctx0, *mega_prog, *stream, gdn_commit).has_value(), "gdn replay commit");

		// Exercise all 21 prefill kernels.
		ctx.expect(prefill::launch_moe_grouped_nvfp4(*ctx0, *pref_prog, *stream, prefill::PrefillMoeGroupedParams{}).has_value(), "prefill 1");
		ctx.expect(prefill::launch_moe_grouped_fp8(*ctx0, *pref_prog, *stream, prefill::PrefillMoeGroupedParams{}).has_value(), "prefill 2");
		ctx.expect(prefill::launch_gemm_int8(*ctx0, *pref_prog, *stream, prefill::PrefillParams{}).has_value(), "prefill 3");
		ctx.expect(prefill::launch_gemm_bf16(*ctx0, *pref_prog, *stream, prefill::PrefillParams{}).has_value(), "prefill 4");
		ctx.expect(prefill::launch_gdn_wy(*ctx0, *pref_prog, *stream, prefill::GdnWyParams{}).has_value(), "prefill 5");
		ctx.expect(prefill::launch_qsa_fa2_bf16kv(*ctx0, *pref_prog, *stream, prefill::QsaFa2Params{}).has_value(), "prefill 6");
		ctx.expect(prefill::launch_qsa_fa2_fp8kv(*ctx0, *pref_prog, *stream, prefill::QsaFa2Params{}).has_value(), "prefill 7");
		ctx.expect(prefill::launch_d3_handoff(*ctx0, *pref_prog, *stream, prefill::D3HandoffParams{}).has_value(), "prefill 8");
		ctx.expect(prefill::launch_embed_hc_init(*ctx0, *pref_prog, *stream, prefill::PrefillEmbedParams{}).has_value(), "prefill 9");
		ctx.expect(prefill::launch_hc_pre_norm(*ctx0, *pref_prog, *stream, prefill::PrefillHcNormParams{}).has_value(), "prefill 10");
		ctx.expect(prefill::launch_hc_z_silu(*ctx0, *pref_prog, *stream, prefill::PrefillHcZParams{}).has_value(), "prefill 11");
		ctx.expect(prefill::launch_hc_accum_lane(*ctx0, *pref_prog, *stream, prefill::PrefillHcLaneParams{}).has_value(), "prefill 12");
		ctx.expect(prefill::launch_hc_post_inject(*ctx0, *pref_prog, *stream, prefill::PrefillHcInjectParams{}).has_value(), "prefill 13");
		ctx.expect(prefill::launch_ple_unpack(*ctx0, *pref_prog, *stream, prefill::PrefillPleParams{}).has_value(), "prefill 14");
		ctx.expect(prefill::launch_ple_gate_norm(*ctx0, *pref_prog, *stream, prefill::PrefillPleParams{}).has_value(), "prefill 15");
		ctx.expect(prefill::launch_ple_conv(*ctx0, *pref_prog, *stream, prefill::PrefillPleParams{}).has_value(), "prefill 16");
		ctx.expect(prefill::launch_gdn_ab(*ctx0, *pref_prog, *stream, prefill::PrefillGdnAbParams{}).has_value(), "prefill 17");
		ctx.expect(prefill::launch_moe_route_csr(*ctx0, *pref_prog, *stream, prefill::PrefillMoeRouteParams{}).has_value(), "prefill 18");
		ctx.expect(prefill::launch_swiglu(*ctx0, *pref_prog, *stream, prefill::PrefillSwigluParams{}).has_value(), "prefill 19");
		ctx.expect(prefill::launch_moe_combine(*ctx0, *pref_prog, *stream, prefill::PrefillMoeCombineParams{}).has_value(), "prefill 20");
		ctx.expect(prefill::launch_lm_head_last(*ctx0, *pref_prog, *stream, prefill::PrefillLmHeadParams{}).has_value(), "prefill 21");

		// Exercise all 8 draft kernels.
		ctx.expect(draft::launch_dflash2_inject(*ctx0, *draft_prog, *stream, draft::Dflash2Params{}).has_value(), "draft 1");
		ctx.expect(draft::launch_dflash2_draft(*ctx0, *draft_prog, *stream, draft::Dflash2Params{}).has_value(), "draft 2");
		ctx.expect(draft::launch_mtp_catchup(*ctx0, *draft_prog, *stream, draft::MtpParams{}).has_value(), "draft 3");
		ctx.expect(draft::launch_mtp_catchup_bf16dense(*ctx0, *draft_prog, *stream, draft::MtpParams{}).has_value(), "draft 4");
		ctx.expect(draft::launch_mtp_draft_tier_a(*ctx0, *draft_prog, *stream, draft::MtpParams{}).has_value(), "draft 5");
		ctx.expect(draft::launch_mtp_draft_tier_b(*ctx0, *draft_prog, *stream, draft::MtpParams{}).has_value(), "draft 6");
		ctx.expect(draft::launch_mtp_draft_tier_a_bf16dense(*ctx0, *draft_prog, *stream, draft::MtpParams{}).has_value(), "draft 7");
		ctx.expect(draft::launch<draft::MtpDraftTierBBf16DenseKernel>(*ctx0, *draft_prog, *stream, draft::MtpParams{}).has_value(), "draft 8");

		auto const launches = fake.launches();
		ctx.expect_eq(launches.size(), std::size_t{36});
		if (launches.size() == 36) {
			ctx.expect_eq(launches[0].entry, "hadal_mega_step_tier_a_bf16kv");
			ctx.expect_eq(launches[0].grid.x, mega::mega_grid_blocks);
			ctx.expect_eq(launches[0].residency, driver::Residency::CoResident);
			ctx.expect_eq(launches[0].parameters.size(), sizeof(mega::MegaParams));
			auto const expected_mega_bytes = std::bit_cast<std::array<std::byte, sizeof(mega::MegaParams)>>(mega_params);
			ctx.expect(std::ranges::equal(launches[0].parameters, expected_mega_bytes), "mega param bytes forwarded intact");
			ctx.expect_eq(launches[6].entry, "hadal_gdn_replay_commit");
			ctx.expect_eq(launches[6].residency, driver::Residency::Ordinary);
			ctx.expect_eq(launches[11].entry, "hadal_prefill_gdn_wy");
			ctx.expect_eq(launches[11].grid.x, prefill::prefill_gdn_wy_grid_blocks);
			ctx.expect_eq(launches[24].entry, "hadal_prefill_moe_route_csr");
			ctx.expect_eq(launches[24].grid.x, std::uint32_t{1});
			ctx.expect_eq(launches[28].entry, "hadal_dflash2_inject_taps");
			ctx.expect_eq(launches[28].grid.x, draft::df2_grid_blocks);
			ctx.expect_eq(launches[35].entry, "hadal_mtp_draft_step_tier_b_bf16dense");
			ctx.expect_eq(launches[35].grid.x, draft::mtp_draft_grid_blocks);
		}
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "36-kernel load/launch clean");
}

auto jit_rejection_and_exhaustive_fault_injection(t::Context& ctx) -> void {
	{
		auto machine = dd::Machine{};
		machine.jit = dd::JitRejects{.status = driver::Status::UnsupportedPtxVersion, .log = "ptx 9.3 unsupported"};
		auto const fake = dd::Fake{std::move(machine)};
		{
			auto ctx0 = driver::Context::retain(fake.driver().cuda, 0);
			if (ctx.expect(ctx0.has_value(), "context retained")) {
				auto const rejected = mega::load(*ctx0);
				if (ctx.expect(!rejected.has_value(), "rejected JIT returns error")) {
					auto const mod = core::alternative<driver::ModuleRejected>(rejected.error().reason);
					ctx.expect(mod.has_value() && mod->status == driver::Status::UnsupportedPtxVersion && mod->log == "ptx 9.3 unsupported",
					           "JIT log preserved");
				}
			}
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "JIT rejection leaks nothing");
	}
	auto const run_once = [](dd::Machine machine) -> std::tuple<bool, bool, std::size_t> {
		auto const fake = dd::Fake{std::move(machine)};
		auto const drv = fake.driver();
		auto ok = false;
		auto total = std::size_t{0};
		{
			auto const cen = driver::census(drv.cuda);
			auto mgmt = cen ? driver::ManagementSession::open(drv.management)
			                : core::Result<driver::ManagementSession, driver::DeviceError>{std::unexpected(cen.error())};
			auto ctx0 = mgmt ? driver::Context::retain(drv.cuda, 0)
			                 : core::Result<driver::Context, driver::DeviceError>{std::unexpected(mgmt.error())};
			auto s0 = ctx0 ? ctx0->create_stream() : core::Result<driver::Stream, driver::DeviceError>{std::unexpected(ctx0.error())};
			auto vmm = s0 ? ctx0->allocate_vmm(vmm_granule) : core::Result<driver::VmmBuffer, driver::DeviceError>{std::unexpected(s0.error())};
			auto slab = vmm ? ctx0->allocate_mapped_slab(4'096, slab_policy)
			                : core::Result<driver::MappedSlab, driver::DeviceError>{std::unexpected(vmm.error())};
			auto prog = slab ? mega::load(*ctx0) : core::Result<mega::MegaProgram, driver::DeviceError>{std::unexpected(slab.error())};
			if (prog) {
				auto const ops = ctx0->copy_htod_vmm(*s0, *vmm, 0, *slab, 0, 128)
				                     .and_then([&] { return ctx0->copy_dtod_vmm(*s0, *vmm, 256, *vmm, 0, 128); })
				                     .and_then([&] { return ctx0->memset_vmm(*s0, *vmm, 512, 0x33U, 128); })
				                     .and_then([&] { return ctx0->copy_dtoh_vmm(*s0, *slab, 0, *vmm, 512, 128); })
				                     .and_then([&] { return mega::launch_gdn_replay_commit(*ctx0, *prog, *s0, mega::GdnCommitParams{}); });
				ok = ops.has_value();
			}
			total = fake.calls();
		}
		return {ok, fake.nothing_live() && fake.violations().empty(), total};
	};
	auto const [base_ok, base_clean, total_calls] = run_once(dd::Machine{});
	if (!ctx.expect(base_ok && base_clean && total_calls > 0, "baseline fault-injection scenario clean")) {
		return;
	}
	for (auto fail_at = std::size_t{0}; fail_at < total_calls; ++fail_at) {
		auto machine = dd::Machine{};
		machine.failing_call = fail_at;
		auto const [ok, clean, ignored] = run_once(std::move(machine));
		std::ignore = ignored;
		ctx.expect(!ok && clean, "every injected failure fails cleanly with zero leaks or violations");
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "driver",
	              {
	                  t::test("error_retry_policy_is_exhaustive", error_retry_policy_is_exhaustive),
	                  t::test("probe_and_management_queries", probe_and_management_queries),
	                  t::test("device_array_transfers_events_and_ring", device_array_transfers_events_and_ring),
	                  t::test("vmm_transfers_roundtrip_overlap_peer_and_memset", vmm_transfers_roundtrip_overlap_peer_and_memset),
	                  t::test("vmm_transfers_refuse_out_of_bounds_and_unmapped_peer", vmm_transfers_refuse_out_of_bounds_and_unmapped_peer),
	                  t::test("qwen4_all_36_kernels_load_and_launch", qwen4_all_36_kernels_load_and_launch),
	                  t::test("jit_rejection_and_exhaustive_fault_injection", jit_rejection_and_exhaustive_fault_injection),
	              });
}
