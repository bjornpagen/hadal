// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.driver;
import engine.driver_double;
import engine.hugepage;
import engine.testing;

namespace driver = engine::driver;
namespace fake_driver = engine::driver_double;
namespace hugepage = engine::hugepage;

namespace {

namespace t = engine::testing;

static_assert(driver::PinnedBytes<driver::MappedSlab>, "MappedSlab satisfies PinnedBytes for async copies");

constexpr std::size_t vmm_granule = std::size_t{2} << 20U;

auto stack_size_limit_zero_configures_both_cards(t::Context& ctx) -> void {
	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		auto ctx1 = driver::Context::retain(api, 1);
		if (!ctx.expect(ctx0.has_value() && ctx1.has_value(), "both card contexts retained")) {
			return;
		}
		auto const set0 = ctx0->set_stack_size_limit(0);
		auto const set1 = ctx1->set_stack_size_limit(0);
		ctx.expect(set0.has_value(), "card 0 stack size limit set");
		ctx.expect(set1.has_value(), "card 1 stack size limit set");
		ctx.expect_eq(fake.limit(0, driver::Limit::StackSize), std::optional<std::size_t>{0});
		ctx.expect_eq(fake.limit(1, driver::Limit::StackSize), std::optional<std::size_t>{0});
	}
	ctx.expect(fake.nothing_live(), "no leaked driver resources");
	ctx.expect(fake.violations().empty(), "no fake driver violations");
}

auto local_vmm_buffer_lifecycle_and_moves(t::Context& ctx) -> void {
	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		if (!ctx.expect(ctx0.has_value(), "card 0 context retained")) {
			return;
		}
		{
			auto first = ctx0->allocate_vmm(1);
			auto second = ctx0->allocate_vmm(2 * vmm_granule + 17);
			if (!ctx.expect(first.has_value() && second.has_value(), "local VMM allocations succeed")) {
				return;
			}
			auto const first_addr = first->address();
			auto const second_addr = second->address();
			ctx.expect_ne(first_addr, std::uint64_t{0});
			ctx.expect_eq(first_addr % vmm_granule, std::uint64_t{0});
			ctx.expect_eq(first->bytes(), vmm_granule);
			ctx.expect_eq(first->ordinal(), 0);
			ctx.expect(!first->peer().has_value(), "local VMM has no peer");

			ctx.expect_ne(second_addr, std::uint64_t{0});
			ctx.expect_eq(second_addr % vmm_granule, std::uint64_t{0});
			ctx.expect_eq(second->bytes(), 3 * vmm_granule);

			ctx.expect_eq(fake.vmm_access(first_addr, 0), std::optional{driver::MemAccessFlags::ReadWrite});
			ctx.expect(!fake.vmm_access(first_addr, 1).has_value(), "local VMM grants no peer access");
			ctx.expect_eq(fake.live(fake_driver::Kind::VmmAllocation), std::size_t{2});
			ctx.expect_eq(fake.live(fake_driver::Kind::VmmAddressRange), std::size_t{2});
			ctx.expect_eq(fake.live(fake_driver::Kind::VmmMapping), std::size_t{2});

			auto moved = std::move(*first);
			ctx.expect_eq(first->address(), std::uint64_t{0});
			ctx.expect_eq(first->bytes(), std::size_t{0});
			ctx.expect_eq(moved.address(), first_addr);
			ctx.expect_eq(moved.bytes(), vmm_granule);

			*second = std::move(moved);
			ctx.expect_eq(second->address(), first_addr);
			ctx.expect_eq(second->bytes(), vmm_granule);
		}
		ctx.expect_eq(fake.live(fake_driver::Kind::VmmAllocation), std::size_t{0});
		ctx.expect_eq(fake.live(fake_driver::Kind::VmmAddressRange), std::size_t{0});
		ctx.expect_eq(fake.live(fake_driver::Kind::VmmMapping), std::size_t{0});
	}
	ctx.expect(fake.nothing_live(), "no leaked driver resources");
	ctx.expect(fake.violations().empty(), "no fake driver violations");
}

auto peer_vmm_window_grants_both_cards_and_refuses_unreachable_peer(t::Context& ctx) -> void {
	{
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		auto const api = fake.driver().cuda;
		{
			auto ctx0 = driver::Context::retain(api, 0);
			auto ctx1 = driver::Context::retain(api, 1);
			if (!ctx.expect(ctx0.has_value() && ctx1.has_value(), "both card contexts retained")) {
				return;
			}
			auto window = ctx0->allocate_vmm(3 * vmm_granule + 17, *ctx1);
			if (!ctx.expect(window.has_value(), "peer VMM window allocated")) {
				return;
			}
			auto const addr = window->address();
			ctx.expect_ne(addr, std::uint64_t{0});
			ctx.expect_eq(addr % vmm_granule, std::uint64_t{0});
			ctx.expect_eq(window->bytes(), 4 * vmm_granule);
			ctx.expect_eq(window->ordinal(), 0);
			ctx.expect_eq(window->peer(), std::optional<driver::CUdevice>{1});
			ctx.expect_eq(fake.vmm_access(addr, 0), std::optional{driver::MemAccessFlags::ReadWrite});
			ctx.expect_eq(fake.vmm_access(addr, 1), std::optional{driver::MemAccessFlags::ReadWrite});
		}
		ctx.expect(fake.nothing_live(), "peer window cleaned up");
		ctx.expect(fake.violations().empty(), "no fake driver violations");
	}
	{
		auto machine = fake_driver::Machine{};
		machine.cards[1].reaches_peer = false;
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto const api = fake.driver().cuda;
		{
			auto ctx0 = driver::Context::retain(api, 0);
			auto ctx1 = driver::Context::retain(api, 1);
			if (!ctx.expect(ctx0.has_value() && ctx1.has_value(), "both card contexts retained")) {
				return;
			}
			auto const refused = ctx0->allocate_vmm(vmm_granule, *ctx1);
			if (ctx.expect(!refused.has_value(), "unreachable peer refused")) {
				auto const failure = engine::core::alternative<driver::Failure>(refused.error().reason);
				ctx.expect(failure.has_value(), "failure carries driver::Failure");
				if (failure) {
					ctx.expect_eq(failure->status, driver::Status::PeerAccessUnsupported);
					ctx.expect_eq(failure->retry(), engine::core::Retry::Permanent);
				}
			}
		}
		ctx.expect(fake.nothing_live(), "refused peer allocation leaks nothing");
		ctx.expect(fake.violations().empty(), "no fake driver violations");
	}
}

auto vmm_oom_is_transient_without_leaks(t::Context& ctx) -> void {
	auto machine = fake_driver::Machine{};
	machine.cards[0].memory_bytes = 4 * vmm_granule;
	auto const fake = fake_driver::Fake{std::move(machine)};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		if (!ctx.expect(ctx0.has_value(), "card 0 context retained")) {
			return;
		}
		auto const oom = ctx0->allocate_vmm(5 * vmm_granule);
		if (ctx.expect(!oom.has_value(), "oversized VMM allocation fails with OOM")) {
			auto const failure = engine::core::alternative<driver::Failure>(oom.error().reason);
			ctx.expect(failure.has_value(), "OOM carries driver::Failure");
			if (failure) {
				ctx.expect_eq(failure->status, driver::Status::OutOfMemory);
			}
			ctx.expect_eq(oom.error().retry(), engine::core::Retry::Transient);
		}
	}
	ctx.expect(fake.nothing_live(), "OOM leaks nothing");
	ctx.expect(fake.violations().empty(), "no fake driver violations");
}

auto mapped_slab_lifecycle_and_policies(t::Context& ctx) -> void {
	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	auto const api = fake.driver().cuda;
	{
		auto ctx0 = driver::Context::retain(api, 0);
		if (!ctx.expect(ctx0.has_value(), "card 0 context retained")) {
			return;
		}
		constexpr auto mib_policy = hugepage::AllocationPolicy{
		    .page_size = hugepage::PageSize::Size2MiB,
		    .numa = hugepage::NumaPolicy::Node0,
		    .lock = hugepage::MemoryLock::LockAll,
		};
		constexpr auto gib_policy = hugepage::AllocationPolicy{
		    .page_size = hugepage::PageSize::Size1GiB,
		    .numa = hugepage::NumaPolicy::Node0,
		    .lock = hugepage::MemoryLock::LockAll,
		};
		{
			auto slab = ctx0->allocate_mapped_slab(65536, mib_policy);
			if (!ctx.expect(slab.has_value(), "2 MiB mapped slab allocated")) {
				return;
			}
			ctx.expect_eq(slab->host().size(), std::size_t{65536});
			ctx.expect_eq(slab->pinned().size(), std::size_t{65536});
			ctx.expect_eq(slab->mapped_bytes(), hugepage::page_bytes);
			ctx.expect_ne(slab->device_address(), std::uint64_t{0});
			ctx.expect(slab->policy() == mib_policy, "2 MiB policy preserved");
			ctx.expect_eq(fake.live(fake_driver::Kind::HostMemory), std::size_t{1});
			slab->host()[0] = std::byte{0x42};
			slab->host()[65535] = std::byte{0x7f};
			auto moved = std::move(*slab);
			ctx.expect(slab->host().empty(), "moved-from slab host is empty");
			ctx.expect_eq(slab->device_address(), std::uint64_t{0});
			ctx.expect_eq(moved.host().size(), std::size_t{65536});
			ctx.expect_eq(moved.host()[0], std::byte{0x42});
			ctx.expect_eq(moved.host()[65535], std::byte{0x7f});

			auto big = ctx0->allocate_mapped_slab(4096, gib_policy);
			if (!ctx.expect(big.has_value(), "1 GiB mapped slab allocated")) {
				return;
			}
			ctx.expect_eq(big->host().size(), std::size_t{4096});
			ctx.expect_eq(big->mapped_bytes(), hugepage::page_bytes_1gib);
			ctx.expect_ne(big->device_address(), std::uint64_t{0});
			ctx.expect(big->policy() == gib_policy, "1 GiB policy preserved");
			ctx.expect_eq(fake.live(fake_driver::Kind::HostMemory), std::size_t{2});

			auto array = ctx0->allocate_mapped<std::uint64_t, 64>(mib_policy);
			if (!ctx.expect(array.has_value(), "mapped array allocated with explicit policy")) {
				return;
			}
			ctx.expect_eq(array->host().size(), std::size_t{64});
			ctx.expect_ne(array->device_address(), std::uint64_t{0});
			ctx.expect_eq(fake.live(fake_driver::Kind::HostMemory), std::size_t{3});
		}
		ctx.expect_eq(fake.live(fake_driver::Kind::HostMemory), std::size_t{0});
	}
	ctx.expect(fake.nothing_live(), "no leaked driver resources");
	ctx.expect(fake.violations().empty(), "no fake driver violations");
}

/** Exhaustive fault-injection search: every failing driver call during VMM, slab, and stack-limit setup leaves zero leaks. */
auto every_injected_failure_cleans_up_without_leaks(t::Context& ctx) -> void {
	auto const run_scenario = [](fake_driver::Machine machine) -> std::tuple<bool, bool, std::size_t> {
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto const api = fake.driver().cuda;
		auto succeeded = false;
		auto setup_calls = std::size_t{0};
		{
			auto ctx0 = driver::Context::retain(api, 0);
			auto ctx1 = ctx0 ? driver::Context::retain(api, 1)
			                 : engine::core::Result<driver::Context, driver::DeviceError>{std::unexpected(ctx0.error())};
			if (ctx0 && ctx1) {
				auto const limit = ctx0->set_stack_size_limit(0);
				auto const local = limit ? ctx0->allocate_vmm(vmm_granule)
				                         : engine::core::Result<driver::VmmBuffer, driver::DeviceError>{std::unexpected(limit.error())};
				auto const peer = local ? ctx0->allocate_vmm(vmm_granule, *ctx1)
				                        : engine::core::Result<driver::VmmBuffer, driver::DeviceError>{std::unexpected(local.error())};
				constexpr auto policy = hugepage::AllocationPolicy{
				    .page_size = hugepage::PageSize::Size2MiB,
				    .numa = hugepage::NumaPolicy::Node0,
				    .lock = hugepage::MemoryLock::LockAll,
				};
				auto const slab = peer ? ctx0->allocate_mapped_slab(4096, policy)
				                       : engine::core::Result<driver::MappedSlab, driver::DeviceError>{std::unexpected(peer.error())};
				succeeded = slab.has_value();
				setup_calls = fake.calls();
			}
		}
		auto const clean = fake.nothing_live() && fake.violations().empty();
		return {succeeded, clean, setup_calls};
	};

	auto const [baseline_ok, baseline_clean, setup_calls] = run_scenario(fake_driver::Machine{});
	if (!ctx.expect(baseline_ok && baseline_clean, "baseline scenario succeeds cleanly") ||
	    !ctx.expect_gt(setup_calls, std::size_t{0})) {
		return;
	}

	for (auto fail_at = std::size_t{0}; fail_at < setup_calls; ++fail_at) {
		auto machine = fake_driver::Machine{};
		machine.failing_call = fail_at;
		auto const [succeeded, clean, ignored_calls] = run_scenario(std::move(machine));
		std::ignore = ignored_calls;
		ctx.expect(!succeeded, "injected failure fails scenario");
		ctx.expect(clean, "injected failure leaves zero leaks or violations");
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "hugepage.vmm",
	              {
	                  t::test("stack_size_limit_zero_configures_both_cards", stack_size_limit_zero_configures_both_cards),
	                  t::test("local_vmm_buffer_lifecycle_and_moves", local_vmm_buffer_lifecycle_and_moves),
	                  t::test("peer_vmm_window_grants_both_cards_and_refuses_unreachable_peer",
	                          peer_vmm_window_grants_both_cards_and_refuses_unreachable_peer),
	                  t::test("vmm_oom_is_transient_without_leaks", vmm_oom_is_transient_without_leaks),
	                  t::test("mapped_slab_lifecycle_and_policies", mapped_slab_lifecycle_and_policies),
	                  t::test("every_injected_failure_cleans_up_without_leaks", every_injected_failure_cleans_up_without_leaks),
	              });
}
