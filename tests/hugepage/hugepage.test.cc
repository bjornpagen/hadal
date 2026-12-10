// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.hugepage;
import engine.testing;

namespace {

namespace t = engine::testing;

using engine::hugepage::AllocationPolicy;
using engine::hugepage::MemoryLock;
using engine::hugepage::NumaPolicy;
using engine::hugepage::page_bytes;
using engine::hugepage::page_bytes_1gib;
using engine::hugepage::page_bytes_for;
using engine::hugepage::PageSize;
using engine::hugepage::Region;

/** A region is the request rounded up to whole pages, page-aligned, zeroed, and writable throughout. */
auto regions_are_whole_zeroed_writable_pages(t::Context& ctx) -> void {
	constexpr auto policy = AllocationPolicy{
	    .page_size = PageSize::Size2MiB,
	    .numa = NumaPolicy::Any,
	    .lock = MemoryLock::None,
	};
	for (auto const bytes : {std::size_t{1}, page_bytes - 1, page_bytes, page_bytes + 1, 3 * page_bytes + 17}) {
		auto region = Region::allocate(bytes, policy);
		if (!ctx.expect(region.has_value(), "Region::allocate succeeds")) {
			return;
		}
		auto const pages = region->bytes();
		auto const expected = (bytes + page_bytes - 1) / page_bytes * page_bytes;
		auto const address = std::bit_cast<std::uintptr_t>(pages.data());
		ctx.expect(region->policy() == policy, "explicit policy preserved");
		ctx.expect_eq(pages.size(), expected);
		ctx.expect_eq(address % 4096, std::uintptr_t{0});
		ctx.expect(std::ranges::all_of(pages, [](std::byte value) { return value == std::byte{0}; }),
		           "fresh region is zeroed");
		auto index = std::uint8_t{0};
		for (auto& value : pages) {
			value = std::byte{index++};
		}
		index = 0;
		ctx.expect(std::ranges::all_of(pages, [&](std::byte value) { return value == std::byte{index++}; }),
		           "region retains written pattern");
	}
}

/** Explicit 1 GiB / NUMA node-0 / LockAll policies round to 1 GiB granules and expose zeroed writable pages. */
auto explicit_policies_round_and_preserve_policy(t::Context& ctx) -> void {
	constexpr auto gib_policy = AllocationPolicy{
	    .page_size = PageSize::Size1GiB,
	    .numa = NumaPolicy::Node0,
	    .lock = MemoryLock::LockAll,
	};
	constexpr auto mib_policy = AllocationPolicy{
	    .page_size = PageSize::Size2MiB,
	    .numa = NumaPolicy::Node0,
	    .lock = MemoryLock::LockAll,
	};
	ctx.expect_eq(page_bytes_for(PageSize::Size2MiB), page_bytes);
	ctx.expect_eq(page_bytes_for(PageSize::Size1GiB), page_bytes_1gib);

	auto small = Region::allocate(4096, mib_policy);
	if (!ctx.expect(small.has_value(), "2 MiB region allocation succeeds")) {
		return;
	}
	ctx.expect(small->policy() == mib_policy, "2 MiB policy preserved");
	ctx.expect_eq(small->bytes().size(), page_bytes);

	auto large = Region::allocate(1, gib_policy);
	if (!ctx.expect(large.has_value(), "1 GiB region allocation succeeds")) {
		return;
	}
	auto const pages = large->bytes();
	auto const address = std::bit_cast<std::uintptr_t>(pages.data());
	ctx.expect(large->policy() == gib_policy, "1 GiB policy preserved");
	ctx.expect_eq(pages.size(), page_bytes_1gib);
	ctx.expect_eq(address % 4096, std::uintptr_t{0});

	// Probe boundary and interior offsets without faulting all 1 GiB of anonymous RSS on the darwin dev host.
	auto const probes = std::array{std::size_t{0}, std::size_t{4096}, page_bytes_1gib / 2, page_bytes_1gib - 1};
	for (auto const offset : probes) {
		ctx.expect_eq(pages[offset], std::byte{0});
		pages[offset] = std::byte{0x5a};
		ctx.expect_eq(pages[offset], std::byte{0x5a});
	}

	auto moved = std::move(*large);
	ctx.expect(large->bytes().empty(), "moved-from region is empty");
	ctx.expect(moved.policy() == gib_policy, "policy preserved across move");
	ctx.expect_eq(moved.bytes().size(), page_bytes_1gib);
}

auto a_moved_region_has_one_owner(t::Context& ctx) -> void {
	constexpr auto policy = AllocationPolicy{
	    .page_size = PageSize::Size2MiB,
	    .numa = NumaPolicy::Any,
	    .lock = MemoryLock::None,
	};
	auto first = Region::allocate(page_bytes, policy);
	if (!ctx.expect(first.has_value(), "first allocation succeeds")) {
		return;
	}
	auto const* const data = first->bytes().data();
	auto second = std::move(*first);
	auto const moved_out = first->bytes().empty();
	auto third = Region::allocate(1, policy);
	if (!ctx.expect(third.has_value(), "third allocation succeeds")) {
		return;
	}
	third = std::move(second);
	ctx.expect(moved_out, "moved-from source is empty");
	ctx.expect(third->bytes().data() == data, "moved destination owns original pages");
	ctx.expect_eq(third->bytes().size(), page_bytes);
}

auto exhaustion_is_transient_and_refusal_permanent(t::Context& ctx) -> void {
	using engine::hugepage::Failure;
	using engine::hugepage::HugepageError;
	ctx.expect_eq(HugepageError{.failure = Failure::Exhausted}.retry(), engine::core::Retry::Transient);
	ctx.expect_eq(HugepageError{.failure = Failure::Refused}.retry(), engine::core::Retry::Permanent);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "hugepage",
	              {
	                  t::test("regions_are_whole_zeroed_writable_pages", regions_are_whole_zeroed_writable_pages),
	                  t::test("explicit_policies_round_and_preserve_policy", explicit_policies_round_and_preserve_policy),
	                  t::test("moved_region_has_one_owner", a_moved_region_has_one_owner),
	                  t::test("exhaustion_is_transient_and_refusal_permanent", exhaustion_is_transient_and_refusal_permanent),
	              });
}
