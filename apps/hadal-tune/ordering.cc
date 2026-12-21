// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:ordering;

import std;
import engine.core;
import engine.driver;
import engine.hugepage;
import engine.model;
import engine.qwen4_prefill;
import :bar0;
import :check;

namespace engine::tune_app {

using Injection = qwen4_prefill::PrefillHcPostInjectKernel;
constexpr auto rows = qwen4_prefill::prefill_grid_blocks;
constexpr auto pairs = model::hidden / 2;
constexpr auto inbox = rows * pairs;
constexpr auto lanes = inbox * 2;
constexpr auto gates = lanes + inbox * model::hc_count;
constexpr auto flags = gates + rows * model::hc_count;
using Staging = driver::MappedArray<std::uint32_t, flags + rows>;
static_assert(Staging::bytes <= hugepage::page_bytes);

// Integer-valued BF16 pairs and their sums are exact. Only the peer knows its contribution at publication.
[[nodiscard]] auto contribution(std::size_t i, int rank, std::uint32_t generation) -> float {
	return static_cast<float>(1UZ + (i * (rank == 0 ? 3UZ : 7UZ)) % 31UZ + (rank == 0 ? 8UZ : 32UZ) * generation);
}

[[nodiscard]] auto packed(float value) -> std::uint32_t {
	auto const bits = std::bit_cast<std::uint32_t>(value);
	return bits | (bits >> 16U);
}

struct ProbeRank {
	driver::Program<Injection> program;
	driver::Stream stream;
	driver::Event done;
	driver::VmmBuffer device;
	Staging host;

	// A live cooperative kernel may still own the peer's memory. Never unwind those allocations mid-flight.
	static auto require_completion(auto const& result) -> void {
		if (!result) {
			std::println("Cannot safely release peer buffers: {}", describe_device_error(result.error()));
			std::ignore = std::fflush(nullptr);
			std::terminate();
		}
	}

	auto drain() const -> void {
		require_completion(done.record(stream));
		require_completion(done.wait_until(std::chrono::steady_clock::time_point::max()));
	}

	[[nodiscard]] auto prepare(driver::Context const& ctx, std::uint32_t generation) -> core::Result<void, driver::DeviceError> {
		auto const data = host.host();
		for (auto i = 0UZ; i < inbox; ++i) { data[i] = packed(contribution(i, ctx.ordinal(), generation)); }
		std::ranges::fill(data.subspan(inbox, gates - inbox), 0U);
		std::ranges::fill(data.subspan(gates, flags - gates), std::bit_cast<std::uint32_t>(1.0F));
		std::ranges::fill(data.subspan(flags), 0U);
		// Initial flags are zero. Later exchanges must distinguish fresh publications from the previous generation.
		auto const bytes = generation == 1U ? Staging::bytes : flags * sizeof(std::uint32_t);
		auto sent = ctx.copy_htod_vmm(stream, device, 0, host, 0, bytes);
		if (sent) { drain(); }
		return sent;
	}

	[[nodiscard]] auto launch(driver::Context const& ctx, ProbeRank const& peer, std::uint32_t generation) const
	    -> core::Result<void, driver::DeviceError> {
		auto p = qwen4_prefill::PrefillHcInjectParams{};
		auto const bind = []<class Field>(Field& field, ProbeRank const& rank, std::size_t offset) {
			field = std::bit_cast<Field>(rank.device.address() + offset * sizeof(std::uint32_t));
		};
		p.chunk_tokens = rows;
		p.nvlink_generation = generation;
		bind(p.local_out, *this, 0);
		bind(p.local_peer_rx, *this, inbox);
		bind(p.peer_out_dst, peer, inbox);
		bind(p.hc_streams, *this, lanes);
		bind(p.hc_inj, *this, gates);
		bind(p.local_flags, *this, flags);
		bind(p.peer_flags, peer, flags);
		return ctx.launch<Injection>(program, stream, p);
	}

	[[nodiscard]] auto verify(driver::Context const& ctx, std::uint32_t generation) -> std::optional<std::string> {
		auto const received = ctx.copy_dtoh_vmm(stream, host, 0, device, 0, Staging::bytes);
		if (!received) { return describe_device_error(received.error()); }
		drain();
		auto const data = host.host();
		for (auto i = 0UZ; i < inbox; ++i) {
			auto const expected = packed(contribution(i, 0, generation) + contribution(i, 1, generation));
			for (auto lane = 0UZ; lane < model::hc_count; ++lane) {
				auto const index = lanes + (i / pairs * model::hc_count + lane) * pairs + i % pairs;
				if (data[index] != expected || data[flags + i / pairs] != generation) {
					return std::format("GPU {} peer ordering mismatch at generation {}, pair {}, lane {}", ctx.ordinal(), generation, i, lane);
				}
			}
		}
		return std::nullopt;
	}
};

[[nodiscard]] auto make_rank(driver::Context const& ctx, driver::Context const& peer, hugepage::AllocationPolicy policy)
    -> core::Result<ProbeRank, driver::DeviceError> {
	auto program = ctx.load<driver::Program<Injection>>();
	if (!program) { return std::unexpected(program.error()); }
	auto stream = ctx.create_stream();
	if (!stream) { return std::unexpected(stream.error()); }
	auto done = ctx.create_event();
	if (!done) { return std::unexpected(done.error()); }
	auto device = ctx.allocate_vmm(Staging::bytes, peer);
	if (!device) { return std::unexpected(device.error()); }
	auto host = ctx.allocate_mapped<std::uint32_t, flags + rows>(policy);
	if (!host) { return std::unexpected(host.error()); }
	return ProbeRank{.program = std::move(*program), .stream = std::move(*stream), .done = std::move(*done),
	                 .device = std::move(*device), .host = std::move(*host)};
}

[[nodiscard]] auto ordered_peer(driver::Context const& a, driver::Context const& b, hugepage::AllocationPolicy policy) -> PeerReport {
	auto const fail = [](std::string msg) { return PeerReport{.status = CheckStatus::Fail, .summary = std::move(msg)}; };
	auto x = make_rank(a, b, policy);
	if (!x) { return fail(describe_device_error(x.error())); }
	auto y = make_rank(b, a, policy);
	if (!y) { return fail(describe_device_error(y.error())); }
	for (auto const generation : {1U, 2U}) {
		if (auto r = x->prepare(a, generation); !r) { return fail(describe_device_error(r.error())); }
		if (auto r = y->prepare(b, generation); !r) { return fail(describe_device_error(r.error())); }
		// Neither rank can finish until both have launched.
		if (auto r = x->launch(a, *y, generation); !r) { return fail(describe_device_error(r.error())); }
		ProbeRank::require_completion(y->launch(b, *x, generation));
		x->drain();
		y->drain();
		if (auto e = x->verify(a, generation)) { return fail(*e); }
		if (auto e = y->verify(b, generation)) { return fail(*e); }
	}
	return {.status = CheckStatus::Pass, .summary = "Verified peer publication and consumption across two prefill generations"};
}

export [[nodiscard]] auto probe_peer(core::Result<driver::Driver, driver::DeviceError> const& loaded,
                                     hugepage::AllocationPolicy policy) -> PeerReport {
	return probe_peer_with(loaded, policy, ordered_peer);
}

}
