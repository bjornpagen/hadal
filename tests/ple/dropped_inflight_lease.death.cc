// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.ple;

// Dropping an uncompleted InFlightLease would orphan a live DMA slot; the destructor must abort immediately.
auto main() -> int {
	auto ring = engine::ple::StagingRing<2>{4096};
	auto lease = ring.acquire_write();
	if (!lease) { return 1; }
	auto const dma = ring.commit_for_dma(std::move(*lease), 256);
	return static_cast<int>(dma.bytes());
}
