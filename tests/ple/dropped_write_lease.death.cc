// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.ple;

// Dropping an un-transitioned WriteLease leaks a staging slot; the destructor must abort immediately.
auto main() -> int {
	auto ring = engine::ple::StagingRing<2>{4096};
	auto const lease = ring.acquire_write();
	return lease ? static_cast<int>(lease->slot()) : 1;
}
