# SPDX-License-Identifier: AGPL-3.0-only
engine_test(ple SOURCES ple.test.cc LINK engine_ple engine_core engine_exec engine_thread_pool)
engine_death_test(ple.dropped_write_lease_aborts SOURCES dropped_write_lease.death.cc LINK engine_ple)
engine_death_test(ple.dropped_inflight_lease_aborts SOURCES dropped_inflight_lease.death.cc LINK engine_ple)
add_dependencies(engine_test_ple engine_test_ple.dropped_write_lease_aborts engine_test_ple.dropped_inflight_lease_aborts)
