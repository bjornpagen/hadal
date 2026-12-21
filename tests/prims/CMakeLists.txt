# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_prims_test_support)
target_sources(engine_prims_test_support PUBLIC FILE_SET CXX_MODULES FILES support.cc)
target_link_libraries(engine_prims_test_support PUBLIC engine_language_profile engine_prims engine_testing)

engine_test(prims.budget SOURCES budget.test.cc LINK engine_prims)
engine_test(prims.tile SOURCES tile.test.cc LINK engine_prims engine_prims_test_support)
engine_test(prims.numeric SOURCES numeric.test.cc LINK engine_prims engine_prims_test_support)
engine_test(prims.fragment SOURCES fragment.test.cc LINK engine_prims engine_prims_test_support)
engine_test(prims.stage_ring SOURCES stage_ring.test.cc LINK engine_prims)
engine_test(prims.nvfp4 SOURCES nvfp4.test.cc LINK engine_prims engine_prims_test_support)
engine_test(prims.fp8_e4m3 SOURCES fp8_e4m3.test.cc LINK engine_prims engine_prims_test_support)
engine_test(prims.int8_tile SOURCES int8_tile.test.cc LINK engine_prims engine_prims_test_support)
engine_test(prims.sfu SOURCES sfu.test.cc LINK engine_prims)
engine_test(prims.rope SOURCES rope.test.cc LINK engine_prims)

# The transcendentals are proven over all 2^32 inputs: one executable, 16 striped ctest shards per function so every
# shard gets the same exponent mix and runs in parallel.
add_executable(engine_test_prims.transcendental transcendental.test.cc)
target_link_libraries(engine_test_prims.transcendental PRIVATE engine_testing engine_language_profile engine_core engine_prims)
foreach(function IN ITEMS exp log rsqrt sigmoid silu softplus)
	foreach(shard RANGE 15)
		add_test(NAME prims.transcendental.${function}.${shard} COMMAND engine_test_prims.transcendental ${function} ${shard})
		set_tests_properties(prims.transcendental.${function}.${shard} PROPERTIES TIMEOUT 120)
	endforeach()
endforeach()

# The ptx gate rejects each occupancy/budget violation it exists to catch: a test passes only when the gate fails with
# that finding.
foreach(fixture IN ITEMS unbounded undeclared mismatched)
	add_test(NAME prims.ptx_gate.rejects_${fixture}
		COMMAND "${CMAKE_COMMAND}" -DPTX=${CMAKE_CURRENT_SOURCE_DIR}/gate/${fixture}.ptx -DSTAMP=${CMAKE_CURRENT_BINARY_DIR}/${fixture}.stamp
			-P "${PROJECT_SOURCE_DIR}/cmake/ptx_gate.cmake"
	)
endforeach()
set_tests_properties(prims.ptx_gate.rejects_unbounded PROPERTIES PASS_REGULAR_EXPRESSION "states no occupancy")
set_tests_properties(prims.ptx_gate.rejects_undeclared PROPERTIES PASS_REGULAR_EXPRESSION "emits no budget record")
set_tests_properties(prims.ptx_gate.rejects_mismatched PROPERTIES PASS_REGULAR_EXPRESSION "launches with 32 threads and 1 block\\(s\\) per SM, but its budget says 64 and 1")
add_test(NAME prims.ptx_gate.assembler_reports
	COMMAND "${CMAKE_COMMAND}" "-DOUT=${CMAKE_CURRENT_BINARY_DIR}/reports" -P "${CMAKE_CURRENT_SOURCE_DIR}/gate/reports.cmake")

# Aggregate target building every prims device PTX image and every prims host test executable.
add_custom_target(prims DEPENDS
	engine_ptx_prims_check
	engine_ptx_prims_qwen4
	engine_test_prims.budget
	engine_test_prims.tile
	engine_test_prims.numeric
	engine_test_prims.fragment
	engine_test_prims.stage_ring
	engine_test_prims.nvfp4
	engine_test_prims.fp8_e4m3
	engine_test_prims.int8_tile
	engine_test_prims.sfu
	engine_test_prims.rope
	engine_test_prims.transcendental
)
