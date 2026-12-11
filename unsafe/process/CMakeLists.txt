# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_process)

# The platform seams: descriptor hygiene on spawn and event-driven child exit waiting, which darwin and linux spell
# differently. Each pair defines one partition (`engine.process:spawn` and `engine.process:wait`) with the same surface.
if(ENGINE_PLATFORM STREQUAL "darwin")
	set(spawn_backend spawn.darwin.cc)
	set(wait_backend wait.darwin.cc)
else()
	set(spawn_backend spawn.linux.cc)
	set(wait_backend wait.linux.cc)
endif()

target_sources(engine_process PUBLIC FILE_SET CXX_MODULES FILES process.cc error.cc reap.cc ${spawn_backend} ${wait_backend} child.cc output.cc)
target_link_libraries(engine_process PUBLIC engine_language_profile engine_core engine_posix)
