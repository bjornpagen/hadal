# SPDX-License-Identifier: AGPL-3.0-only
include(FetchContent)

# GoogleTest v1.18.0, pinned by the SHA-256 of the tagged commit's source archive. Only its amalgamated
# `googletest/src/gtest-all.cc` is built; SOURCE_SUBDIR names a directory without a CMakeLists.txt so none of
# GoogleTest's own build (options, install rules, gmock, tests) enters the graph.
FetchContent_Declare(googletest
	URL https://github.com/google/googletest/archive/063de7e9578f82b369302001269680b4b1553359.tar.gz
	URL_HASH SHA256=623fe05d283020f37a579a8985ba338091ac7229da62b5591ff40acdf05b95e2
	SOURCE_SUBDIR googletest/engine-none
)
FetchContent_MakeAvailable(googletest)

find_package(Threads REQUIRED)

# Vendor code: the module-ABI flags every unit shares, none of the dialect's warnings, no lint.
add_library(engine_gtest_vendor STATIC "${googletest_SOURCE_DIR}/googletest/src/gtest-all.cc")
target_include_directories(engine_gtest_vendor SYSTEM PUBLIC "${googletest_SOURCE_DIR}/googletest/include")
target_include_directories(engine_gtest_vendor SYSTEM PRIVATE "${googletest_SOURCE_DIR}/googletest")
target_compile_definitions(engine_gtest_vendor PUBLIC GTEST_HAS_EXCEPTIONS=0 GTEST_HAS_RTTI=0)
target_link_libraries(engine_gtest_vendor PUBLIC Threads::Threads)
set_target_properties(engine_gtest_vendor PROPERTIES CXX_CLANG_TIDY "")

add_library(engine_gtest)
target_sources(engine_gtest
	PUBLIC FILE_SET CXX_MODULES FILES gtest.cc
	PRIVATE bridge.cc
)
target_link_libraries(engine_gtest PUBLIC engine_language_profile engine_core PRIVATE engine_gtest_vendor)
