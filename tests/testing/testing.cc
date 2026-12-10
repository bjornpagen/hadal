// SPDX-License-Identifier: AGPL-3.0-only
export module engine.testing;

import std;
import engine.gtest;

namespace engine::testing {

export using gtest::Context;
export using gtest::init;
export using gtest::record_failure;
export using gtest::run;
export using gtest::Suite;
export using gtest::Test;
export using gtest::test;

/**
 * The generator every property test draws from. A fixed seed makes a failure a replayable input; tests that want
 * breadth run several seeds, each named in the case.
 */
export [[nodiscard]] auto generator(std::uint64_t seed) -> std::mt19937_64 {
	return std::mt19937_64{seed};
}

}
