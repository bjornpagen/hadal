// SPDX-License-Identifier: AGPL-3.0-only
module;
#include "qwen4_score/layout.h"
export module engine.qwen4_score;

import std;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_score {

export using device::qwen4_score::Params;
constexpr char text[] = {
#embed "qwen4_score.ptx" suffix(, '\0')
};
inline constexpr ptx::Image image = ptx::image(text);
static_assert(image.header == ptx::abi.header);
constexpr auto grid = driver::grid_1d(static_cast<std::uint32_t>(device::prims::sm86.sms * device::qwen4_score::budget.blocks_per_sm));
export using Logits = driver::KernelSpec<&image, "hadal_student_logits", grid, driver::Residency::Ordinary, Params>;
static_assert(driver::same_budget(Logits::budget, device::qwen4_score::budget));
export using Program = driver::Program<Logits>;

}
