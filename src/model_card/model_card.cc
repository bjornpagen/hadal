// SPDX-License-Identifier: AGPL-3.0-only
export module engine.model_card;

import std;

namespace engine::model_card {

// A prompt-protocol change requires rebaking even when no weight tensor has changed.
export inline constexpr std::string_view model_id = "Qwen4-35B-A3B";
export inline constexpr std::string_view chat_revision = "qwen4-chat/1";

}
