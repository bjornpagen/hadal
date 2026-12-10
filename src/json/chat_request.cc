// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:chat_request;

import std;
import engine.core;
import :text;
import :request;

/**
 * The OpenAI Chat Completions create request (`POST /v1/chat/completions`) as the engine accepts it: every member
 * the server implements, strongly typed, so unknown or unserved options are refused once at the boundary.
 */
namespace engine::json {

/**
 * Maximum stop sequences allowed on a single Chat Completions request.
 * @limitKind published
 * @owner src/json/chat_request.cc
 * @unit stop sequences
 * @scope `stop` array on `POST /v1/chat/completions`
 * @constraint at most 4 stop sequences
 * @source OpenAI Chat Completions API specification / openai-python v3.59.0 (`CompletionCreateParams.stop`)
 * @quote "Up to 4 sequences where the API will stop generating further tokens."
 * @verified 2026-12-09
 */
export inline constexpr std::size_t max_stop_sequences = 4;

/** Whether a Chat Completions SSE stream ends with a final usage chunk before `[DONE]`. */
export enum class IncludeUsage : std::uint8_t {
	No,
	Yes,
};

/** Which token-budget member a Chat Completions request set, so a refusal names the member the client sent. */
export enum class TokenLimitField : std::uint8_t {
	MaxCompletionTokens,
	MaxTokens,
};

/** A past assistant tool call inside a Chat Completions message. */
export struct ChatToolCall {
	std::string id;
	std::string name;
	JsonText arguments;

	[[nodiscard]] auto operator==(ChatToolCall const&) const -> bool = default;
};

/** A system or developer message. */
export struct ChatSystemMessage {
	Role role;
	std::string text;

	[[nodiscard]] auto operator==(ChatSystemMessage const&) const -> bool = default;
};

export struct ChatUserMessage {
	std::string text;

	[[nodiscard]] auto operator==(ChatUserMessage const&) const -> bool = default;
};

export struct ChatAssistantMessage {
	std::string reasoning;
	std::string content;
	std::vector<ChatToolCall> tool_calls;

	[[nodiscard]] auto operator==(ChatAssistantMessage const&) const -> bool = default;
};

export struct ChatToolMessage {
	std::string tool_call_id;
	std::string content;

	[[nodiscard]] auto operator==(ChatToolMessage const&) const -> bool = default;
};

export using ChatMessage = std::variant<ChatSystemMessage, ChatUserMessage, ChatAssistantMessage, ChatToolMessage>;

/** `POST /v1/chat/completions`. */
export struct ChatCompletionRequest {
	std::optional<std::string> model;
	std::vector<ChatMessage> messages;
	std::vector<Tool> tools;
	ToolChoice tool_choice;
	TextFormat format;
	Effort effort;
	std::optional<std::int64_t> max_completion_tokens;
	TokenLimitField limit_field;
	std::optional<double> temperature;
	std::optional<double> top_p;
	std::optional<std::int64_t> seed;
	std::vector<std::string> stop;
	Delivery delivery;
	IncludeUsage include_usage;

	[[nodiscard]] auto operator==(ChatCompletionRequest const&) const -> bool = default;
};

}
