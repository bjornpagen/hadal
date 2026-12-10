// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:chat_response;

import std;
import engine.core;
import :write;
import :response;

/**
 * OpenAI Chat Completions wire responses: whole `chat.completion` documents and streamed `chat.completion.chunk`
 * SSE payloads (including `reasoning_content` and incremental `tool_calls` deltas), plus the `[DONE]` sentinel.
 */
namespace engine::json {

/** The SSE sentinel data line that terminates a Chat Completions stream. */
export inline constexpr std::string_view chat_stream_done = "[DONE]";

export enum class FinishReason : std::uint8_t {
	Stop,
	Length,
	ToolCalls,
};

[[nodiscard]] constexpr auto spelling(FinishReason reason) -> std::string_view {
	switch (reason) {
	case FinishReason::Stop:
		return "stop";
	case FinishReason::Length:
		return "length";
	case FinishReason::ToolCalls:
		return "tool_calls";
	}
	std::unreachable();
}

export struct ChatCompletionToolCall {
	std::string id;
	std::string name;
	std::string arguments;

	[[nodiscard]] auto operator==(ChatCompletionToolCall const&) const -> bool = default;
};

/** A whole `chat.completion` response object. */
export struct ChatCompletion {
	std::string id;
	/** Unix seconds. */
	std::int64_t created;
	std::string model;
	std::optional<std::string> reasoning_content;
	std::optional<std::string> content;
	std::vector<ChatCompletionToolCall> tool_calls;
	FinishReason finish_reason;
	Usage usage;

	[[nodiscard]] auto operator==(ChatCompletion const&) const -> bool = default;
};

template<Sink O>
auto put_chat_usage(Members<O>& members, Usage const& usage) -> void {
	core::invariant(usage.cached_tokens <= usage.input_tokens && usage.reasoning_tokens <= usage.output_tokens);
	core::invariant(usage.output_tokens <= std::numeric_limits<std::uint64_t>::max() - usage.input_tokens);
	members.object("usage", [&usage](Members<O>& inner) {
		inner.integer("prompt_tokens", usage.input_tokens);
		inner.integer("completion_tokens", usage.output_tokens);
		inner.integer("total_tokens", usage.input_tokens + usage.output_tokens);
		inner.object("prompt_tokens_details", [&usage](Members<O>& details) {
			details.integer("cached_tokens", usage.cached_tokens);
		});
		inner.object("completion_tokens_details", [&usage](Members<O>& details) {
			details.integer("reasoning_tokens", usage.reasoning_tokens);
		});
	});
}

template<Sink O>
auto put_chat_completion(Members<O>& members, ChatCompletion const& completion) -> void {
	members.string("id", completion.id);
	members.string("object", "chat.completion");
	members.integer("created", completion.created);
	members.string("model", completion.model);
	members.array("choices", [&completion](Elements<O>& choices) {
		choices.object([&completion](Members<O>& choice) {
			choice.integer("index", 0);
			choice.object("message", [&completion](Members<O>& message) {
				message.string("role", "assistant");
				if (completion.content) {
					message.string("content", *completion.content);
				} else {
					message.null("content");
				}
				if (completion.reasoning_content) {
					message.string("reasoning_content", *completion.reasoning_content);
				}
				if (!completion.tool_calls.empty()) {
					message.array("tool_calls", [&completion](Elements<O>& calls) {
						for (auto const& call : completion.tool_calls) {
							calls.object([&call](Members<O>& entry) {
								entry.string("id", call.id);
								entry.string("type", "function");
								entry.object("function", [&call](Members<O>& fn) {
									fn.string("name", call.name);
									fn.string("arguments", call.arguments);
								});
							});
						}
					});
				}
			});
			choice.null("logprobs");
			choice.string("finish_reason", spelling(completion.finish_reason));
		});
	});
	put_chat_usage(members, completion.usage);
}

/** Appends a whole `chat.completion` JSON document. */
export [[nodiscard]] auto append(Buffer& buffer, ChatCompletion const& completion) -> core::Result<void, Overflow> {
	return buffer.append([&completion](auto& out) {
		write_object(out, [&completion](auto& members) {
			put_chat_completion(members, completion);
		});
	});
}

/** Encodes a whole `chat.completion` JSON document. */
export [[nodiscard]] auto encode(ChatCompletion const& completion) -> std::string {
	return encode([&completion](auto& out) {
		write_object(out, [&completion](auto& members) {
			put_chat_completion(members, completion);
		});
	});
}

/** Opening chunk announcing the assistant role. */
export struct ChatRoleDelta {};

export struct ChatReasoningDelta {
	std::string_view text;
};

export struct ChatContentDelta {
	std::string_view text;
};

/** Opens one streamed function tool call with its index, id and name. */
export struct ChatToolCallStartDelta {
	std::uint32_t index;
	std::string_view id;
	std::string_view name;
};

/** Appends incremental argument JSON text to an open streamed tool call. */
export struct ChatToolCallArgumentsDelta {
	std::uint32_t index;
	std::string_view arguments;
};

/** Closes choice 0 with its finish reason. */
export struct ChatFinishDelta {
	FinishReason finish_reason;
};

/** Final usage chunk when `stream_options.include_usage` is true. */
export struct ChatUsageDelta {
	Usage usage;
};

export using ChatChunkDelta = std::variant<ChatRoleDelta, ChatReasoningDelta, ChatContentDelta, ChatToolCallStartDelta,
                                           ChatToolCallArgumentsDelta, ChatFinishDelta, ChatUsageDelta>;

/** One `chat.completion.chunk` SSE payload. Its views live for the one call that writes it. */
export struct ChatCompletionChunk {
	std::string_view id;
	std::int64_t created;
	std::string_view model;
	ChatChunkDelta delta;
};

template<Sink O>
struct WriteChatDelta {
	Members<O>& choice;

	auto operator()(ChatRoleDelta const& /*delta*/) const -> void {
		choice.object("delta", [](Members<O>& delta) {
			delta.string("role", "assistant");
			delta.string("content", "");
		});
		choice.null("logprobs");
		choice.null("finish_reason");
	}

	auto operator()(ChatReasoningDelta const& piece) const -> void {
		choice.object("delta", [&piece](Members<O>& delta) {
			delta.string("reasoning_content", piece.text);
		});
		choice.null("logprobs");
		choice.null("finish_reason");
	}

	auto operator()(ChatContentDelta const& piece) const -> void {
		choice.object("delta", [&piece](Members<O>& delta) {
			delta.string("content", piece.text);
		});
		choice.null("logprobs");
		choice.null("finish_reason");
	}

	auto operator()(ChatToolCallStartDelta const& start) const -> void {
		choice.object("delta", [&start](Members<O>& delta) {
			delta.array("tool_calls", [&start](Elements<O>& calls) {
				calls.object([&start](Members<O>& entry) {
					entry.integer("index", start.index);
					entry.string("id", start.id);
					entry.string("type", "function");
					entry.object("function", [&start](Members<O>& fn) {
						fn.string("name", start.name);
						fn.string("arguments", "");
					});
				});
			});
		});
		choice.null("logprobs");
		choice.null("finish_reason");
	}

	auto operator()(ChatToolCallArgumentsDelta const& part) const -> void {
		choice.object("delta", [&part](Members<O>& delta) {
			delta.array("tool_calls", [&part](Elements<O>& calls) {
				calls.object([&part](Members<O>& entry) {
					entry.integer("index", part.index);
					entry.object("function", [&part](Members<O>& fn) {
						fn.string("arguments", part.arguments);
					});
				});
			});
		});
		choice.null("logprobs");
		choice.null("finish_reason");
	}

	auto operator()(ChatFinishDelta const& finish) const -> void {
		choice.object("delta", [](Members<O>&) {});
		choice.null("logprobs");
		choice.string("finish_reason", spelling(finish.finish_reason));
	}

	auto operator()(ChatUsageDelta const& /*usage*/) const -> void {}
};

template<Sink O>
auto put_chat_chunk(Members<O>& members, ChatCompletionChunk const& chunk) -> void {
	members.string("id", chunk.id);
	members.string("object", "chat.completion.chunk");
	members.integer("created", chunk.created);
	members.string("model", chunk.model);
	if (auto const usage = core::alternative<ChatUsageDelta>(chunk.delta)) {
		members.array("choices", [](Elements<O>&) {});
		put_chat_usage(members, usage->usage);
		return;
	}
	members.array("choices", [&chunk](Elements<O>& choices) {
		choices.object([&chunk](Members<O>& choice) {
			choice.integer("index", 0);
			std::visit(WriteChatDelta<O>{.choice = choice}, chunk.delta);
		});
	});
}

/** Appends one `chat.completion.chunk` JSON payload. */
export [[nodiscard]] auto append(Buffer& buffer, ChatCompletionChunk const& chunk) -> core::Result<void, Overflow> {
	return buffer.append([&chunk](auto& out) {
		write_object(out, [&chunk](auto& members) {
			put_chat_chunk(members, chunk);
		});
	});
}

/** Encodes one `chat.completion.chunk` JSON payload. */
export [[nodiscard]] auto encode(ChatCompletionChunk const& chunk) -> std::string {
	return encode([&chunk](auto& out) {
		write_object(out, [&chunk](auto& members) {
			put_chat_chunk(members, chunk);
		});
	});
}

/** Exact byte length of one `chat.completion.chunk` JSON payload. */
export [[nodiscard]] auto measure(ChatCompletionChunk const& chunk) -> std::size_t {
	auto measured = Measure{};
	write_object(measured, [&chunk](Members<Measure>& members) {
		put_chat_chunk(members, chunk);
	});
	return measured.bytes();
}

}
