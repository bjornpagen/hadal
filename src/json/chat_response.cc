// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:chat_response;

import std;
import engine.core;
import :write;
import :response;

/** OpenAI Chat Completions wire responses: whole `chat.completion` documents and streamed `chat.completion.chunk` SSE payloads. */
namespace engine::json {

export inline constexpr std::string_view chat_stream_done = "[DONE]";
export enum class FinishReason : std::uint8_t { Stop, Length, ToolCalls };

export inline constexpr auto finish_reason_names = core::EnumMap<FinishReason, 3>{{{
    {"stop", FinishReason::Stop}, {"length", FinishReason::Length}, {"tool_calls", FinishReason::ToolCalls},
}}};
static_assert(finish_reason_names.valid_unique());

export struct ChatCompletionToolCall {
	std::string id;
	std::string name;
	std::string arguments;
	[[nodiscard]] auto operator==(ChatCompletionToolCall const&) const -> bool = default;
};

export struct TopLogprob {
	std::string token;
	double logprob;
	std::vector<std::uint8_t> bytes;
	std::optional<std::uint32_t> token_id = std::nullopt;
	[[nodiscard]] auto operator==(TopLogprob const&) const -> bool = default;
};

export struct TokenLogprob {
	std::string token;
	double logprob;
	std::vector<std::uint8_t> bytes;
	std::vector<TopLogprob> top_logprobs;
	[[nodiscard]] auto operator==(TokenLogprob const&) const -> bool = default;
};

export struct ChatCompletion {
	std::string id;
	std::int64_t created;
	std::string model;
	std::optional<std::string> reasoning_content;
	std::optional<std::string> content;
	std::vector<ChatCompletionToolCall> tool_calls;
	FinishReason finish_reason;
	Usage usage;
	std::optional<std::vector<TokenLogprob>> logprobs = std::nullopt;
	[[nodiscard]] auto operator==(ChatCompletion const&) const -> bool = default;
};

export struct ChatRoleDelta {};
export struct ChatReasoningDelta { std::string_view text; };
export struct ChatContentDelta { std::string_view text; };
export struct ChatToolCallStartDelta { std::uint32_t index; std::string_view id; std::string_view name; };
export struct ChatToolCallArgumentsDelta { std::uint32_t index; std::string_view arguments; };
export struct ChatFinishDelta { FinishReason finish_reason; };
export struct ChatUsageDelta { Usage usage; };

export using ChatChunkDelta = std::variant<ChatRoleDelta, ChatReasoningDelta, ChatContentDelta, ChatToolCallStartDelta,
                                           ChatToolCallArgumentsDelta, ChatFinishDelta, ChatUsageDelta>;

export struct ChatCompletionChunk {
	std::string_view id;
	std::int64_t created;
	std::string_view model;
	ChatChunkDelta delta;
	std::optional<std::span<TokenLogprob const>> logprobs = std::nullopt;
};

template<Sink O>
auto put_chat_header(Members<O>& members, std::string_view id, std::string_view object, std::int64_t created, std::string_view model) -> void {
	members.string("id", id);
	members.string("object", object);
	members.integer("created", created);
	members.string("model", model);
}

template<Sink O>
auto put_chat_usage(Members<O>& members, Usage const& usage) -> void {
	check_usage_invariants(usage);
	members.object("usage", [&usage](Members<O>& inner) {
		inner.integer("prompt_tokens", usage.input_tokens);
		inner.integer("completion_tokens", usage.output_tokens);
		inner.integer("total_tokens", usage.input_tokens + usage.output_tokens);
		inner.object("prompt_tokens_details", [&usage](Members<O>& d) { d.integer("cached_tokens", usage.cached_tokens); });
		inner.object("completion_tokens_details", [&usage](Members<O>& d) { d.integer("reasoning_tokens", usage.reasoning_tokens); });
	});
}

template<Sink O>
auto put_logprob_fields(Members<O>& obj, std::string_view token, double logprob, std::span<std::uint8_t const> bytes) -> void {
	obj.string("token", token);
	obj.real("logprob", logprob);
	obj.array("bytes", [bytes](Elements<O>& out) {
		for (auto const byte : bytes) {
			out.integer(byte);
		}
	});
}

template<Sink O>
auto put_chat_logprobs(Members<O>& choice, std::optional<std::span<TokenLogprob const>> logprobs) -> void {
	if (!logprobs) {
		choice.null("logprobs");
		return;
	}
	choice.object("logprobs", [items = *logprobs](Members<O>& lp) {
		lp.array("content", [items](Elements<O>& content) {
			for (auto const& item : items) {
				content.object([&item](Members<O>& entry) {
					put_logprob_fields(entry, item.token, item.logprob, item.bytes);
					entry.array("top_logprobs", [&item](Elements<O>& tops) {
						for (auto const& top : item.top_logprobs) {
							tops.object([&top](Members<O>& cand) {
								put_logprob_fields(cand, top.token, top.logprob, top.bytes);
								if (top.token_id) {
									cand.integer("token_id", *top.token_id);
								}
							});
						}
					});
				});
			}
		});
	});
}

template<Sink O>
auto put_chat_completion(Members<O>& members, ChatCompletion const& completion) -> void {
	put_chat_header(members, completion.id, "chat.completion", completion.created, completion.model);
	members.array("choices", [&completion](Elements<O>& choices) {
		choices.object([&completion](Members<O>& choice) {
			choice.integer("index", 0);
			choice.object("message", [&completion](Members<O>& message) {
				message.string("role", "assistant");
				message.nullable("content", completion.content);
				if (completion.reasoning_content) {
					message.string("reasoning_content", *completion.reasoning_content);
				}
				if (!completion.tool_calls.empty()) {
					message.array("tool_calls", [&completion](Elements<O>& calls) {
						for (auto const& call : completion.tool_calls) {
							calls.object([&call](Members<O>& entry) {
								entry.string("id", call.id);
								entry.string("type", "function");
								entry.object("function", [&call](Members<O>& fn) { fn.string("name", call.name); fn.string("arguments", call.arguments); });
							});
						}
					});
				}
			});
			auto const lp = completion.logprobs ? std::optional<std::span<TokenLogprob const>>{*completion.logprobs} : std::nullopt;
			put_chat_logprobs(choice, lp);
			choice.string("finish_reason", finish_reason_names.name(completion.finish_reason));
		});
	});
	put_chat_usage(members, completion.usage);
}

template<Sink O>
auto put_chat_chunk(Members<O>& members, ChatCompletionChunk const& chunk) -> void {
	put_chat_header(members, chunk.id, "chat.completion.chunk", chunk.created, chunk.model);
	if (auto const usage = core::alternative<ChatUsageDelta>(chunk.delta)) {
		core::invariant(!chunk.logprobs);
		members.array("choices", [](Elements<O>&) {});
		put_chat_usage(members, usage->usage);
		return;
	}
	members.array("choices", [&chunk](Elements<O>& choices) {
		choices.object([&chunk](Members<O>& choice) {
			choice.integer("index", 0);
			choice.object("delta", [&chunk](Members<O>& delta) {
				auto const put_call_delta = [&](std::uint32_t index, auto const& fill) {
					delta.array("tool_calls", [&](Elements<O>& calls) {
						calls.object([&](Members<O>& entry) { entry.integer("index", index); fill(entry); });
					});
				};
				core::match(
				    chunk.delta,
				    [&](ChatRoleDelta const&) { delta.string("role", "assistant"); delta.string("content", ""); },
				    [&](ChatReasoningDelta const& piece) { delta.string("reasoning_content", piece.text); },
				    [&](ChatContentDelta const& piece) { delta.string("content", piece.text); },
				    [&](ChatToolCallStartDelta const& start) {
					    put_call_delta(start.index, [&start](Members<O>& entry) {
						    entry.string("id", start.id);
						    entry.string("type", "function");
						    entry.object("function", [&start](Members<O>& fn) { fn.string("name", start.name); fn.string("arguments", ""); });
					    });
				    },
				    [&](ChatToolCallArgumentsDelta const& part) {
					    put_call_delta(part.index, [&part](Members<O>& entry) {
						    entry.object("function", [&part](Members<O>& fn) { fn.string("arguments", part.arguments); });
					    });
				    },
				    [](ChatFinishDelta const&) {},
				    [](ChatUsageDelta const&) {});
			});
			put_chat_logprobs(choice, chunk.logprobs);
			auto const finish = core::alternative<ChatFinishDelta>(chunk.delta);
			choice.nullable("finish_reason", finish ? std::optional{finish_reason_names.name(finish->finish_reason)} : std::nullopt);
		});
	});
}

export [[nodiscard]] auto append(Buffer& buffer, ChatCompletion const& completion) -> core::Result<void, Overflow> {
	return append_object(buffer, [&completion](auto& members) { put_chat_completion(members, completion); });
}
export [[nodiscard]] auto encode(ChatCompletion const& completion) -> std::string {
	return encode_object([&completion](auto& members) { put_chat_completion(members, completion); });
}
export [[nodiscard]] auto append(Buffer& buffer, ChatCompletionChunk const& chunk) -> core::Result<void, Overflow> {
	return append_object(buffer, [&chunk](auto& members) { put_chat_chunk(members, chunk); });
}
export [[nodiscard]] auto encode(ChatCompletionChunk const& chunk) -> std::string {
	return encode_object([&chunk](auto& members) { put_chat_chunk(members, chunk); });
}
export [[nodiscard]] auto measure(ChatCompletionChunk const& chunk) -> std::size_t {
	return measure_object([&chunk](auto& members) { put_chat_chunk(members, chunk); });
}

}
