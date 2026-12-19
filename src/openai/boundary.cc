// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:boundary;

import std;
import engine.chat;
import engine.core;
import engine.grammar;
import engine.http;
import engine.json;
import engine.model;
import engine.model_card;
import engine.net;
import engine.sampling;
import engine.sched;
import engine.sha256;
import engine.tokenizer;
import :error;

/** Typed boundary between the HTTP service and the inference engine: submissions in, typed outputs and snapshots out. */
namespace engine::openai {

export using model_card::model_id;
// @limitKind derived: `http::max_posted_messages` (`2 * http::max_connections = 256`, submit + cancel per connection).
export inline constexpr std::size_t intake_capacity = http::max_posted_messages;
static_assert(intake_capacity == 2 * http::max_connections, "the intake holds every connection's submit and cancel");

export [[nodiscard]] constexpr auto outgrown(grammar::MatchError error) -> bool {
	switch (error.fault) {
	case grammar::MatchFault::LexerTooLarge:
	case grammar::MatchFault::RowTooLarge: return true;
	case grammar::MatchFault::NoContinuation:
	case grammar::MatchFault::Refused:
	case grammar::MatchFault::Ended:
	case grammar::MatchFault::UnknownToken: return false;
	}
	std::unreachable();
}

export using Ending = std::variant<sched::Stopped, sched::Truncated>;
export struct Finish { Ending ending; sched::Usage usage; [[nodiscard]] auto operator==(Finish const&) const -> bool = default; };
export template<class Tag, class Grammar, class Reply> struct Prepared { Tag tag; sched::Submission request; Grammar grammar; Reply reply; };
export struct Vacant { [[nodiscard]] constexpr auto operator==(Vacant const&) const -> bool = default; };

export template<class Tag>
struct Prefilling {
	Tag tag;
	std::uint64_t prompt_tokens;
	std::uint64_t cached_tokens;
	std::uint64_t prefilled_tokens;
	[[nodiscard]] auto operator==(Prefilling const&) const -> bool = default;
};

export template<class Tag>
struct Decoding {
	Tag tag;
	std::uint64_t prompt_tokens;
	std::uint64_t cached_tokens;
	std::uint64_t generated_tokens;
	[[nodiscard]] auto operator==(Decoding const&) const -> bool = default;
};

export template<class Tag> using SlotView = std::variant<Vacant, Prefilling<Tag>, Decoding<Tag>>;

export struct HostTransfer {
	std::uint64_t count, bytes;
	[[nodiscard]] constexpr auto operator==(HostTransfer const&) const -> bool = default;
};

export struct HostCache {
	std::uint64_t blocks, used_blocks, snapshots, capacity, evictions;
	HostTransfer parked, restored;
	[[nodiscard]] constexpr auto operator==(HostCache const&) const -> bool = default;
};

/** Exclusive host wall times. Submission includes device progress overlapping host enqueue. */
export struct PhaseTimes {
	std::chrono::nanoseconds prepare{}, submit{}, finish{}, replay{};
	[[nodiscard]] constexpr auto operator==(PhaseTimes const&) const -> bool = default;
};

// Request waits can overlap one another. Device intervals can overlap host submission and each other.
export struct CycleProfile {
	std::uint64_t admissions{}, snapshot_copies{}, kv_drains{};
	std::chrono::nanoseconds queue{}, assembly{}, kv_submit{}, kv_wait{}, decode_check{}, prefill_check{};
	std::array<std::chrono::nanoseconds, model::cards> decode_stream{}, prefill_stream{};
	[[nodiscard]] constexpr auto operator==(CycleProfile const&) const -> bool = default;
};

export template<class Tag>
struct SnapshotView {
	std::array<SlotView<Tag>, model::slots> slots;
	std::uint64_t queued;
	sched::PoolFacts pool;
	sched::Counters counters;
	HostCache host{};
	sha256::Digest sources{};
	PhaseTimes decode_wall{}, prefill_wall{};
	std::optional<CycleProfile> profile = std::nullopt;
	[[nodiscard]] auto operator==(SnapshotView const&) const -> bool = default;
};

export template<core::Classified CardError>
struct [[nodiscard]] EngineError {
	std::variant<CardError, net::NetError> cause;
	[[nodiscard]] auto retry() const -> core::Retry { return std::visit([](auto const& f) { return f.retry(); }, cause); }
	[[nodiscard]] auto operator==(EngineError const&) const -> bool = default;
};

export template<class E> concept Describable = requires(E const& error) { { describe(error) } -> std::convertible_to<std::string>; };

export template<Describable CardError>
[[nodiscard]] auto describe(EngineError<CardError> const& error) -> std::string {
	return core::match(
	    error.cause,
	    [](net::NetError const& net) { return std::format("the engine's thread could not wait for work: {}", net::describe(net)); },
	    [](CardError const& card) { return std::format("the cards failed: {}", std::string{describe(card)}); });
}

export struct Fresh { chat::Conversation conversation; [[nodiscard]] auto operator==(Fresh const&) const -> bool = default; };
export struct Continued {
	std::vector<tokenizer::Id> sequence;
	std::vector<chat::Turn> turns;
	chat::Options options;
	[[nodiscard]] auto operator==(Continued const&) const -> bool = default;
};
export using Prompt = std::variant<Fresh, Continued>;

export struct Submission {
	std::string tag;
	Prompt prompt;
	std::optional<grammar::Grammar> grammar;
	std::vector<json::Tool> tools;
	sampling::Params sampling;
	sched::Limit limit;
	json::Logprobs logprobs = json::Logprobs::Off;
	std::uint8_t top_logprobs = 0;
};

export [[nodiscard]] inline auto thinking_of(Prompt const& prompt) -> chat::Thinking {
	return core::match(
	    prompt, [](Fresh const& f) { return chat::thinking_of(f.conversation.options); },
	    [](Continued const& c) { return chat::thinking_of(c.options); });
}

export struct Accepted { [[nodiscard]] constexpr auto operator==(Accepted const&) const -> bool = default; };
export struct PromptTooLong { std::uint64_t prompt_tokens; [[nodiscard]] constexpr auto operator==(PromptTooLong const&) const -> bool = default; };
export struct Reasoning { std::string text; [[nodiscard]] auto operator==(Reasoning const&) const -> bool = default; };
export struct Content { std::string text; std::optional<std::vector<json::TokenLogprob>> logprobs = std::nullopt; [[nodiscard]] auto operator==(Content const&) const -> bool = default; };
export enum class Callee : std::uint8_t { Function, Custom };
export struct CallBegin { std::uint32_t index; std::string name; Callee callee; [[nodiscard]] auto operator==(CallBegin const&) const -> bool = default; };
export struct CallDelta { std::uint32_t index; std::string text; [[nodiscard]] auto operator==(CallDelta const&) const -> bool = default; };
export enum class Closing : std::uint8_t { Closed, CutOff };
export struct CallEnd { std::uint32_t index; std::string text; Closing closing; [[nodiscard]] auto operator==(CallEnd const&) const -> bool = default; };
export struct Finished { Ending ending; json::Usage usage; [[nodiscard]] auto operator==(Finished const&) const -> bool = default; };
export struct Overran { grammar::MatchError fault; [[nodiscard]] constexpr auto operator==(Overran const&) const -> bool = default; };

/** Engine acknowledgement of a cancelled request, carrying exact token usage when available (e.g. stop-sequence cancellation). */
export struct Cancelled {
	std::optional<json::Usage> usage = std::nullopt;
	[[nodiscard]] constexpr auto operator==(Cancelled const&) const -> bool = default;
};

export using Output =
    std::variant<Accepted, PromptTooLong, Reasoning, Content, CallBegin, CallDelta, CallEnd, Finished, Overran, Cancelled>;
export struct Addressed { http::Exchange exchange; Output output; [[nodiscard]] auto operator==(Addressed const&) const -> bool = default; };
export struct Outputs { std::vector<Addressed> items; [[nodiscard]] auto operator==(Outputs const&) const -> bool = default; };
export using Snapshot = SnapshotView<std::string>;
export struct Ready { [[nodiscard]] constexpr auto operator==(Ready const&) const -> bool = default; };
export struct EngineFailed { std::string reason; [[nodiscard]] auto operator==(EngineFailed const&) const -> bool = default; };
export struct Compiled {
	http::Exchange exchange;
	core::Result<std::variant<std::string, Submission>, ApiError> result;
};
export using Update = std::variant<Outputs, Snapshot, Ready, EngineFailed, Compiled>;

export template<class E>
concept Engine = requires(E& engine, http::Exchange exchange, Submission submission) {
	{ engine.submit(exchange, std::move(submission)) } -> std::same_as<void>;
	{ engine.cancel(exchange) } -> std::same_as<void>;
};

export template<class S>
concept Sources = requires(S& sources) {
	{ sources.unix_seconds() } -> std::same_as<std::int64_t>;
	{ sources.draw() } -> std::same_as<std::uint64_t>;
};

template<Sources S>
[[nodiscard]] auto fresh_id(S& sources, std::string_view prefix) -> std::string {
	auto const high = sources.draw();
	auto const low = sources.draw();
	return std::format("{}_{:016x}{:016x}", prefix, high, low);
}

}
