// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:boundary;

import std;
import engine.chat;
import engine.core;
import engine.grammar;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import engine.sampling;
import engine.sched;
import engine.tokenizer;

/**
 * The boundary between the api and the engine behind it. The service hands the engine validated, typed submissions;
 * the engine's front renders them, runs them under their grammar, and posts back typed outputs, status snapshots and,
 * if it fails, why. Nothing on the service's side renders or tokenizes.
 */
namespace engine::openai {

/** The one model this server serves, as `/v1/models` lists it and every response names it. */
export inline constexpr std::string_view model_id = "Qwen4-35B-A3B";

/**
 * Engine intake capacity: holds every open connection's submit and cancel at once.
 * @limitKind derived
 * @owner src/openai/boundary.cc
 * @unit messages
 * @scope bounded intake channel between HTTP owner loop and engine thread
 * @derivation `http::max_posted_messages` (`2 * http::max_connections = 256`)
 * @from src/http/server.cc engine::http::max_posted_messages
 */
export inline constexpr std::size_t intake_capacity = http::max_posted_messages;

static_assert(intake_capacity == 2 * http::max_connections, "the intake holds every connection's submit and cancel");

/** Whether a matcher's fault is its grammar outgrowing its bounds, rather than a token that cannot come there. */
export [[nodiscard]] constexpr auto outgrown(grammar::MatchError error) -> bool {
	switch (error.fault) {
	case grammar::MatchFault::LexerTooLarge:
	case grammar::MatchFault::RowTooLarge:
		return true;
	case grammar::MatchFault::Refused:
	case grammar::MatchFault::Ended:
	case grammar::MatchFault::UnknownToken:
		return false;
	}
	std::unreachable();
}

/**
 * Why generation ended, with the exact sequence the request leaves (the prompt as it ran, then every generated token),
 * which a stored response keeps: `Stopped` when the model ended its turn (the end-of-turn token last), `Truncated`
 * when the budget, the context or the pool ran out.
 */
export using Ending = std::variant<sched::Stopped, sched::Truncated>;

/** A request's end: why, and its counts (generated tokens include the one that ended the turn). */
export struct Finish {
	Ending ending;
	sched::Usage usage;

	[[nodiscard]] auto operator==(Finish const&) const -> bool = default;
};

/**
 * One request as the api's adapter prepared it on the engine's thread: `tag` names it in status snapshots, `request`
 * is its rendered prompt with sampling and budget, `grammar` its parser state over the grammar the boundary compiled,
 * and `reply` what turns its tokens into the api's outputs.
 */
export template<class Tag, class Grammar, class Reply>
struct Prepared {
	Tag tag;
	sched::Submission request;
	Grammar grammar;
	Reply reply;
};

export struct Vacant {
	[[nodiscard]] constexpr auto operator==(Vacant const&) const -> bool = default;
};

/** A slot reading a prompt: `prefilled` of `prompt_tokens` positions done, the first `cached_tokens` from cache. */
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

export template<class Tag>
using SlotView = std::variant<Vacant, Prefilling<Tag>, Decoding<Tag>>;

/** What the engine is doing: the scheduler's facts, with each running request named by its tag. */
export template<class Tag>
struct SnapshotView {
	std::array<SlotView<Tag>, model::slots> slots;
	/** Requests accepted and not yet in a slot. */
	std::uint64_t queued;
	sched::PoolFacts pool;
	sched::Counters counters;

	[[nodiscard]] auto operator==(SnapshotView const&) const -> bool = default;
};

/** Why the engine stopped serving: the cards failed with their own error, or its thread could not wait for work. */
export template<core::Classified CardError>
struct [[nodiscard]] EngineError {
	std::variant<CardError, net::NetError> cause;

	[[nodiscard]] auto retry() const -> core::Retry {
		return std::visit(
		    [](auto const& failure) {
			    return failure.retry();
		    },
		    cause);
	}

	[[nodiscard]] auto operator==(EngineError const&) const -> bool = default;
};

/** A card error an operator can read: its component describes it, found beside it. */
export template<class E>
concept Describable = requires(E const& error) {
	{ describe(error) } -> std::convertible_to<std::string>;
};

/**
 * One sentence for an operator on why the engine stopped: the cards' own description of their failure, or the
 * reactor's of the wait that failed. It is what the api reports when the engine dies mid-run.
 */
export template<Describable CardError>
[[nodiscard]] auto describe(EngineError<CardError> const& error) -> std::string {
	if (auto const net = core::alternative<net::NetError>(error.cause)) {
		return std::format("the engine's thread could not wait for work: {}", net::describe(*net));
	}
	return std::format("the cards failed: {}", std::string{describe(std::get<CardError>(error.cause))});
}

/** A request with no stored predecessor: its whole chat, rendered from the start. */
export struct Fresh {
	chat::Conversation conversation;

	[[nodiscard]] auto operator==(Fresh const&) const -> bool = default;
};

/**
 * A continuation of a stored response: its exact token sequence (prompt and reply, through the token that ended its
 * turn), then the new turns rendered after it with the stored response's options, never a re-render of the past.
 */
export struct Continued {
	std::vector<tokenizer::Id> sequence;
	std::vector<chat::Turn> turns;
	chat::Options options;

	[[nodiscard]] auto operator==(Continued const&) const -> bool = default;
};

export using Prompt = std::variant<Fresh, Continued>;

/** One validated request, owned: what the engine's front prepares on the engine's thread. */
export struct Submission {
	/** The request's id, naming it in status snapshots. */
	std::string tag;
	Prompt prompt;
	/** The output grammar compiled at the boundary, or absent on the 0-cost mask-free fast path. */
	std::optional<grammar::Grammar> grammar;
	/** Its tools, as its reply's parser reads its calls: function arguments cast by their schemas, a custom tool's input. */
	std::vector<json::Tool> tools;
	/** Already carrying its effort's defaults and a fresh seed. */
	sampling::Params sampling;
	sched::Limit limit;
};

/** Whether a prompt's generation prompt opened the thinking block: where its reply, and the reply's parser, start. */
export [[nodiscard]] inline auto thinking_of(Prompt const& prompt) -> chat::Thinking {
	if (auto const fresh = core::alternative<Fresh>(prompt)) {
		return fresh->conversation.options().thinking;
	}
	return std::get<Continued>(prompt).options.thinking;
}

/** The prompt is rendered and fits: the request is queued for a slot. */
export struct Accepted {
	[[nodiscard]] constexpr auto operator==(Accepted const&) const -> bool = default;
};

/** The rendered prompt and the budget do not fit the context; the request's only output. */
export struct PromptTooLong {
	std::uint64_t prompt_tokens;

	[[nodiscard]] constexpr auto operator==(PromptTooLong const&) const -> bool = default;
};

/** More of the reply's reasoning: whole utf-8 characters, final. */
export struct Reasoning {
	std::string text;

	[[nodiscard]] auto operator==(Reasoning const&) const -> bool = default;
};

/** More of the reply's answer: whole utf-8 characters, final. */
export struct Content {
	std::string text;

	[[nodiscard]] auto operator==(Content const&) const -> bool = default;
};

/** Which kind of tool a call calls: what the response reports it as. */
export enum class Callee : std::uint8_t {
	Function,
	/** A custom tool: its call carries the one `input` string. */
	Custom,
};

/** A tool call opens: the reply's `index`-th, from zero; the call before it has ended. */
export struct CallBegin {
	std::uint32_t index;
	std::string name;
	Callee callee;

	[[nodiscard]] auto operator==(CallBegin const&) const -> bool = default;
};

/** Incremental argument text emitted live while tool call `index` is open. */
export struct CallDelta {
	std::uint32_t index;
	std::string text;

	[[nodiscard]] auto operator==(CallDelta const&) const -> bool = default;
};

/** How a call ended: its closing tag, or the reply's end, or the budget cutting it off. */
export enum class Closing : std::uint8_t {
	Closed,
	CutOff,
};

/**
 * The open call ends with its whole text: a function's arguments as one JSON object, a custom tool's input. No part
 * of a call is final before it closes, so it arrives whole.
 */
export struct CallEnd {
	std::uint32_t index;
	std::string text;
	Closing closing;

	[[nodiscard]] auto operator==(CallEnd const&) const -> bool = default;
};

/** The request's end: why, with the exact sequence it leaves, and its usage. */
export struct Finished {
	Ending ending;
	json::Usage usage;

	[[nodiscard]] auto operator==(Finished const&) const -> bool = default;
};

/** The request's grammar outgrew its bounds while the reply was decoded: the reply ended there, without its finish. */
export struct Overran {
	grammar::MatchError fault;

	[[nodiscard]] constexpr auto operator==(Overran const&) const -> bool = default;
};

/** The engine let go of a request the service cancelled. */
export struct Cancelled {
	[[nodiscard]] constexpr auto operator==(Cancelled const&) const -> bool = default;
};

/**
 * One output for one request. Its outputs are: `PromptTooLong` alone; or `Accepted`, the texts and calls in order,
 * then `Finished`, or `Overran` in its place; or, once the service cancelled it, `Cancelled` after whatever was said
 * before. The last of these is its terminal output; nothing follows it. An engine that posts anything else violates
 * the service's invariants.
 */
export using Output =
    std::variant<Accepted, PromptTooLong, Reasoning, Content, CallBegin, CallDelta, CallEnd, Finished, Overran, Cancelled>;

/** One output addressed to the exchange that asked for it. */
export struct Addressed {
	http::Exchange exchange;
	Output output;

	[[nodiscard]] auto operator==(Addressed const&) const -> bool = default;
};

/** Outputs for any number of requests, each request's in order: one batch per engine round. */
export struct Outputs {
	std::vector<Addressed> items;

	[[nodiscard]] auto operator==(Outputs const&) const -> bool = default;
};

/** What the engine is doing, each running request named by its submission's tag. */
export using Snapshot = SnapshotView<std::string>;

/** The engine serves: posted once, by whoever started it, after it loaded. */
export struct Ready {
	[[nodiscard]] constexpr auto operator==(Ready const&) const -> bool = default;
};

/** The engine could not start, or stopped serving; nothing it has not answered will be. */
export struct EngineFailed {
	std::string reason;

	[[nodiscard]] auto operator==(EngineFailed const&) const -> bool = default;
};

/** What reaches the service through the `http::Poster<Update>` of the server it serves behind. */
export using Update = std::variant<Outputs, Snapshot, Ready, EngineFailed>;

/**
 * The engine as the service drives it, on the server's owner thread, bounded and nonblocking: `submit` hands it a
 * request, whose outputs come back posted; `cancel` lets go of one whose client left or fell behind, which the engine
 * answers with `Cancelled` unless it already said the request's terminal output.
 */
export template<class E>
concept Engine = requires(E& engine, http::Exchange exchange, Submission submission) {
	{ engine.submit(exchange, std::move(submission)) } -> std::same_as<void>;
	{ engine.cancel(exchange) } -> std::same_as<void>;
};

/**
 * Where the service's time and randomness come from, passed in so that nothing it does draws on hidden state:
 * `unix_seconds` stamps responses, `draw` makes their ids and every request's fresh seed.
 */
export template<class S>
concept Sources = requires(S& sources) {
	{ sources.unix_seconds() } -> std::same_as<std::int64_t>;
	{ sources.draw() } -> std::same_as<std::uint64_t>;
};

/** An id of the server's: `prefix`, an underscore, and 128 bits from the sources as 32 hex digits. */
template<Sources S>
[[nodiscard]] auto fresh_id(S& sources, std::string_view prefix) -> std::string {
	auto const high = sources.draw();
	auto const low = sources.draw();
	return std::format("{}_{:016x}{:016x}", prefix, high, low);
}

}
