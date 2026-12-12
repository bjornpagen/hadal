// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:front;

import std;
import engine.chat;
import engine.core;
import engine.grammar;
import engine.json;
import engine.sched;
import engine.tokenizer;
import :boundary;

/** Engine-thread front: renders submissions, creates grammar matchers, and turns committed token IDs into API outputs. */
namespace engine::openai {

enum class Region : std::uint8_t { Thinking, Answering };
enum class ContentPhase : std::uint8_t { Leading, Active, OpeningCall };

/** Turns committed token IDs into outputs via token-ID `chat::Parser` (zero substring scanning) while counting reasoning tokens. */
export class Reply {
public:
	Reply(chat::Parser parser, std::span<json::Tool const> tools, chat::Thinking thinking)
	    : parser_{std::move(parser)},
	      custom_{tools | std::views::filter([](json::Tool const& t) { return std::holds_alternative<json::CustomTool>(t.input); }) |
	              std::views::transform(&json::Tool::name) | std::ranges::to<std::vector<std::string>>()},
	      region_{thinking == chat::Thinking::Enabled ? Region::Thinking : Region::Answering} {}

	[[nodiscard]] auto feed(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token) -> std::vector<Output> { return feed(tokenizer, token, std::nullopt); }

	[[nodiscard]] auto feed(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token,
	                        std::optional<json::TokenLogprob> logprob) -> std::vector<Output> {
		auto const special = tokenizer::added(token);
		if (special == tokenizer::Added::think) { region_ = Region::Thinking; pending_logprobs_.clear(); content_phase_ = ContentPhase::Leading; }
		if (region_ == Region::Thinking) { ++reasoning_tokens_; }
		if (special == tokenizer::Added::think_end) { region_ = Region::Answering; pending_logprobs_.clear(); content_phase_ = ContentPhase::Leading; }
		if (region_ == Region::Answering && !open_ && special == tokenizer::Added::tool_call) { content_phase_ = ContentPhase::OpeningCall; }
		auto events = parser_.push(tokenizer, token);
		core::invariant(events.has_value());
		if (logprob && region_ == Region::Answering && !open_) {
			auto const structural = special == tokenizer::Added::think || special == tokenizer::Added::think_end ||
			                        special == tokenizer::Added::tool_call || special == tokenizer::Added::tool_call_end ||
			                        special == tokenizer::Added::im_end || special == tokenizer::Added::endoftext;
			// Leading valid-UTF-8 whitespace is stripped by `chat::Parser` in `Fresh` segments, so keep only emitted tokens.
			auto const stripped = content_phase_ == ContentPhase::Leading && events->empty() &&
			                      core::utf8::valid(tokenizer.token(token).value_or(std::string_view{}));
			if (!structural && !stripped) { pending_logprobs_.push_back(*std::move(logprob)); }
		}
		auto outputs = std::vector<Output>{};
		take(outputs, *std::move(events), Closing::Closed);
		return outputs;
	}

	/** Projects scheduler token counts plus tracked reasoning tokens into OpenAI wire usage (for both Finished and Cancelled). */
	[[nodiscard]] auto usage_of(sched::Usage const& usage) const -> json::Usage {
		return json::Usage{.input_tokens = usage.prompt_tokens, .cached_tokens = usage.cached_tokens,
		                   .output_tokens = usage.generated_tokens, .reasoning_tokens = reasoning_tokens_};
	}

	[[nodiscard]] auto end(tokenizer::Tokenizer const& tokenizer, Finish finish) -> std::vector<Output> {
		auto outputs = std::vector<Output>{};
		auto const last = std::holds_alternative<sched::Truncated>(finish.ending) ? Closing::CutOff : Closing::Closed;
		take(outputs, parser_.finish(tokenizer), last);
		outputs.emplace_back(Finished{.ending = std::move(finish.ending), .usage = usage_of(finish.usage)});
		return outputs;
	}

private:
	auto take(std::vector<Output>& outputs, std::vector<chat::Event> events, Closing closing) -> void {
		for (auto& event : events) {
			core::match(
			    event,
			    [&](chat::ReasoningDelta& r) { pending_logprobs_.clear(); content_phase_ = ContentPhase::Leading; outputs.emplace_back(Reasoning{.text = std::move(r.text)}); },
			    [&](chat::ContentDelta& c) {
				    content_phase_ = ContentPhase::Active;
				    auto lp = pending_logprobs_.empty() ? std::optional<std::vector<json::TokenLogprob>>{} : std::optional{std::exchange(pending_logprobs_, {})};
				    outputs.emplace_back(Content{.text = std::move(c.text), .logprobs = std::move(lp)});
			    },
			    [&](chat::ToolCallStart& s) {
				    auto const called = std::ranges::contains(custom_, s.name) ? Callee::Custom : Callee::Function;
				    pending_logprobs_.clear();
				    content_phase_ = ContentPhase::Leading;
				    open_ = called;
				    outputs.emplace_back(CallBegin{.index = core::narrow<std::uint32_t>(s.index), .name = std::move(s.name), .callee = called});
			    },
			    [&](chat::ToolCallDelta& d) {
				    core::invariant(open_.has_value());
				    if (open_.value() == Callee::Function) {
					    outputs.emplace_back(CallDelta{.index = core::narrow<std::uint32_t>(d.index), .text = std::move(d.text)});
				    }
			    },
			    [&](chat::ToolCallEnd& e) {
				    core::invariant(open_.has_value());
				    auto text = open_.value() == Callee::Custom ? chat::custom_input(e.arguments).value_or(std::string{}) : std::move(e.arguments);
				    outputs.emplace_back(CallEnd{.index = core::narrow<std::uint32_t>(e.index), .text = std::move(text), .closing = closing});
				    open_.reset();
				    content_phase_ = ContentPhase::Leading;
			    });
		}
	}

	chat::Parser parser_;
	std::vector<std::string> custom_;
	Region region_;
	ContentPhase content_phase_ = ContentPhase::Leading;
	std::uint64_t reasoning_tokens_ = 0;
	std::optional<Callee> open_;
	std::vector<json::TokenLogprob> pending_logprobs_;
};

struct RenderedPrompt { std::vector<tokenizer::Id> prompt; sched::Marks marks; };

/** Engine-thread adapter: renders fresh/continued prompts, initializes matchers, and constructs typed updates. */
export class Front {
public:
	using Submission = openai::Submission;
	using Output = openai::Output;
	using Update = openai::Update;
	using Tag = std::string;
	using Grammar = std::optional<grammar::Matcher>;
	using Reply = openai::Reply;

	[[nodiscard]] static auto make() -> core::Result<Front, json::ReadError> {
		return chat::Renderer::make().transform([](chat::Renderer r) { return Front{std::move(r)}; });
	}

	[[nodiscard]] auto prepare(tokenizer::Tokenizer const& tokenizer, Submission submission) -> Prepared<Tag, Grammar, Reply> {
		auto rendered = std::visit([&](auto const& prompt) { return render(tokenizer, prompt); }, submission.prompt);
		auto const thinking = thinking_of(submission.prompt);
		auto parser = chat::Parser::make(submission.tools, thinking);
		core::invariant(parser.has_value());
		// Only grammar-constrained calls have a unique declared prefix before arbitrary additional keys.
		if (submission.grammar) { parser->stream_declared_parameters(); }
		auto matcher = submission.grammar.transform([](grammar::Grammar g) { return grammar::Matcher::make(std::move(g), grammar::engine_layout); });
		return Prepared<Tag, Grammar, Reply>{
		    .tag = std::move(submission.tag),
		    .request = {.prompt = std::move(rendered.prompt), .marks = rendered.marks, .sampling = submission.sampling, .limit = submission.limit},
		    .grammar = std::move(matcher),
		    .reply = Reply{*std::move(parser), submission.tools, thinking},
		};
	}

	[[nodiscard]] auto accepted() const -> Output { return Accepted{}; }
	[[nodiscard]] auto refused(sched::PromptTooLong refusal) const -> Output { return PromptTooLong{.prompt_tokens = refusal.prompt_tokens}; }
	[[nodiscard]] auto cancelled() const -> Output { return Cancelled{}; }
	[[nodiscard]] auto cancelled(json::Usage usage) const -> Output { return Cancelled{.usage = usage}; }
	[[nodiscard]] auto overran(grammar::MatchError fault) const -> Output { return Overran{.fault = fault}; }
	[[nodiscard]] auto batch(std::vector<Addressed> outputs) const -> Update { return Outputs{.items = std::move(outputs)}; }
	[[nodiscard]] auto status(Snapshot snapshot) const -> Update { return snapshot; }
	template<Describable CardError> [[nodiscard]] auto failed(EngineError<CardError> const& error) const -> Update {
		return EngineFailed{.reason = describe(error)};
	}

private:
	explicit Front(chat::Renderer renderer) : renderer_{std::move(renderer)} {}

	[[nodiscard]] auto render(tokenizer::Tokenizer const& tokenizer, Fresh const& fresh) -> RenderedPrompt {
		auto prompt = renderer_.render(tokenizer, fresh.conversation);
		core::invariant(prompt.has_value());
		return {.prompt = std::move(prompt->ids),
		        .marks = {.system_end = prompt->first_turn > 0 ? std::optional<sched::Count>{prompt->first_turn} : std::nullopt,
		                  .last_user_start = prompt->last_query, .generation_start = prompt->generation}};
	}

	[[nodiscard]] auto render(tokenizer::Tokenizer const& tokenizer, Continued const& continued) -> RenderedPrompt {
		auto rest = renderer_.continuation(tokenizer, continued.turns, continued.options);
		core::invariant(rest.has_value());
		auto prompt = continued.sequence;
		prompt.insert(prompt.end(), rest->ids.begin(), rest->ids.end());
		return {.prompt = std::move(prompt),
		        .marks = {.system_end = std::nullopt, .last_user_start = std::nullopt,
		                  .generation_start = continued.sequence.size() + rest->generation}};
	}

	chat::Renderer renderer_;
};

}
