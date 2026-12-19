// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:service;

import std;
import engine.core;
import engine.grammar;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import engine.store;
import :boundary;
import :error;
import :validate;
import :compilation;
import :assembly;
import :stream;
import :routes;

namespace engine::openai {

export inline constexpr http::BodyBounds body_bounds{.bytes = json::request_bounds.document_bytes, .padding = json::padding,
                                               .grammar_bytes = grammar::typecomb_max_bytes};
// @limitKind provisional: 60s request read / keep-alive idle timeout and 30s outbound write-stall timeout.
export inline constexpr auto read_timeout = std::chrono::milliseconds{60'000};
export inline constexpr auto write_timeout = std::chrono::milliseconds{30'000};

export template<Sources S>
[[nodiscard]] auto server_config(net::Endpoint endpoint, S& sources) -> http::ServerConfig {
	return http::ServerConfig{.endpoint = endpoint, .read_timeout = read_timeout, .write_timeout = write_timeout, .id_seed = sources.draw()};
}

export using Server = http::Server<Update, body_bounds>;
export using Port = http::Port<body_bounds>;

export struct Limits {
	std::size_t requests;
	std::size_t backlog_bytes;
	store::Bounds store;
};

// @limitKind provisional: 4 MiB per-stream unread SSE backlog cap (`http::max_connections * 4 MiB = 512 MiB` worst-case host RAM).
inline constexpr std::size_t server_backlog_bytes = std::size_t{4} << 20U;
// @limitKind derived: `.requests = http::max_connections` (128), `.backlog_bytes = 4 MiB`, `.store = store::server_bounds`.
export inline constexpr Limits server_limits{.requests = http::max_connections, .backlog_bytes = server_backlog_bytes, .store = store::server_bounds};

static_assert(server_limits.requests == http::max_connections, "outstanding requests never exceed open connections");
static_assert(server_limits.requests * 2 == intake_capacity, "every outstanding request may owe both submit and cancel");

/** Engine lifecycle for one live exchange: `Cancelling` awaits terminal usage after a stop-sequence cancel. */
enum class Producer : std::uint8_t { Running, Cancelling, Done };

struct ResponseLive {
	Assembly assembly;
	std::vector<json::StoredInput> input;
	PhaseOf<ResponsesWire> phase;
};

using Session = std::variant<ResponseLive, ChatSession>;

struct Pending {
	http::Exchange exchange;
	net::Deadline deadline;
	std::optional<Session> session;
};

struct Live {
	http::Exchange exchange;
	Producer producer;
	Session session;
};

export [[nodiscard]] auto terminal(Output const& o) -> bool {
	return std::holds_alternative<PromptTooLong>(o) || std::holds_alternative<Finished>(o) ||
	       std::holds_alternative<Overran>(o) || std::holds_alternative<Cancelled>(o);
}

[[nodiscard]] auto overrun_error(Overran const& o) -> ApiError {
	if (o.fault.fault == grammar::MatchFault::NoContinuation) {
		return ApiError{.code = grammar::Refusal::Empty, .message = "the grammar permits no token after the generated prefix", .param = std::nullopt};
	}
	core::invariant(outgrown(o.fault));
	auto const bound = o.fault.fault == grammar::MatchFault::LexerTooLarge ? "its lexer's" : "a parser row's";
	return ApiError{.code = Code::GrammarOverrun,
	                .message = std::format("the request's grammar outgrew {} bound while the reply was decoded; the reply ended there", bound),
	                .param = std::nullopt};
}

[[nodiscard]] auto not_found(std::string_view id) -> ApiError {
	return ApiError{.code = Code::ResponseNotFound, .message = std::format("no stored response has the id '{}'", id), .param = std::nullopt};
}

[[nodiscard]] auto ok(std::string body) -> http::Response {
	return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = std::move(body)};
}

[[nodiscard]] auto too_long(PromptTooLong refused, std::optional<std::int64_t> budget, std::string_view param) -> ApiError {
	auto message = budget ? std::format("the prompt's {} tokens and max_output_tokens {} exceed the context of {} tokens",
	                                    refused.prompt_tokens, *budget, model::max_positions)
	                      : std::format("the prompt's {} tokens leave no room in the context of {} tokens", refused.prompt_tokens,
	                                    model::max_positions);
	return ApiError{.code = Code::ContextLengthExceeded, .message = std::move(message), .param = std::string{param}};
}

[[nodiscard]] auto outgrown_error() -> ApiError {
	return ApiError{.code = Code::ResponseTooLarge, .message = "the response grew past what one response may carry", .param = std::nullopt};
}

[[nodiscard]] auto backlogged_error() -> ApiError {
	return ApiError{.code = Code::StreamBacklog, .message = "the client read the stream too slowly; the response was cancelled", .param = std::nullopt};
}

template<class Fn>
[[nodiscard]] auto with_stream(Live& live, Fn&& fn) -> bool {
	return core::match(
	    live.session,
	    [&](ResponseLive& r) {
		    auto const s = core::alternative<ResponseStream>(r.phase);
		    if (!s) { return false; }
		    std::forward<Fn>(fn)(*s);
		    return true;
	    },
	    [&](ChatSession& c) {
		    auto const s = core::alternative<ChatStream>(c.phase);
		    if (!s) { return false; }
		    std::forward<Fn>(fn)(*s);
		    return true;
	    });
}

[[nodiscard]] auto is_streaming(Live const& live) -> bool {
	return core::match(
	    live.session, [](ResponseLive const& r) { return std::holds_alternative<ResponseStream>(r.phase); },
	    [](ChatSession const& c) { return std::holds_alternative<ChatStream>(c.phase); });
}

auto push_stream_error(Live& live, ApiError error) -> void {
	core::match(
	    live.session,
	    [&](ResponseLive& r) { std::get<ResponseStream>(r.phase).push(Fault{.error = std::move(error)}); },
	    [&](ChatSession& c) {
		    auto& s = std::get<ChatStream>(c.phase);
		    s.push(ChatErrorPiece{.error = std::move(error)});
		    s.push(ChatDonePiece{});
	    });
}

/** OpenAI Responses (`/v1/responses`) and Chat Completions (`/v1/chat/completions`) `http::Service` on the owner thread. */
export template<Engine E, Sources S, Limits L>
class BasicService {
public:
	[[nodiscard]] static auto open(E engine, S sources, http::Poster<Update> poster) -> core::Result<BasicService, json::ReadError> {
		return Gate::make().transform([&](Gate gate) { return BasicService{std::move(engine), std::move(sources), std::move(gate), poster}; });
	}

	[[nodiscard]] auto serve(http::Exchange exchange, http::Request<body_bounds> request) -> http::Answer {
		if (std::holds_alternative<http::Health>(request.route)) { return health_response(readiness_); }
		if (auto const refused = unready(readiness_)) { return error_response(*refused); }
		return std::visit([&](auto const& route) { return answer(exchange, request.id, route); }, request.route);
	}

	auto deliver(Update update, Port& port) -> void {
		core::match(
		    update,
		    [&](Compiled& done) { compiled(std::move(done), port); },
		    [&](Outputs& outputs) {
			    for (auto& item : outputs.items) { advance(item, port); }
		    },
		    [&](Snapshot& snapshot) { snapshot_ = std::move(snapshot); },
		    [&](Ready const&) { core::invariant(std::holds_alternative<Loading>(readiness_)); readiness_ = Ready{}; },
		    [&](EngineFailed const& failed) { fail(failed, port); });
	}

	auto drained(http::Exchange exchange, Port& port) -> void {
		auto const index = find(exchange);
		if (!index) { return; }
		core::invariant(with_stream(live_[*index], [](auto& s) { s.resume(); }));
		flush(*index, port);
	}

	auto abandoned(http::Exchange exchange) -> void {
		// A job retains its queue credit until the worker acknowledges this exchange generation.
		if (std::erase_if(pending_, [&](Pending const& p) { return p.exchange == exchange; }) != 0) { return; }
		auto const index = find(exchange);
		if (!index) { return; }
		if (live_[*index].producer != Producer::Done) { cancel(live_[*index]); }
		forget(*index);
	}

	[[nodiscard]] auto engine() -> E& { return engine_; }

private:
	BasicService(E engine, S sources, Gate gate, http::Poster<Update> poster)
	    : engine_{std::move(engine)}, sources_{std::move(sources)}, gate_{std::move(gate)}, started_{sources_.unix_seconds()},
	      compiler_{std::make_unique<CompilationWorker>(Compiler{poster})} {
		pending_.reserve(L.requests);
		live_.reserve(http::max_connections);
		orphans_.reserve(L.requests);
	}

	[[nodiscard]] auto busy() const -> bool { return outstanding_ + compiling_ >= L.requests; }

	[[nodiscard]] static auto overloaded() -> http::Response {
		return error_response(ApiError{.code = Code::EngineBusy, .message = "the engine is at capacity", .param = std::nullopt});
	}

	[[nodiscard]] auto enqueue(http::Exchange ex, std::variant<std::string, Binding> input, std::optional<Session> session) -> http::Answer {
		auto const deadline = net::Clock::now() + read_timeout;
		pending_.push_back(Pending{.exchange = ex, .deadline = deadline, .session = std::move(session)});
		++compiling_;
		compiler_->post(Compile{.exchange = ex, .deadline = deadline, .input = std::move(input)});
		return http::Deferred{};
	}

	auto compiled(Compiled done, Port& port) -> void {
		--compiling_;
		auto const found = std::ranges::find(pending_, done.exchange, &Pending::exchange);
		if (found == pending_.end()) { return; }
		auto pending = std::move(*found);
		pending_.erase(found);
		auto const respond = [&](http::Response const& response) { std::ignore = port.respond(done.exchange, response); };
		if (auto const refused = unready(readiness_)) { return respond(error_response(*refused)); }
		if (net::Clock::now() >= pending.deadline) { return respond(overloaded()); }
		if (!done.result) { return respond(error_response(done.result.error())); }
		if (auto const id = core::alternative<std::string>(*done.result)) {
			return respond(ok(std::format(R"({{"id":"{}"}})", *id)));
		}
		core::invariant(pending.session.has_value());
		start(done.exchange, *std::move(pending.session), std::get<Submission>(*std::move(done.result)));
	}

	auto start(http::Exchange exchange, Session session, Submission submission) -> void {
		core::invariant(live_.size() < http::max_connections);
		live_.push_back(Live{.exchange = exchange, .producer = Producer::Running, .session = std::move(session)});
		++outstanding_;
		engine_.submit(exchange, std::move(submission));
	}

	template<class AdmitFn, class MakeSession>
	[[nodiscard]] auto submit_create(http::Exchange exchange, AdmitFn&& admit_fn, MakeSession&& make_session) -> http::Answer {
		if (busy()) { return overloaded(); }
		auto admitted = std::forward<AdmitFn>(admit_fn)();
		if (!admitted) { return error_response(admitted.error()); }
		auto binding = std::move(admitted->binding);
		auto session = std::forward<MakeSession>(make_session)(*std::move(admitted));
		// Plain text has no language to bind and must not queue behind compilation of unrelated tools.
		auto const mode = core::alternative<json::TextFormatMode>(binding.format);
		if (binding.tools.empty() && mode && *mode == json::TextFormatMode::Text) {
			start(exchange, std::move(session), bind_output(std::move(binding), std::nullopt));
			return http::Deferred{};
		}
		return enqueue(exchange, std::move(binding), std::move(session));
	}

	[[nodiscard]] auto answer(http::Exchange ex, http::RequestId const&, http::RegisterGrammar<body_bounds> const& r) -> http::Answer {
		if (busy()) { return overloaded(); }
		return enqueue(ex, std::string{r.body.text()}, std::nullopt);
	}

	[[nodiscard]] auto answer(http::Exchange ex, http::RequestId const& id, http::CreateResponse<body_bounds> const& r) -> http::Answer {
		return submit_create(
		    ex, [&] { return gate_.admit_padded(json::PaddedView::over(r.body.padded(), r.body.length()), id.text(), sources_, store_); },
		    [](Admitted a) {
			    return ResponseLive{.assembly = Assembly{std::move(a.response)}, .input = std::move(a.input), .phase = Waiting{.delivery = a.delivery}};
		    });
	}

	[[nodiscard]] auto answer(http::Exchange ex, http::RequestId const& id, http::CreateChatCompletion<body_bounds> const& r) -> http::Answer {
		return submit_create(
		    ex, [&] { return gate_.admit_chat_padded(json::PaddedView::over(r.body.padded(), r.body.length()), id.text(), sources_); },
		    [](AdmittedChat a) { return ChatSession::from(std::move(a)); });
	}

	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::RetrieveResponse const& r) -> http::Answer {
		if (auto const checked = check_retrieve(r.query); !checked) { return error_response(checked.error()); }
		auto const stored = lookup(r.id);
		return stored ? ok(json::encode(stored->response)) : error_response(not_found(r.id.text));
	}

	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::DeleteResponse const& r) -> http::Answer {
		auto const id = store::ResponseId::parse(r.id.text);
		return !id || store_.remove(*id) == store::Removal::Absent ? error_response(not_found(r.id.text)) : ok(json::encode_deleted(r.id.text));
	}

	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::ListInputItems const& r) -> http::Answer {
		auto const paging = paging_of(r.query);
		if (!paging) { return error_response(paging.error()); }
		auto const stored = lookup(r.id);
		if (!stored) { return error_response(not_found(r.id.text)); }
		auto page = page_of(stored->input, *paging);
		return page ? ok(*std::move(page)) : error_response(page.error());
	}

	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::CancelResponse const&) const -> http::Answer {
		return error_response(ApiError{.code = Code::UnsupportedParameter,
		                               .message = "only background responses can be cancelled, and background responses are not supported",
		                               .param = "background"});
	}
	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::ListModels const&) const -> http::Answer { return ok(models_body(started_)); }
	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::Health const&) const -> http::Answer { return health_response(readiness_); }
	[[nodiscard]] auto answer(http::Exchange, http::RequestId const&, http::ServerStatus const&) const -> http::Answer { return ok(status_body(snapshot_)); }

	[[nodiscard]] auto lookup(http::ResourceId const& named) -> std::optional<store::Stored const&> {
		auto const id = store::ResponseId::parse(named.text);
		return id ? store_.find(*id) : std::nullopt;
	}

	[[nodiscard]] auto find(http::Exchange exchange) const -> std::optional<std::size_t> {
		auto const found = std::ranges::find(live_, exchange, &Live::exchange);
		return found == live_.end() ? std::nullopt : std::optional{core::narrow<std::size_t>(found - live_.begin())};
	}

	auto forget(std::size_t index) -> void {
		if (index + 1 != live_.size()) { live_[index] = std::move(live_.back()); }
		live_.pop_back();
	}

	auto respond_and_forget(std::size_t index, http::Response const& response, Port& port) -> void {
		std::ignore = port.respond(live_[index].exchange, response);
		forget(index);
	}

	/** Detaches a live exchange from its producer; sends `engine_.cancel` at most once per exchange. */
	auto cancel(Live& live) -> void {
		core::invariant(live.producer != Producer::Done && orphans_.size() < L.requests);
		if (live.producer == Producer::Running) { engine_.cancel(live.exchange); }
		orphans_.push_back(live.exchange);
		live.producer = Producer::Done;
	}

	auto emit_error_or_respond(std::size_t index, ApiError error, Port& port) -> void {
		if (is_streaming(live_[index])) {
			push_stream_error(live_[index], std::move(error));
			flush(index, port);
			return;
		}
		respond_and_forget(index, error_response(error), port);
	}

	/** Enforces whole-body size and per-stream unread backlog bounds, flushing any open stream. */
	auto enforce_bounds_and_flush(std::size_t index, std::size_t text_bytes, Port& port) -> void {
		auto& live = live_[index];
		auto const outgrew = live.producer != Producer::Done && text_bytes > http::max_response_body_bytes;
		auto backlog = std::size_t{0};
		if (!with_stream(live, [&](auto const& s) { backlog = s.backlog_bytes(); })) {
			if (outgrew) {
				cancel(live);
				respond_and_forget(index, error_response(outgrown_error()), port);
			}
			return;
		}
		if (outgrew) {
			cancel(live);
			push_stream_error(live, outgrown_error());
		} else if (live.producer != Producer::Done && backlog > L.backlog_bytes) {
			cancel(live);
			std::ignore = with_stream(live, [](auto& s) { s.clear(); });
			push_stream_error(live, backlogged_error());
		}
		flush(index, port);
	}

	auto advance(Addressed& item, Port& port) -> void {
		if (auto const orphan = std::ranges::find(orphans_, item.exchange); orphan != orphans_.end()) {
			if (terminal(item.output)) {
				orphans_.erase(orphan);
				outstanding_ -= 1;
			}
			return;
		}
		auto const index = find(item.exchange);
		core::invariant(index.has_value() && live_[*index].producer != Producer::Done);
		auto& live = live_[*index];
		if (terminal(item.output)) {
			outstanding_ -= 1;
			auto const previous = std::exchange(live.producer, Producer::Done);
			// A grammar fault can follow the stop text in the same batch, before cancellation reaches the engine.
			if (auto const overran = core::alternative<Overran>(item.output)) {
				emit_error_or_respond(*index, overrun_error(*overran), port);
				return;
			}
			if (previous == Producer::Cancelling) {
				// Only a live chat reply can emit stop text. Both possible acknowledgements carry its usage.
				auto const finished = core::alternative<Finished>(item.output);
				auto const cancelled = core::alternative<Cancelled>(item.output);
				core::invariant(finished || (cancelled && cancelled->usage));
				finish_chat(*index, json::FinishReason::Stop, finished ? finished->usage : cancelled->usage.value(), port);
				return;
			}
		} else if (live.producer == Producer::Cancelling) {
			return;
		}
		if (auto const response = core::alternative<ResponseLive>(live_[*index].session)) {
			if (auto const waiting = core::alternative<Waiting>(response->phase)) {
				start_session<ResponsesWire>(*index, response->phase, waiting->delivery, response->assembly.response().max_output_tokens,
				                             "input", item.output, port, [&](ResponseStream& stream) {
					                             if (auto opened = opening(response->assembly)) {
						                             for (auto& event : *opened) { stream.push(std::move(event)); }
					                             } else {
						                             cancel(live_[*index]);
						                             stream.push(Fault{.error = outgrown_error()});
					                             }
				                             });
				return;
			}
			produce_response(*index, item.output, port);
			return;
		}
		auto& chat = std::get<ChatSession>(live_[*index].session);
		if (auto const waiting = core::alternative<Waiting>(chat.phase)) {
			start_session<ChatWire>(*index, chat.phase, waiting->delivery, chat.max_tokens, "messages", item.output, port,
			                        [](ChatStream& stream) { stream.push(ChatRolePiece{}); });
			return;
		}
		produce_chat(*index, item.output, port);
	}

	template<class Wire, class InitStream>
	auto start_session(std::size_t index, PhaseOf<Wire>& phase, json::Delivery delivery, std::optional<std::int64_t> budget,
	                   std::string_view param, Output const& verdict, Port& port, InitStream&& init_stream) -> void {
		auto& live = live_[index];
		if (auto const refused = core::alternative<PromptTooLong>(verdict)) {
			respond_and_forget(index, error_response(too_long(*refused, budget, param)), port);
			return;
		}
		core::invariant(std::holds_alternative<Accepted>(verdict));
		if (delivery == json::Delivery::Whole) {
			phase = Gathering{};
			return;
		}
		if (port.open_stream(live.exchange) == http::Delivery::Gone) {
			cancel(live);
			forget(index);
			return;
		}
		auto stream = StreamSession<Wire>{};
		std::forward<InitStream>(init_stream)(stream);
		phase = std::move(stream);
		flush(index, port);
	}

	auto keep(ResponseLive& live, Ending const& ending) -> void {
		auto const& response = live.assembly.response();
		if (response.storage == json::Storage::Unstored) { return; }
		auto sequence = std::visit([](auto const& end) { return end.sequence; }, ending);
		auto const id = store::ResponseId::parse(response.id);
		core::invariant(id.has_value());
		store_.insert(*id, store::Stored{.response = response, .input = std::move(live.input), .sequence = std::move(sequence)});
	}

	auto produce_response(std::size_t index, Output const& output, Port& port) -> void {
		auto& live = live_[index];
		auto& response = std::get<ResponseLive>(live.session);
		auto made = response.assembly.take(output, sources_);
		if (auto const finished = core::alternative<Finished>(output)) {
			keep(response, finished->ending);
		}
		if (auto const stream = core::alternative<ResponseStream>(response.phase)) {
			for (auto& step : made) {
				stream->push(std::visit([](auto& chosen) { return ResponsePiece{std::move(chosen)}; }, step));
			}
			if (live.producer == Producer::Done) { stream->push(Terminal{}); }
		} else if (live.producer == Producer::Done) {
			respond_and_forget(index, ok(json::encode(response.assembly.response())), port);
			return;
		}
		enforce_bounds_and_flush(index, response.assembly.text_bytes(), port);
	}

	auto finish_chat(std::size_t index, json::FinishReason reason, json::Usage usage, Port& port) -> void {
		auto& chat = std::get<ChatSession>(live_[index].session);
		if (auto const stream = core::alternative<ChatStream>(chat.phase)) {
			stream->push(ChatFinishPiece{.reason = reason});
			if (chat.include_usage == json::IncludeUsage::Yes) { stream->push(ChatUsagePiece{.usage = usage}); }
			stream->push(ChatDonePiece{});
			flush(index, port);
			return;
		}
		respond_and_forget(index, ok(json::encode(std::move(chat).build_completion(reason, usage))), port);
	}

	auto produce_chat(std::size_t index, Output& output, Port& port) -> void {
		auto& live = live_[index];
		auto& chat = std::get<ChatSession>(live.session);
		auto const emit = [&](ChatPiece piece) {
			if (auto const stream = core::alternative<ChatStream>(chat.phase)) { stream->push(std::move(piece)); }
		};
		auto const accept_content = [&](ChatContentPiece piece) {
			if (piece.text.empty()) { return; }
			if (auto const stream = core::alternative<ChatStream>(chat.phase)) { stream->push(std::move(piece)); }
			else { chat.content.append(std::move(piece)); }
		};

		auto finished_now = false;
		core::match(
		    output,
		    [&](Reasoning& r) {
			    chat.text_bytes += r.text.size();
			    if (auto const stream = core::alternative<ChatStream>(chat.phase)) { stream->push(ChatReasoningPiece{.text = std::move(r.text)}); }
			    else { chat.reasoning.append(r.text); }
		    },
		    [&](Content& c) {
			    auto [visible, state] = chat.filter_content(std::move(c));
			    accept_content(std::move(visible));
			    if (state == StopState::Matched) {
				    live.producer = Producer::Cancelling;
				    engine_.cancel(live.exchange);
			    }
		    },
		    [&](CallBegin const& b) {
			    accept_content(std::exchange(chat.pending, {}));
			    core::invariant(b.index == chat.calls.size());
			    auto call_id = fresh_id(sources_, "call");
			    chat.text_bytes += b.name.size();
			    chat.calls.push_back(json::ChatCompletionToolCall{.id = call_id, .name = b.name, .arguments = {}});
			    emit(ChatCallStartPiece{.index = b.index, .id = std::move(call_id), .name = b.name});
		    },
		    [&](CallDelta const& d) {
			    core::invariant(d.index < chat.calls.size());
			    chat.calls[d.index].arguments.append(d.text);
			    chat.text_bytes += d.text.size();
			    emit(ChatCallArgsPiece{.index = d.index, .text = d.text});
		    },
		    [&](CallEnd const& e) {
			    core::invariant(e.index < chat.calls.size());
			    if (auto delta = reconcile_call_text(chat.calls[e.index].arguments, std::string{e.text}, chat.text_bytes)) {
				    emit(ChatCallArgsPiece{.index = e.index, .text = *std::move(delta)});
			    }
		    },
		    [&](Finished const& f) {
			    finished_now = true;
			    accept_content(std::exchange(chat.pending, {}));
			    auto const reason = std::holds_alternative<sched::Truncated>(f.ending) ? json::FinishReason::Length
			                        : !chat.calls.empty()                              ? json::FinishReason::ToolCalls
			                                                                           : json::FinishReason::Stop;
			    finish_chat(index, reason, f.usage, port);
		    },
		    [](auto const&) { core::invariant(false); });
		if (!finished_now) {
			enforce_bounds_and_flush(index, chat.text_bytes, port);
		}
	}

	auto flush(std::size_t index, Port& port) -> void {
		auto& live = live_[index];
		for (;;) {
			auto const result = core::match(
			    live.session,
			    [&](ResponseLive& r) { return std::get<ResponseStream>(r.phase).pump(ResponsesWire{.assembly = r.assembly}, port, live.exchange); },
			    [&](ChatSession& c) {
				    return std::get<ChatStream>(c.phase).pump(ChatWire{.id = c.id, .created = c.created, .logprobs = c.logprobs}, port, live.exchange);
			    });
			switch (result) {
			case Pumped::Idle:
			case Pumped::Blocked: return;
			case Pumped::Outgrown:
				if (live.producer != Producer::Done) { cancel(live); }
				continue;
			case Pumped::Ended: forget(index); return;
			case Pumped::Gone:
				if (live.producer != Producer::Done) { cancel(live); }
				forget(index);
				return;
			}
		}
	}

	auto fail(EngineFailed const& failed, Port& port) -> void {
		readiness_ = failed;
		orphans_.clear();
		outstanding_ = 0;
		auto const server_error = ApiError{
		    .code = Code::ServerError, .message = std::format("the engine failed while answering: {}", failed.reason), .param = std::nullopt};
		for (auto index = live_.size(); index > 0; --index) {
			auto& live = live_[index - 1];
			if (live.producer == Producer::Done) { continue; }
			live.producer = Producer::Done;
			if (!is_streaming(live)) {
				respond_and_forget(index - 1, error_response(server_error), port);
				continue;
			}
			core::match(
			    live.session,
			    [&](ResponseLive& r) { std::get<ResponseStream>(r.phase).push(Failing{.reason = failed.reason}); },
			    [&](ChatSession& c) {
				    auto& s = std::get<ChatStream>(c.phase);
				    s.push(ChatErrorPiece{.error = server_error});
				    s.push(ChatDonePiece{});
			    });
			flush(index - 1, port);
		}
	}

	E engine_;
	S sources_;
	Gate gate_;
	store::BasicStore<L.store> store_;
	std::int64_t started_;
	Readiness readiness_ = Loading{};
	std::optional<Snapshot> snapshot_;
	std::vector<Live> live_;
	std::vector<http::Exchange> orphans_;
	std::size_t outstanding_ = 0;
	std::vector<Pending> pending_;
	std::size_t compiling_ = 0;
	std::unique_ptr<CompilationWorker> compiler_;
};

export template<Engine E, Sources S>
using Service = BasicService<E, S, server_limits>;

}
