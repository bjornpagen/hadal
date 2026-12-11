// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:service;

import std;
import engine.core;
import engine.grammar;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import engine.sha256;
import engine.store;
import :boundary;
import :error;
import :validate;
import :assembly;
import :stream;
import :chat_session;
import :routes;

namespace engine::openai {

/** The create routes' body bounds: the decoder's document bound, padded so it reads the body in place. */
export inline constexpr http::BodyBounds body_bounds{.bytes = json::request_bounds.document_bytes, .padding = json::padding};

/**
 * How long a client may take to deliver one full request (up to `body_bounds.bytes` = 64 MiB for 1M context), and how
 * long an idle keep-alive connection stays open. A request already admitted to the engine has no read deadline.
 * @limitKind provisional
 * @owner src/openai/service.cc
 * @unit milliseconds
 * @scope per-connection HTTP request read and keep-alive idle timeout
 * @guards Slow-loris connection slot retention while allowing large 1M-context (64 MiB) uploads over LAN/WAN.
 * @measure Upload duration of maximal 64 MiB requests and keep-alive reuse intervals on target client networks.
 * @origin pre-existing OpenAI service read timeout
 * @recorded 2026-12-09
 */
export inline constexpr auto read_timeout = std::chrono::milliseconds{60'000};

/**
 * How long pending outbound response bytes may go without socket write progress before the client is abandoned.
 * @limitKind provisional
 * @owner src/openai/service.cc
 * @unit milliseconds
 * @scope per-connection HTTP outbound write-stall timeout
 * @guards Connection-table and GPU-slot retention by silently disconnected or wedged peers.
 * @measure Tail TCP write-stall intervals on live streaming clients under production load.
 * @origin pre-existing OpenAI service write timeout
 * @recorded 2026-12-09
 */
export inline constexpr auto write_timeout = std::chrono::milliseconds{30'000};

/** The server's configuration: listening at `endpoint` with the service's timeouts, its request ids seeded by `sources`. */
export template<Sources S>
[[nodiscard]] auto server_config(net::Endpoint endpoint, S& sources) -> http::ServerConfig {
	return http::ServerConfig{
	    .endpoint = endpoint, .read_timeout = read_timeout, .write_timeout = write_timeout, .id_seed = sources.draw()};
}

/** The http server the service runs behind; the engine posts its updates through this server's poster. */
export using Server = http::Server<Update, body_bounds>;

export using Port = http::Port<body_bounds>;

/** The service's bounds, each a compile-time fact of the server. */
export struct Limits {
	/** Engine requests outstanding at once (submitted, without their terminal output): past it, creates are refused. */
	std::size_t requests;
	/** Bytes a streaming client may leave unread before its stream ends with `stream_backlog`. */
	std::size_t backlog_bytes;
	store::Bounds store;
};

/**
 * Maximum unread streaming backlog bytes buffered per slow client before cancelling generation with `stream_backlog`.
 * @limitKind provisional
 * @owner src/openai/service.cc
 * @unit bytes
 * @scope per-stream unread SSE backlog cap (`Limits::backlog_bytes`)
 * @guards Worst-case host RAM across all concurrent streams (`http::max_connections * 4 MiB = 512 MiB`) while
 *         absorbing transient client pauses without dropping live streams.
 * @measure Peak streaming backlog depth under realistic client read jitter on the dual-3090 serving host.
 * @origin pre-existing service stream backlog bound
 * @recorded 2026-12-09
 */
inline constexpr std::size_t server_backlog_bytes = std::size_t{4} << 20U;

/**
 * The server's admission bounds, unified with `http::max_connections` (`128`) and `intake_capacity` (`256`): at most
 * one outstanding request per open connection, with intake room for both submit and cancel on every request.
 * @limitKind derived
 * @owner src/openai/service.cc
 * @unit requests / bytes
 * @scope default `Service` admission and streaming bounds
 * @derivation `.requests = http::max_connections` (`128`), `.backlog_bytes = server_backlog_bytes`,
 *             `.store = store::server_bounds`
 * @from src/http/connections.cc engine::http::max_connections, src/openai/boundary.cc engine::openai::intake_capacity
 */
export inline constexpr Limits server_limits{
    .requests = http::max_connections,
    .backlog_bytes = server_backlog_bytes,
    .store = store::server_bounds,
};

static_assert(server_limits.requests == http::max_connections, "outstanding requests never exceed open connections");
static_assert(server_limits.requests * 2 == intake_capacity, "every outstanding request may owe both submit and cancel");

/** Submitted; the engine has neither accepted nor refused it. */
struct Waiting {
	json::Delivery delivery;
};

/** Accepted, answered whole once it finishes. */
struct Gathering {};

using Phase = std::variant<Waiting, Gathering, Streaming>;

/** Whether the engine still owes a request its terminal output. */
enum class Producer : std::uint8_t {
	Running,
	/** Finished, or cancelled by the service: anything more the engine posts for it is not this exchange's to hear. */
	Done,
};

/** One live `POST /v1/responses` exchange. */
struct ResponseLive {
	Assembly assembly;
	std::vector<json::StoredInput> input;
	Phase phase;
	http::Derivation derivation;
};

/** A request the service owes an answer, keyed by its exchange. */
struct Live {
	http::Exchange exchange;
	Producer producer;
	std::variant<ResponseLive, ChatSession> session;
};

[[nodiscard]] auto terminal(Output const& output) -> bool {
	return std::holds_alternative<PromptTooLong>(output) || std::holds_alternative<Finished>(output) ||
	       std::holds_alternative<Overran>(output) || std::holds_alternative<Cancelled>(output);
}

[[nodiscard]] auto overrun(Overran const& overran) -> ApiError {
	// The engine answers `overran` only for a grammar that outgrew its bounds, never for a token it refused.
	core::invariant(outgrown(overran.fault));
	auto const bound = overran.fault.fault == grammar::MatchFault::LexerTooLarge ? "its lexer's" : "a parser row's";
	return ApiError{
	    .code = Code::GrammarOverrun,
	    .message = std::format("the request's grammar outgrew {} bound while the reply was decoded; the reply ended there", bound),
	    .param = std::nullopt,
	};
}

[[nodiscard]] auto not_found(std::string_view id) -> ApiError {
	return ApiError{
	    .code = Code::ResponseNotFound, .message = std::format("no stored response has the id '{}'", id), .param = std::nullopt};
}

[[nodiscard]] auto ok(std::string body) -> http::Response {
	return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = std::move(body)};
}

/** Extracts a base64 HDT1 derivation tape for the first completed custom Lark tool call in `response`, if any. */
[[nodiscard]] auto derivation_tape_header(json::Response const& response) -> std::optional<std::string> {
	if (response.status != json::ResponseStatus::Completed) {
		return std::nullopt;
	}
	for (auto const& item : response.output) {
		auto const call = core::alternative<json::CustomCallOutput>(item);
		if (!call) {
			continue;
		}
		auto const tool = std::ranges::find(response.tools, call->name, &json::Tool::name);
		if (tool == response.tools.end()) {
			continue;
		}
		auto const custom = core::alternative<json::CustomTool>(tool->input);
		if (!custom || !custom->grammar || custom->grammar->syntax != json::GrammarSyntax::Lark) {
			continue;
		}
		auto const compiled = grammar::compile_lark(custom->grammar->definition);
		if (!compiled) {
			return std::nullopt;
		}
		auto const digest = sha256::digest(custom->grammar->definition);
		auto sha_bytes = std::array<std::uint8_t, 32>{};
		std::ranges::transform(digest.bytes, sha_bytes.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
		auto const tape = grammar::extract_derivation_tape(*compiled, call->input, sha_bytes);
		if (!tape) {
			return std::nullopt;
		}
		return grammar::base64_encode(*tape);
	}
	return std::nullopt;
}

[[nodiscard]] auto too_long(PromptTooLong refused, std::optional<std::int64_t> budget, std::string_view param) -> ApiError {
	auto message = budget ? std::format("the prompt's {} tokens and max_output_tokens {} exceed the context of {} tokens",
	                                    refused.prompt_tokens, *budget, model::max_positions)
	                      : std::format("the prompt's {} tokens leave no room in the context of {} tokens", refused.prompt_tokens,
	                                    model::max_positions);
	return ApiError{.code = Code::ContextLengthExceeded, .message = std::move(message), .param = std::string{param}};
}

[[nodiscard]] auto outgrown() -> ApiError {
	return ApiError{.code = Code::ResponseTooLarge, .message = "the response grew past what one response may carry", .param = std::nullopt};
}

[[nodiscard]] auto backlogged() -> ApiError {
	return ApiError{
	    .code = Code::StreamBacklog, .message = "the client read the stream too slowly; the response was cancelled", .param = std::nullopt};
}

/**
 * The OpenAI Responses (`/v1/responses`) and Chat Completions (`/v1/chat/completions`) APIs over an engine, as an
 * `http::Service` on the server's owner thread: validates and refuses at the boundary, submits typed requests, turns
 * the engine's outputs into whole responses and streams, and keeps stored responses.
 */
export template<Engine E, Sources S, Limits L>
class BasicService {
public:
	[[nodiscard]] static auto open(E engine, S sources) -> core::Result<BasicService, json::ReadError> {
		auto gate = Gate::make();
		if (!gate) {
			return std::unexpected(gate.error());
		}
		return BasicService{std::move(engine), std::move(sources), *std::move(gate)};
	}

	[[nodiscard]] auto serve(http::Exchange exchange, http::Request<body_bounds> request) -> http::Answer {
		if (std::holds_alternative<http::Health>(request.route)) {
			return health_response(readiness_);
		}
		if (auto const refused = unready(readiness_)) {
			return error_response(*refused);
		}
		return std::visit(
		    [&](auto& route) {
			    return answer(exchange, request.id, request.derivation, route);
		    },
		    request.route);
	}

	auto deliver(Update update, Port& port) -> void {
		if (auto const outputs = core::alternative<Outputs>(update)) {
			for (auto& item : outputs->items) {
				advance(item, port);
			}
		} else if (auto const snapshot = core::alternative<Snapshot>(update)) {
			snapshot_ = std::move(*snapshot);
		} else if (std::holds_alternative<Ready>(update)) {
			// The engine starts once; a second start, or one after it failed, is a bug in whoever posted it.
			core::invariant(std::holds_alternative<Loading>(readiness_));
			readiness_ = Ready{};
		} else {
			fail(std::get<EngineFailed>(update), port);
		}
	}

	auto drained(http::Exchange exchange, Port& port) -> void {
		auto const index = find(exchange);
		if (!index) {
			return;
		}
		auto& live = live_[*index];
		if (auto const response = core::alternative<ResponseLive>(live.session)) {
			auto const stream = core::alternative<Streaming>(response->phase);
			// Only a stream refuses events, so only a stream is drained.
			core::invariant(stream.has_value());
			stream->flowing = Flowing::Moving;
			flush_response(*index, port);
			return;
		}
		auto& chat = std::get<ChatSession>(live.session);
		auto const stream = core::alternative<ChatStreaming>(chat.phase);
		core::invariant(stream.has_value());
		stream->flowing = Flowing::Moving;
		flush_chat(*index, port);
	}

	auto abandoned(http::Exchange exchange) -> void {
		auto const index = find(exchange);
		if (!index) {
			return;
		}
		if (live_[*index].producer == Producer::Running) {
			cancel(live_[*index]);
		}
		forget(*index);
	}

	/** The engine, for the caller that owns the service. */
	[[nodiscard]] auto engine() -> E& {
		return engine_;
	}

private:
	BasicService(E engine, S sources, Gate gate)
	    : engine_{std::move(engine)}, sources_{std::move(sources)}, gate_{std::move(gate)}, started_{sources_.unix_seconds()} {
		live_.reserve(http::max_connections);
		orphans_.reserve(L.requests);
	}

	[[nodiscard]] auto busy_response() const -> http::Answer {
		return error_response(ApiError{
		    .code = Code::EngineBusy,
		    .message = std::format("the engine holds {} requests, its bound; retry once some finish", L.requests),
		    .param = std::nullopt,
		});
	}

	[[nodiscard]] auto answer(http::Exchange exchange, http::RequestId const& id, http::Derivation derivation,
	                          http::CreateResponse<body_bounds>& route) -> http::Answer {
		if (outstanding_ >= L.requests) {
			return busy_response();
		}
		auto const& body = route.body;
		auto admitted = gate_.admit_padded(json::PaddedView::over(body.padded(), body.length()), id.text(), sources_, store_);
		if (!admitted) {
			return error_response(admitted.error());
		}
		// A connection carries one exchange at a time, so the requests owed an answer never outnumber connections.
		core::invariant(live_.size() < http::max_connections);
		live_.push_back(Live{
		    .exchange = exchange,
		    .producer = Producer::Running,
		    .session =
		        ResponseLive{
		            .assembly = Assembly{std::move(admitted->response)},
		            .input = std::move(admitted->input),
		            .phase = Waiting{.delivery = admitted->delivery},
		            .derivation = derivation,
		        },
		});
		outstanding_ += 1;
		engine_.submit(exchange, std::move(admitted->submission));
		return http::Deferred{};
	}

	[[nodiscard]] auto answer(http::Exchange exchange, http::RequestId const& id, http::Derivation /*derivation*/,
	                          http::CreateChatCompletion<body_bounds>& route) -> http::Answer {
		if (outstanding_ >= L.requests) {
			return busy_response();
		}
		auto const& body = route.body;
		auto admitted = gate_.admit_chat_padded(json::PaddedView::over(body.padded(), body.length()), id.text(), sources_);
		if (!admitted) {
			return error_response(admitted.error());
		}
		core::invariant(live_.size() < http::max_connections);
		auto submission = std::move(admitted->submission);
		live_.push_back(Live{
		    .exchange = exchange,
		    .producer = Producer::Running,
		    .session = ChatSession::from(std::move(*admitted)),
		});
		outstanding_ += 1;
		engine_.submit(exchange, std::move(submission));
		return http::Deferred{};
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::RetrieveResponse const& route) -> http::Answer {
		if (auto const checked = check_retrieve(route.query); !checked) {
			return error_response(checked.error());
		}
		auto const stored = lookup(route.id);
		if (!stored) {
			return error_response(not_found(route.id.text));
		}
		return ok(json::encode(stored->response));
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::DeleteResponse const& route) -> http::Answer {
		auto const id = store::ResponseId::parse(route.id.text);
		if (!id || store_.remove(*id) == store::Removal::Absent) {
			return error_response(not_found(route.id.text));
		}
		return ok(json::encode_deleted(route.id.text));
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::ListInputItems const& route) -> http::Answer {
		auto const paging = paging_of(route.query);
		if (!paging) {
			return error_response(paging.error());
		}
		auto const stored = lookup(route.id);
		if (!stored) {
			return error_response(not_found(route.id.text));
		}
		auto page = page_of(stored->input, *paging);
		if (!page) {
			return error_response(page.error());
		}
		return ok(*std::move(page));
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::CancelResponse const& /*route*/) const -> http::Answer {
		return error_response(ApiError{
		    .code = Code::UnsupportedParameter,
		    .message = "only background responses can be cancelled, and background responses are not supported",
		    .param = "background",
		});
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::ListModels const& /*route*/) const -> http::Answer {
		return ok(models_body(started_));
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::Health const& /*route*/) const -> http::Answer {
		return health_response(readiness_);
	}

	[[nodiscard]] auto answer(http::Exchange /*exchange*/, http::RequestId const& /*id*/, http::Derivation /*derivation*/,
	                          http::ServerStatus const& /*route*/) const -> http::Answer {
		return ok(status_body(snapshot_));
	}

	[[nodiscard]] auto lookup(http::ResourceId const& named) -> std::optional<store::Stored const&> {
		auto const id = store::ResponseId::parse(named.text);
		if (!id) {
			return std::nullopt;
		}
		return store_.find(*id);
	}

	[[nodiscard]] auto find(http::Exchange exchange) const -> std::optional<std::size_t> {
		auto const found = std::ranges::find(live_, exchange, &Live::exchange);
		if (found == live_.end()) {
			return std::nullopt;
		}
		return core::narrow<std::size_t>(found - live_.begin());
	}

	auto forget(std::size_t index) -> void {
		if (index + 1 != live_.size()) {
			live_[index] = std::move(live_.back());
		}
		live_.pop_back();
	}

	/** Lets go of a request whose answer is settled without the engine: what it still posts for it is dropped. */
	auto cancel(Live& live) -> void {
		core::invariant(live.producer == Producer::Running && orphans_.size() < L.requests);
		engine_.cancel(live.exchange);
		orphans_.push_back(live.exchange);
		live.producer = Producer::Done;
	}

	auto advance(Addressed& item, Port& port) -> void {
		// A cancelled request's outputs end with its terminal one, which frees its place in the bound.
		if (auto const orphan = std::ranges::find(orphans_, item.exchange); orphan != orphans_.end()) {
			if (terminal(item.output)) {
				orphans_.erase(orphan);
				outstanding_ -= 1;
			}
			return;
		}
		auto const index = find(item.exchange);
		// The engine posts only for requests it holds, and nothing after a request's terminal output.
		core::invariant(index.has_value() && live_[*index].producer == Producer::Running);
		auto& live = live_[*index];
		if (terminal(item.output)) {
			outstanding_ -= 1;
		}
		if (auto const response = core::alternative<ResponseLive>(live.session)) {
			if (auto const waiting = core::alternative<Waiting>(response->phase)) {
				start_response(*index, waiting->delivery, item.output, port);
				return;
			}
			produce_response(*index, item.output, port);
			return;
		}
		auto& chat = std::get<ChatSession>(live.session);
		if (auto const waiting = core::alternative<ChatWaiting>(chat.phase)) {
			start_chat(*index, waiting->delivery, item.output, port);
			return;
		}
		produce_chat(*index, item.output, port);
	}

	/** The engine's first output for a Responses request: accepted or refused. */
	auto start_response(std::size_t index, json::Delivery delivery, Output const& verdict, Port& port) -> void {
		auto& live = live_[index];
		auto& response = std::get<ResponseLive>(live.session);
		if (auto const refused = core::alternative<PromptTooLong>(verdict)) {
			live.producer = Producer::Done;
			std::ignore =
			    port.respond(live.exchange, error_response(too_long(*refused, response.assembly.response().max_output_tokens, "input")));
			forget(index);
			return;
		}
		core::invariant(std::holds_alternative<Accepted>(verdict));
		switch (delivery) {
		case json::Delivery::Whole:
			response.phase = Gathering{};
			return;
		case json::Delivery::Stream:
			break;
		}
		if (port.open_stream(live.exchange) == http::Delivery::Gone) {
			cancel(live);
			forget(index);
			return;
		}
		auto stream = Streaming{.backlog = {}, .sequence = 0, .flowing = Flowing::Moving};
		if (auto const opened = opening(response.assembly)) {
			for (auto const& event : *opened) {
				stream.backlog.push(event);
			}
		} else {
			cancel(live);
			stream.backlog.push(Fault{.error = outgrown()});
		}
		response.phase = std::move(stream);
		flush_response(index, port);
	}

	/** The engine's first output for a Chat Completions request: accepted or refused. */
	auto start_chat(std::size_t index, json::Delivery delivery, Output const& verdict, Port& port) -> void {
		auto& live = live_[index];
		auto& chat = std::get<ChatSession>(live.session);
		if (auto const refused = core::alternative<PromptTooLong>(verdict)) {
			live.producer = Producer::Done;
			std::ignore = port.respond(live.exchange, error_response(too_long(*refused, chat.max_tokens, "messages")));
			forget(index);
			return;
		}
		core::invariant(std::holds_alternative<Accepted>(verdict));
		switch (delivery) {
		case json::Delivery::Whole:
			chat.phase = ChatGathering{};
			return;
		case json::Delivery::Stream:
			break;
		}
		if (port.open_stream(live.exchange) == http::Delivery::Gone) {
			cancel(live);
			forget(index);
			return;
		}
		auto stream = ChatStreaming{.backlog = {}, .flowing = Flowing::Moving};
		stream.backlog.push(ChatRolePiece{});
		chat.phase = std::move(stream);
		flush_chat(index, port);
	}

	[[nodiscard]] auto steps(Live& live, Output const& output) -> std::vector<Step> {
		auto& response = std::get<ResponseLive>(live.session);
		auto made = response.assembly.take(output, sources_);
		if (auto const finished = core::alternative<Finished>(output)) {
			live.producer = Producer::Done;
			keep(response, finished->ending);
		}
		return made;
	}

	/** Stores a finished Responses object that asked to be stored, with its input items and exact sequence. */
	auto keep(ResponseLive& live, Ending const& ending) -> void {
		auto const& response = live.assembly.response();
		if (response.storage == json::Storage::Unstored) {
			return;
		}
		auto sequence = std::visit(
		    [](auto const& end) {
			    return end.sequence;
		    },
		    ending);
		auto const id = store::ResponseId::parse(response.id);
		// The service issued the id.
		core::invariant(id.has_value());
		store_.insert(*id, store::Stored{.response = response, .input = std::move(live.input), .sequence = std::move(sequence)});
	}

	/** What an accepted Responses reply makes of its response. */
	auto produce_response(std::size_t index, Output const& output, Port& port) -> void {
		auto& live = live_[index];
		auto& response = std::get<ResponseLive>(live.session);
		if (auto const overran = core::alternative<Overran>(output)) {
			live.producer = Producer::Done;
			if (auto const stream = core::alternative<Streaming>(response.phase)) {
				stream->backlog.push(Fault{.error = overrun(*overran)});
				flush_response(index, port);
				return;
			}
			std::ignore = port.respond(live.exchange, error_response(overrun(*overran)));
			forget(index);
			return;
		}
		auto made = steps(live, output);
		auto const outgrew = live.producer == Producer::Running && response.assembly.text_bytes() > http::max_response_body_bytes;
		if (std::holds_alternative<Gathering>(response.phase)) {
			if (outgrew) {
				cancel(live);
				std::ignore = port.respond(live.exchange, error_response(outgrown()));
				forget(index);
			} else if (live.producer == Producer::Done) {
				auto answered = ok(json::encode(response.assembly.response()));
				if (response.derivation == http::Derivation::Requested) {
					answered.derivation_tape = derivation_tape_header(response.assembly.response());
				}
				std::ignore = port.respond(live.exchange, answered);
				forget(index);
			}
			return;
		}
		auto& stream = std::get<Streaming>(response.phase);
		stream.backlog.push(std::move(made));
		if (live.producer == Producer::Done) {
			stream.backlog.push(Terminal{});
		} else if (outgrew) {
			cancel(live);
			stream.backlog.push(Fault{.error = outgrown()});
		} else if (stream.backlog.bytes() > L.backlog_bytes) {
			cancel(live);
			stream.backlog.clear();
			stream.backlog.push(Fault{.error = backlogged()});
		}
		flush_response(index, port);
	}

	/** What an accepted Chat Completions reply makes of its completion or SSE stream. */
	auto produce_chat(std::size_t index, Output const& output, Port& port) -> void {
		auto& live = live_[index];
		auto& chat = std::get<ChatSession>(live.session);
		auto const streaming = std::holds_alternative<ChatStreaming>(chat.phase);
		if (auto const overran = core::alternative<Overran>(output)) {
			live.producer = Producer::Done;
			if (streaming) {
				auto& stream = std::get<ChatStreaming>(chat.phase);
				stream.backlog.push(ChatErrorPiece{.error = overrun(*overran)});
				stream.backlog.push(ChatDonePiece{});
				flush_chat(index, port);
				return;
			}
			std::ignore = port.respond(live.exchange, error_response(overrun(*overran)));
			forget(index);
			return;
		}

		auto emit_piece = [&](ChatPiece piece) {
			if (streaming) {
				std::get<ChatStreaming>(chat.phase).backlog.push(std::move(piece));
			}
		};

		if (auto const reasoning = core::alternative<Reasoning>(output)) {
			chat.reasoning.append(reasoning->text);
			chat.text_bytes += reasoning->text.size();
			emit_piece(ChatReasoningPiece{.text = reasoning->text});
		} else if (auto const content = core::alternative<Content>(output)) {
			auto emitted = chat.filter_content(content->text);
			if (!emitted.empty()) {
				chat.content.append(emitted);
				chat.text_bytes += emitted.size();
				emit_piece(ChatContentPiece{.text = std::move(emitted)});
			}
			if (chat.stop_state == StopState::Matched) {
				cancel(live);
				if (!streaming) {
					auto const done = chat.build_completion(json::FinishReason::Stop, json::Usage{});
					std::ignore = port.respond(live.exchange, ok(json::encode(done)));
					forget(index);
					return;
				}
				emit_piece(ChatFinishPiece{.reason = json::FinishReason::Stop});
				emit_piece(ChatDonePiece{});
				flush_chat(index, port);
				return;
			}
		} else if (auto const begin = core::alternative<CallBegin>(output)) {
			core::invariant(begin->index == chat.calls.size());
			auto call_id = fresh_id(sources_, "call");
			chat.text_bytes += begin->name.size();
			chat.calls.push_back(json::ChatCompletionToolCall{.id = call_id, .name = begin->name, .arguments = {}});
			emit_piece(ChatCallStartPiece{.index = begin->index, .id = std::move(call_id), .name = begin->name});
		} else if (auto const delta = core::alternative<CallDelta>(output)) {
			core::invariant(delta->index < chat.calls.size());
			chat.calls[delta->index].arguments.append(delta->text);
			chat.text_bytes += delta->text.size();
			emit_piece(ChatCallArgsPiece{.index = delta->index, .text = delta->text});
		} else if (auto const end = core::alternative<CallEnd>(output)) {
			core::invariant(end->index < chat.calls.size());
			auto& current = chat.calls[end->index].arguments;
			if (current.empty() && !end->text.empty()) {
				chat.text_bytes += end->text.size();
				current = end->text;
				emit_piece(ChatCallArgsPiece{.index = end->index, .text = end->text});
			} else if (end->text.size() > current.size() && std::string_view{end->text}.starts_with(current)) {
				auto rest = end->text.substr(current.size());
				chat.text_bytes += rest.size();
				current = end->text;
				emit_piece(ChatCallArgsPiece{.index = end->index, .text = std::move(rest)});
			} else if (current != end->text) {
				current = end->text;
			}
		} else {
			auto const& finished = std::get<Finished>(output);
			live.producer = Producer::Done;
			if (!chat.stop_buffer.empty()) {
				chat.content.append(chat.stop_buffer);
				chat.text_bytes += chat.stop_buffer.size();
				emit_piece(ChatContentPiece{.text = std::exchange(chat.stop_buffer, {})});
			}
			auto const reason = std::holds_alternative<sched::Truncated>(finished.ending) ? json::FinishReason::Length
			                    : !chat.calls.empty()                                     ? json::FinishReason::ToolCalls
			                                                                              : json::FinishReason::Stop;
			if (!streaming) {
				auto const done = chat.build_completion(reason, finished.usage);
				std::ignore = port.respond(live.exchange, ok(json::encode(done)));
				forget(index);
				return;
			}
			emit_piece(ChatFinishPiece{.reason = reason});
			if (chat.include_usage == json::IncludeUsage::Yes) {
				emit_piece(ChatUsagePiece{.usage = finished.usage});
			}
			emit_piece(ChatDonePiece{});
			flush_chat(index, port);
			return;
		}

		auto const outgrew = live.producer == Producer::Running && chat.text_bytes > http::max_response_body_bytes;
		if (!streaming) {
			if (outgrew) {
				cancel(live);
				std::ignore = port.respond(live.exchange, error_response(outgrown()));
				forget(index);
			}
			return;
		}
		auto& stream = std::get<ChatStreaming>(chat.phase);
		if (outgrew) {
			cancel(live);
			stream.backlog.push(ChatErrorPiece{.error = outgrown()});
			stream.backlog.push(ChatDonePiece{});
		} else if (stream.backlog.bytes() > L.backlog_bytes) {
			cancel(live);
			stream.backlog.clear();
			stream.backlog.push(ChatErrorPiece{.error = backlogged()});
			stream.backlog.push(ChatDonePiece{});
		}
		flush_chat(index, port);
	}

	/** Sends what a Responses stream holds, unless its client is behind; forgets it once it ends or is gone. */
	auto flush_response(std::size_t index, Port& port) -> void {
		auto& live = live_[index];
		auto& response = std::get<ResponseLive>(live.session);
		auto& stream = std::get<Streaming>(response.phase);
		for (;;) {
			switch (pump(stream, response.assembly, port, live.exchange)) {
			case Pumped::Idle:
			case Pumped::Blocked:
				return;
			case Pumped::Outgrown:
				if (live.producer == Producer::Running) {
					cancel(live);
				}
				continue;
			case Pumped::Ended:
				forget(index);
				return;
			case Pumped::Gone:
				if (live.producer == Producer::Running) {
					cancel(live);
				}
				forget(index);
				return;
			}
		}
	}

	/** Sends what a Chat Completions stream holds, unless its client is behind; forgets it once it ends or is gone. */
	auto flush_chat(std::size_t index, Port& port) -> void {
		auto& live = live_[index];
		auto& chat = std::get<ChatSession>(live.session);
		for (;;) {
			switch (pump_chat(chat, port, live.exchange)) {
			case Pumped::Idle:
			case Pumped::Blocked:
				return;
			case Pumped::Outgrown:
				if (live.producer == Producer::Running) {
					cancel(live);
				}
				continue;
			case Pumped::Ended:
				forget(index);
				return;
			case Pumped::Gone:
				if (live.producer == Producer::Running) {
					cancel(live);
				}
				forget(index);
				return;
			}
		}
	}

	/**
	 * The engine failed: it answers nothing more. Every request it still owed an answer ends now (a stream with its
	 * failure event, a whole response with a 500), every request it held is let go, and new ones are refused.
	 */
	auto fail(EngineFailed const& failed, Port& port) -> void {
		readiness_ = failed;
		orphans_.clear();
		outstanding_ = 0;
		for (auto index = live_.size(); index > 0; --index) {
			auto& live = live_[index - 1];
			if (live.producer == Producer::Done) {
				continue;
			}
			live.producer = Producer::Done;
			auto const server_error = ApiError{
			    .code = Code::ServerError,
			    .message = std::format("the engine failed while answering: {}", failed.reason),
			    .param = std::nullopt,
			};
			if (auto const response = core::alternative<ResponseLive>(live.session)) {
				if (auto const stream = core::alternative<Streaming>(response->phase)) {
					stream->backlog.push(Failing{.reason = failed.reason});
					flush_response(index - 1, port);
					continue;
				}
				std::ignore = port.respond(live.exchange, error_response(server_error));
				forget(index - 1);
				continue;
			}
			auto& chat = std::get<ChatSession>(live.session);
			if (auto const stream = core::alternative<ChatStreaming>(chat.phase)) {
				stream->backlog.push(ChatErrorPiece{.error = server_error});
				stream->backlog.push(ChatDonePiece{});
				flush_chat(index - 1, port);
				continue;
			}
			std::ignore = port.respond(live.exchange, error_response(server_error));
			forget(index - 1);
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
	/** Requests the service cancelled whose terminal output the engine has not posted yet. */
	std::vector<http::Exchange> orphans_;
	/** Engine requests submitted without their terminal output: the live ones still running, and the orphans. */
	std::size_t outstanding_ = 0;
};

/** The service with the server's bounds. */
export template<Engine E, Sources S>
using Service = BasicService<E, S, server_limits>;

}
