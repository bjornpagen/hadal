// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.http;
import engine.http_test_client;
import engine.json;
import engine.json_model;
import engine.net;
import engine.testing;
import engine.thread_pool;

namespace core = engine::core;
namespace http = engine::http;
namespace jm = engine::json_model;
namespace net = engine::net;
namespace client = engine::http_test_client;
using namespace std::chrono_literals;

namespace {

constexpr http::BodyBounds bounds{.bytes = std::size_t{1} << 20U, .padding = 64};

struct Reply { http::Exchange exchange; http::Response response; };
struct Open { http::Exchange exchange; };
struct Emit { http::Exchange exchange; std::string data; std::optional<std::string> event = std::nullopt; };
struct End { http::Exchange exchange; };
struct StopLoop {};
using Message = std::variant<Reply, Open, Emit, End, StopLoop>;

enum class Mode : std::uint8_t { Echo, Stream, AutoStream, Defer, Oversized };
enum class Departure : std::uint8_t { Close, Reset };
enum class Breaks : std::uint8_t { None, Scattered };

struct Recorder {
	Mode mode;
	std::optional<http::Poster<Message>> auto_poster = std::nullopt;
	bool stop_requested = false;
	std::vector<http::Exchange> exchanges;
	std::vector<http::Request<bounds>> requests;
	std::vector<http::Exchange> gone;
	std::vector<http::Exchange> resumed;
	std::vector<http::Flow> flows;
	std::vector<http::Delivery> deliveries;

	[[nodiscard]] auto serve(http::Exchange exchange, http::Request<bounds> request) -> http::Answer {
		exchanges.push_back(exchange);
		requests.push_back(request);
		auto const id = std::string{request.id.text()};
		return core::match(
		    request.route,
		    [&](http::Health const&) -> http::Answer { return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Text, .body = "health " + id}; },
		    [&](http::ListModels const&) -> http::Answer { return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = "models " + id}; },
		    [](http::ServerStatus const&) -> http::Answer { return http::Deferred{}; },
		    [&](auto const& route) -> http::Answer {
			    auto const body = [&] -> std::optional<std::string_view> {
				    if constexpr (requires { route.body.text(); }) { return route.body.text(); }
				    return std::nullopt;
			    }();
			    if (!body) { return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = "answered " + id}; }
			    switch (mode) {
			    case Mode::Echo: return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = std::string{*body}};
			    case Mode::Stream: return http::OpenStream{};
			    case Mode::AutoStream:
				    if (auto_poster) {
					    std::ignore = auto_poster->post(Emit{.exchange = exchange, .data = R"({"delta":"hi"})", .event = "response.output_text.delta"});
					    std::ignore = auto_poster->post(Emit{.exchange = exchange, .data = "line1\nline2", .event = "custom.multi"});
					    std::ignore = auto_poster->post(Emit{.exchange = exchange, .data = "[DONE]"});
					    std::ignore = auto_poster->post(End{.exchange = exchange});
				    }
				    return http::OpenStream{};
			    case Mode::Defer: return http::Deferred{};
			    case Mode::Oversized:
				    return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Text, .body = std::string(http::max_response_body_bytes + 1, 'x')};
			    }
			    std::unreachable();
		    });
	}

	auto deliver(Message message, http::Port<bounds>& port) -> void {
		core::match(
		    message,
		    [&](Reply const& r) { deliveries.push_back(port.respond(r.exchange, r.response)); },
		    [&](Open const& o) { deliveries.push_back(port.open_stream(o.exchange)); },
		    [&](Emit const& e) { flows.push_back(port.send(e.exchange, http::Event{.data = e.data, .event = e.event})); },
		    [&](End const& e) { deliveries.push_back(port.finish(e.exchange)); },
		    [&](StopLoop const&) { stop_requested = true; });
	}
	auto drained(http::Exchange exchange, http::Port<bounds>&) -> void { resumed.push_back(exchange); }
	auto abandoned(http::Exchange exchange) -> void { gone.push_back(exchange); }
};
static_assert(http::Service<Recorder, Message, bounds>);

struct Timeouts { std::chrono::milliseconds read; std::chrono::milliseconds write; };
constexpr auto quick = Timeouts{.read = 2000ms, .write = 2000ms};

struct Harness {
	http::Server<Message, bounds> server;
	Recorder service;
	http::Poster<Message> poster;

	template<class Done>
	[[nodiscard]] auto pump(client::Client& peer, Done done, std::chrono::milliseconds budget) -> bool {
		for (auto const deadline = net::Clock::now() + budget;;) {
			peer.pull();
			if (done()) { return true; }
			if (net::Clock::now() >= deadline || !server.turn(service, net::Clock::now() + 2ms)) { return false; }
		}
	}

	auto idle(std::chrono::milliseconds span) -> void {
		for (auto const deadline = net::Clock::now() + span; net::Clock::now() < deadline;) {
			std::ignore = server.turn(service, net::Clock::now() + 2ms);
		}
	}

	auto wait_gone(std::chrono::milliseconds budget) -> void {
		for (auto const deadline = net::Clock::now() + budget; service.gone.empty() && net::Clock::now() < deadline;) {
			std::ignore = server.turn(service, net::Clock::now() + 2ms);
		}
	}

	[[nodiscard]] auto push(client::Client& peer, std::string_view bytes) -> bool {
		auto sent = std::size_t{0};
		for (auto const deadline = net::Clock::now() + 5000ms; sent < bytes.size() && net::Clock::now() < deadline;) {
			sent += peer.push(bytes.substr(sent));
			std::ignore = server.turn(service, net::Clock::now() + 1ms);
		}
		return sent == bytes.size();
	}

	[[nodiscard]] auto post(Message message) const -> bool { return poster.post(std::move(message)) == net::Posted::Accepted; }
};

[[nodiscard]] auto harness(Mode mode, Timeouts t) -> std::unique_ptr<Harness> {
	auto server = http::Server<Message, bounds>::open(
	    {.endpoint = {.address = net::loopback, .port = 0}, .read_timeout = t.read, .write_timeout = t.write, .id_seed = 7});
	if (!server) { return nullptr; }
	auto const poster = server->poster();
	return std::make_unique<Harness>(Harness{
	    .server = std::move(*server),
	    .service = Recorder{.mode = mode, .auto_poster = mode == Mode::AutoStream ? std::optional{poster} : std::nullopt, .stop_requested = false,
	                        .exchanges = {}, .requests = {}, .gone = {}, .resumed = {}, .flows = {}, .deliveries = {}},
	    .poster = poster,
	});
}

[[nodiscard]] auto bodiless(std::string_view m, std::string_view t, std::string_view ex) -> std::string {
	return std::format("{} {} HTTP/1.1\r\nHost: test\r\n{}\r\n", m, t, ex);
}
[[nodiscard]] auto get(std::string_view t, std::string_view ex) -> std::string { return bodiless("GET", t, ex); }
[[nodiscard]] auto post_json(std::string_view p, std::string_view b, std::string_view ex) -> std::string {
	return std::format("POST {} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}\r\n{}", p, b.size(), ex, b);
}
[[nodiscard]] auto create(std::string_view b, std::string_view ex) -> std::string { return post_json("/v1/responses", b, ex); }
[[nodiscard]] auto responses(client::Client const& p) -> client::Responses { return client::parse_responses(p.received); }
[[nodiscard]] auto has_responses(client::Client const& p, std::size_t n) { return [&p, n] { return responses(p).complete.size() >= n; }; }
[[nodiscard]] auto closed(client::Client const& p) { return [&p] { return p.peer == client::Peer::Closed; }; }
[[nodiscard]] auto field(client::Parsed const& r, std::string const& name) -> std::string {
	auto const it = r.fields.find(name);
	return it == r.fields.end() ? std::string{} : it->second;
}
[[nodiscard]] auto is_issued_id(std::string_view id) -> bool {
	return id.size() == 16 && std::ranges::all_of(id, [](char c) { return core::ascii_digit(c) || (c >= 'a' && c <= 'f'); });
}

struct OpenedStream { std::unique_ptr<Harness> h; client::Client peer; http::Exchange exchange; };

[[nodiscard]] auto open_exchange(Mode mode, Timeouts timeouts, std::string_view req) -> std::optional<OpenedStream> {
	auto h = harness(mode, timeouts);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	if (!peer || !h->push(*peer, req) || !h->pump(*peer, [&] { return !h->service.exchanges.empty(); }, 2000ms)) { return std::nullopt; }
	auto const ex = h->service.exchanges.front();
	return OpenedStream{.h = std::move(h), .peer = std::move(*peer), .exchange = ex};
}

[[nodiscard]] auto is_error_object(engine::json::Reader<engine::json::request_bounds>& reader, client::Parsed const& r,
                                   std::string_view type, std::string_view code) -> bool {
	auto const m = jm::read_model(reader, r.body);
	if (!m) { return false; }
	auto const root = m->object_at({});
	auto const err = m->object_at("error");
	auto const msg = m->string_at({"error", "message"});
	return field(r, "content-type") == "application/json" && is_issued_id(field(r, "x-request-id")) && root && root->size() == 1 && err &&
	       err->size() == 4 && msg && !msg->empty() && m->string_at({"error", "type"}) == type && m->string_at({"error", "code"}) == code &&
	       m->is_null_at({"error", "param"});
}

[[nodiscard]] auto keep_alive_serves_requests_in_turn() -> bool {
	auto h = harness(Mode::Echo, quick);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	if (!peer || !h->push(*peer, get("/health", "")) || !h->pump(*peer, has_responses(*peer, 1), 2000ms) ||
	    !h->push(*peer, get("/v1/models", "X-Request-Id: client-7\r\n")) || !h->pump(*peer, has_responses(*peer, 2), 2000ms)) {
		return false;
	}
	auto const p = responses(*peer);
	auto const id0 = field(p.complete[0], "x-request-id");
	return !p.malformed && p.rest == 0 && p.complete[0].status == 200 && p.complete[0].body == "health " + id0 && is_issued_id(id0) &&
	       field(p.complete[0], "connection") == "keep-alive" && field(p.complete[0], "content-type") == "text/plain; charset=utf-8" &&
	       p.complete[1].status == 200 && field(p.complete[1], "x-request-id") == "client-7" && p.complete[1].body == "models client-7" &&
	       field(p.complete[1], "content-type") == "application/json" && peer->peer == client::Peer::Open && h->service.exchanges.size() == 2 &&
	       h->service.exchanges[0].connection == h->service.exchanges[1].connection &&
	       h->service.exchanges[0].sequence != h->service.exchanges[1].sequence;
}

[[nodiscard]] auto an_insane_client_id_is_replaced() -> bool {
	auto h = harness(Mode::Echo, quick);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	if (!peer || !h->push(*peer, get("/health", "X-Request-Id: has spaces and/slash\r\n") + get("/health", "") + get("/health", "")) ||
	    !h->pump(*peer, has_responses(*peer, 3), 2000ms)) {
		return false;
	}
	auto ids = std::set<std::string>{};
	for (auto const& r : responses(*peer).complete) {
		auto const id = field(r, "x-request-id");
		if (!is_issued_id(id) || r.body != "health " + id) { return false; }
		ids.insert(id);
	}
	return ids.size() == 3;
}

[[nodiscard]] auto connection_close_is_honoured() -> bool {
	auto h = harness(Mode::Echo, quick);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	if (!peer || !h->push(*peer, get("/health", "Connection: close\r\n") + get("/health", "")) || !h->pump(*peer, closed(*peer), 4000ms)) {
		return false;
	}
	auto const p = responses(*peer);
	return p.complete.size() == 1 && field(p.complete[0], "connection") == "close" && h->service.exchanges.size() == 1;
}

struct Refusal { std::string request; int status; http::HttpError error; std::optional<std::string_view> allow; };
[[nodiscard]] auto refuse(std::string req, int status, http::HttpError err, std::optional<std::string_view> allow) -> Refusal {
	return {.request = std::move(req), .status = status, .error = std::move(err), .allow = allow};
}
[[nodiscard]] auto wrong(std::initializer_list<http::Method> list) -> http::HttpError {
	auto m = http::Methods{};
	for (auto const x : list) { m = m.with(x); }
	return http::HttpError{http::WrongMethod{.allowed = m}};
}

[[nodiscard]] auto refusals_are_named_and_close_the_connection() -> bool {
	using enum http::HttpErrorKind;
	using enum http::Method;
	auto reader = jm::make_reader();
	auto const too_many = std::views::iota(std::size_t{0}, http::max_query_parameters + 1) |
	                      std::views::transform([](std::size_t i) { return std::format("p{}=1", i); }) |
	                      std::views::join_with('&') | std::ranges::to<std::string>();
	auto const refusals = std::array{
	    refuse(get("/nowhere", ""), 404, {NotFound}, std::nullopt),
	    refuse("POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 2\r\n\r\n{}", 404, {NotFound}, std::nullopt),
	    refuse(get("/v1/chat/completions", ""), 405, wrong({Post}), "POST"),
	    refuse(get("/v1/responses", ""), 405, wrong({Post}), "POST"),
	    refuse(bodiless("POST", "/v1/responses/resp_1", ""), 405, wrong({Get, Delete}), "GET, DELETE"),
	    refuse(bodiless("PUT", "/v1/responses/resp_1", ""), 405, wrong({Get, Delete}), "GET, DELETE"),
	    refuse(bodiless("DELETE", "/v1/responses/r/input_items", ""), 405, wrong({Get}), "GET"),
	    refuse(get("/v1/responses/r/cancel", ""), 405, wrong({Post}), "POST"),
	    refuse(bodiless("DELETE", "/health", ""), 405, wrong({Get}), "GET"),
	    refuse(get("/v1/responses/resp.1", ""), 400, {InvalidResourceId}, std::nullopt),
	    refuse(get("/v1/responses/r?after=%zz", ""), 400, {Malformed}, std::nullopt),
	    refuse(get("/v1/responses/r/input_items?" + too_many, ""), 400, {TooManyQueryParameters}, std::nullopt),
	    refuse(get("/v1/models?limit=1", ""), 400, {QueryNotAllowed}, std::nullopt),
	    refuse(bodiless("DELETE", "/v1/responses/r?x", ""), 400, {QueryNotAllowed}, std::nullopt),
	    refuse(bodiless("DELETE", "/v1/responses/r", "Content-Length: 2\r\n") + "{}", 400, {BodyNotAllowed}, std::nullopt),
	    refuse(bodiless("POST", "/v1/responses/r/cancel", "Content-Length: 2\r\n") + "{}", 400, {BodyNotAllowed}, std::nullopt),
	    refuse("POST /v1/responses HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n", 411, {ChunkedUpload}, std::nullopt),
	    refuse(bodiless("POST", "/v1/responses", ""), 411, {LengthRequired}, std::nullopt),
	    refuse(std::format("POST /v1/responses HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{}", bounds.bytes + 1, std::string(4096, 'z')),
	           413, {BodyTooLarge}, std::nullopt),
	    refuse("POST /v1/responses HTTP/1.1\r\nHost: t\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{}", 400, {AmbiguousFraming}, std::nullopt),
	    refuse("GET /health HTTP/1.0\r\nHost: t\r\n\r\n", 505, {UnsupportedVersion}, std::nullopt),
	    refuse(get("/health", "X-Big: " + std::string(http::max_head_bytes, 'a') + "\r\n"), 431, {HeadTooLarge}, std::nullopt),
	    refuse("GET /health HTTP/1.1\r\n\r\n", 400, {HostRequired}, std::nullopt),
	    refuse("G@T /health HTTP/1.1\r\nHost: t\r\n\r\n", 400, {Malformed}, std::nullopt),
	};
	for (auto const& r : refusals) {
		auto h = harness(Mode::Echo, quick);
		auto peer = h ? client::connect(h->server.port()) : std::nullopt;
		if (!peer) { return false; }
		std::ignore = h->push(*peer, r.request);
		if (!h->pump(*peer, closed(*peer), 4000ms)) { return false; }
		auto const p = responses(*peer);
		auto const allow = p.complete.empty() || !p.complete[0].fields.contains("allow") ? std::nullopt
		                                                                                 : std::optional<std::string>{field(p.complete[0], "allow")};
		if (p.complete.size() != 1 || p.complete[0].status != r.status || field(p.complete[0], "connection") != "close" ||
		    !h->service.exchanges.empty() || allow != r.allow ||
		    !is_error_object(*reader, p.complete[0], "invalid_request_error", http::error_code(r.error))) {
			return false;
		}
	}
	return true;
}

struct Pipelined { std::string bytes; std::vector<http::Route<bounds>> routes; };
struct Answered { std::vector<client::Parsed> responses; std::vector<http::Route<bounds>> routes; };

[[nodiscard]] auto pipelined(std::uint64_t seed, std::size_t count) -> Pipelined {
	auto rng = engine::testing::generator(seed);
	auto out = Pipelined{.bytes = "", .routes = {}};
	auto const rand_bytes = [&rng](std::size_t n) {
		auto s = std::string(n, '\0');
		std::ranges::generate(s, [&rng] { return static_cast<char>(rng() & 0xffU); });
		return s;
	};
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const extra = std::format("X-Request-Id: r{}-{}\r\n", seed, i);
		auto const id = http::ResourceId{.text = std::format("resp_{:x}", rng())};
		auto sent = std::vector<client::Parameter>{};
		for (auto p = rng() % 4; p > 0; --p) { sent.push_back({.name = rand_bytes(1 + (rng() % 6)), .value = rand_bytes(rng() % 9)}); }
		auto const q = http::Query{.parameters = sent | std::views::transform([](auto const& p) { return http::QueryParameter{.name = p.name, .value = p.value}; }) |
		                                         std::ranges::to<std::vector>()};
		auto const target = sent.empty() ? std::string{} : "?" + client::query_string(sent, rng);
		switch (rng() % 8) {
		case 0: out.bytes += get("/health", extra); out.routes.emplace_back(http::Health{}); break;
		case 1: out.bytes += get("/v1/models", extra); out.routes.emplace_back(http::ListModels{}); break;
		case 2: out.bytes += get("/v1/responses/" + id.text + target, extra); out.routes.emplace_back(http::RetrieveResponse{.id = id, .query = q}); break;
		case 3: out.bytes += bodiless("DELETE", "/v1/responses/" + id.text, extra); out.routes.emplace_back(http::DeleteResponse{.id = id}); break;
		case 4: out.bytes += get("/v1/responses/" + id.text + "/input_items" + target, extra); out.routes.emplace_back(http::ListInputItems{.id = id, .query = q}); break;
		case 5: out.bytes += bodiless("POST", "/v1/responses/" + id.text + "/cancel", extra); out.routes.emplace_back(http::CancelResponse{.id = id}); break;
		case 6: {
			auto const b = rand_bytes(rng() % 300);
			out.bytes += post_json("/v1/chat/completions", b, extra);
			out.routes.emplace_back(http::CreateChatCompletion<bounds>{.body = http::Body<bounds>::copy_of(b)});
			break;
		}
		default: {
			auto const b = rand_bytes(rng() % 300);
			out.bytes += create(b, extra);
			out.routes.emplace_back(http::CreateResponse<bounds>{.body = http::Body<bounds>::copy_of(b)});
			break;
		}
		}
	}
	return out;
}

[[nodiscard]] auto answered(std::string_view wire, std::size_t count, std::size_t piece) -> std::optional<Answered> {
	auto h = harness(Mode::Echo, quick);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	if (!peer) { return std::nullopt; }
	for (auto off = std::size_t{0}; off < wire.size(); off += piece) {
		if (!h->push(*peer, wire.substr(off, piece))) { return std::nullopt; }
		std::ignore = h->server.turn(h->service, net::Clock::now());
	}
	if (!h->pump(*peer, has_responses(*peer, count), 5000ms)) { return std::nullopt; }
	return Answered{.responses = responses(*peer).complete,
	                .routes = h->service.requests | std::views::transform(&http::Request<bounds>::route) | std::ranges::to<std::vector>()};
}

[[nodiscard]] auto socket_fragmentation_never_changes_the_answers(std::uint64_t seed) -> bool {
	constexpr auto count = std::size_t{8};
	auto const gen = pipelined(seed, count);
	auto const whole = answered(gen.bytes, count, gen.bytes.size());
	auto const single = answered(gen.bytes, count, 1);
	auto const odd = answered(gen.bytes, count, 7);
	auto const same = [](client::Parsed const& l, client::Parsed const& r) { return l.status == r.status && l.body == r.body && l.fields == r.fields; };
	return whole && single && odd && whole->responses.size() == count && std::ranges::equal(whole->responses, single->responses, same) &&
	       std::ranges::equal(whole->responses, odd->responses, same) && whole->routes == gen.routes && single->routes == gen.routes &&
	       odd->routes == gen.routes;
}

[[nodiscard]] auto a_deferred_answer_arrives_through_the_mailbox() -> bool {
	auto opened = open_exchange(Mode::Defer, quick, get("/status", ""));
	if (!opened || !opened->h->post(Reply{.exchange = opened->exchange, .response = {.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = R"({"live":1})"}}) ||
	    !opened->h->pump(opened->peer, has_responses(opened->peer, 1), 2000ms)) {
		return false;
	}
	auto const p = responses(opened->peer);
	return p.complete.size() == 1 && p.complete[0].body == R"({"live":1})" && opened->h->service.deliveries == std::vector{http::Delivery::Accepted};
}

[[nodiscard]] auto events_round_trip(std::uint64_t seed) -> bool {
	auto rng = engine::testing::generator(seed);
	auto opened = open_exchange(Mode::Stream, quick, create("{}", ""));
	if (!opened) { return false; }
	constexpr std::string_view alphabet = "abc xyz{}\":,\r\n\r\n\xc3\xa9\xe2\x82\xac[DONE]";
	auto sent = std::vector<std::string>{};
	for (auto n = 1 + (rng() % 40); n > 0; --n) {
		auto data = std::string(rng() % 200, ' ');
		std::ranges::generate(data, [&] { return alphabet[rng() % alphabet.size()]; });
		sent.push_back(std::move(data));
		if (!opened->h->post(Emit{.exchange = opened->exchange, .data = sent.back()})) { return false; }
	}
	if (!opened->h->post(End{.exchange = opened->exchange}) || !opened->h->pump(opened->peer, has_responses(opened->peer, 1), 2000ms) ||
	    !opened->h->push(opened->peer, get("/health", "")) || !opened->h->pump(opened->peer, has_responses(opened->peer, 2), 2000ms)) {
		return false;
	}
	auto const p = responses(opened->peer);
	auto const& st = p.complete[0];
	return st.status == 200 && field(st, "content-type") == "text/event-stream" && field(st, "transfer-encoding") == "chunked" &&
	       field(st, "cache-control") == "no-cache" &&
	       std::ranges::equal(client::decode_events(st.body), sent | std::views::transform([](auto const& s) { return client::normalized(s); })) &&
	       p.complete[1].status == 200 && std::ranges::all_of(opened->h->service.flows, [](http::Flow f) { return f == http::Flow::Accepted; });
}

[[nodiscard]] auto named_sse_event_framing() -> bool {
	auto opened = open_exchange(Mode::Stream, quick, create("{}", ""));
	if (!opened || !opened->h->post(Emit{.exchange = opened->exchange, .data = R"({"t":1})", .event = "response.output_text.delta"}) ||
	    !opened->h->post(Emit{.exchange = opened->exchange, .data = "a\nb", .event = "custom.evt"}) ||
	    !opened->h->post(Emit{.exchange = opened->exchange, .data = "[DONE]"}) ||
	    !opened->h->post(End{.exchange = opened->exchange}) || !opened->h->pump(opened->peer, has_responses(opened->peer, 1), 2000ms)) {
		return false;
	}
	auto const p = responses(opened->peer);
	constexpr std::string_view wire = "event: response.output_text.delta\ndata: {\"t\":1}\n\nevent: custom.evt\ndata: a\ndata: b\n\ndata: [DONE]\n\n";
	if (p.complete.size() != 1 || p.complete[0].body != wire) { return false; }
	auto dec = http::SseDecoder{};
	auto const msgs = dec.feed(p.complete[0].body);
	return msgs && *msgs == std::vector<http::SseMessage>{{.event = "response.output_text.delta", .data = R"({"t":1})"},
	                                                      {.event = "custom.evt", .data = "a\nb"},
	                                                      {.event = "", .data = "[DONE]"}};
}

constexpr std::size_t delta_bytes = 4096;
[[nodiscard]] auto event_data(std::size_t i) -> std::string { return std::format("{:05}:{}", i, std::string(delta_bytes - 6, 'e')); }

[[nodiscard]] auto fill_until_stuck(Harness& h, http::Exchange ex) -> std::optional<std::vector<std::string>> {
	auto accepted = std::vector<std::string>{};
	for (auto idx = std::size_t{0}; idx < 20000;) {
		auto const first = h.service.flows.size();
		auto const resumed = h.service.resumed.size();
		for (auto b = 0; b < 32; ++b, ++idx) { if (!h.post(Emit{.exchange = ex, .data = event_data(idx)})) { return std::nullopt; } }
		std::ignore = h.server.turn(h.service, net::Clock::now() + 1ms);
		for (auto f = first; f < h.service.flows.size(); ++f) {
			if (h.service.flows[f] == http::Flow::Accepted) { accepted.push_back(event_data(f)); }
		}
		if (std::ranges::contains(std::span{h.service.flows}.subspan(first), http::Flow::Full)) {
			h.idle(50ms);
			if (h.service.resumed.size() == resumed) { return accepted; }
		}
	}
	return std::nullopt;
}

[[nodiscard]] auto a_slow_client_is_held_to_the_window() -> bool {
	auto opened = open_exchange(Mode::Stream, {.read = 2000ms, .write = 5000ms}, create("{}", ""));
	auto accepted = opened ? fill_until_stuck(*opened->h, opened->exchange) : std::nullopt;
	if (!accepted) { return false; }
	auto const resumed = opened->h->service.resumed.size();
	if (!opened->h->pump(opened->peer, [&] { return opened->h->service.resumed.size() > resumed; }, 5000ms) ||
	    opened->h->service.resumed.back() != opened->exchange || !opened->h->post(Emit{.exchange = opened->exchange, .data = "after"}) ||
	    !opened->h->post(End{.exchange = opened->exchange}) || !opened->h->pump(opened->peer, has_responses(opened->peer, 1), 5000ms)) {
		return false;
	}
	accepted->emplace_back("after");
	return client::decode_events(responses(opened->peer).complete.front().body) == *accepted && opened->h->service.flows.back() == http::Flow::Accepted;
}

[[nodiscard]] auto ended(client::Client const& p) { return [&p] { return p.received.ends_with("\r\n0\r\n\r\n"); }; }

[[nodiscard]] auto longest_event(std::mt19937_64& rng, Breaks breaks) -> std::string {
	constexpr std::string_view alpha = R"(abcdefghijklmnopqrstuvwxyz0123456789 {}":,[])";
	auto data = std::string(http::max_event_bytes, ' ');
	std::ranges::generate(data, [&rng, alpha] { return alpha[rng() % alpha.size()]; });
	if (breaks == Breaks::Scattered) {
		constexpr auto kinds = std::array<std::string_view, 3>{"\r\n", "\r", "\n"};
		for (auto at = rng() % 4096; at + 2 <= data.size(); at += 1 + (rng() % 8192)) {
			auto const k = kinds[rng() % kinds.size()];
			data.replace(at, k.size(), k);
		}
	}
	return data;
}

[[nodiscard]] auto send_through(Harness& h, client::Client& peer, http::Exchange ex, std::string const& data) -> bool {
	for (;;) {
		auto const flows = h.service.flows.size();
		auto const resumed = h.service.resumed.size();
		if (!h.post(Emit{.exchange = ex, .data = data}) || !h.pump(peer, [&] { return h.service.flows.size() > flows; }, 5000ms)) { return false; }
		if (h.service.flows.back() == http::Flow::Accepted) { return true; }
		if (h.service.flows.back() != http::Flow::Full || !h.pump(peer, [&] { return h.service.resumed.size() > resumed; }, 20000ms)) { return false; }
	}
}

[[nodiscard]] auto an_event_as_long_as_a_whole_response_arrives_whole(std::uint64_t seed) -> bool {
	auto rng = engine::testing::generator(seed);
	auto const sent = std::vector<std::string>{"first", longest_event(rng, Breaks::None), "between", longest_event(rng, Breaks::Scattered), "last"};
	auto opened = open_exchange(Mode::Stream, {.read = 2000ms, .write = 5000ms}, create("{}", ""));
	if (!opened) { return false; }
	for (auto const& d : sent) { if (!send_through(*opened->h, opened->peer, opened->exchange, d)) { return false; } }
	if (!opened->h->post(End{.exchange = opened->exchange}) || !opened->h->pump(opened->peer, ended(opened->peer), 20000ms)) { return false; }
	auto const p = responses(opened->peer);
	return p.complete.size() == 1 && p.complete[0].status == 200 &&
	       std::ranges::equal(client::decode_events(p.complete[0].body), sent | std::views::transform([](auto const& s) { return client::normalized(s); }));
}

[[nodiscard]] auto one_long_event_is_held_beside_a_full_buffer() -> bool {
	auto rng = engine::testing::generator(4);
	// Generating both 64 MiB payloads while the socket is blocked consumes the very stall deadline under test.
	auto held = longest_event(rng, Breaks::None);
	auto rejected = longest_event(rng, Breaks::Scattered);
	auto pending = held;
	auto opened = open_exchange(Mode::Stream, {.read = 2000ms, .write = 5000ms}, create("{}", ""));
	auto accepted = opened ? fill_until_stuck(*opened->h, opened->exchange) : std::nullopt;
	if (!accepted) { return false; }
	auto const flows = opened->h->service.flows.size();
	if (!opened->h->post(Emit{.exchange = opened->exchange, .data = std::move(pending)}) || !opened->h->post(Emit{.exchange = opened->exchange, .data = "small"}) ||
	    !opened->h->post(Emit{.exchange = opened->exchange, .data = std::move(rejected)})) {
		return false;
	}
	opened->h->idle(50ms);
	if (opened->h->service.flows.size() != flows + 3 ||
	    !std::ranges::equal(std::span{opened->h->service.flows}.subspan(flows), std::array{http::Flow::Accepted, http::Flow::Full, http::Flow::Full})) {
		return false;
	}
	auto const resumed = opened->h->service.resumed.size();
	if (!opened->h->pump(opened->peer, [&] { return opened->h->service.resumed.size() > resumed; }, 20000ms) ||
	    !opened->h->post(Emit{.exchange = opened->exchange, .data = "after"}) || !opened->h->post(End{.exchange = opened->exchange}) ||
	    !opened->h->pump(opened->peer, ended(opened->peer), 20000ms)) {
		return false;
	}
	accepted->push_back(std::move(held));
	accepted->emplace_back("after");
	auto const p = responses(opened->peer);
	return p.complete.size() == 1 && client::decode_events(p.complete[0].body) == *accepted && opened->h->service.flows.back() == http::Flow::Accepted;
}

[[nodiscard]] auto a_stalled_client_is_abandoned_at_the_write_deadline() -> bool {
	auto opened = open_exchange(Mode::Stream, {.read = 2000ms, .write = 300ms}, create("{}", ""));
	auto const started = net::Clock::now();
	if (!opened || !fill_until_stuck(*opened->h, opened->exchange)) { return false; }
	opened->h->wait_gone(2000ms);
	if (opened->h->service.gone != std::vector{opened->exchange} || net::Clock::now() - started < 300ms) { return false; }
	opened->h->service.flows.clear();
	std::ignore = opened->h->post(Emit{.exchange = opened->exchange, .data = "late"});
	opened->h->idle(20ms);
	return opened->h->service.flows == std::vector{http::Flow::Gone};
}

[[nodiscard]] auto a_departing_client_abandons_its_stream(Departure dep) -> bool {
	auto opened = open_exchange(Mode::Stream, quick, create("{}", ""));
	if (!opened || !opened->h->post(Emit{.exchange = opened->exchange, .data = "first"}) ||
	    !opened->h->pump(opened->peer, [&] { return opened->peer.received.contains("first"); }, 2000ms)) {
		return false;
	}
	auto h = std::move(opened->h);
	auto const ex = opened->exchange;
	if (dep == Departure::Reset) { std::move(opened->peer.socket).abort(); }
	opened.reset();
	h->wait_gone(2000ms);
	std::ignore = h->post(Emit{.exchange = ex, .data = "late"});
	std::ignore = h->post(End{.exchange = ex});
	h->idle(20ms);
	return h->service.gone == std::vector{ex} && h->service.flows == std::vector{http::Flow::Accepted, http::Flow::Gone} &&
	       h->service.deliveries.back() == http::Delivery::Gone;
}

[[nodiscard]] auto a_client_that_leaves_before_the_answer_abandons_it() -> bool {
	auto opened = open_exchange(Mode::Defer, quick, create(R"({"slow":true})", ""));
	if (!opened) { return false; }
	auto h = std::move(opened->h);
	auto const ex = opened->exchange;
	opened.reset();
	h->wait_gone(2000ms);
	std::ignore = h->post(Reply{.exchange = ex, .response = {.status = http::StatusCode::Ok, .content_type = http::ContentType::Json, .body = "{}"}});
	h->idle(20ms);
	return h->service.gone == std::vector{ex} && h->service.deliveries == std::vector{http::Delivery::Gone};
}

[[nodiscard]] auto an_idle_connection_is_closed_at_the_read_deadline() -> bool {
	auto h = harness(Mode::Echo, {.read = 200ms, .write = 2000ms});
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	if (!peer || !h->push(*peer, "GET /health HTTP/1.1\r\nHo")) { return false; }
	auto const started = net::Clock::now();
	return h->pump(*peer, closed(*peer), 2000ms) && net::Clock::now() - started >= 150ms && peer->received.empty() &&
	       h->service.exchanges.empty() && h->service.gone.empty();
}

[[nodiscard]] auto continue_is_sent_before_the_body() -> bool {
	auto h = harness(Mode::Echo, quick);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	constexpr std::string_view body = R"({"messages":[]})";
	auto const head = std::format("POST /v1/responses HTTP/1.1\r\nHost: t\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", body.size());
	if (!peer || !h->push(*peer, head) || !h->pump(*peer, [&] { return responses(*peer).interim == 1; }, 2000ms) ||
	    !h->push(*peer, body) || !h->pump(*peer, has_responses(*peer, 1), 2000ms)) {
		return false;
	}
	auto const p = responses(*peer);
	return p.interim == 1 && p.complete[0].status == 200 && p.complete[0].body == body;
}

[[nodiscard]] auto an_oversized_answer_is_a_500() -> bool {
	auto h = harness(Mode::Oversized, quick);
	auto peer = h ? client::connect(h->server.port()) : std::nullopt;
	auto reader = jm::make_reader();
	if (!peer || !h->push(*peer, create("{}", "")) || !h->pump(*peer, has_responses(*peer, 1), 2000ms)) { return false; }
	auto const p = responses(*peer);
	return p.complete[0].status == 500 && is_error_object(*reader, p.complete[0], "server_error", "response_too_large");
}

[[nodiscard]] auto stop_drains_in_flight_streams() -> bool {
	auto opened = open_exchange(Mode::Stream, quick, create("{}", ""));
	auto idle = opened ? client::connect(opened->h->server.port()) : std::nullopt;
	if (!idle) { return false; }
	opened->h->server.stop();
	if (!opened->h->pump(*idle, closed(*idle), 2000ms)) { return false; }
	auto const late = client::connect(opened->h->server.port());
	if (!opened->h->post(Emit{.exchange = opened->exchange, .data = "last"}) || !opened->h->post(End{.exchange = opened->exchange}) ||
	    !opened->h->pump(opened->peer, closed(opened->peer), 4000ms)) {
		return false;
	}
	auto const p = responses(opened->peer);
	auto h = std::move(opened->h);
	opened.reset();
	auto stopped = false;
	for (auto const deadline = net::Clock::now() + 3000ms; !stopped && net::Clock::now() < deadline;) {
		auto const t = h->server.turn(h->service, net::Clock::now() + 2ms);
		stopped = t && *t == http::Turn::Stopped;
	}
	return !late && stopped && p.complete.size() == 1 && client::decode_events(p.complete[0].body) == std::vector<std::string>{"last"} &&
	       h->service.gone.empty();
}

[[nodiscard]] auto a_second_signal_stops_hard() -> bool {
	auto h = harness(Mode::Defer, quick);
	if (!h || !h->server.stop_on_signals()) { return false; }
	auto peer = client::connect(h->server.port());
	if (!peer || !h->push(*peer, create("{}", "")) || !h->pump(*peer, [&] { return !h->service.exchanges.empty(); }, 2000ms)) { return false; }
	net::raise_stop(net::StopSignal::Terminate);
	auto const first = h->server.turn(h->service, net::Clock::now() + 200ms);
	net::raise_stop(net::StopSignal::Interrupt);
	auto const second = h->server.turn(h->service, net::Clock::now() + 200ms);
	return first && *first == http::Turn::Running && second && *second == http::Turn::Stopped &&
	       h->service.gone == std::vector{h->service.exchanges.front()};
}

[[nodiscard]] auto client_decoders_fragmentation_and_errors() -> bool {
	auto parser = http::HttpResponseParser{};
	auto sse = http::SseDecoder{};
	constexpr std::string_view wire =
	    "HTTP/1.1 100 Continue\r\n\r\n"
	    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n"
	    "23;ext=1\r\nevent: token\r\ndata: hello\r\ndata: w\r\r\n"
	    "1a\r\n\n\r\n:comment\ndata: [DONE]\n\n\r\n"
	    "0\r\n\r\n";
	auto got = std::vector<http::SseMessage>{};
	auto done = false;
	for (auto i = std::size_t{0}; i < wire.size(); ++i) {
		auto const fed = parser.feed(wire.substr(i, 1));
		if (!fed) { return false; }
		auto const evs = sse.feed(fed->body);
		if (!evs) { return false; }
		got.insert(got.end(), evs->begin(), evs->end());
		if (fed->extent == http::BodyExtent::Complete) { done = true; }
	}
	auto const head = parser.head();
	auto const trailing = parser.feed("x");
	auto bad_ambig = http::HttpResponseParser{};
	auto const ambig = bad_ambig.feed("HTTP/1.1 200 OK\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n");
	auto bad_chunk = http::ChunkDecoder{};
	auto const broken_chunk = bad_chunk.feed("zz\r\n");
	return done && head && head->status == 200 && head->is_chunked() && head->is_sse() && !head->content_length() && !trailing &&
	       trailing.error().fault == http::ClientFault::Protocol && !ambig && ambig.error().fault == http::ClientFault::Protocol &&
	       !broken_chunk && broken_chunk.error().fault == http::ClientFault::Protocol &&
	       got == std::vector<http::SseMessage>{{.event = "token", .data = "hello\nw"}, {.event = "", .data = "[DONE]"}} &&
	       http::ClientError{.fault = http::ClientFault::Timeout, .detail = ""}.retry() == core::Retry::Transient &&
	       http::ClientError{.fault = http::ClientFault::Disconnected, .detail = ""}.retry() == core::Retry::Transient &&
	       http::ClientError{.fault = http::ClientFault::UnexpectedStatus, .http_status = 429, .detail = ""}.retry() == core::Retry::Transient &&
	       http::ClientError{.fault = http::ClientFault::UnexpectedStatus, .http_status = 503, .detail = ""}.retry() == core::Retry::Transient &&
	       http::ClientError{.fault = http::ClientFault::UnexpectedStatus, .http_status = 404, .detail = ""}.retry() == core::Retry::Permanent &&
	       http::ClientError{.fault = http::ClientFault::Protocol, .detail = ""}.retry() == core::Retry::Permanent;
}

template<class Work>
[[nodiscard]] auto with_live_server(Mode mode, Work work) -> bool {
	auto h = harness(mode, quick);
	if (!h) { return false; }
	auto const ep = net::Endpoint{.address = net::loopback, .port = h->server.port()};
	auto const poster = h->poster;
	auto ok = false;
	auto pool = engine::thread_pool::Pool{1};
	pool.share(2, [&](std::size_t idx) {
		if (idx == 0) {
			while (!h->service.stop_requested) { std::ignore = h->server.turn(h->service, net::Clock::now() + 2ms); }
			return;
		}
		ok = work(ep);
		std::ignore = poster.post(StopLoop{});
	});
	return ok;
}

[[nodiscard]] auto client_send_request_live_server() -> bool {
	return with_live_server(Mode::Echo, [](net::Endpoint ep) -> bool {
		auto const models = http::send_request(ep, http::ClientRequest::get("/v1/models"), 2000ms);
		auto const echoed = http::send_request(ep, http::ClientRequest::post_json("/v1/responses", R"({"ok":true})"), 2000ms);
		auto const missing = http::send_request(ep, http::ClientRequest::get("/nowhere"), 2000ms);
		auto const timed_out = http::send_request(ep, http::ClientRequest::get("/status"), 80ms);
		return models && models->head.status == 200 && models->head.is_json() && models->body.starts_with("models ") && echoed &&
		       echoed->head.status == 200 && echoed->body == R"({"ok":true})" && missing && missing->head.status == 404 &&
		       missing->head.is_json() && !timed_out && timed_out.error().fault == http::ClientFault::Timeout;
	});
}

[[nodiscard]] auto client_stream_sse_live_server() -> bool {
	return with_live_server(Mode::AutoStream, [](net::Endpoint ep) -> bool {
		auto events = std::vector<http::SseMessage>{};
		auto const req = http::ClientRequest{.method = http::Method::Post,
		                                     .path = "/v1/responses",
		                                     .host = "",
		                                     .content_type = "application/json",
		                                     .accept = "text/event-stream",
		                                     .body = R"({"stream":true})"};
		auto const streamed = http::stream_sse(ep, req, 2000ms, [&](http::SseMessage const& m) { events.push_back(m); });
		auto stopped = std::vector<http::SseMessage>{};
		auto const early = http::stream_sse(ep, req, 2000ms, [&](http::SseMessage const& m) { stopped.push_back(m); return http::StreamControl::Stop; });
		auto const refused = http::stream_sse(ep, http::ClientRequest::get("/nowhere"), 2000ms, [](http::SseMessage const&) {});
		return streamed && streamed->status == 200 && streamed->is_sse() && streamed->is_chunked() &&
		       events == std::vector<http::SseMessage>{{.event = "response.output_text.delta", .data = R"({"delta":"hi"})"},
		                                               {.event = "custom.multi", .data = "line1\nline2"},
		                                               {.event = "", .data = "[DONE]"}} &&
		       early && stopped.size() == 1 && !refused && refused.error().fault == http::ClientFault::UnexpectedStatus &&
		       refused.error().http_status == 404 && refused.error().detail.contains("route_not_found");
	});
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	return t::run(
	    argc, argv, "http.server",
	    {
	        t::test("keep_alive_serves_requests_in_turn", [](t::Context& c) { c.expect(keep_alive_serves_requests_in_turn(), "keep-alive"); }),
	        t::test("insane_client_id_replaced", [](t::Context& c) { c.expect(an_insane_client_id_is_replaced(), "insane id replaced"); }),
	        t::test("connection_close_honoured", [](t::Context& c) { c.expect(connection_close_is_honoured(), "Connection: close"); }),
	        t::test("refusals_named_and_close_connection", [](t::Context& c) { c.expect(refusals_are_named_and_close_the_connection(), "refusals"); }),
	        t::test("socket_fragmentation_seed_1", [](t::Context& c) { c.expect(socket_fragmentation_never_changes_the_answers(1), "frag 1"); }),
	        t::test("socket_fragmentation_seed_2", [](t::Context& c) { c.expect(socket_fragmentation_never_changes_the_answers(2), "frag 2"); }),
	        t::test("deferred_answer_arrives_through_mailbox", [](t::Context& c) { c.expect(a_deferred_answer_arrives_through_the_mailbox(), "deferred"); }),
	        t::test("events_round_trip_seed_1", [](t::Context& c) { c.expect(events_round_trip(1), "SSE round-trip 1"); }),
	        t::test("events_round_trip_seed_2", [](t::Context& c) { c.expect(events_round_trip(2), "SSE round-trip 2"); }),
	        t::test("named_sse_event_framing", [](t::Context& c) { c.expect(named_sse_event_framing(), "named SSE event: framing"); }),
	        t::test("slow_client_held_to_window", [](t::Context& c) { c.expect(a_slow_client_is_held_to_the_window(), "flow control"); }),
	        t::test("max_event_bytes_arrives_whole_seed_3", [](t::Context& c) { c.expect(an_event_as_long_as_a_whole_response_arrives_whole(3), "max_event"); }),
	        t::test("one_long_event_held_beside_full_buffer", [](t::Context& c) { c.expect(one_long_event_is_held_beside_a_full_buffer(), "long beside full"); }),
	        t::test("stalled_client_abandoned_at_write_deadline", [](t::Context& c) { c.expect(a_stalled_client_is_abandoned_at_the_write_deadline(), "write timeout"); }),
	        t::test("departing_client_close_abandons_stream", [](t::Context& c) { c.expect(a_departing_client_abandons_its_stream(Departure::Close), "close stream"); }),
	        t::test("departing_client_reset_abandons_stream", [](t::Context& c) { c.expect(a_departing_client_abandons_its_stream(Departure::Reset), "reset stream"); }),
	        t::test("departing_client_before_answer_abandons", [](t::Context& c) { c.expect(a_client_that_leaves_before_the_answer_abandons_it(), "early leave"); }),
	        t::test("idle_connection_closed_at_read_deadline", [](t::Context& c) { c.expect(an_idle_connection_is_closed_at_the_read_deadline(), "read timeout"); }),
	        t::test("continue_sent_before_body", [](t::Context& c) { c.expect(continue_is_sent_before_the_body(), "100-continue"); }),
	        t::test("oversized_answer_is_500", [](t::Context& c) { c.expect(an_oversized_answer_is_a_500(), "oversized 500"); }),
	        t::test("stop_drains_in_flight_streams", [](t::Context& c) { c.expect(stop_drains_in_flight_streams(), "graceful stop"); }),
	        t::test("second_signal_stops_hard", [](t::Context& c) { c.expect(a_second_signal_stops_hard(), "hard stop"); }),
	        t::test("client_decoders_fragmentation_and_errors", [](t::Context& c) { c.expect(client_decoders_fragmentation_and_errors(), "client decoders"); }),
	        t::test("client_send_request_live_server", [](t::Context& c) { c.expect(client_send_request_live_server(), "client send_request live"); }),
	        t::test("client_stream_sse_live_server", [](t::Context& c) { c.expect(client_stream_sse_live_server(), "client stream_sse live"); }),
	    });
}
