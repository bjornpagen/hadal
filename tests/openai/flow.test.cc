// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.http;
import engine.http_test_client;
import engine.json;
import engine.net;
import engine.openai;
import engine.openai_engine_double;
import engine.openai_harness;
import engine.sched;
import engine.sha256;
import engine.testing;
import engine.tokenizer;

namespace {

namespace http = engine::http;
namespace json = engine::json;
namespace openai = engine::openai;
namespace sched = engine::sched;
namespace sha256 = engine::sha256;
namespace tok = engine::tokenizer;
namespace client = engine::http_test_client;
using engine::openai_engine_double::Cancels, engine::openai_engine_double::EngineDouble, engine::openai_engine_double::Script;
using engine::openai_harness::array_size, engine::openai_harness::create, engine::openai_harness::decode_sse_frames,
    engine::openai_harness::echoes, engine::openai_harness::FixedSources, engine::openai_harness::get, engine::openai_harness::JsonReader,
    engine::openai_harness::quick, engine::openai_harness::Timeouts;
using namespace std::chrono_literals;

constexpr auto small = openai::Limits{.requests = 3, .backlog_bytes = std::size_t{64} << 10U, .store = {.responses = 16, .bytes = std::size_t{1} << 24U}};
constexpr auto roomy = openai::Limits{.requests = small.requests, .backlog_bytes = openai::server_limits.backlog_bytes, .store = small.store};

template<openai::Limits L> using Harness = engine::openai_harness::Harness<openai::BasicService<EngineDouble, FixedSources, L>>;

template<openai::Limits L>
[[nodiscard]] auto loading(Timeouts timeouts, Cancels cancels) -> std::unique_ptr<Harness<L>> {
	return engine::openai_harness::harness<openai::BasicService<EngineDouble, FixedSources, L>>(
	    timeouts, [cancels](http::Poster<openai::Update> p) { return EngineDouble{p, cancels}; }, FixedSources{.state = 7});
}

template<openai::Limits L>
[[nodiscard]] auto serving(Timeouts timeouts, Cancels cancels) -> std::unique_ptr<Harness<L>> {
	auto h = loading<L>(timeouts, cancels);
	if (!h || !h->service.engine().post(openai::Update{openai::Ready{}})) { return nullptr; }
	h->idle(5ms);
	return h;
}

template<class H> [[nodiscard]] auto connect_to(std::unique_ptr<H> const& h) -> std::optional<client::Client> {
	return h ? client::connect(h->server.port()) : std::nullopt;
}

[[nodiscard]] auto finished() -> openai::Output {
	return openai::Finished{.ending = sched::Stopped{.sequence = {1, tok::id(tok::Added::im_end)}},
	                        .usage = {.input_tokens = 1, .cached_tokens = 0, .output_tokens = 1, .reasoning_tokens = 0}};
}

constexpr std::string_view hello = R"({"input":"hi"})";
constexpr std::string_view hello_streamed = R"({"input":"hi","stream":true})";

[[nodiscard]] auto code_of(JsonReader& r, client::Parsed const& ans) -> std::string {
	auto const d = r.parse(ans.body);
	return d ? std::string{d->string_at({"error", "code"}).value_or("?")} : "?";
}

template<class H>
[[nodiscard]] auto submitted(H& h, client::Client& peer, std::string_view body) -> std::optional<http::Exchange> {
	auto const before = h.service.engine().submissions().size();
	if (!h.push(peer, create(body, "")) || !h.wait([&] { return h.service.engine().submissions().size() > before; }, 2000ms)) { return std::nullopt; }
	return h.service.engine().submissions().back().first;
}

[[nodiscard]] auto content_of(JsonReader& r, std::string_view body) -> std::string {
	auto text = std::string{};
	for (auto const& frame : decode_sse_frames(body)) {
		if (auto const d = r.parse(frame.data); d && d->string_at("type") == "response.output_text.delta") { text += d->string_at("delta").value_or(""); }
	}
	return text;
}

[[nodiscard]] auto readiness_gates_every_route(JsonReader& r) -> bool {
	auto h = loading<small>(quick, Cancels::Answered);
	auto peer = connect_to(h);
	if (!peer) { return false; }
	auto const health = h->ask(*peer, get("/health", "health-1"));
	auto const refused = h->ask(*peer, create(hello, "create-1"));
	auto const models = h->ask(*peer, get("/v1/models", ""));
	auto const status = h->ask(*peer, get("/status", ""));
	auto const stored = h->ask(*peer, get("/v1/responses/resp_00000000000000000000000000000000", ""));
	if (!health || !refused || !models || !status || !stored || !h->service.engine().post(openai::Update{openai::Ready{}})) { return false; }
	h->idle(5ms);
	auto const ready = h->ask(*peer, get("/health", "health-2"));
	auto const listed = h->ask(*peer, get("/v1/models", ""));
	auto const snap = h->ask(*peer, get("/status", ""));
	auto const hd = r.parse(health->body);
	auto const rd = r.parse(refused->body);
	auto const ok_hd = ready ? r.parse(ready->body) : std::nullopt;
	auto const ld = listed ? r.parse(listed->body) : std::nullopt;
	auto const sd = snap ? r.parse(snap->body) : std::nullopt;
	return health->status == 503 && hd && hd->string_at("status") == "loading" && hd->string_at("reason").has_value() &&
	       echoes(*health, "health-1") && refused->status == 503 && rd && rd->string_at({"error", "code"}) == "engine_loading" &&
	       rd->string_at({"error", "type"}) == "server_error" && echoes(*refused, "create-1") && models->status == 503 &&
	       status->status == 503 && stored->status == 503 && code_of(r, *stored) == "engine_loading" && ok_hd && ready->status == 200 &&
	       ok_hd->string_at("status") == "ok" && ld && listed->status == 200 && ld->string_at({"data", 0UZ, "id"}) == openai::model_id &&
	       sd && snap->status == 200 && sd->is_null_at({"engine"}) && h->service.engine().submissions().empty();
}

[[nodiscard]] auto failed_start_fails_closed(JsonReader& r) -> bool {
	auto h = loading<small>(quick, Cancels::Answered);
	auto peer = connect_to(h);
	if (!peer || !h->service.engine().post(openai::Update{openai::EngineFailed{.reason = "no CUDA driver on this machine"}})) { return false; }
	h->idle(5ms);
	auto const health = h->ask(*peer, get("/health", ""));
	auto const refused = h->ask(*peer, create(hello, ""));
	auto const hd = health ? r.parse(health->body) : std::nullopt;
	auto const rd = refused ? r.parse(refused->body) : std::nullopt;
	return health && health->status == 503 && hd && hd->string_at("status") == "failed" &&
	       hd->string_at("reason") == "no CUDA driver on this machine" && refused && refused->status == 503 && rd &&
	       rd->string_at({"error", "code"}) == "engine_failed" && rd->string_at({"error", "message"}).value_or("").contains("no CUDA driver") &&
	       h->service.engine().submissions().empty();
}

[[nodiscard]] auto status_writes_latest_snapshot(JsonReader& r) -> bool {
	auto h = serving<small>(quick, Cancels::Answered);
	auto peer = connect_to(h);
	if (!peer) { return false; }
	auto snap = openai::Snapshot{.slots = {}, .queued = 2, .pool = {.blocks = 100, .used_blocks = 30, .cached_blocks = 20}, .counters = {}};
	snap.slots[0] = openai::Prefilling<std::string>{.tag = "req-a", .prompt_tokens = 100, .cached_tokens = 40, .prefilled_tokens = 64};
	snap.slots[3] = openai::Decoding<std::string>{.tag = "req-b", .prompt_tokens = 10, .cached_tokens = 0, .generated_tokens = 7};
	snap.counters.cycles = 50;
	snap.counters.preemptions = 1;
	snap.sources = sha256::digest("checkpoint");
	snap.decode_wall.replay = 32ns;
	snap.prefill_wall.submit = 73ns;
	snap.profile = openai::CycleProfile{.admissions = 3, .snapshot_copies = 4, .queue = 89ns, .decode_stream = {11ns, 13ns}};
	if (!h->service.engine().post(openai::Update{snap})) { return false; }
	h->idle(5ms);
	auto const ans = h->ask(*peer, get("/status", "status-1"));
	auto const d = ans ? r.parse(ans->body) : std::nullopt;
	return ans && ans->status == 200 && echoes(*ans, "status-1") && d && array_size(*d, {"engine", "slots"}) == 8 &&
	       d->string_at({"engine", "slots", 0UZ, "phase"}) == "prefill" && d->string_at({"engine", "slots", 0UZ, "request"}) == "req-a" &&
	       d->int_at({"engine", "slots", 0UZ, "prefilled_tokens"}) == 64 && d->string_at({"engine", "slots", 1UZ, "phase"}) == "vacant" &&
	       d->int_at({"engine", "slots", 3UZ, "generated_tokens"}) == 7 && d->int_at({"engine", "queued"}) == 2 &&
	       d->int_at({"engine", "kv_pool", "used_blocks"}) == 30 && d->int_at({"engine", "counters", "cycles"}) == 50 &&
	       d->int_at({"engine", "counters", "preemptions"}) == 1 &&
	       d->string_at({"engine", "sources_sha256"}) == std::format("{}", snap.sources) &&
	       d->int_at({"engine", "decode_ns", "replay"}) == 32 && d->int_at({"engine", "prefill_ns", "submit"}) == 73 &&
	       d->int_at({"engine", "profile", "snapshot_copies"}) == 4 && d->int_at({"engine", "profile", "queue_ns"}) == 89 &&
	       d->int_at({"engine", "profile", "decode_stream_ns", 1UZ}) == 13;
}

[[nodiscard]] auto engine_failure_ends_every_request(JsonReader& r) -> bool {
	auto h = serving<small>(quick, Cancels::Answered);
	auto streaming = connect_to(h);
	auto gathering = connect_to(h);
	auto waiting = connect_to(h);
	if (!streaming || !gathering || !waiting) { return false; }
	auto const s_ex = submitted(*h, *streaming, hello_streamed);
	auto const w_ex = submitted(*h, *gathering, hello);
	auto const p_ex = submitted(*h, *waiting, hello);
	if (!s_ex || !w_ex || !p_ex || !h->service.engine().post(*s_ex, {openai::Accepted{}, openai::Content{.text = "partial"}}) ||
	    !h->service.engine().post(*w_ex, {openai::Accepted{}, openai::Content{.text = "partial"}}) ||
	    !h->service.engine().post(openai::Update{openai::EngineFailed{.reason = "card 1 lost its link"}})) { return false; }
	auto const streamed = h->ask(*streaming, "");
	auto const gathered = h->ask(*gathering, "");
	auto const pended = h->ask(*waiting, "");
	auto fresh = client::connect(h->server.port());
	auto const refused = fresh ? h->ask(*fresh, create(hello, "")) : std::nullopt;
	auto const health = fresh ? h->ask(*fresh, get("/health", "")) : std::nullopt;
	if (!streamed || !gathered || !pended || !refused || !health) { return false; }
	auto const frames = decode_sse_frames(streamed->body);
	auto const last = !frames.empty() ? r.parse(frames.back().data) : std::nullopt;
	auto const hd = r.parse(health->body);
	return last && frames.back().event == "response.failed" && last->string_at("type") == "response.failed" &&
	       last->string_at({"response", "status"}) == "failed" && last->string_at({"response", "error", "code"}) == "server_error" &&
	       last->string_at({"response", "error", "message"}) == "card 1 lost its link" &&
	       last->int_at("sequence_number") == std::ssize(frames) - 1 && gathered->status == 500 && code_of(r, *gathered) == "server_error" &&
	       pended->status == 500 && refused->status == 503 && code_of(r, *refused) == "engine_failed" && health->status == 503 && hd &&
	       hd->string_at("reason") == "card 1 lost its link" && h->service.engine().cancellations().empty();
}

[[nodiscard]] auto intake_bound_counts_unanswered_requests(JsonReader& r) -> bool {
	auto h = serving<small>(quick, Cancels::Held);
	if (!h) { return false; }
	auto peers = std::vector<std::optional<client::Client>>{};
	auto exchanges = std::vector<http::Exchange>{};
	for (auto i = std::size_t{0}; i < small.requests; ++i) {
		auto peer = client::connect(h->server.port());
		auto const ex = peer ? submitted(*h, *peer, hello) : std::nullopt;
		if (!ex) { return false; }
		peers.push_back(std::move(peer));
		exchanges.push_back(*ex);
	}
	auto extra = client::connect(h->server.port());
	auto const busy = extra ? h->ask(*extra, create(hello, "busy")) : std::nullopt;
	peers.front().reset();
	if (!h->wait([&] { return h->service.engine().cancellations().size() == 1; }, 2000ms)) { return false; }
	auto again = client::connect(h->server.port());
	auto const still = again ? h->ask(*again, create(hello, "still")) : std::nullopt;
	if (!h->service.engine().post(exchanges.front(), {openai::Cancelled{}})) { return false; }
	h->idle(5ms);
	auto const before = h->service.engine().submissions().size();
	auto freed = client::connect(h->server.port());
	auto const taken = freed ? submitted(*h, *freed, hello) : std::nullopt;
	auto const answered = h->service.engine().post(exchanges[1], {openai::Accepted{}, finished()});
	auto const done = answered ? h->ask(peers[1].value(), "") : std::nullopt;
	auto last = client::connect(h->server.port());
	auto const after_finish = last ? submitted(*h, *last, hello) : std::nullopt;
	return busy && busy->status == 503 && code_of(r, *busy) == "engine_busy" && echoes(*busy, "busy") && still && still->status == 503 &&
	       h->service.engine().cancellations().front() == exchanges.front() && taken &&
	       h->service.engine().submissions().size() == before + 2 && done && done->status == 200 && after_finish;
}

[[nodiscard]] auto slow_client_receives_merged_deltas(JsonReader& r) -> bool {
	auto h = serving<roomy>(Timeouts{.read = 5000ms, .write = 10000ms}, Cancels::Answered);
	auto peer = connect_to(h);
	auto const ex = peer ? submitted(*h, *peer, hello_streamed) : std::nullopt;
	if (!ex || !h->service.engine().post(*ex, {openai::Accepted{}})) { return false; }
	auto written = std::string{};
	constexpr auto pieces = 3000;
	for (auto i = 0; i < pieces; ++i) {
		auto text = std::format("{:05}:{}|", i, std::string(250, static_cast<char>('a' + (i % 26))));
		written += text;
		if (!h->service.engine().post(*ex, {openai::Content{.text = std::move(text)}})) { return false; }
		if (i % 32 == 0) { h->turn(); }
	}
	if (!h->service.engine().post(*ex, {finished()})) { return false; }
	h->idle(20ms);
	auto const ans = h->ask(*peer, "");
	if (!ans) { return false; }
	auto const frames = decode_sse_frames(ans->body);
	auto deltas = 0;
	for (auto const [pos, frame] : std::views::enumerate(frames)) {
		auto const d = r.parse(frame.data);
		if (!d || !frame.event || d->string_at("type") != *frame.event || d->int_at("sequence_number") != pos) { return false; }
		if (*frame.event == "response.output_text.delta") { ++deltas; }
	}
	return content_of(r, ans->body) == written && deltas < pieces && !frames.empty() && frames.back().event == "response.completed" &&
	       h->service.engine().cancellations().empty();
}

[[nodiscard]] auto stalled_stream_is_bounded(JsonReader& r) -> bool {
	auto h = serving<small>(Timeouts{.read = 5000ms, .write = 20000ms}, Cancels::Answered);
	auto peer = connect_to(h);
	auto const ex = peer ? submitted(*h, *peer, hello_streamed) : std::nullopt;
	if (!ex || !h->service.engine().post(*ex, {openai::Accepted{}})) { return false; }
	auto written = std::string{};
	for (auto i = 0; i < 1024 && h->service.engine().cancellations().empty(); ++i) {
		auto text = std::format("{:05}{}", i, std::string(16'384 - 5, static_cast<char>('a' + (i % 26))));
		written += text;
		if (!h->service.engine().post(*ex, {openai::Content{.text = std::move(text)}})) { return false; }
		h->turn();
		h->turn();
	}
	if (h->service.engine().cancellations().size() != 1 || h->service.engine().cancellations().front() != *ex) { return false; }
	auto const ans = h->ask(*peer, "");
	if (!ans) { return false; }
	auto const frames = decode_sse_frames(ans->body);
	auto const last = !frames.empty() ? r.parse(frames.back().data) : std::nullopt;
	auto const received = content_of(r, ans->body);
	return last && frames.back().event == "error" && last->string_at("type") == "error" && last->string_at("code") == "stream_backlog" &&
	       written.starts_with(received) && received.size() < written.size();
}

enum class Departure : std::uint8_t { MidStream, WhileGathering, BeforeAcceptance };

[[nodiscard]] auto departing_client_cancels_request(Departure dep) -> bool {
	auto h = serving<small>(quick, Cancels::Held);
	auto peer = connect_to(h);
	auto const ex = peer ? submitted(*h, *peer, dep == Departure::MidStream ? hello_streamed : hello) : std::nullopt;
	if (!ex) { return false; }
	if (dep != Departure::BeforeAcceptance && !h->service.engine().post(*ex, {openai::Accepted{}, openai::Content{.text = "first"}})) { return false; }
	h->idle(5ms);
	peer.reset();
	if (!h->wait([&] { return !h->service.engine().cancellations().empty(); }, 2000ms)) { return false; }
	if (!h->service.engine().post(*ex, {openai::Content{.text = "late"}, openai::Cancelled{}})) { return false; }
	h->idle(20ms);
	return h->service.engine().cancellations().size() == 1 && h->service.engine().cancellations().front() == *ex;
}

[[nodiscard]] auto overrun_grammar_ends_request(JsonReader& r) -> bool {
	auto h = serving<small>(quick, Cancels::Answered);
	auto wp = connect_to(h);
	auto sp = connect_to(h);
	if (!wp || !sp) { return false; }
	auto const fault = openai::Overran{.fault = engine::grammar::MatchError{.fault = engine::grammar::MatchFault::LexerTooLarge}};
	auto const w = submitted(*h, *wp, hello);
	auto const s = submitted(*h, *sp, hello_streamed);
	if (!w || !s || !h->service.engine().post(*w, {openai::Accepted{}, openai::Content{.text = "so far"}, fault}) ||
	    !h->service.engine().post(*s, {openai::Accepted{}, openai::Content{.text = "so far"}, fault})) { return false; }
	auto const refused = h->ask(*wp, "");
	auto const streamed = h->ask(*sp, "");
	if (!refused || !streamed) { return false; }
	auto const frames = decode_sse_frames(streamed->body);
	auto const last = !frames.empty() ? r.parse(frames.back().data) : std::nullopt;
	return refused->status == 400 && code_of(r, *refused) == "grammar_overrun" && content_of(r, streamed->body) == "so far" &&
	       last && frames.back().event == "error" && last->string_at("type") == "error" && last->string_at("code") == "grammar_overrun" &&
	       h->service.engine().cancellations().empty();
}

[[nodiscard]] auto outgrown_whole_response_refused(JsonReader& r) -> bool {
	auto h = serving<small>(quick, Cancels::Answered);
	auto peer = connect_to(h);
	auto const ex = peer ? submitted(*h, *peer, hello) : std::nullopt;
	if (!ex || !h->service.engine().post(*ex, {openai::Accepted{}})) { return false; }
	auto const piece = std::string(std::size_t{1} << 20U, 'x');
	for (auto i = std::size_t{0}; i * piece.size() <= http::max_response_body_bytes; ++i) {
		if (!h->service.engine().post(*ex, {openai::Content{.text = piece}})) { return false; }
		h->turn();
	}
	auto const ans = h->ask(*peer, "");
	return ans && ans->status == 500 && code_of(r, *ans) == "response_too_large" && h->service.engine().cancellations().size() == 1;
}

[[nodiscard]] auto escaped_chat_delta_with_all_scores(JsonReader& r) -> bool {
	auto h = serving<roomy>(quick, Cancels::Answered);
	auto peer = connect_to(h);
	if (!peer) { return false; }
	// Every input byte requires a six-byte JSON escape. The event must traverse the oversized HTTP writer intact.
	auto const raw = std::string(32, '\x01');
	auto const bytes = std::vector<std::uint8_t>(raw.size(), 1);
	auto const top = json::TopLogprob{.token = raw, .logprob = -123.5, .bytes = bytes, .token_id = 99};
	auto const item = json::TokenLogprob{.token = raw, .logprob = -123.5, .bytes = bytes,
	                                     .top_logprobs = std::vector<json::TopLogprob>(json::max_top_logprobs, top)};
	auto const scores = std::vector<json::TokenLogprob>(256, item);
	auto const text = std::string(scores.size() * raw.size(), '\x01');
	h->service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = text, .logprobs = scores}, finished()}});
	auto const body = std::format(R"({{"messages":[{{"role":"user","content":"hi"}}],"stream":true,"logprobs":true,"top_logprobs":{}}})",
	                              json::max_top_logprobs);
	auto const ans = h->ask(*peer, engine::openai_harness::create_chat(body, ""));
	if (!ans) { return false; }
	auto const frames = decode_sse_frames(ans->body);
	if (frames.empty() || frames.back().data != "[DONE]") { return false; }
	for (auto const& frame : frames) {
		if (frame.data.size() <= http::max_stream_buffer_bytes) { continue; }
		auto const doc = r.parse(frame.data);
		return doc && doc->string_at({"choices", 0UZ, "delta", "content"}) == text &&
		       array_size(*doc, {"choices", 0UZ, "logprobs", "content"}) == scores.size() &&
		       array_size(*doc, {"choices", 0UZ, "logprobs", "content", 0UZ, "top_logprobs"}) == json::max_top_logprobs;
	}
	return false;
}

[[nodiscard]] auto registered_grammar_round_trip(JsonReader& r) -> bool {
	auto h = serving<small>(quick, Cancels::Answered);
	auto peer = connect_to(h);
	if (!peer) { return false; }
	// One production with five references to the byte set [+1-4]. This fixture is independent of the Idris writer.
	using namespace std::string_view_literals;
	constexpr auto artifact = "TCB1\1\0\0\0\1\0\0\0\5\0\0\0\1\0\0\0"
	                          "\1\0\0\0\5\0\0\0"
	                          "\0\0\0\x80\0\0\0\x80\0\0\0\x80\0\0\0\x80\0\0\0\x80"
	                          "\0\0\0\0\0\x08\x1e\0\0\0\0\0\0\0\0\0"
	                          "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"sv;
	static_assert(artifact.size() == 80);
	auto const id = std::format("{}", sha256::digest(artifact));
	auto const body = [&](json::Delivery delivery) {
		return std::format(R"({{"input":"add",{}"tools":[{{"type":"custom","name":"calc","format":{{"type":"grammar","syntax":"typecomb","definition":"{}"}}}}],"tool_choice":{{"type":"custom","name":"calc"}}}})",
		                   delivery == json::Delivery::Stream ? R"("stream":true,)" : "", id);
	};
	auto const upload = [&](std::string_view image) {
		return h->ask(*peer, std::format("POST /v1/grammars HTTP/1.1\r\nHost: test\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n{}", image.size(), image));
	};
	auto const unknown = h->ask(*peer, create(body(json::Delivery::Whole), "unknown"));
	if (!unknown || unknown->status != 404 || code_of(r, *unknown) != "grammar_not_found") { return false; }
	auto const malformed = upload(artifact.substr(1));
	if (!malformed || malformed->status != 400 || code_of(r, *malformed) != "typecomb_invalid") { return false; }
	for (auto pass = 0; pass < 2; ++pass) {
		auto const reply = upload(artifact);
		if (!reply || reply->status != 200 || reply->body != std::format(R"({{"id":"{}"}})", id)) { return false; }
	}
	auto const script = Script{{openai::Accepted{}, openai::CallBegin{.index = 0, .name = "calc", .callee = openai::Callee::Custom},
	                            openai::CallDelta{.index = 0, .text = "12+"}, openai::CallDelta{.index = 0, .text = "34"},
	                            openai::CallEnd{.index = 0, .text = "12+34", .closing = openai::Closing::Closed}, finished()}};
	h->service.engine().queue(script);
	h->service.engine().queue(script);
	auto const whole = h->ask(*peer, create(body(json::Delivery::Whole), "registered"));
	auto const streamed = h->ask(*peer, create(body(json::Delivery::Stream), "registered-stream"));
	if (!whole || !streamed || whole->status != 200 || streamed->status != 200) { return false; }
	auto const doc = r.parse(whole->body);
	if (!doc || doc->string_at({"output", 0UZ, "input"}) != "12+34" || doc->string_at({"tools", 0UZ, "format", "definition"}) != id) { return false; }
	auto const frames = decode_sse_frames(streamed->body);
	auto deltas = std::string{};
	for (auto const& frame : frames) {
		if (auto const d = r.parse(frame.data); d && d->string_at("type") == "response.custom_tool_call_input.delta") { deltas += d->string_at("delta").value_or(""); }
	}
	auto const last = !frames.empty() ? r.parse(frames.back().data) : std::nullopt;
	if (!last || deltas != "12+34" || last->string_at({"response", "output", 0UZ, "input"}) != deltas) { return false; }

	// Registration churn cannot reinterpret a stored tool name or implicitly submit another generation.
	auto next = std::string{artifact};
	for (auto i = std::size_t{1}; i <= openai::GrammarCatalog::capacity; ++i) {
		next.at(next.size() - 24) = std::bit_cast<char>(engine::core::narrow<std::uint8_t>(i));
		auto const reply = upload(next);
		if (!reply || reply->status != 200) { return false; }
	}
	auto const evicted = h->ask(*peer, create(body(json::Delivery::Whole), "old-id"));
	if (!evicted || evicted->status != 404 || code_of(r, *evicted) != "grammar_not_found" ||
	    h->service.engine().submissions().size() != 2) { return false; }
	auto const again = upload(artifact);
	return again && again->status == 200 && again->body == std::format(R"({{"id":"{}"}})", id);
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto suite = t::Suite{"openai.flow"};
	auto const add_r = [&](std::string_view name, auto fn) {
		suite.add(name, [name, fn](t::Context& c) {
			auto r = JsonReader::make();
			if (!c.expect(r.has_value(), "json reader")) { return; }
			c.expect(fn(*r), name);
		});
	};
	add_r("readiness_gates_every_route", readiness_gates_every_route);
	add_r("failed_start_fails_closed", failed_start_fails_closed);
	add_r("status_writes_latest_snapshot", status_writes_latest_snapshot);
	add_r("engine_failure_ends_every_request", engine_failure_ends_every_request);
	add_r("intake_bound_counts_unanswered_requests", intake_bound_counts_unanswered_requests);
	add_r("slow_client_receives_merged_deltas", slow_client_receives_merged_deltas);
	add_r("stalled_stream_is_bounded", stalled_stream_is_bounded);
	suite.add("departing_client_mid_stream_cancels", [](t::Context& c) { c.expect(departing_client_cancels_request(Departure::MidStream), "mid-stream cancel"); });
	suite.add("departing_client_while_gathering_cancels", [](t::Context& c) { c.expect(departing_client_cancels_request(Departure::WhileGathering), "gathering cancel"); });
	suite.add("departing_client_before_acceptance_cancels", [](t::Context& c) { c.expect(departing_client_cancels_request(Departure::BeforeAcceptance), "pre-accept cancel"); });
	add_r("overrun_grammar_ends_request", overrun_grammar_ends_request);
	add_r("outgrown_whole_response_refused", outgrown_whole_response_refused);
	add_r("escaped_chat_delta_with_all_scores", escaped_chat_delta_with_all_scores);
	add_r("registered_grammar_round_trip", registered_grammar_round_trip);
	return suite.run(argc, argv);
}
