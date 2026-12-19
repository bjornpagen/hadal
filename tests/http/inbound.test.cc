// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.http;
import engine.http_test_client;
import engine.testing;

namespace core = engine::core;
namespace http = engine::http;
namespace client = engine::http_test_client;

namespace {

constexpr http::BodyBounds bounds{.bytes = std::size_t{1} << 20U, .padding = 64, .grammar_bytes = 4};
using Rng = std::mt19937_64;
using Route = http::Route<bounds>;
using Outcome = std::variant<http::Assembled<bounds>, http::HttpError>;

struct Draft { std::string request_line; std::vector<std::string> fields; std::string body; };
struct Generated { Draft draft; Outcome expected; bool continues; };
struct Stream { std::string bytes; std::vector<Generated> requests; };
struct Observed { std::vector<Outcome> outcomes; std::size_t continues; };

[[nodiscard]] auto render(Draft const& d) -> std::string {
	auto out = d.request_line + "\r\n";
	for (auto const& f : d.fields) { out += f + "\r\n"; }
	return out + "\r\n" + d.body;
}
[[nodiscard]] auto pick(Rng& rng, std::size_t n) -> std::size_t { return static_cast<std::size_t>(rng() % n); }
[[nodiscard]] auto chance(Rng& rng, std::size_t n) -> bool { return pick(rng, n) == 0; }
[[nodiscard]] auto ows(Rng& rng) -> std::string_view {
	constexpr auto spaces = std::array<std::string_view, 4>{"", " ", "  ", "\t "};
	return spaces[pick(rng, spaces.size())];
}
[[nodiscard]] auto spell(Rng& rng, std::string_view name) -> std::string {
	auto out = std::string{name};
	if (auto const m = pick(rng, 3); m == 0) {
		std::ranges::transform(out, out.begin(), core::ascii_lower);
	} else if (m == 1) {
		std::ranges::transform(out, out.begin(), [](char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 32) : c; });
	}
	return out;
}
[[nodiscard]] auto field(Rng& rng, std::string_view name, std::string_view value) -> std::string {
	return std::format("{}:{}{}{}", spell(rng, name), ows(rng), value, ows(rng));
}
[[nodiscard]] auto text(Rng& rng, std::size_t len, std::string_view alpha) -> std::string {
	auto out = std::string(len, ' ');
	std::ranges::generate(out, [&] { return alpha[pick(rng, alpha.size())]; });
	return out;
}
[[nodiscard]] auto bytes(Rng& rng, std::size_t len) -> std::string {
	auto out = std::string(len, '\0');
	std::ranges::generate(out, [&rng] { return static_cast<char>(rng() & 0xffU); });
	return out;
}

constexpr std::string_view id_alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:";
constexpr std::string_view resource_alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_";
constexpr std::string_view value_alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 !\"#$%&'()*+,-./;<=>?@[\\]^_`{|}~";

enum class Shape : std::uint8_t { Responses, ChatCompletions, Response, InputItems, Cancel, Models, Health, Status };
enum class ShapeReads : std::uint8_t { Nothing, Query, Body };
struct ShapeSpec { Shape shape; std::string_view prefix; std::string_view suffix; http::Methods allowed; ShapeReads reads; };

constexpr auto with_m(std::initializer_list<http::Method> list) -> http::Methods {
	auto out = http::Methods{};
	for (auto const m : list) { out = out.with(m); }
	return out;
}

consteval auto shape_spec(Shape shape, std::string_view prefix, std::string_view suffix, http::Methods allowed, ShapeReads reads) -> ShapeSpec {
	return {.shape = shape, .prefix = prefix, .suffix = suffix, .allowed = allowed, .reads = reads};
}

constexpr auto shape_table = std::array<ShapeSpec, 8>{{
    shape_spec(Shape::Responses, "/v1/responses", "", with_m({http::Method::Post}), ShapeReads::Body),
    shape_spec(Shape::ChatCompletions, "/v1/chat/completions", "", with_m({http::Method::Post}), ShapeReads::Body),
    shape_spec(Shape::Response, "/v1/responses/", "", with_m({http::Method::Get, http::Method::Delete}), ShapeReads::Query),
    shape_spec(Shape::InputItems, "/v1/responses/", "/input_items", with_m({http::Method::Get}), ShapeReads::Query),
    shape_spec(Shape::Cancel, "/v1/responses/", "/cancel", with_m({http::Method::Post}), ShapeReads::Nothing),
    shape_spec(Shape::Models, "/v1/models", "", with_m({http::Method::Get}), ShapeReads::Nothing),
    shape_spec(Shape::Health, "/health", "", with_m({http::Method::Get}), ShapeReads::Nothing),
    shape_spec(Shape::Status, "/status", "", with_m({http::Method::Get}), ShapeReads::Nothing),
}};

[[nodiscard]] constexpr auto spec_of(Shape s) -> ShapeSpec const& { return shape_table[std::to_underlying(s)]; }
[[nodiscard]] auto path_of(Shape s, std::string_view id) -> std::string {
	auto const& sp = spec_of(s);
	return sp.prefix.ends_with('/') ? std::format("{}{}{}", sp.prefix, id, sp.suffix) : std::string{sp.prefix};
}
[[nodiscard]] auto route_for(Shape s, http::Method m, std::string_view id, http::Query q, std::string_view body) -> Route {
	auto const res = http::ResourceId{.text = std::string{id}};
	switch (s) {
	case Shape::Responses: return http::CreateResponse<bounds>{.body = http::Body<bounds>::copy_of(body)};
	case Shape::ChatCompletions: return http::CreateChatCompletion<bounds>{.body = http::Body<bounds>::copy_of(body)};
	case Shape::Response:
		return m == http::Method::Delete ? Route{http::DeleteResponse{.id = res}} : Route{http::RetrieveResponse{.id = res, .query = std::move(q)}};
	case Shape::InputItems: return http::ListInputItems{.id = res, .query = std::move(q)};
	case Shape::Cancel: return http::CancelResponse{.id = res};
	case Shape::Models: return http::ListModels{};
	case Shape::Health: return http::Health{};
	case Shape::Status: return http::ServerStatus{};
	}
	std::unreachable();
}

[[nodiscard]] auto parameters(Rng& rng, std::size_t count) -> std::vector<client::Parameter> {
	auto out = std::vector<client::Parameter>{};
	for (auto i = std::size_t{0}; i < count; ++i) {
		out.push_back(client::Parameter{.name = bytes(rng, 1 + pick(rng, 8)), .value = bytes(rng, pick(rng, 12))});
	}
	return out;
}
[[nodiscard]] auto query_of(std::span<client::Parameter const> sent) -> http::Query {
	return http::Query{.parameters = sent | std::views::transform([](auto const& p) { return http::QueryParameter{.name = p.name, .value = p.value}; }) |
	                                 std::ranges::to<std::vector>()};
}
[[nodiscard]] auto suffix(Rng& rng, std::span<client::Parameter const> sent) -> std::string {
	return sent.empty() ? (chance(rng, 3) ? "?" : "") : "?" + client::query_string(sent, rng);
}

[[nodiscard]] auto valid(Rng& rng) -> Generated {
	auto const& spec = shape_table[pick(rng, shape_table.size())];
	constexpr auto known = std::array{http::Method::Get, http::Method::Post, http::Method::Delete};
	auto method = http::Method::Get;
	do { method = known[pick(rng, known.size())]; } while (!spec.allowed.contains(method));
	auto const id = text(rng, 1 + pick(rng, http::max_resource_id_bytes), resource_alphabet);
	auto const sent = spec.reads == ShapeReads::Query && method == http::Method::Get
	                      ? parameters(rng, pick(rng, http::max_query_parameters + 1))
	                      : std::vector<client::Parameter>{};
	auto draft = Draft{.request_line = std::format("{} {}{} HTTP/1.1", http::method_name(method), path_of(spec.shape, id), suffix(rng, sent)),
	                   .fields = {field(rng, "Host", "localhost:8080")},
	                   .body = ""};
	auto continues = false;
	if (spec.reads == ShapeReads::Body) {
		draft.body = bytes(rng, chance(rng, 3) ? 0 : pick(rng, 3000));
		draft.fields.push_back(field(rng, "Content-Length", std::format("{}{}", chance(rng, 5) ? "00" : "", draft.body.size())));
		draft.fields.push_back(field(rng, "Content-Type", "application/json"));
		if (chance(rng, 3)) { draft.fields.push_back(field(rng, "Expect", spell(rng, "100-continue"))); continues = !draft.body.empty(); }
	} else if (chance(rng, 4)) {
		draft.fields.push_back(field(rng, "Content-Length", "0"));
	}
	auto expected = http::Assembled<bounds>{
	    .route = route_for(spec.shape, method, id, query_of(sent), draft.body), .client_id = std::nullopt, .persistence = http::Persistence::KeepAlive};
	if (auto const p = pick(rng, 4); p == 0) {
		auto const cid = text(rng, 1 + pick(rng, http::max_request_id_bytes), id_alphabet);
		draft.fields.push_back(field(rng, "X-Request-Id", cid));
		expected.client_id = http::RequestId::parse(cid);
	} else if (p == 1) {
		draft.fields.push_back(
		    field(rng, "X-Request-Id", chance(rng, 2) ? text(rng, http::max_request_id_bytes + 1, id_alphabet) : std::string{"has/slash"}));
	}
	if (auto const conn = pick(rng, 4); conn < 2) {
		draft.fields.push_back(field(rng, "Connection", (conn == 1 ? "keep-alive, " : "") + spell(rng, "close")));
		expected.persistence = http::Persistence::Close;
	} else if (conn == 2) {
		draft.fields.push_back(field(rng, "Connection", spell(rng, "keep-alive")));
	}
	for (auto f = pick(rng, 6); f > 0; --f) {
		draft.fields.push_back(field(rng, std::format("X-Filler-{}", f), text(rng, pick(rng, 40), value_alphabet)));
	}
	std::ranges::shuffle(draft.fields, rng);
	return Generated{.draft = std::move(draft), .expected = std::move(expected), .continues = continues};
}

[[nodiscard]] auto get_draft(Rng& rng, std::string_view target) -> Draft {
	return Draft{.request_line = std::format("GET {} HTTP/1.1", target), .fields = {field(rng, "Host", "h")}, .body = ""};
}
[[nodiscard]] auto create_draft(Rng& rng) -> Draft {
	return Draft{.request_line = "POST /v1/responses HTTP/1.1", .fields = {field(rng, "Host", "h"), field(rng, "Content-Length", "2")}, .body = "{}"};
}
[[nodiscard]] auto valid_query(Rng& rng, std::size_t n) -> std::string { return client::query_string(parameters(rng, n), rng); }
[[nodiscard]] auto malformed_query(Rng& rng) -> std::string {
	constexpr auto broken = std::array<std::string_view, 9>{"a=%", "a=%4", "a=%G1", "a=%1g", "%=1", "=1", "", "=", "b%zz=1"};
	auto pieces = std::vector<std::string>{std::string{broken[pick(rng, broken.size())]}};
	for (auto extra = pick(rng, http::max_query_parameters); extra > 0; --extra) { pieces.push_back(valid_query(rng, 1)); }
	std::ranges::shuffle(pieces, rng);
	auto const out = pieces | std::views::join_with('&') | std::ranges::to<std::string>();
	return out.empty() ? "&" : out;
}

struct SimpleDefect { std::string_view line; std::string_view bad_field; http::HttpErrorKind kind; };
consteval auto defect_entry(std::string_view line, std::string_view bad_field, http::HttpErrorKind kind) -> SimpleDefect {
	return {.line = line, .bad_field = bad_field, .kind = kind};
}
constexpr auto simple_defects = std::array<SimpleDefect, 11>{{
    defect_entry("G@T /health HTTP/1.1", "", http::HttpErrorKind::Malformed),
    defect_entry("GET  /health HTTP/1.1", "", http::HttpErrorKind::Malformed),
    defect_entry("GET /health", "", http::HttpErrorKind::Malformed),
    defect_entry("GET /health HTTP/11", "", http::HttpErrorKind::Malformed),
    defect_entry("GET /health\x80 HTTP/1.1", "", http::HttpErrorKind::Malformed),
    defect_entry("", "NoColonHere", http::HttpErrorKind::Malformed),
    defect_entry("", "X-Bad : value", http::HttpErrorKind::Malformed),
    defect_entry("", " folded: continuation", http::HttpErrorKind::Malformed),
    defect_entry("", "X-Bad: a\x01z", http::HttpErrorKind::Malformed),
    defect_entry("", "X-Bad: a\nInjected: yes", http::HttpErrorKind::Malformed),
    defect_entry("", "Expect: 200-ok", http::HttpErrorKind::UnsupportedExpectation),
}};

[[nodiscard]] auto defective(Rng& rng) -> Generated {
	using enum http::HttpErrorKind;
	auto draft = get_draft(rng, "/health");
	auto error = http::HttpError{Malformed};
	auto const id = text(rng, 1 + pick(rng, http::max_resource_id_bytes), resource_alphabet);
	auto const choice = pick(rng, simple_defects.size() + 19);
	if (choice < simple_defects.size()) {
		auto const& d = simple_defects[choice];
		if (!d.line.empty()) { draft.request_line = std::string{d.line}; }
		if (!d.bad_field.empty()) { draft.fields.emplace_back(d.bad_field); }
		error = http::HttpError{d.kind};
	} else {
		switch (choice - simple_defects.size()) {
		case 0: draft.request_line = chance(rng, 2) ? "GET /health HTTP/1.0" : "GET /health HTTP/2.0"; error = {UnsupportedVersion}; break;
		case 1: draft.fields.clear(); error = {HostRequired}; break;
		case 2: draft.fields.push_back(field(rng, "Host", "second")); error = {HostRequired}; break;
		case 3: draft = create_draft(rng); draft.fields.push_back(field(rng, "Transfer-Encoding", "chunked")); error = {AmbiguousFraming}; break;
		case 4: draft = create_draft(rng); draft.fields.back() = field(rng, "Transfer-Encoding", spell(rng, "chunked")); error = {ChunkedUpload}; break;
		case 5: draft = create_draft(rng); draft.fields.back() = field(rng, "Transfer-Encoding", "chunked, gzip"); error = {UnsupportedTransferCoding}; break;
		case 6: {
			constexpr auto bad = std::array<std::string_view, 5>{"+2", "2, 2", "two", "99999999999999999999999", "-1"};
			draft = create_draft(rng);
			draft.fields.back() = field(rng, "Content-Length", bad[pick(rng, bad.size())]);
			error = {BadContentLength};
			break;
		}
		case 7: draft = create_draft(rng); draft.fields.push_back(field(rng, "Content-Length", "2")); error = {BadContentLength}; break;
		case 8: draft = create_draft(rng); draft.fields.pop_back(); error = {LengthRequired}; break;
		case 9:
			draft = create_draft(rng);
			draft.fields.back() = field(rng, "Content-Length", std::format("{}", bounds.bytes + 1));
			draft.body.clear();
			error = {BodyTooLarge};
			break;
		case 10: {
			constexpr auto bodiless =
			    std::array<std::string_view, 4>{"GET /health", "GET /v1/responses/{}", "DELETE /v1/responses/{}", "POST /v1/responses/{}/cancel"};
			draft.request_line = std::vformat(bodiless[pick(rng, bodiless.size())], std::make_format_args(id)) + " HTTP/1.1";
			draft.fields.push_back(field(rng, "Content-Length", "3"));
			draft.body = "abc";
			error = {BodyNotAllowed};
			break;
		}
		case 11: {
			constexpr auto missing = std::array<std::string_view, 9>{"/v1/missing", "/v1/completions", "/v1/responses/abc/", "/v1/Responses",
			                                                         "/v1/responses/abc/input_items/x", "/v1/responses/abc/cancel/", "/health/",
			                                                         "http://h/health", "*"};
			draft.request_line = std::format("{} {} HTTP/1.1", chance(rng, 2) ? "GET" : "POST", missing[pick(rng, missing.size())]);
			error = {NotFound};
			break;
		}
		case 12: {
			constexpr auto tokens = std::array<std::string_view, 8>{"GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS", "get"};
			constexpr auto known = std::array{http::Method::Get, http::Method::Post, http::Method::Delete};
			auto const& spec = shape_table[pick(rng, shape_table.size())];
			auto m = tokens[0];
			do { m = tokens[pick(rng, tokens.size())]; } while (
			    std::ranges::any_of(known, [&](http::Method k) { return http::method_name(k) == m && spec.allowed.contains(k); }));
			draft.request_line = std::format("{} {} HTTP/1.1", m, path_of(spec.shape, id));
			error = {http::WrongMethod{.allowed = spec.allowed}};
			break;
		}
		case 13:
			for (auto i = std::size_t{0}; i < http::max_header_count; ++i) { draft.fields.push_back(std::format("X-Filler-{}: {}", i, i)); }
			error = {TooManyHeaders};
			break;
		case 14: draft.fields.push_back("X-Huge: " + std::string(http::max_head_bytes, 'a')); error = {HeadTooLarge}; break;
		case 15: {
			constexpr std::string_view outside = ".~%!*+:@$'(),;=#[]";
			auto bad = std::string{};
			if (auto const k = pick(rng, 3); k == 1) {
				bad = text(rng, http::max_resource_id_bytes + 1 + pick(rng, 8), resource_alphabet);
			} else if (k == 2) {
				bad = id;
				bad.insert(pick(rng, bad.size() + 1), 1, outside[pick(rng, outside.size())]);
			}
			constexpr auto with_ids = std::array{Shape::Response, Shape::InputItems, Shape::Cancel};
			auto const shape = with_ids[pick(rng, with_ids.size())];
			auto const m = shape == Shape::Cancel ? "POST" : (shape == Shape::Response && chance(rng, 2) ? "DELETE" : "GET");
			draft.request_line = std::format("{} {} HTTP/1.1", m, path_of(shape, bad));
			error = {InvalidResourceId};
			break;
		}
		case 16:
			draft = get_draft(rng, std::format("{}?{}", path_of(chance(rng, 2) ? Shape::Response : Shape::InputItems, id), malformed_query(rng)));
			break;
		case 17:
			draft = get_draft(rng, std::format("{}?{}", path_of(chance(rng, 2) ? Shape::Response : Shape::InputItems, id),
			                                   valid_query(rng, http::max_query_parameters + 1 + pick(rng, 4))));
			error = {TooManyQueryParameters};
			break;
		default: {
			constexpr auto without =
			    std::array{Shape::Responses, Shape::ChatCompletions, Shape::Response, Shape::Cancel, Shape::Models, Shape::Health, Shape::Status};
			auto const shape = without[pick(rng, without.size())];
			auto const& s = spec_of(shape);
			auto const m = shape == Shape::Response ? http::Method::Delete
			               : s.reads == ShapeReads::Body || shape == Shape::Cancel ? http::Method::Post
			                                                                       : http::Method::Get;
			draft.request_line = std::format("{} {}?{} HTTP/1.1", http::method_name(m), path_of(shape, id),
			                                 valid_query(rng, 1 + pick(rng, http::max_query_parameters)));
			if (s.reads == ShapeReads::Body) { draft.fields.push_back(field(rng, "Content-Length", "2")); draft.body = "{}"; }
			error = {QueryNotAllowed};
			break;
		}
		}
	}
	std::ranges::shuffle(draft.fields, rng);
	return Generated{.draft = std::move(draft), .expected = std::move(error), .continues = false};
}

[[nodiscard]] auto stream(Rng& rng) -> Stream {
	auto out = Stream{.bytes = "", .requests = {}};
	for (auto n = 1 + pick(rng, 5); n > 0; --n) { out.requests.push_back(valid(rng)); }
	if (chance(rng, 2)) { out.requests.push_back(defective(rng)); }
	for (auto const& req : out.requests) { out.bytes += render(req.draft); }
	return out;
}

template<class Piece>
[[nodiscard]] auto deliver(std::string_view wire, Piece piece) -> Observed {
	auto inbound = std::make_unique<http::Inbound<bounds>>();
	auto observed = Observed{.outcomes = {}, .continues = 0};
	for (auto offset = std::size_t{0};;) {
		for (;;) {
			auto assembly = inbound->assemble();
			if (std::holds_alternative<http::Partial>(assembly)) { break; }
			if (std::holds_alternative<http::Continue>(assembly)) { ++observed.continues; continue; }
			if (auto const asmb = core::alternative<http::Assembled<bounds>>(assembly)) { observed.outcomes.emplace_back(std::move(*asmb)); continue; }
			observed.outcomes.emplace_back(std::get<http::Refused>(assembly).error);
			return observed;
		}
		if (offset == wire.size()) { return observed; }
		auto const space = inbound->space();
		auto const count = std::min({space.size(), piece(), wire.size() - offset});
		std::ranges::copy(wire.substr(offset, count), space.begin());
		inbound->commit(count);
		offset += count;
	}
}

[[nodiscard]] auto whole(std::string_view wire) -> std::vector<Outcome> { return deliver(wire, [] { return std::size_t{4096}; }).outcomes; }
[[nodiscard]] auto request(std::string_view m, std::string_view t) -> std::string { return std::format("{} {} HTTP/1.1\r\nHost: x\r\n\r\n", m, t); }
[[nodiscard]] auto assembled(Route r) -> std::vector<Outcome> {
	return {http::Assembled<bounds>{.route = std::move(r), .client_id = std::nullopt, .persistence = http::Persistence::KeepAlive}};
}
[[nodiscard]] auto refused(http::HttpError e) -> std::vector<Outcome> { return {std::move(e)}; }

[[nodiscard]] auto fragmentation_never_changes_the_parse(std::uint64_t seed, std::size_t streams) -> bool {
	auto rng = engine::testing::generator(seed);
	for (auto i = std::size_t{0}; i < streams; ++i) {
		auto const gen = stream(rng);
		auto const expected = gen.requests | std::views::transform(&Generated::expected) | std::ranges::to<std::vector>();
		auto const asked = static_cast<std::size_t>(std::ranges::count_if(gen.requests, &Generated::continues));
		auto const at_once = deliver(gen.bytes, [] { return std::numeric_limits<std::size_t>::max(); });
		auto const pieces = deliver(gen.bytes, [&rng] { return 1 + pick(rng, 64); });
		auto const single = deliver(gen.bytes, [] { return std::size_t{1}; });
		if (at_once.outcomes != expected || pieces.outcomes != expected || single.outcomes != expected || at_once.continues > asked ||
		    pieces.continues > asked || single.continues != asked) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto every_escape_decodes_or_is_refused() -> bool {
	for (auto hi_c = '!'; hi_c <= '~'; ++hi_c) {
		for (auto lo_c = '!'; lo_c <= '~'; ++lo_c) {
			auto const esc = std::format("%{}{}", hi_c, lo_c);
			auto const as_val = whole(request("GET", "/v1/responses/r?v=" + esc));
			auto const as_name = whole(request("GET", "/v1/responses/r/input_items?" + esc + "=v"));
			auto const hi = core::hex_digit(hi_c);
			auto const lo = core::hex_digit(lo_c);
			if (!hi || !lo) {
				if (as_val != refused({http::HttpErrorKind::Malformed}) || as_name != refused({http::HttpErrorKind::Malformed})) { return false; }
				continue;
			}
			auto const b = std::string(1, std::bit_cast<char>(core::narrow<std::uint8_t>((unsigned{*hi} << 4U) | unsigned{*lo})));
			auto const id = http::ResourceId{.text = "r"};
			if (as_val != assembled(http::RetrieveResponse{.id = id, .query = {.parameters = {{.name = "v", .value = b}}}}) ||
			    as_name != assembled(http::ListInputItems{.id = id, .query = {.parameters = {{.name = b, .value = "v"}}}})) {
				return false;
			}
		}
	}
	return true;
}

[[nodiscard]] auto plus_is_a_space_and_order_is_kept() -> bool {
	auto const id = http::ResourceId{.text = "resp_1"};
	return whole(request("GET", "/v1/responses/resp_1?a+b=c+%2B+d&x&x=")) ==
	           assembled(http::RetrieveResponse{.id = id, .query = {.parameters = {{.name = "a b", .value = "c + d"}, {.name = "x", .value = ""}, {.name = "x", .value = ""}}}}) &&
	       whole(request("GET", "/v1/responses/resp_1?a+b=1&x=&a+b=2")) ==
	           assembled(http::RetrieveResponse{.id = id, .query = {.parameters = {{.name = "a b", .value = "1"}, {.name = "x", .value = ""}, {.name = "a b", .value = "2"}}}});
}

[[nodiscard]] auto exactly_max_query_parameters_are_read() -> bool {
	auto const with = [](std::size_t n) {
		auto q = std::string{};
		auto exp = http::Query{.parameters = {}};
		for (auto i = std::size_t{0}; i < n; ++i) {
			q += std::format("{}p{}={}", i == 0 ? "" : "&", i, i);
			exp.parameters.push_back({.name = std::format("p{}", i), .value = std::format("{}", i)});
		}
		return std::pair{whole(request("GET", "/v1/responses/r/input_items?" + q)), std::move(exp)};
	};
	auto const [at, query] = with(http::max_query_parameters);
	return at == assembled(http::ListInputItems{.id = {.text = "r"}, .query = query}) &&
	       with(http::max_query_parameters + 1).first == refused({http::HttpErrorKind::TooManyQueryParameters});
}

[[nodiscard]] auto every_one_byte_id_is_read_or_refused() -> bool {
	auto const is_res = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || core::ascii_digit(c) || c == '-' || c == '_'; };
	for (auto v = 0; v < 256; ++v) {
		auto const c = static_cast<char>(v);
		auto const exp = is_res(c)                 ? assembled(http::DeleteResponse{.id = {.text = std::string(1, c)}})
		                 : c == '/'                ? refused({http::HttpErrorKind::NotFound})
		                 : (c > ' ' && c < '\x7f') ? refused({http::HttpErrorKind::InvalidResourceId})
		                                           : refused({http::HttpErrorKind::Malformed});
		if (whole(request("DELETE", std::string{"/v1/responses/"} + c)) != exp) { return false; }
	}
	return true;
}

[[nodiscard]] auto every_method_on_every_path() -> bool {
	constexpr auto tokens = std::array<std::string_view, 9>{"GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS", "get", "Delete"};
	constexpr auto known = std::array{http::Method::Get, http::Method::Post, http::Method::Delete};
	for (auto const& spec : shape_table) {
		auto const target = path_of(spec.shape, "resp_0");
		for (auto const m : tokens) {
			auto const out = whole(spec.reads == ShapeReads::Body ? std::format("{} {} HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n", m, target)
			                                                      : request(m, target));
			auto const ok = std::ranges::find_if(known, [&](http::Method k) { return http::method_name(k) == m && spec.allowed.contains(k); });
			auto const exp = ok == known.end() ? refused({http::WrongMethod{.allowed = spec.allowed}})
			                                   : assembled(route_for(spec.shape, *ok, "resp_0", http::Query{.parameters = {}}, ""));
			if (out != exp) { return false; }
		}
	}
	return true;
}

[[nodiscard]] auto every_torn_prefix_is_partial() -> bool {
	constexpr std::string_view wire = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nhello";
	for (auto len = std::size_t{0}; len < wire.size(); ++len) {
		auto inbound = std::make_unique<http::Inbound<bounds>>();
		std::ranges::copy(wire.substr(0, len), inbound->space().begin());
		inbound->commit(len);
		if (!std::holds_alternative<http::Partial>(inbound->assemble())) { return false; }
	}
	return true;
}

[[nodiscard]] auto binary_grammar_framing() -> bool {
	auto const head = std::string{"POST /v1/grammars HTTP/1.1\r\nHost: h\r\nContent-Type: application/octet-stream\r\n"};
	auto const body = std::string{"T\0B1", 4};
	return whole(head + "Content-Length: 4\r\n\r\n" + body) == assembled(http::RegisterGrammar<bounds>{.body = http::Body<bounds>::copy_of(body)}) &&
	       whole(head + "Content-Length: 5\r\nExpect: 100-continue\r\n\r\n") == refused({http::HttpErrorKind::BodyTooLarge}) &&
	       whole("POST /v1/grammars HTTP/1.1\r\nHost: h\r\nContent-Length: 0\r\n\r\n") == refused({http::HttpErrorKind::Malformed});
}

[[nodiscard]] auto a_body_at_the_limit_is_read() -> bool {
	auto const body = std::string(bounds.bytes, 'b');
	auto const obs = deliver(std::format("POST /v1/responses HTTP/1.1\r\nHost: h\r\nContent-Length: {}\r\n\r\n{}", body.size(), body),
	                         [] { return std::size_t{1} << 16U; });
	auto const asmb = obs.outcomes.size() == 1 ? core::alternative<http::Assembled<bounds>>(obs.outcomes.front()) : std::nullopt;
	auto const created = asmb ? core::alternative<http::CreateResponse<bounds>>(asmb->route) : std::nullopt;
	return created && created->body.text() == body && created->body.padded().size() == body.size() + bounds.padding &&
	       std::ranges::equal(created->body.padded().first(body.size()), body);
}

[[nodiscard]] auto status_of_is_the_named_response() -> bool {
	using K = http::HttpErrorKind;
	using S = http::StatusCode;
	constexpr auto expected = std::array<std::pair<K, S>, 17>{{
	    {K::Malformed, S::BadRequest}, {K::HeadTooLarge, S::HeaderFieldsTooLarge}, {K::TooManyHeaders, S::HeaderFieldsTooLarge},
	    {K::UnsupportedVersion, S::VersionNotSupported}, {K::HostRequired, S::BadRequest}, {K::AmbiguousFraming, S::BadRequest},
	    {K::UnsupportedTransferCoding, S::BadRequest}, {K::ChunkedUpload, S::LengthRequired}, {K::BadContentLength, S::BadRequest},
	    {K::LengthRequired, S::LengthRequired}, {K::BodyTooLarge, S::ContentTooLarge}, {K::BodyNotAllowed, S::BadRequest},
	    {K::UnsupportedExpectation, S::ExpectationFailed}, {K::NotFound, S::NotFound}, {K::InvalidResourceId, S::BadRequest},
	    {K::TooManyQueryParameters, S::BadRequest}, {K::QueryNotAllowed, S::BadRequest},
	}};
	return std::ranges::all_of(expected, [](auto const& row) { return http::status_of({row.first}) == row.second; }) &&
	       http::status_of({http::WrongMethod{.allowed = spec_of(Shape::Response).allowed}}) == S::MethodNotAllowed;
}

[[nodiscard]] auto error_codes_are_distinct() -> bool {
	using enum http::HttpErrorKind;
	constexpr auto kinds = std::array{Malformed, HeadTooLarge, TooManyHeaders, UnsupportedVersion, HostRequired, AmbiguousFraming,
	                                  UnsupportedTransferCoding, ChunkedUpload, BadContentLength, LengthRequired, BodyTooLarge,
	                                  BodyNotAllowed, UnsupportedExpectation, NotFound, InvalidResourceId, TooManyQueryParameters,
	                                  QueryNotAllowed};
	auto codes = kinds | std::views::transform([](auto k) { return std::string{http::error_code({k})}; }) | std::ranges::to<std::set>();
	codes.insert(std::string{http::error_code({http::WrongMethod{.allowed = spec_of(Shape::Health).allowed}})});
	return codes.size() == kinds.size() + 1;
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	return t::run(
	    argc, argv, "http.inbound",
	    {
	        t::test("fragmentation_seed_1", [](t::Context& c) { c.expect(fragmentation_never_changes_the_parse(1, 300), "seed 1"); }),
	        t::test("fragmentation_seed_2", [](t::Context& c) { c.expect(fragmentation_never_changes_the_parse(2, 300), "seed 2"); }),
	        t::test("fragmentation_seed_3", [](t::Context& c) { c.expect(fragmentation_never_changes_the_parse(3, 300), "seed 3"); }),
	        t::test("every_escape_decodes_or_refused", [](t::Context& c) { c.expect(every_escape_decodes_or_is_refused(), "escapes"); }),
	        t::test("plus_is_space_and_order_kept", [](t::Context& c) { c.expect(plus_is_a_space_and_order_is_kept(), "plus/order"); }),
	        t::test("max_query_parameters_bound", [](t::Context& c) { c.expect(exactly_max_query_parameters_are_read(), "query cap"); }),
	        t::test("every_one_byte_id_routed", [](t::Context& c) { c.expect(every_one_byte_id_is_read_or_refused(), "1-byte ids"); }),
	        t::test("max_resource_id_bytes_bound", [](t::Context& c) {
		        auto const at = std::string(http::max_resource_id_bytes, 'r');
		        c.expect(whole(request("POST", "/v1/responses/" + at + "/cancel")) == assembled(http::CancelResponse{.id = {.text = at}}) &&
		                     whole(request("POST", "/v1/responses/" + at + "r/cancel")) == refused({http::HttpErrorKind::InvalidResourceId}),
		                 "id cap");
	        }),
	        t::test("every_method_on_every_path", [](t::Context& c) { c.expect(every_method_on_every_path(), "method/path matrix"); }),
	        t::test("every_torn_prefix_is_partial", [](t::Context& c) { c.expect(every_torn_prefix_is_partial(), "torn prefixes"); }),
	        t::test("max_head_bytes_bound", [](t::Context& c) {
		        auto const make = [](std::size_t n) {
			        auto const p = std::string{"GET /health HTTP/1.1\r\nHost: x\r\nX-Pad: "};
			        return whole(p + std::string(n - p.size() - 4, 'a') + "\r\n\r\n");
		        };
		        c.expect(make(http::max_head_bytes) == assembled(http::Health{}) &&
		                     make(http::max_head_bytes + 1) == refused({http::HttpErrorKind::HeadTooLarge}),
		                 "head cap");
	        }),
	        t::test("binary_grammar_framing", [](t::Context& c) { c.expect(binary_grammar_framing(), "binary grammar framing"); }),
	        t::test("body_at_limit_is_read_with_padding", [](t::Context& c) { c.expect(a_body_at_the_limit_is_read(), "max body"); }),
	        t::test("max_header_count_bound", [](t::Context& c) {
		        auto const make = [](std::size_t n) {
			        auto h = std::string{"GET /health HTTP/1.1\r\nHost: x\r\n"};
			        for (auto i = std::size_t{1}; i < n; ++i) { h += std::format("X-F{}: v\r\n", i); }
			        return whole(h + "\r\n");
		        };
		        c.expect(make(http::max_header_count) == assembled(http::Health{}) &&
		                     make(http::max_header_count + 1) == refused({http::HttpErrorKind::TooManyHeaders}),
		                 "header cap");
	        }),
	        t::test("nothing_after_refusal_parsed", [](t::Context& c) {
		        c.expect(whole(request("GET", "/nope") + request("GET", "/health")) == refused({http::HttpErrorKind::NotFound}), "refusal stops");
	        }),
	        t::test("status_of_refusals", [](t::Context& c) { c.expect(status_of_is_the_named_response(), "status codes"); }),
	        t::test("error_codes_are_distinct", [](t::Context& c) { c.expect(error_codes_are_distinct(), "distinct codes"); }),
	        t::test("request_ids_sane_or_absent", [](t::Context& c) {
		        c.expect(http::RequestId::parse("req_01HZ-x.y:z").has_value() && !http::RequestId::parse("").has_value() &&
		                     !http::RequestId::parse("a b").has_value() && !http::RequestId::parse(std::string(http::max_request_id_bytes + 1, 'a')) &&
		                     http::RequestId::parse(std::string(http::max_request_id_bytes, 'a')).has_value(),
		                 "X-Request-Id");
	        }),
	    });
}
