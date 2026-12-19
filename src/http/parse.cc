// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:parse;

import std;
import engine.core;
import engine.store;
import :types;

namespace engine::http {

// @limitKind derived: matches `store::ResponseId::text_bytes` ("resp_" + 32 hex digits = 37).
export inline constexpr std::size_t max_resource_id_bytes = store::ResponseId::text_bytes;
static_assert(max_resource_id_bytes == 37);

// @limitKind provisional: bounds per-request header parsing against header floods while exceeding SDK/proxy headers.
export inline constexpr std::size_t max_header_count = 48;

enum class Expectation : std::uint8_t { None, Continue };
enum class BodyTarget : std::uint8_t { RegisterGrammar, CreateResponse, CreateChatCompletion };
enum class Reads : std::uint8_t { Nothing, Query, Body };
enum class Target : std::uint8_t {
	RegisterGrammar, CreateResponse, CreateChatCompletion, RetrieveResponse, DeleteResponse, ListInputItems, CancelResponse, ListModels, Health, Status,
};

struct Creating { BodyTarget target; std::size_t body_length; Expectation expectation; };
using Bodiless = std::variant<RetrieveResponse, DeleteResponse, ListInputItems, CancelResponse, ListModels, Health, ServerStatus>;
using Routed = std::variant<Creating, Bodiless>;

struct Head {
	Routed routed;
	std::optional<RequestId> client_id;
	Persistence persistence;
};

struct RouteEntry {
	std::string_view path;
	Method method;
	Target target;
	Reads reads;
	std::size_t query_parameters;
};

constexpr std::string_view crlf = "\r\n";
constexpr std::string_view id_segment = "{id}";

consteval auto route_entry(std::string_view path, Method method, Target target, Reads reads, std::size_t query_parameters) -> RouteEntry {
	return {.path = path, .method = method, .target = target, .reads = reads, .query_parameters = query_parameters};
}

constexpr auto route_table = std::array<RouteEntry, 10>{{
    route_entry("/v1/grammars", Method::Post, Target::RegisterGrammar, Reads::Body, 0),
    route_entry("/v1/responses", Method::Post, Target::CreateResponse, Reads::Body, 0),
    route_entry("/v1/chat/completions", Method::Post, Target::CreateChatCompletion, Reads::Body, 0),
    route_entry("/v1/responses/{id}", Method::Get, Target::RetrieveResponse, Reads::Query, 2),
    route_entry("/v1/responses/{id}", Method::Delete, Target::DeleteResponse, Reads::Nothing, 0),
    route_entry("/v1/responses/{id}/input_items", Method::Get, Target::ListInputItems, Reads::Query, 3),
    route_entry("/v1/responses/{id}/cancel", Method::Post, Target::CancelResponse, Reads::Nothing, 0),
    route_entry("/v1/models", Method::Get, Target::ListModels, Reads::Nothing, 0),
    route_entry("/health", Method::Get, Target::Health, Reads::Nothing, 0),
    route_entry("/status", Method::Get, Target::Status, Reads::Nothing, 0),
}};

// @limitKind derived: max query parameters across `route_table` (`ListInputItems`: after, limit, order).
export inline constexpr std::size_t max_query_parameters = [] {
	auto highest = std::size_t{0};
	for (auto const& entry : route_table) {
		highest = std::max(highest, entry.query_parameters);
	}
	return highest;
}();
static_assert(max_query_parameters == 3);

[[nodiscard]] constexpr auto is_tchar(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || core::ascii_digit(c) || std::string_view{"!#$%&'*+-.^_`|~"}.contains(c);
}
[[nodiscard]] constexpr auto is_token(std::string_view text) -> bool { return !text.empty() && std::ranges::all_of(text, is_tchar); }
[[nodiscard]] constexpr auto is_vchar(char c) -> bool { return c > '\x20' && c != '\x7f'; }
[[nodiscard]] constexpr auto is_field_char(char c) -> bool { return is_vchar(c) || c == ' ' || c == '\t'; }
[[nodiscard]] constexpr auto is_resource_id_char(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || core::ascii_digit(c) || c == '-' || c == '_';
}

[[nodiscard]] constexpr auto trim_ows(std::string_view text) -> std::string_view {
	auto const first = text.find_first_not_of(" \t");
	return first == std::string_view::npos ? std::string_view{} : text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

[[nodiscard]] constexpr auto next_line(std::string_view& remaining) -> std::string_view {
	auto const end = remaining.find(crlf);
	if (end == std::string_view::npos) {
		return std::exchange(remaining, std::string_view{});
	}
	auto const line = remaining.substr(0, end);
	remaining.remove_prefix(end + crlf.size());
	return line;
}

[[nodiscard]] constexpr auto is_http_version(std::string_view text) -> bool {
	return text.size() == 8 && text.starts_with("HTTP/") && core::ascii_digit(text[5]) && text[6] == '.' && core::ascii_digit(text[7]);
}

[[nodiscard]] constexpr auto parse_decimal_size(std::string_view text) -> std::optional<std::size_t> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = std::size_t{0};
	for (auto const c : text) {
		if (!core::ascii_digit(c)) {
			return std::nullopt;
		}
		auto const digit = static_cast<std::size_t>(c - '0');
		if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
			return std::nullopt;
		}
		value = (value * 10) + digit;
	}
	return value;
}

[[nodiscard]] constexpr auto lists(std::string_view value, std::string_view token) -> bool {
	for (auto const element : std::views::split(value, ',')) {
		if (core::equal_ascii_fold(trim_ows(std::string_view{element}), token)) {
			return true;
		}
	}
	return false;
}

[[nodiscard]] constexpr auto last_element(std::string_view value) -> std::string_view {
	auto const comma = value.rfind(',');
	return trim_ows(comma == std::string_view::npos ? value : value.substr(comma + 1));
}

struct PathMatch { std::optional<std::string_view> id; };

[[nodiscard]] auto match_path(std::string_view pattern, std::string_view path) -> std::optional<PathMatch> {
	auto wanted = std::views::split(pattern, '/');
	auto segments = std::views::split(path, '/');
	if (std::ranges::distance(wanted) != std::ranges::distance(segments)) {
		return std::nullopt;
	}
	auto found = PathMatch{.id = std::nullopt};
	for (auto const [want, segment] : std::views::zip(wanted, segments)) {
		if (std::string_view{want} == id_segment) {
			found.id = std::string_view{segment};
		} else if (std::string_view{want} != std::string_view{segment}) {
			return std::nullopt;
		}
	}
	return found;
}

struct FoundRoute { Target target; Reads reads; std::optional<ResourceId> id; };

[[nodiscard]] auto find_route(std::optional<Method> method, std::string_view path) -> core::Result<FoundRoute, HttpError> {
	auto allowed = Methods{};
	for (auto const& entry : route_table) {
		auto const matched = match_path(entry.path, path);
		if (!matched) {
			continue;
		}
		if (method != entry.method) {
			allowed = allowed.with(entry.method);
			continue;
		}
		if (!matched->id) {
			return FoundRoute{.target = entry.target, .reads = entry.reads, .id = std::nullopt};
		}
		auto const seg = *matched->id;
		if (seg.empty() || seg.size() > max_resource_id_bytes || !std::ranges::all_of(seg, is_resource_id_char)) {
			return std::unexpected(HttpError{HttpErrorKind::InvalidResourceId});
		}
		return FoundRoute{.target = entry.target, .reads = entry.reads, .id = ResourceId{.text = std::string{seg}}};
	}
	if (allowed.members.none()) {
		return std::unexpected(HttpError{HttpErrorKind::NotFound});
	}
	return std::unexpected(HttpError{WrongMethod{.allowed = allowed}});
}

[[nodiscard]] auto form_decoded(std::string_view text) -> core::Result<std::string, HttpError> {
	auto out = std::string{};
	out.reserve(text.size());
	while (!text.empty()) {
		if (text.front() != '%') {
			out += text.front() == '+' ? ' ' : text.front();
			text.remove_prefix(1);
			continue;
		}
		auto const high = text.size() >= 3 ? core::hex_digit(text[1]) : std::nullopt;
		auto const low = text.size() >= 3 ? core::hex_digit(text[2]) : std::nullopt;
		if (!high || !low) {
			return std::unexpected(HttpError{HttpErrorKind::Malformed});
		}
		out += std::bit_cast<char>(core::narrow<std::uint8_t>((unsigned{*high} << 4U) | unsigned{*low}));
		text.remove_prefix(3);
	}
	return out;
}

[[nodiscard]] auto parse_query(std::string_view text) -> core::Result<Query, HttpError> {
	auto query = Query{.parameters = {}};
	if (text.empty()) {
		return query;
	}
	query.parameters.reserve(max_query_parameters);
	for (auto const piece : std::views::split(text, '&')) {
		if (query.parameters.size() == max_query_parameters) {
			return std::unexpected(HttpError{HttpErrorKind::TooManyQueryParameters});
		}
		auto const parameter = std::string_view{piece};
		auto const equals = parameter.find('=');
		auto name = form_decoded(parameter.substr(0, equals));
		auto value = form_decoded(equals == std::string_view::npos ? std::string_view{} : parameter.substr(equals + 1));
		if (!name || !value || name->empty()) {
			return std::unexpected(HttpError{HttpErrorKind::Malformed});
		}
		query.parameters.push_back(QueryParameter{.name = std::move(*name), .value = std::move(*value)});
	}
	return query;
}

template<BodyBounds B>
[[nodiscard]] auto route(std::string_view method, std::string_view target, std::optional<std::size_t> length, Expectation expectation)
    -> core::Result<Routed, HttpError> {
	auto const q = target.find('?');
	auto found = find_route(method_of(method), target.substr(0, q));
	if (!found) {
		return std::unexpected(found.error());
	}
	auto query = parse_query(q == std::string_view::npos ? std::string_view{} : target.substr(q + 1));
	if (!query) {
		return std::unexpected(query.error());
	}
	if (found->reads != Reads::Query && !query->parameters.empty()) {
		return std::unexpected(HttpError{HttpErrorKind::QueryNotAllowed});
	}
	if (found->reads == Reads::Body && !length) {
		return std::unexpected(HttpError{HttpErrorKind::LengthRequired});
	}
	auto const body_length = length.value_or(0);
	if (found->reads != Reads::Body && body_length != 0) {
		return std::unexpected(HttpError{HttpErrorKind::BodyNotAllowed});
	}
	static_assert(B.grammar_bytes <= B.bytes);
	auto const bound = found->target == Target::RegisterGrammar ? B.grammar_bytes : B.bytes;
	if (body_length > bound) {
		return std::unexpected(HttpError{HttpErrorKind::BodyTooLarge});
	}
	auto const take_id = [&found] {
		core::invariant(found->id.has_value());
		return std::move(*found->id);
	};
	auto const expect = body_length != 0 ? expectation : Expectation::None;
	switch (found->target) {
	case Target::RegisterGrammar: return Creating{.target = BodyTarget::RegisterGrammar, .body_length = body_length, .expectation = expect};
	case Target::CreateResponse: return Creating{.target = BodyTarget::CreateResponse, .body_length = body_length, .expectation = expect};
	case Target::CreateChatCompletion:
		return Creating{.target = BodyTarget::CreateChatCompletion, .body_length = body_length, .expectation = expect};
	case Target::RetrieveResponse: return Bodiless{RetrieveResponse{.id = take_id(), .query = std::move(*query)}};
	case Target::DeleteResponse: return Bodiless{DeleteResponse{.id = take_id()}};
	case Target::ListInputItems: return Bodiless{ListInputItems{.id = take_id(), .query = std::move(*query)}};
	case Target::CancelResponse: return Bodiless{CancelResponse{.id = take_id()}};
	case Target::ListModels: return Bodiless{ListModels{}};
	case Target::Health: return Bodiless{Health{}};
	case Target::Status: return Bodiless{ServerStatus{}};
	}
	std::unreachable();
}

/** Parses and validates one HTTP/1.1 request head (without the terminating CRLF CRLF). */
template<BodyBounds B>
[[nodiscard]] auto parse_head(std::string_view head) -> core::Result<Head, HttpError> {
	auto const req_line = next_line(head);
	auto const sp1 = req_line.find(' ');
	auto const sp2 = sp1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', sp1 + 1);
	if (sp2 == std::string_view::npos) {
		return std::unexpected(HttpError{HttpErrorKind::Malformed});
	}
	auto const method = req_line.substr(0, sp1);
	auto const target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
	auto const version = req_line.substr(sp2 + 1);
	if (!is_token(method) || target.empty() || !std::ranges::all_of(target, is_vchar) || !is_http_version(version)) {
		return std::unexpected(HttpError{HttpErrorKind::Malformed});
	}
	if (version != "HTTP/1.1") {
		return std::unexpected(HttpError{HttpErrorKind::UnsupportedVersion});
	}

	auto hosts = std::size_t{0};
	auto media = std::optional<std::string_view>{};
	auto lengths = std::size_t{0};
	auto ids = std::size_t{0};
	auto count = std::size_t{0};
	auto length_str = std::string_view{};
	auto id_str = std::string_view{};
	auto transfer = std::optional<std::string_view>{};
	auto expect = std::optional<std::string_view>{};
	auto persistence = Persistence::KeepAlive;
	while (!head.empty()) {
		auto const line = next_line(head);
		auto const colon = line.find(':');
		if (colon == std::string_view::npos) {
			return std::unexpected(HttpError{HttpErrorKind::Malformed});
		}
		auto const name = line.substr(0, colon);
		auto const value = trim_ows(line.substr(colon + 1));
		if (!is_token(name) || !std::ranges::all_of(value, is_field_char)) {
			return std::unexpected(HttpError{HttpErrorKind::Malformed});
		}
		if (++count > max_header_count) {
			return std::unexpected(HttpError{HttpErrorKind::TooManyHeaders});
		}
		if (core::equal_ascii_fold(name, "Host")) {
			++hosts;
		} else if (core::equal_ascii_fold(name, "Content-Type")) {
			if (media) { return std::unexpected(HttpError{HttpErrorKind::Malformed}); }
			media = value;
		} else if (core::equal_ascii_fold(name, "Content-Length")) {
			++lengths;
			length_str = value;
		} else if (core::equal_ascii_fold(name, "Transfer-Encoding")) {
			transfer = last_element(value);
		} else if (core::equal_ascii_fold(name, "Connection")) {
			persistence = lists(value, "close") ? Persistence::Close : persistence;
		} else if (core::equal_ascii_fold(name, "Expect")) {
			expect = value;
		} else if (core::equal_ascii_fold(name, "X-Request-Id")) {
			++ids;
			id_str = value;
		}
	}

	if (hosts != 1) {
		return std::unexpected(HttpError{HttpErrorKind::HostRequired});
	}
	if (transfer) {
		if (lengths != 0) {
			return std::unexpected(HttpError{HttpErrorKind::AmbiguousFraming});
		}
		return std::unexpected(
		    HttpError{core::equal_ascii_fold(*transfer, "chunked") ? HttpErrorKind::ChunkedUpload : HttpErrorKind::UnsupportedTransferCoding});
	}
	auto const length = lengths == 0 ? std::optional<std::size_t>{} : parse_decimal_size(length_str);
	if (lengths > 1 || (lengths == 1 && !length)) {
		return std::unexpected(HttpError{HttpErrorKind::BadContentLength});
	}
	auto routed = route<B>(method, target, length, expect ? Expectation::Continue : Expectation::None);
	if (!routed) {
		return std::unexpected(routed.error());
	}
	if (auto const create = core::alternative<Creating>(*routed); create && create->target == BodyTarget::RegisterGrammar &&
	    (!media || !core::equal_ascii_fold(*media, "application/octet-stream"))) {
		return std::unexpected(HttpError{HttpErrorKind::Malformed});
	}
	if (expect && !core::equal_ascii_fold(*expect, "100-continue")) {
		return std::unexpected(HttpError{HttpErrorKind::UnsupportedExpectation});
	}
	return Head{.routed = std::move(*routed),
	            .client_id = ids == 1 ? RequestId::parse(id_str) : std::nullopt,
	            .persistence = persistence};
}

}
