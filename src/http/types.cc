// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:types;

import std;
import engine.core;

namespace engine::http {

/** Statuses this server sends; reason phrases are derived, never supplied. */
export enum class StatusCode : std::uint16_t {
	Ok = 200, BadRequest = 400, NotFound = 404, MethodNotAllowed = 405, LengthRequired = 411, ContentTooLarge = 413,
	ExpectationFailed = 417, UnprocessableContent = 422, TooManyRequests = 429, HeaderFieldsTooLarge = 431,
	InternalServerError = 500, ServiceUnavailable = 503, VersionNotSupported = 505,
};

[[nodiscard]] constexpr auto reason(StatusCode status) -> std::string_view {
	switch (status) {
	case StatusCode::Ok: return "OK";
	case StatusCode::BadRequest: return "Bad Request";
	case StatusCode::NotFound: return "Not Found";
	case StatusCode::MethodNotAllowed: return "Method Not Allowed";
	case StatusCode::LengthRequired: return "Length Required";
	case StatusCode::ContentTooLarge: return "Content Too Large";
	case StatusCode::ExpectationFailed: return "Expectation Failed";
	case StatusCode::UnprocessableContent: return "Unprocessable Content";
	case StatusCode::TooManyRequests: return "Too Many Requests";
	case StatusCode::HeaderFieldsTooLarge: return "Request Header Fields Too Large";
	case StatusCode::InternalServerError: return "Internal Server Error";
	case StatusCode::ServiceUnavailable: return "Service Unavailable";
	case StatusCode::VersionNotSupported: return "HTTP Version Not Supported";
	}
	std::unreachable();
}

export enum class ContentType : std::uint8_t { Json, Text };

[[nodiscard]] constexpr auto media_type(ContentType type) -> std::string_view {
	switch (type) {
	case ContentType::Json: return "application/json";
	case ContentType::Text: return "text/plain; charset=utf-8";
	}
	std::unreachable();
}

export enum class Method : std::uint8_t { Get, Post, Delete };

constexpr auto method_map = core::EnumMap<Method, 3>{{{{"GET", Method::Get}, {"POST", Method::Post}, {"DELETE", Method::Delete}}}};
static_assert(method_map.valid_unique());

export [[nodiscard]] constexpr auto method_name(Method method) -> std::string_view { return method_map.name(method); }
[[nodiscard]] constexpr auto method_of(std::string_view token) -> std::optional<Method> { return method_map.parse(token); }

/** Method set for a path, rendered in 405 `Allow` headers. */
export struct Methods {
	std::bitset<method_map.entries.size()> members;
	[[nodiscard]] constexpr auto contains(Method method) const -> bool { return members.test(std::to_underlying(method)); }
	[[nodiscard]] constexpr auto with(Method method) const -> Methods {
		auto out = *this;
		out.members.set(std::to_underlying(method));
		return out;
	}
	[[nodiscard]] constexpr auto operator==(Methods const&) const -> bool = default;
};

[[nodiscard]] auto allow_value(Methods allowed) -> std::string {
	auto text = std::string{};
	for (auto const& [label, method] : method_map.entries) {
		if (allowed.contains(method)) {
			text += text.empty() ? "" : ", ";
			text += label;
		}
	}
	return text;
}

/** Printable ASCII without quotes or backslashes: validated at compile time so refusal JSON needs no runtime escaping. */
struct JsonText {
	std::string_view text;
	consteval explicit JsonText(std::string_view literal) : text{literal} {
		for (auto const c : literal) {
			core::invariant(c >= ' ' && c <= '~' && c != '"' && c != '\\');
		}
	}
};

export enum class HttpErrorKind : std::uint8_t {
	Malformed, HeadTooLarge, TooManyHeaders, UnsupportedVersion, HostRequired, AmbiguousFraming, UnsupportedTransferCoding,
	ChunkedUpload, BadContentLength, LengthRequired, BodyTooLarge, BodyNotAllowed, UnsupportedExpectation, NotFound,
	InvalidResourceId, TooManyQueryParameters, QueryNotAllowed,
};

struct HttpErrorMeta {
	HttpErrorKind kind;
	StatusCode status;
	JsonText code;
	JsonText message;
	core::Retry retry;
};

consteval auto err_meta(HttpErrorKind kind, StatusCode status, std::string_view code, std::string_view message) -> HttpErrorMeta {
	return {.kind = kind, .status = status, .code = JsonText{code}, .message = JsonText{message}, .retry = core::Retry::Permanent};
}

constexpr auto http_error_meta = std::array<HttpErrorMeta, 17>{{
    err_meta(HttpErrorKind::Malformed, StatusCode::BadRequest, "malformed_request", "the request line, its query or a header field is malformed"),
    err_meta(HttpErrorKind::HeadTooLarge, StatusCode::HeaderFieldsTooLarge, "request_head_too_large", "the request head is too large"),
    err_meta(HttpErrorKind::TooManyHeaders, StatusCode::HeaderFieldsTooLarge, "too_many_header_fields", "the request has too many header fields"),
    err_meta(HttpErrorKind::UnsupportedVersion, StatusCode::VersionNotSupported, "http_version_not_supported", "only HTTP/1.1 is served"),
    err_meta(HttpErrorKind::HostRequired, StatusCode::BadRequest, "host_required", "exactly one Host field is required"),
    err_meta(HttpErrorKind::AmbiguousFraming, StatusCode::BadRequest, "ambiguous_framing", "Transfer-Encoding and Content-Length must not appear together"),
    err_meta(HttpErrorKind::UnsupportedTransferCoding, StatusCode::BadRequest, "unsupported_transfer_coding", "the final transfer coding must be chunked"),
    err_meta(HttpErrorKind::ChunkedUpload, StatusCode::LengthRequired, "chunked_upload_refused", "chunked uploads are refused; send Content-Length"),
    err_meta(HttpErrorKind::BadContentLength, StatusCode::BadRequest, "invalid_content_length", "Content-Length must be one decimal number"),
    err_meta(HttpErrorKind::LengthRequired, StatusCode::LengthRequired, "length_required", "creating a response needs Content-Length"),
    err_meta(HttpErrorKind::BodyTooLarge, StatusCode::ContentTooLarge, "request_body_too_large", "the request body is too large"),
    err_meta(HttpErrorKind::BodyNotAllowed, StatusCode::BadRequest, "body_not_allowed", "this route takes no request body"),
    err_meta(HttpErrorKind::UnsupportedExpectation, StatusCode::ExpectationFailed, "unsupported_expectation", "only Expect: 100-continue is supported"),
    err_meta(HttpErrorKind::NotFound, StatusCode::NotFound, "route_not_found", "no route has this path"),
    err_meta(HttpErrorKind::InvalidResourceId, StatusCode::BadRequest, "invalid_resource_id", "the id in the path is not letters, digits, - or _ of a sane length"),
    err_meta(HttpErrorKind::TooManyQueryParameters, StatusCode::BadRequest, "too_many_query_parameters", "the query has too many parameters"),
    err_meta(HttpErrorKind::QueryNotAllowed, StatusCode::BadRequest, "query_not_allowed", "this route takes no query parameters"),
}};

constexpr auto wrong_method_meta = HttpErrorMeta{
    .kind = HttpErrorKind::Malformed,
    .status = StatusCode::MethodNotAllowed,
    .code = JsonText{"method_not_allowed"},
    .message = JsonText{"this path does not take this method; Allow lists the methods it takes"},
    .retry = core::Retry::Permanent,
};

static_assert(std::to_underlying(HttpErrorKind::QueryNotAllowed) + 1 == http_error_meta.size());
static_assert([] {
	for (auto i = std::size_t{0}; i < http_error_meta.size(); ++i) {
		if (std::to_underlying(http_error_meta[i].kind) != i || http_error_meta[i].code.text == wrong_method_meta.code.text) {
			return false;
		}
		for (auto j = i + 1; j < http_error_meta.size(); ++j) {
			if (http_error_meta[i].code.text == http_error_meta[j].code.text) {
				return false;
			}
		}
	}
	return true;
}());

export struct WrongMethod {
	Methods allowed;
	[[nodiscard]] constexpr auto operator==(WrongMethod const&) const -> bool = default;
};

export struct [[nodiscard]] HttpError {
	std::variant<HttpErrorKind, WrongMethod> cause;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return core::match(
		    cause,
		    [](HttpErrorKind kind) { return http_error_meta[std::to_underlying(kind)].retry; },
		    [](WrongMethod const&) { return wrong_method_meta.retry; });
	}
	[[nodiscard]] constexpr auto operator==(HttpError const&) const -> bool = default;
};

[[nodiscard]] constexpr auto meta_of(HttpError const& error) -> HttpErrorMeta const& {
	return core::match(
	    error.cause,
	    [](HttpErrorKind kind) -> HttpErrorMeta const& { return http_error_meta[std::to_underlying(kind)]; },
	    [](WrongMethod const&) -> HttpErrorMeta const& { return wrong_method_meta; });
}

export [[nodiscard]] constexpr auto status_of(HttpError const& error) -> StatusCode { return meta_of(error).status; }
[[nodiscard]] constexpr auto code_text(HttpError const& error) -> JsonText { return meta_of(error).code; }
export [[nodiscard]] constexpr auto error_code(HttpError const& error) -> std::string_view { return meta_of(error).code.text; }
[[nodiscard]] constexpr auto explanation(HttpError const& error) -> JsonText { return meta_of(error).message; }
[[nodiscard]] constexpr auto allowed_methods(HttpError const& error) -> std::optional<Methods> {
	auto const wrong = core::alternative<WrongMethod>(error.cause);
	return wrong ? std::optional<Methods>{wrong->allowed} : std::nullopt;
}

// @limitKind provisional: caps echoed `X-Request-Id` header bytes (admits UUIDs and OpenAI client ids).
export inline constexpr std::size_t max_request_id_bytes = 64;

[[nodiscard]] constexpr auto is_id_char(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || core::ascii_digit(c) || c == '-' || c == '_' || c == '.' || c == ':';
}

/** Validated `X-Request-Id` safe to echo verbatim into headers and logs. */
export class RequestId {
public:
	[[nodiscard]] static auto parse(std::string_view text) -> std::optional<RequestId> {
		if (text.empty() || text.size() > max_request_id_bytes || !std::ranges::all_of(text, is_id_char)) {
			return std::nullopt;
		}
		return RequestId{std::string{text}};
	}
	[[nodiscard]] auto text() const -> std::string_view { return text_; }
	[[nodiscard]] auto operator==(RequestId const&) const -> bool = default;

private:
	explicit RequestId(std::string text) : text_{std::move(text)} {}
	std::string text_;
	friend class IdIssuer;
};

/** Issues unique 16-hex-digit server request ids via SplitMix64 bijection. */
class IdIssuer {
public:
	explicit IdIssuer(std::uint64_t seed) : seed_{seed} {}
	[[nodiscard]] auto issue() -> RequestId {
		return RequestId{std::format("{:016x}", core::splitmix64(seed_ + (next_++ * 0x9e37'79b9'7f4a'7c15ULL)))};
	}

private:
	std::uint64_t seed_;
	std::uint64_t next_ = 0;
};

/** Compile-time body size bound and trailing SIMD padding for in-place JSON parsing. */
export struct BodyBounds {
	std::size_t bytes;
	std::size_t padding;
	std::size_t grammar_bytes = bytes;
};

export template<BodyBounds B>
class Inbound;

/** Owned request body followed by `B.padding` readable bytes. */
export template<BodyBounds B>
class Body {
public:
	static_assert(B.bytes > 0);
	[[nodiscard]] static auto copy_of(std::string_view text) -> Body {
		core::invariant(text.size() <= B.bytes);
		auto body = Body{text.size()};
		std::ranges::copy(text, body.storage_.begin());
		return body;
	}
	[[nodiscard]] auto length() const -> std::size_t { return length_; }
	[[nodiscard]] auto text() const -> std::string_view { return std::string_view{storage_}.substr(0, length_); }
	[[nodiscard]] auto padded() const -> std::span<char const> { return storage_; }
	[[nodiscard]] auto operator==(Body const& other) const -> bool { return text() == other.text(); }

private:
	explicit Body(std::size_t length) : storage_(length + B.padding, '\0'), length_{length} {}
	[[nodiscard]] auto unread(std::size_t filled) -> std::span<char> { return std::span{storage_}.subspan(filled, length_ - filled); }
	std::string storage_;
	std::size_t length_;
	friend class Inbound<B>;
};

export struct ResourceId { std::string text; [[nodiscard]] auto operator==(ResourceId const&) const -> bool = default; };
export struct QueryParameter { std::string name; std::string value; [[nodiscard]] auto operator==(QueryParameter const&) const -> bool = default; };
export struct Query { std::vector<QueryParameter> parameters; [[nodiscard]] auto operator==(Query const&) const -> bool = default; };
export template<BodyBounds B> struct RegisterGrammar { Body<B> body; [[nodiscard]] auto operator==(RegisterGrammar const&) const -> bool = default; };
export template<BodyBounds B> struct CreateResponse { Body<B> body; [[nodiscard]] auto operator==(CreateResponse const&) const -> bool = default; };
export template<BodyBounds B> struct CreateChatCompletion { Body<B> body; [[nodiscard]] auto operator==(CreateChatCompletion const&) const -> bool = default; };
export struct RetrieveResponse { ResourceId id; Query query; [[nodiscard]] auto operator==(RetrieveResponse const&) const -> bool = default; };
export struct DeleteResponse { ResourceId id; [[nodiscard]] auto operator==(DeleteResponse const&) const -> bool = default; };
export struct ListInputItems { ResourceId id; Query query; [[nodiscard]] auto operator==(ListInputItems const&) const -> bool = default; };
export struct CancelResponse { ResourceId id; [[nodiscard]] auto operator==(CancelResponse const&) const -> bool = default; };
export struct ListModels { [[nodiscard]] constexpr auto operator==(ListModels const&) const -> bool = default; };
export struct Health { [[nodiscard]] constexpr auto operator==(Health const&) const -> bool = default; };
export struct ServerStatus { [[nodiscard]] constexpr auto operator==(ServerStatus const&) const -> bool = default; };

export template<BodyBounds B>
using Route = std::variant<RegisterGrammar<B>, CreateResponse<B>, CreateChatCompletion<B>, RetrieveResponse, DeleteResponse, ListInputItems, CancelResponse,
                           ListModels, Health, ServerStatus>;

export enum class Persistence : std::uint8_t { KeepAlive, Close };

export template<BodyBounds B>
struct Request {
	RequestId id;
	Route<B> route;
	[[nodiscard]] auto operator==(Request const&) const -> bool = default;
};

}
