// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:request;

import std;
import engine.core;

namespace engine::http {

/**
 * Maximum length of a client-supplied `X-Request-Id` header echoed into responses and logs; longer values are replaced
 * with a server-issued 16-hex-digit id.
 * @limitKind provisional
 * @owner src/http/request.cc
 * @unit bytes
 * @scope `X-Request-Id` request header echoed per exchange
 * @guards Response header and log-line amplification while admitting UUIDs (36 bytes) and OpenAI client request ids.
 * @measure Maximum `X-Request-Id` length observed from OpenAI SDK clients and ingress proxies.
 * @origin pre-existing HTTP request-id cap
 * @recorded 2026-12-09
 */
export inline constexpr std::size_t max_request_id_bytes = 64;

[[nodiscard]] constexpr auto is_id_char(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':';
}

/**
 * The id that tags one request in logs and in its response's X-Request-Id: 1 to max_request_id_bytes of letters,
 * digits, '-', '_', '.' or ':', so it can be echoed into a header and a log line verbatim.
 */
export class RequestId {
public:
	/** The client's id when it is sane; otherwise the server issues one. */
	[[nodiscard]] static auto parse(std::string_view text) -> std::optional<RequestId> {
		if (text.empty() || text.size() > max_request_id_bytes || !std::ranges::all_of(text, is_id_char)) {
			return std::nullopt;
		}
		return RequestId{std::string{text}};
	}

	[[nodiscard]] auto text() const -> std::string_view {
		return text_;
	}

	[[nodiscard]] auto operator==(RequestId const&) const -> bool = default;

private:
	explicit RequestId(std::string text) : text_{std::move(text)} {}

	std::string text_;

	friend class IdIssuer;
};

/** A bijection on 64-bit words (splitmix64's finalizer): distinct inputs give distinct ids. */
[[nodiscard]] constexpr auto mix(std::uint64_t value) -> std::uint64_t {
	value = (value ^ (value >> 30U)) * 0xbf58'476d'1ce4'e5b9ULL;
	value = (value ^ (value >> 27U)) * 0x94d0'49bb'1331'11ebULL;
	return value ^ (value >> 31U);
}

/** Issues request ids for one server: sixteen hex digits, never repeating within 2^64 issues. */
class IdIssuer {
public:
	explicit IdIssuer(std::uint64_t seed) : seed_{seed} {}

	[[nodiscard]] auto issue() -> RequestId {
		// The golden-ratio step is odd, so the counter's images are distinct, and mix keeps them distinct.
		auto const word = mix(seed_ + (next_ * 0x9e37'79b9'7f4a'7c15ULL));
		++next_;
		return RequestId{std::format("{:016x}", word)};
	}

private:
	std::uint64_t seed_;
	std::uint64_t next_ = 0;
};

/**
 * The bounds of a request body, compile-time parameters of the route that carries one: at most `bytes` bytes
 * (Content-Length past it is refused 413), stored with `padding` readable bytes after the last, so a parser that
 * reads past the end in place needs no copy. The application instantiates them from its parser's own constants.
 */
export struct BodyBounds {
	std::size_t bytes;
	std::size_t padding;
};

export template<BodyBounds B>
class Inbound;

/** A request body, owned, with B.padding readable bytes after it (their contents carry no meaning). */
export template<BodyBounds B>
class Body {
public:
	static_assert(B.bytes > 0);

	/** A padded copy of `text`: for a service or a test that builds a request itself. */
	[[nodiscard]] static auto copy_of(std::string_view text) -> Body {
		core::invariant(text.size() <= B.bytes);
		auto body = Body{text.size()};
		std::ranges::copy(text, body.storage_.begin());
		return body;
	}

	[[nodiscard]] auto length() const -> std::size_t {
		return length_;
	}

	/** The body alone. */
	[[nodiscard]] auto text() const -> std::string_view {
		return std::string_view{storage_}.substr(0, length_);
	}

	/** The body followed by B.padding readable bytes: `length() + B.padding` bytes in all. */
	[[nodiscard]] auto padded() const -> std::span<char const> {
		return storage_;
	}

	[[nodiscard]] auto operator==(Body const& other) const -> bool {
		return text() == other.text();
	}

private:
	explicit Body(std::size_t length) : storage_(length + B.padding, '\0'), length_{length} {}

	/** Where the body's bytes are read into. */
	[[nodiscard]] auto unread(std::size_t filled) -> std::span<char> {
		return std::span{storage_}.subspan(filled, length_ - filled);
	}

	std::string storage_;
	std::size_t length_;

	friend class Inbound<B>;
};

/**
 * The id a route's path names: the segment after `/v1/responses/`, 1 to max_resource_id_bytes of [A-Za-z0-9_-],
 * owned. The service parses it further.
 */
export struct ResourceId {
	std::string text;

	[[nodiscard]] auto operator==(ResourceId const&) const -> bool = default;
};

/** One query parameter, percent-decoded (and '+' as space), owned. */
export struct QueryParameter {
	std::string name;
	std::string value;

	[[nodiscard]] auto operator==(QueryParameter const&) const -> bool = default;
};

/** A request's query: its parameters in the order sent, at most max_query_parameters, names repeating as sent. */
export struct Query {
	std::vector<QueryParameter> parameters;

	[[nodiscard]] auto operator==(Query const&) const -> bool = default;
};

/** POST /v1/responses: the body is the client's json, unparsed. */
export template<BodyBounds B>
struct CreateResponse {
	Body<B> body;

	[[nodiscard]] auto operator==(CreateResponse const&) const -> bool = default;
};

/** POST /v1/chat/completions: the body is the client's json, unparsed. */
export template<BodyBounds B>
struct CreateChatCompletion {
	Body<B> body;

	[[nodiscard]] auto operator==(CreateChatCompletion const&) const -> bool = default;
};

/** GET /v1/responses/{id}. */
export struct RetrieveResponse {
	ResourceId id;
	Query query;

	[[nodiscard]] auto operator==(RetrieveResponse const&) const -> bool = default;
};

/** DELETE /v1/responses/{id}. */
export struct DeleteResponse {
	ResourceId id;

	[[nodiscard]] auto operator==(DeleteResponse const&) const -> bool = default;
};

/** GET /v1/responses/{id}/input_items. */
export struct ListInputItems {
	ResourceId id;
	Query query;

	[[nodiscard]] auto operator==(ListInputItems const&) const -> bool = default;
};

/** POST /v1/responses/{id}/cancel; it takes no body. */
export struct CancelResponse {
	ResourceId id;

	[[nodiscard]] auto operator==(CancelResponse const&) const -> bool = default;
};

/** GET /v1/models. */
export struct ListModels {
	[[nodiscard]] constexpr auto operator==(ListModels const&) const -> bool = default;
};

/** GET /health. */
export struct Health {
	[[nodiscard]] constexpr auto operator==(Health const&) const -> bool = default;
};

/** GET /status. */
export struct ServerStatus {
	[[nodiscard]] constexpr auto operator==(ServerStatus const&) const -> bool = default;
};

/**
 * Exactly the routes this server serves; a request that names no route never reaches a service. Only
 * CreateResponse and CreateChatCompletion have a body, and only RetrieveResponse and ListInputItems read a query:
 * every other route refuses one.
 */
export template<BodyBounds B>
using Route = std::variant<CreateResponse<B>, CreateChatCompletion<B>, RetrieveResponse, DeleteResponse, ListInputItems, CancelResponse,
                           ListModels, Health, ServerStatus>;

/** Whether the client opted in to an out-of-band HDT1 derivation tape header (`X-Hadal-Derivation: 1`). */
export enum class Derivation : std::uint8_t {
	Absent,
	Requested,
};

/** A request the service handles. It owns every byte it carries. */
export template<BodyBounds B>
struct Request {
	RequestId id;
	Route<B> route;
	Derivation derivation = Derivation::Absent;

	[[nodiscard]] auto operator==(Request const&) const -> bool = default;
};

/** Whether the connection carries another request after this exchange. */
export enum class Persistence : std::uint8_t {
	KeepAlive,
	Close,
};

}
