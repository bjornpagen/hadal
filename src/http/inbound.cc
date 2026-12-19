// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:inbound;

import std;
import engine.core;
import :parse;
import :types;

namespace engine::http {

// @limitKind provisional: 8 KiB per-connection request head buffer bounding static RAM and slow-loris headers.
export inline constexpr std::size_t max_head_bytes = 8192;

export struct Partial { [[nodiscard]] constexpr auto operator==(Partial const&) const -> bool = default; };
export struct Continue { [[nodiscard]] constexpr auto operator==(Continue const&) const -> bool = default; };
export struct Refused { HttpError error; [[nodiscard]] constexpr auto operator==(Refused const&) const -> bool = default; };

export template<BodyBounds B>
struct Assembled {
	Route<B> route;
	std::optional<RequestId> client_id;
	Persistence persistence;
	[[nodiscard]] auto operator==(Assembled const&) const -> bool = default;
};

export template<BodyBounds B>
using Assembly = std::variant<Partial, Continue, Assembled<B>, Refused>;

template<BodyBounds B>
[[nodiscard]] auto body_route(BodyTarget target, Body<B> body) -> Route<B> {
	switch (target) {
	case BodyTarget::RegisterGrammar: return RegisterGrammar<B>{.body = std::move(body)};
	case BodyTarget::CreateResponse: return CreateResponse<B>{.body = std::move(body)};
	case BodyTarget::CreateChatCompletion: return CreateChatCompletion<B>{.body = std::move(body)};
	}
	std::unreachable();
}

/** Per-connection incremental request assembler preserving pipelined trailing bytes across arbitrary read splits. */
export template<BodyBounds B>
class Inbound {
public:
	[[nodiscard]] auto space() -> std::span<char> {
		auto const reading = core::alternative<Reading>(stage_);
		return reading ? reading->body.unread(reading->filled) : std::span{buffer_}.subspan(buffered_);
	}

	[[nodiscard]] auto full() const -> bool {
		auto const reading = core::alternative<Reading>(stage_);
		return reading ? reading->filled == reading->body.length() : buffered_ == buffer_.size();
	}

	auto commit(std::size_t count) -> void {
		if (auto const reading = core::alternative<Reading>(stage_)) {
			core::invariant(count <= reading->body.length() - reading->filled);
			reading->filled += count;
			return;
		}
		core::invariant(count <= buffer_.size() - buffered_);
		buffered_ += count;
	}

	[[nodiscard]] auto empty() const -> bool { return std::holds_alternative<Heading>(stage_) && buffered_ == 0; }

	auto discard() -> void {
		buffered_ = 0;
		stage_ = Heading{};
	}

	[[nodiscard]] auto assemble() -> Assembly<B> {
		if (auto const reading = core::alternative<Reading>(stage_)) {
			if (reading->filled < reading->body.length()) {
				return Partial{};
			}
			auto out = Assembled<B>{.route = body_route<B>(reading->target, std::move(reading->body)),
			                        .client_id = std::move(reading->client_id),
			                        .persistence = reading->persistence};
			stage_ = Heading{};
			return out;
		}
		auto const held = std::string_view{buffer_.data(), buffered_};
		auto const end = held.find("\r\n\r\n");
		if (end == std::string_view::npos) {
			return buffered_ == buffer_.size() ? Assembly<B>{Refused{.error = HttpError{HttpErrorKind::HeadTooLarge}}} : Assembly<B>{Partial{}};
		}
		auto head = parse_head<B>(held.substr(0, end));
		if (!head) {
			return Refused{.error = head.error()};
		}
		consume(end + 4);
		return core::match(
		    head->routed,
		    [&](Bodiless& route) -> Assembly<B> {
			    return Assembled<B>{.route = std::visit([](auto& r) -> Route<B> { return std::move(r); }, route),
			                        .client_id = std::move(head->client_id),
			                        .persistence = head->persistence};
		    },
		    [&](Creating const& creating) -> Assembly<B> {
			    auto body = Body<B>{creating.body_length};
			    auto const ready = std::min(buffered_, body.length());
			    std::ranges::copy(std::span{buffer_}.first(ready), body.unread(0).begin());
			    consume(ready);
			    if (ready == body.length()) {
				    return Assembled<B>{.route = body_route<B>(creating.target, std::move(body)),
				                        .client_id = std::move(head->client_id),
				                        .persistence = head->persistence};
			    }
			    stage_ = Reading{.target = creating.target,
			                     .client_id = std::move(head->client_id),
			                     .persistence = head->persistence,
			                     .body = std::move(body),
			                     .filled = ready};
			    return creating.expectation == Expectation::Continue ? Assembly<B>{Continue{}} : Assembly<B>{Partial{}};
		    });
	}

private:
	struct Heading {};
	struct Reading {
		BodyTarget target;
		std::optional<RequestId> client_id;
		Persistence persistence;
		Body<B> body;
		std::size_t filled;
	};

	auto consume(std::size_t count) -> void {
		core::invariant(count <= buffered_);
		std::ranges::copy(std::span{buffer_}.subspan(count, buffered_ - count), buffer_.begin());
		buffered_ -= count;
	}

	std::array<char, max_head_bytes> buffer_{};
	std::size_t buffered_ = 0;
	std::variant<Heading, Reading> stage_;
};

}
