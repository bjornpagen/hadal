// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai_engine_double;

import std;
import engine.core;
import engine.http;
import engine.json;
import engine.net;
import engine.openai;

namespace engine::openai_engine_double {

namespace openai = engine::openai;

export using Script = std::vector<std::vector<openai::Output>>;
export enum class Cancels : std::uint8_t { Answered, Held };

[[nodiscard]] auto is_terminal(openai::Output const& output) -> bool {
	return std::holds_alternative<openai::PromptTooLong>(output) || std::holds_alternative<openai::Finished>(output) ||
	       std::holds_alternative<openai::Overran>(output) || std::holds_alternative<openai::Cancelled>(output);
}

/**
 * Scripted `openai::Engine` test double posting batches through the server's mailbox. Respects the Engine contract by
 * never posting `Cancelled` after a terminal output was already posted for that exchange.
 */
export class EngineDouble {
public:
	EngineDouble(http::Poster<openai::Update> poster, Cancels cancels) : poster_{poster}, cancels_{cancels} {}

	auto submit(http::Exchange exchange, openai::Submission submission) -> void {
		submissions_.emplace_back(exchange, std::move(submission));
		if (scripts_.empty()) { return; }
		auto script = std::move(scripts_.front());
		scripts_.pop_front();
		for (auto& batch : script) {
			core::invariant(post(exchange, std::move(batch)));
		}
	}

	auto cancel(http::Exchange exchange) -> void {
		cancellations_.push_back(exchange);
		if (cancels_ == Cancels::Answered && !std::ranges::contains(ended_, exchange)) {
			core::invariant(post(exchange, {openai::Cancelled{.usage = cancel_usage_}}));
		}
	}

	auto queue(Script script) -> void { scripts_.push_back(std::move(script)); }
	auto set_cancel_usage(std::optional<json::Usage> usage) -> void { cancel_usage_ = usage; }

	[[nodiscard]] auto post(http::Exchange exchange, std::vector<openai::Output> outputs) -> bool {
		auto batch = openai::Outputs{};
		for (auto& output : outputs) {
			if (is_terminal(output) && !std::ranges::contains(ended_, exchange)) {
				ended_.push_back(exchange);
			}
			batch.items.push_back(openai::Addressed{.exchange = exchange, .output = std::move(output)});
		}
		return poster_.post(openai::Update{std::move(batch)}) == net::Posted::Accepted;
	}

	[[nodiscard]] auto post(openai::Update update) const -> bool {
		return poster_.post(std::move(update)) == net::Posted::Accepted;
	}

	[[nodiscard]] auto submissions() const -> std::span<std::pair<http::Exchange, openai::Submission> const> { return submissions_; }
	[[nodiscard]] auto cancellations() const -> std::span<http::Exchange const> { return cancellations_; }

private:
	http::Poster<openai::Update> poster_;
	Cancels cancels_;
	std::optional<json::Usage> cancel_usage_;
	std::deque<Script> scripts_;
	std::vector<http::Exchange> ended_;
	std::vector<std::pair<http::Exchange, openai::Submission>> submissions_;
	std::vector<http::Exchange> cancellations_;
};

static_assert(openai::Engine<EngineDouble>);

}
