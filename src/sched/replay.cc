// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sched:replay;

import std;
import engine.core;
import engine.sha256;
import engine.tokenizer;
import :types;

namespace engine::sched {

// @limitKind provisional
// @guards In-memory queue of recent finished turns awaiting a conversation's next request.
// @measure Measure pending-turn hit rate under 128 concurrent multi-turn clients on Linux production server.
export inline constexpr Count replay_recent = 64;

// @limitKind provisional
// @guards Host RAM cap (~16 MiB at 4 B/token) for cached `(rendered, generated)` turn replay pairs.
// @measure Measure multi-turn replay hit rate and host memory usage across 64K-1M agentic coding sessions.
export inline constexpr Count replay_tokens = Count{1} << 22U;

// @limitKind provisional
// @guards Fast-reject prefix suffix check length before computing SHA-256 over the full prompt prefix.
// @measure Profile SHA-256 false-positive rate vs tail comparison cost on multi-turn coding prompts.
inline constexpr Count replay_tail = 16;

export struct Replayed {
	std::vector<Token> prompt;
	Marks marks;
	std::optional<Count> divergence_ceiling;

	[[nodiscard]] auto operator==(Replayed const&) const -> bool = default;
};

struct Turn {
	Count length;
	std::vector<Token> tail;
	sha256::Digest digest;
	std::vector<Token> generation_prompt;
	std::vector<Token> generated;
};

struct Key {
	std::vector<Token> generation_prompt;
	std::vector<Token> rendered;

	[[nodiscard]] auto operator<=>(Key const&) const = default;
	[[nodiscard]] auto operator==(Key const&) const -> bool = default;
};

struct Stored {
	std::vector<Token> generated;
	std::uint64_t used;
};

struct Splice {
	Count start;
	Count end;
	std::vector<Token> replacement;
};

[[nodiscard]] auto digest_of(std::span<Token const> tokens) -> sha256::Digest { return sha256::digest(std::as_bytes(tokens)); }

[[nodiscard]] constexpr auto is_turn_markup_token(Token token) -> bool {
	return token == tokenizer::id(tokenizer::Added::think) || token == tokenizer::id(tokenizer::Added::think_end) ||
	       token == tokenizer::id(tokenizer::Added::tool_call) || token == tokenizer::id(tokenizer::Added::tool_call_end);
}

[[nodiscard]] auto first_divergence(std::span<Token const> lhs, std::span<Token const> rhs) -> Count {
	return core::narrow<Count>(std::ranges::mismatch(lhs, rhs).in1 - lhs.begin());
}

[[nodiscard]] auto slice(std::span<Token const> tokens, Count from, Count to) -> std::vector<Token> {
	auto const part = tokens.subspan(from, to - from);
	return {part.begin(), part.end()};
}

/**
 * Replays generated assistant turns back into subsequent prompts in place of client re-renderings that differ only in
 * whitespace or structural markup token IDs. On a real edit or BPE boundary mismatch at token `X`, sets
 * `divergence_ceiling = X` so the prefix cache recovers the deepest valid 4-state snapshot strictly `< X`.
 */
export class Replay {
public:
	auto finished(std::span<Token const> prompt, std::span<Token const> generated) -> void {
		core::invariant(!generated.empty() && ends_turn(generated.back()));
		auto const start = std::ranges::find_last(prompt, im_start);
		if (start.empty()) {
			return;
		}
		auto const tail = prompt.last(std::min(replay_tail, prompt.size()));
		auto turn = Turn{
		    .length = prompt.size(),
		    .tail = {tail.begin(), tail.end()},
		    .digest = digest_of(prompt),
		    .generation_prompt = {start.begin(), prompt.end()},
		    .generated = {generated.begin(), generated.end()},
		};
		turn.generated.back() = im_end;
		pending_.push_back(std::move(turn));
		if (pending_.size() > replay_recent) {
			pending_.pop_front();
		}
	}

	[[nodiscard]] auto apply(tokenizer::Tokenizer const& tokenizer, std::vector<Token> prompt, Marks marks) -> Replayed {
		auto const splices = substitutions(prompt);
		auto replayed = splice(Replayed{.prompt = std::move(prompt), .marks = marks, .divergence_ceiling = std::nullopt}, splices);
		auto& tokens = replayed.prompt;
		for (auto at = pending_.size(); at > 0; --at) {
			if (!continues(tokens, pending_[at - 1])) {
				continue;
			}
			auto const taken = pending_[at - 1];
			pending_.erase(pending_.begin() + core::narrow<std::ptrdiff_t>(at - 1));
			auto const close = find_turn_close(tokens, taken.length);
			if (!close) {
				replayed.divergence_ceiling = taken.length;
				break;
			}
			auto const rendered = slice(tokens, taken.length, *close);
			if (rendered == taken.generated) {
				break;
			}
			if (normal(tokenizer, rendered) != normal(tokenizer, taken.generated)) {
				replayed.divergence_ceiling = taken.length + first_divergence(rendered, taken.generated);
				break;
			}
			store(Key{.generation_prompt = taken.generation_prompt, .rendered = rendered}, taken.generated);
			replayed = splice(std::move(replayed), std::array{Splice{.start = taken.length, .end = *close, .replacement = taken.generated}});
			break;
		}
		return replayed;
	}

	[[nodiscard]] auto stored_tokens() const -> Count { return stored_tokens_; }
	[[nodiscard]] auto pending() const -> Count { return pending_.size(); }

private:
	static constexpr Token im_start = tokenizer::id(tokenizer::Added::im_start);
	static constexpr Token im_end = tokenizer::id(tokenizer::Added::im_end);

	[[nodiscard]] static auto find_turn_close(std::span<Token const> tokens, Count start) -> std::optional<Count> {
		auto const rest = tokens.subspan(start);
		auto const end = std::ranges::find(rest, im_end);
		return end == rest.end() ? std::nullopt : std::optional{start + core::narrow<Count>(end - rest.begin()) + 1};
	}

	[[nodiscard]] static auto continues(std::span<Token const> tokens, Turn const& turn) -> bool {
		if (turn.length >= tokens.size()) {
			return false;
		}
		auto const prefix = tokens.first(turn.length);
		return std::ranges::equal(prefix.last(turn.tail.size()), turn.tail) && digest_of(prefix) == turn.digest;
	}

	[[nodiscard]] static auto normal(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens) -> std::string {
		auto const filtered =
		    tokens | std::views::filter([](Token t) { return !is_turn_markup_token(t); }) | std::ranges::to<std::vector>();
		auto text = tokenizer.decode(filtered);
		// Every id came from the tokenizer or sampler, neither of which yields a padding id.
		core::invariant(text.has_value());
		std::erase_if(*text, core::ascii_space);
		return std::move(*text);
	}

	[[nodiscard]] auto substitutions(std::span<Token const> tokens) -> std::vector<Splice> {
		auto splices = std::vector<Splice>{};
		if (pairs_.empty()) {
			return splices;
		}
		auto at = Count{0};
		for (auto index = Count{0}; index < tokens.size(); ++index) {
			if (tokens[index] != im_start || index < at) {
				continue;
			}
			for (auto const& [generation_prompt, pairs] : prompts_) {
				if (!std::ranges::starts_with(tokens.subspan(index), generation_prompt)) {
					continue;
				}
				auto const start = index + generation_prompt.size();
				if (auto const close = find_turn_close(tokens, start)) {
					if (auto const found = pairs_.find({.generation_prompt = generation_prompt, .rendered = slice(tokens, start, *close)});
					    found != pairs_.end()) {
						found->second.used = ++clock_;
						splices.push_back({.start = start, .end = *close, .replacement = found->second.generated});
						at = *close;
					}
				}
				break;
			}
		}
		return splices;
	}

	[[nodiscard]] static auto splice(Replayed replayed, std::span<Splice const> splices) -> Replayed {
		if (splices.empty()) {
			return replayed;
		}
		auto const tokens = std::span<Token const>{replayed.prompt};
		auto out = std::vector<Token>{};
		auto at = Count{0};
		for (auto const& each : splices) {
			out.append_range(tokens.subspan(at, each.start - at));
			out.append_range(each.replacement);
			at = each.end;
		}
		out.append_range(tokens.subspan(at));
		auto const moved = [&](std::optional<Count> mark) {
			return mark.transform([&](Count pos) {
				auto shifted = pos;
				for (auto const& each : splices) {
					core::invariant(pos <= each.start || pos >= each.end);
					if (pos >= each.end) {
						shifted = shifted + each.replacement.size() - (each.end - each.start);
					}
				}
				return shifted;
			});
		};
		return Replayed{
		    .prompt = std::move(out),
		    .marks = {.system_end = moved(replayed.marks.system_end),
		              .last_user_start = moved(replayed.marks.last_user_start),
		              .generation_start = moved(replayed.marks.generation_start)},
		    .divergence_ceiling = replayed.divergence_ceiling,
		};
	}

	[[nodiscard]] static auto weight(Key const& key, std::span<Token const> generated) -> Count {
		return key.generation_prompt.size() + key.rendered.size() + generated.size();
	}

	auto store(Key key, std::span<Token const> generated) -> void {
		if (weight(key, generated) > replay_tokens) {
			return;
		}
		clock_ += 1;
		if (auto const found = pairs_.find(key); found != pairs_.end()) {
			stored_tokens_ -= weight(found->first, found->second.generated);
			found->second = {.generated = {generated.begin(), generated.end()}, .used = clock_};
			stored_tokens_ += weight(found->first, generated);
		} else {
			stored_tokens_ += weight(key, generated);
			prompts_[key.generation_prompt] += 1;
			pairs_.emplace(std::move(key), Stored{.generated = {generated.begin(), generated.end()}, .used = clock_});
		}
		while (stored_tokens_ > replay_tokens) {
			auto const oldest = std::ranges::min_element(pairs_, {}, [](auto const& p) { return p.second.used; });
			stored_tokens_ -= weight(oldest->first, oldest->second.generated);
			if (auto const uses = prompts_.find(oldest->first.generation_prompt); --uses->second == 0) {
				prompts_.erase(uses);
			}
			pairs_.erase(oldest);
		}
	}

	std::deque<Turn> pending_;
	std::map<Key, Stored> pairs_;
	std::map<std::vector<Token>, Count> prompts_;
	Count stored_tokens_ = 0;
	std::uint64_t clock_ = 0;
};

}
