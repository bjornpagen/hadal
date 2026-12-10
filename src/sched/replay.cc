// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sched:replay;

import std;
import engine.core;
import engine.sha256;
import engine.tokenizer;
import :request;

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

/** A prompt after replay, with its marks shifted and any exact token index where BPE re-tokenization diverged. */
export struct Replayed {
	std::vector<Token> prompt;
	Marks marks;
	/**
	 * When a continuing turn's rendered tokens diverged from the generated turn (edit or BPE boundary mismatch), the
	 * exact first differing token index `X` so `prefix::BasicCache::lookup_before(prompt, X)` recovers the deepest
	 * valid 4-state snapshot strictly `< X` instead of cold prefill.
	 */
	std::optional<Count> divergence_ceiling;

	[[nodiscard]] auto operator==(Replayed const&) const -> bool = default;
};

/** A request that ended its turn, waiting for the prompt of its conversation's next turn. */
struct Turn {
	Count length;
	std::vector<Token> tail;
	sha256::Digest digest;
	/** The prompt from its last `<|im_start|>`: the generation prompt the turn followed. */
	std::vector<Token> generation_prompt;
	/** The tokens generated, the last one `<|im_end|>`, as the chat format closes a turn. */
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

/** Tokens [start, end) of a prompt become `replacement`. */
struct Splice {
	Count start;
	Count end;
	std::vector<Token> replacement;
};

[[nodiscard]] auto digest_of(std::span<Token const> tokens) -> sha256::Digest {
	return sha256::digest(std::as_bytes(tokens));
}

[[nodiscard]] constexpr auto ascii_space(char letter) -> bool {
	return letter == ' ' || letter == '\t' || letter == '\n' || letter == '\r' || letter == '\f' || letter == '\v';
}

/** Structural turn/tool markup tokens normalized solely by token ID, never by UTF-8 substring scanning. */
[[nodiscard]] constexpr auto is_turn_markup_token(Token token) -> bool {
	return token == tokenizer::id(tokenizer::Added::think) || token == tokenizer::id(tokenizer::Added::think_end) ||
	       token == tokenizer::id(tokenizer::Added::tool_call) || token == tokenizer::id(tokenizer::Added::tool_call_end);
}

/** Index of the first token where `lhs` and `rhs` differ, or `min(lhs.size(), rhs.size())` if one prefixes the other. */
[[nodiscard]] auto first_divergence(std::span<Token const> lhs, std::span<Token const> rhs) -> Count {
	auto const common = std::min(lhs.size(), rhs.size());
	for (auto index = Count{0}; index < common; ++index) {
		if (lhs[index] != rhs[index]) {
			return index;
		}
	}
	return common;
}

/**
 * Generated assistant turns, put back into later prompts in place of their rendering. A client sends a turn back as
 * parsed text and the chat format renders it again; whitespace the parser dropped and structural markup tokens it
 * normalized (`Added::think`, `Added::think_end`, `Added::tool_call`, `Added::tool_call_end`) make that rendering
 * differ from the tokens the model generated. Comparison strips structural markup strictly by special token IDs before
 * decoding so literal `<think>` or `<tool_call>` prose/code is never conflated with markup. When a turn genuinely
 * diverges at token `X` (edit or BPE re-tokenization boundary mismatch), `divergence_ceiling` records `X` so the
 * prefix cache recovers the deepest valid 4-state snapshot strictly `< X`.
 */
export class Replay {
public:
	/** A request ended its turn: `prompt` as it ran, `generated` its tokens through the one that ended the turn. */
	auto finished(std::span<Token const> prompt, std::span<Token const> generated) -> void {
		core::invariant(!generated.empty() && ends_turn(generated.back()));
		auto const start = std::ranges::find_last(prompt, im_start);
		if (start.empty()) {
			return;
		}
		auto turn = Turn{
		    .length = prompt.size(),
		    .tail = {prompt.end() - core::narrow<std::ptrdiff_t>(std::min(replay_tail, prompt.size())), prompt.end()},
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

	/** The prompt with every stored turn replayed, and the finished turn it continues, if its text is unchanged. */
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
			auto const end = std::ranges::find(std::span{tokens}.subspan(taken.length), im_end);
			if (end == std::span{tokens}.subspan(taken.length).end()) {
				replayed.divergence_ceiling = taken.length;
				break;
			}
			auto const close = taken.length + core::narrow<Count>(end - std::span{tokens}.subspan(taken.length).begin()) + 1;
			auto const rendered = std::vector<Token>{tokens.begin() + core::narrow<std::ptrdiff_t>(taken.length),
			                                         tokens.begin() + core::narrow<std::ptrdiff_t>(close)};
			if (rendered == taken.generated) {
				break;
			}
			if (normal(tokenizer, rendered) != normal(tokenizer, taken.generated)) {
				replayed.divergence_ceiling = taken.length + first_divergence(rendered, taken.generated);
				break;
			}
			store(Key{.generation_prompt = taken.generation_prompt, .rendered = rendered}, taken.generated);
			replayed = splice(std::move(replayed), std::array{Splice{.start = taken.length, .end = close, .replacement = taken.generated}});
			break;
		}
		return replayed;
	}

	/** Tokens the stored pairs hold, keys included. */
	[[nodiscard]] auto stored_tokens() const -> Count {
		return stored_tokens_;
	}

	[[nodiscard]] auto pending() const -> Count {
		return pending_.size();
	}

private:
	static constexpr Token im_start = tokenizer::id(tokenizer::Added::im_start);
	static constexpr Token im_end = tokenizer::id(tokenizer::Added::im_end);

	[[nodiscard]] static auto continues(std::span<Token const> tokens, Turn const& turn) -> bool {
		if (turn.length >= tokens.size()) {
			return false;
		}
		auto const prefix = tokens.first(turn.length);
		return std::ranges::equal(prefix.last(turn.tail.size()), turn.tail) && digest_of(prefix) == turn.digest;
	}

	/**
	 * Strips structural turn/tool markup strictly by special token IDs (`Added::think`, `Added::think_end`,
	 * `Added::tool_call`, `Added::tool_call_end`) before decoding, then strips ASCII whitespace so literal prose/code
	 * mentioning `<think>` or `<tool_call>` is preserved untouched.
	 */
	[[nodiscard]] static auto normal(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens) -> std::string {
		auto filtered = std::vector<Token>{};
		filtered.reserve(tokens.size());
		for (auto const tok : tokens) {
			if (!is_turn_markup_token(tok)) {
				filtered.push_back(tok);
			}
		}
		auto text = tokenizer.decode(filtered);
		// Every id here is one the tokenizer produced or the sampler drew, and neither yields a padding id.
		core::invariant(text.has_value());
		std::erase_if(*text, ascii_space);
		return std::move(*text);
	}

	/** Each rendered turn of a stored pair in the prompt, to be replaced by its generated tokens, in prompt order. */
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
				auto const end = std::ranges::find(tokens.subspan(start), im_end);
				if (end == tokens.subspan(start).end()) {
					break;
				}
				auto const close = start + core::narrow<Count>(end - tokens.subspan(start).begin()) + 1;
				auto const found = pairs_.find(Key{
				    .generation_prompt = generation_prompt,
				    .rendered = {tokens.begin() + core::narrow<std::ptrdiff_t>(start), tokens.begin() + core::narrow<std::ptrdiff_t>(close)},
				});
				if (found != pairs_.end()) {
					clock_ += 1;
					found->second.used = clock_;
					splices.push_back({.start = start, .end = close, .replacement = found->second.generated});
					at = close;
				}
				break;
			}
		}
		return splices;
	}

	/** Applies `splices` (disjoint, in order) to the prompt and moves each mark past a splice by its change in length. */
	[[nodiscard]] static auto splice(Replayed replayed, std::span<Splice const> splices) -> Replayed {
		if (splices.empty()) {
			return replayed;
		}
		auto const& tokens = replayed.prompt;
		auto out = std::vector<Token>{};
		auto at = Count{0};
		for (auto const& each : splices) {
			out.insert(out.end(), tokens.begin() + core::narrow<std::ptrdiff_t>(at), tokens.begin() + core::narrow<std::ptrdiff_t>(each.start));
			out.insert(out.end(), each.replacement.begin(), each.replacement.end());
			at = each.end;
		}
		out.insert(out.end(), tokens.begin() + core::narrow<std::ptrdiff_t>(at), tokens.end());
		auto const moved = [&](std::optional<Count> mark) {
			return mark.transform([&](Count position) {
				auto shifted = position;
				for (auto const& each : splices) {
					// A mark is the offset of an `<|im_start|>`, and a replaced turn runs from after its generation
					// prompt through its `<|im_end|>`, so no mark falls inside one.
					core::invariant(position <= each.start || position >= each.end);
					if (position >= each.end) {
						shifted = shifted + each.replacement.size() - (each.end - each.start);
					}
				}
				return shifted;
			});
		};
		return Replayed{
		    .prompt = std::move(out),
		    .marks =
		        {
		            .system_end = moved(replayed.marks.system_end),
		            .last_user_start = moved(replayed.marks.last_user_start),
		            .generation_start = moved(replayed.marks.generation_start),
		        },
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
			found->second = Stored{.generated = {generated.begin(), generated.end()}, .used = clock_};
			stored_tokens_ += weight(found->first, generated);
		} else {
			stored_tokens_ += weight(key, generated);
			prompts_[key.generation_prompt] += 1;
			pairs_.emplace(std::move(key), Stored{.generated = {generated.begin(), generated.end()}, .used = clock_});
		}
		while (stored_tokens_ > replay_tokens) {
			auto const oldest = std::ranges::min_element(pairs_, {}, [](auto const& pair) {
				return pair.second.used;
			});
			stored_tokens_ -= weight(oldest->first, oldest->second.generated);
			auto const uses = prompts_.find(oldest->first.generation_prompt);
			uses->second -= 1;
			if (uses->second == 0) {
				prompts_.erase(uses);
			}
			pairs_.erase(oldest);
		}
	}

	std::deque<Turn> pending_;
	std::map<Key, Stored> pairs_;
	/** The generation prompts of the stored pairs, with how many pairs have each. */
	std::map<std::vector<Token>, Count> prompts_;
	Count stored_tokens_ = 0;
	std::uint64_t clock_ = 0;
};

}
