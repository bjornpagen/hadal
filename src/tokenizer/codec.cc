// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tokenizer:codec;

import std;
import engine.core;
import engine.tokenizer_image;
import :added;
import :bpe;
import :image;
import :split;

namespace engine::tokenizer {

/** How an added token's spelling inside text is read: as that added token, or as raw characters (preventing forgery). */
export enum class Spelling : std::uint8_t { Token, Characters };

export struct Text {
	std::string_view utf8;
	Spelling spelling;
};

/** Hard segment boundary: flushes the current pretokenizer run without emitting a token. */
export struct Boundary {
	[[nodiscard]] constexpr auto operator==(Boundary const&) const -> bool = default;
};

export using Piece = std::variant<Text, Added, Boundary>;

/** The input is not UTF-8: piece `piece`, from byte `offset`, is not a valid sequence. */
export struct [[nodiscard]] EncodeError {
	std::size_t piece;
	std::size_t offset;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(EncodeError const&) const -> bool = default;
};

/** The id names no token: the model's lm_head is padded past the tokenizer's vocabulary. */
export struct [[nodiscard]] DecodeError {
	Id id;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(DecodeError const&) const -> bool = default;
};

struct EncodeScratch {
	Scratch bpe;
	std::string run_bytes;
	std::vector<char32_t> run;
	std::vector<Kind> kinds;
};

/**
 * Qwen4's byte-level BPE tokenizer, matching `tiktoken` (`tiktoken.model`) and `tokenizer-compat/tokenizer.json`:
 * added tokens and `Boundary` markers split the input; each run is split by `pattern` (no NFC normalization),
 * resolved directly in the vocabulary when whole (`ignore_merges: true`), or merged by rank.
 */
export class Tokenizer {
public:
	[[nodiscard]] static auto parse(std::span<std::byte const> image) -> core::Result<Tokenizer, LoadError> {
		return read_image(image).transform([](Tables tables) { return Tokenizer{std::move(tables)}; });
	}

	Tokenizer(Tokenizer const&) = delete;
	auto operator=(Tokenizer const&) -> Tokenizer& = delete;
	Tokenizer(Tokenizer&&) noexcept = default;
	auto operator=(Tokenizer&&) noexcept -> Tokenizer& = default;
	~Tokenizer() = default;

	[[nodiscard]] auto encode(std::span<Piece const> pieces) const -> core::Result<std::vector<Id>, EncodeError> {
		auto scratch = EncodeScratch{};
		for (auto index = std::size_t{0}; index < pieces.size(); ++index) {
			auto const ok = core::match(
			    pieces[index],
			    [](Boundary) -> core::Result<void, EncodeError> {
				    return {};
			    },
			    [&](Added token) -> core::Result<void, EncodeError> {
				    scratch.bpe.ids.push_back(id(token));
				    return {};
			    },
			    [&](Text text) -> core::Result<void, EncodeError> {
				    for (auto from = std::size_t{0};;) {
					    auto const spelled = text.spelling == Spelling::Token ? find_spelled(text.utf8, from) : std::nullopt;
					    auto const until = spelled ? spelled->begin : text.utf8.size();
					    auto const chunk = text.utf8.substr(from, until - from);
					    if (auto const bad = append_run(scratch, chunk)) {
						    return std::unexpected(EncodeError{.piece = index, .offset = from + *bad});
					    }
					    // Only adjacent text can extend a run beyond this piece.
					    if (!spelled && index + 1 < pieces.size() && std::holds_alternative<Text>(pieces[index + 1])) {
						    scratch.run_bytes.append(chunk);
						    return {};
					    }
					    flush(scratch, chunk);
					    if (!spelled) {
						    return {};
					    }
					    scratch.bpe.ids.push_back(id(spelled->token));
					    from = spelled->begin + entry(spelled->token).spelling.size();
				    }
			    });
			if (!ok) {
				return std::unexpected(ok.error());
			}
		}
		return std::move(scratch.bpe.ids);
	}

	/** Token batches can split a scalar. Preserve each unmatched byte between complete UTF-8 runs. */
	[[nodiscard]] auto encode_fragment(std::string_view bytes) const -> std::vector<Id> {
		auto scratch = EncodeScratch{};
		while (auto const bad = append_run(scratch, bytes)) {
			flush(scratch, bytes.substr(0, *bad));
			scratch.bpe.ids.push_back(tables_.find_whole(bytes.substr(*bad, 1)).value());
			bytes.remove_prefix(*bad + 1);
		}
		flush(scratch, bytes);
		return std::move(scratch.bpe.ids);
	}

	[[nodiscard]] auto token(Id id) const -> std::optional<std::string_view> {
		if (id < bpe_vocabulary) {
			return tables_.token(id);
		}
		return added(id).transform([](Added named) { return entry(named).spelling; });
	}

	/** Concatenates each token's bytes, replacing each maximal invalid UTF-8 subpart with U+FFFD. */
	[[nodiscard]] auto decode(std::span<Id const> ids) const -> core::Result<std::string, DecodeError>;

private:
	explicit Tokenizer(Tables tables) : tables_{std::move(tables)}, fast_kinds_{build_fast_kinds(tables_.unicode)} {}

	[[nodiscard]] auto append_run(EncodeScratch& scratch, std::string_view chunk) const -> std::optional<std::size_t> {
		// Subsequent pieces grow geometrically even if a run spans many small chunks.
		if (scratch.run.empty()) {
			scratch.run.reserve(chunk.size());
			scratch.kinds.reserve(chunk.size());
		}
		auto at = std::size_t{0};
		while (at < chunk.size()) {
			auto const byte = std::bit_cast<std::uint8_t>(chunk[at]);
			if (byte < 0x80U) [[likely]] {
				scratch.run.push_back(char32_t{byte});
				scratch.kinds.push_back(fast_kinds_.at(byte));
				++at;
				continue;
			}
			auto const next = core::utf8::step(chunk.substr(at));
			if (!std::holds_alternative<core::utf8::Scalar>(next)) {
				return at;
			}
			auto const scalar = std::get<core::utf8::Scalar>(next);
			scratch.run.push_back(scalar.value);
			scratch.kinds.push_back(kind_of(tables_.unicode, fast_kinds_, scalar.value));
			at += scalar.length;
		}
		return std::nullopt;
	}

	auto flush(EncodeScratch& scratch, std::string_view last) const -> void {
		if (scratch.run.empty()) {
			return;
		}
		auto const all_bytes = scratch.run_bytes.empty() ? last : std::string_view{scratch.run_bytes.append(last)};
		auto const ascii = scratch.run.size() == all_bytes.size();
		auto byte_pos = std::size_t{0};
		split(scratch.run, scratch.kinds, [&](std::size_t begin, std::size_t end) {
			auto raw = std::string_view{};
			if (ascii) {
				raw = all_bytes.substr(begin, end - begin);
			} else {
				auto byte_len = std::size_t{0};
				for (auto i = begin; i < end; ++i) {
					byte_len += core::utf8::encoded_length(scratch.run[i]);
				}
				raw = all_bytes.substr(byte_pos, byte_len);
				byte_pos += byte_len;
			}
			// Qwen4 (`tiktoken` / `ignore_merges: true`) emits a pretokenized piece directly if it is in the vocabulary.
			if (auto const direct = tables_.find_whole(raw)) {
				scratch.bpe.ids.push_back(*direct);
			} else {
				merge_word(tables_.merges, scratch.bpe, raw, tables_.byte_tokens);
			}
		});
		core::invariant(ascii || byte_pos == all_bytes.size());
		scratch.run_bytes.clear();
		scratch.run.clear();
		scratch.kinds.clear();
	}

	Tables tables_;
	std::array<Kind, 256> fast_kinds_;
};

export [[nodiscard]] auto load() -> core::Result<Tokenizer, LoadError> {
	return Tokenizer::parse(tokenizer_image::bytes());
}

auto append_utf8(std::string& pending, std::string_view bytes, std::string& out) -> void {
	auto const view = pending.empty() ? bytes : std::string_view{pending.append(bytes)};
	auto begin = std::size_t{0};
	auto at = std::size_t{0};
	while (at < view.size()) {
		if (std::bit_cast<std::uint8_t>(view[at]) < 0x80U) [[likely]] {
			++at;
			continue;
		}
		auto const next = core::utf8::step(view.substr(at));
		if (std::holds_alternative<core::utf8::Scalar>(next)) {
			at += std::get<core::utf8::Scalar>(next).length;
		} else if (std::holds_alternative<core::utf8::Invalid>(next)) {
			out.append(view.substr(begin, at - begin));
			out.append(core::utf8::replacement);
			at += std::get<core::utf8::Invalid>(next).length;
			begin = at;
		} else {
			break;
		}
	}
	out.append(view.substr(begin, at - begin));
	if (!pending.empty()) {
		pending.erase(0, at);
	} else if (at < view.size()) {
		pending.assign(view.substr(at));
	}
	core::invariant(pending.size() < 4);
}

/** Streams token ids to valid UTF-8 chunks, holding at most three trailing bytes of an incomplete scalar. */
export class Detokenizer {
public:
	[[nodiscard]] auto push(Tokenizer const& tokenizer, Id id) -> core::Result<std::string, DecodeError> {
		auto const bytes = tokenizer.token(id);
		if (!bytes) {
			return std::unexpected(DecodeError{.id = id});
		}
		auto out = std::string{};
		append_utf8(pending_, *bytes, out);
		return out;
	}

	[[nodiscard]] auto finish() -> std::string {
		auto out = pending_.empty() ? std::string{} : std::string{core::utf8::replacement};
		pending_.clear();
		return out;
	}

private:
	std::string pending_;
};

auto Tokenizer::decode(std::span<Id const> ids) const -> core::Result<std::string, DecodeError> {
	auto out = std::string{};
	out.reserve(ids.size() * 4);
	auto pending = std::string{};
	for (auto const id_val : ids) {
		auto const bytes = token(id_val);
		if (!bytes) {
			return std::unexpected(DecodeError{.id = id_val});
		}
		append_utf8(pending, *bytes, out);
	}
	if (!pending.empty()) {
		out.append(core::utf8::replacement);
	}
	return out;
}

}
