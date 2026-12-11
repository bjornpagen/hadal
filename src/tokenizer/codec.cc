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

enum class RunEncoding : std::uint8_t { Ascii, Utf8 };

[[nodiscard]] constexpr auto utf8_length(char32_t point) noexcept -> std::size_t {
	auto const u = std::uint32_t{point};
	return std::size_t{1} + static_cast<std::size_t>(u >= 0x80U) + static_cast<std::size_t>(u >= 0x800U) +
	       static_cast<std::size_t>(u >= 0x10000U);
}

[[nodiscard]] inline auto is_all_ascii(std::string_view bytes) noexcept -> bool {
	auto acc = std::uint8_t{0};
	for (auto const ch : bytes) {
		acc |= std::bit_cast<std::uint8_t>(ch);
	}
	return (acc & 0x80U) == 0;
}

struct EncodeScratch {
	Scratch bpe;
	std::string run_bytes;
	std::vector<char32_t> run;
	std::vector<Kind> kinds;
	std::vector<Id> word;
	RunEncoding encoding = RunEncoding::Ascii;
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
		for (auto const [index, piece] : std::views::enumerate(pieces)) {
			auto const ok = core::match(
			    piece,
			    [&](Boundary) -> core::Result<void, EncodeError> {
				    flush(scratch);
				    return {};
			    },
			    [&](Added token) -> core::Result<void, EncodeError> {
				    flush(scratch);
				    scratch.bpe.ids.push_back(id(token));
				    return {};
			    },
			    [&](Text text) -> core::Result<void, EncodeError> {
				    for (auto from = std::size_t{0};;) {
					    auto const spelled = text.spelling == Spelling::Token ? find_spelled(text.utf8, from) : std::nullopt;
					    auto const until = spelled ? spelled->begin : text.utf8.size();
					    if (auto const bad = append_run(scratch, text.utf8.substr(from, until - from))) {
						    return std::unexpected(
						        EncodeError{.piece = core::narrow<std::size_t>(index), .offset = from + *bad});
					    }
					    if (!spelled) {
						    return {};
					    }
					    flush(scratch);
					    scratch.bpe.ids.push_back(id(spelled->token));
					    from = spelled->begin + entry(spelled->token).spelling.size();
				    }
			    });
			if (!ok) {
				return std::unexpected(ok.error());
			}
		}
		flush(scratch);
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
	[[nodiscard]] static auto build_first_byte_offsets(Tables const& tables) -> std::array<std::uint32_t, 257> {
		auto offsets = std::array<std::uint32_t, 257>{};
		for (auto byte = 0U; byte < 256U; ++byte) {
			auto const target = static_cast<std::uint8_t>(byte);
			auto const it = std::ranges::lower_bound(tables.by_bytes, target, std::less<>{},
			                                         [&](Id tok_id) { return std::bit_cast<std::uint8_t>(tables.token(tok_id)[0]); });
			offsets.at(byte) = core::narrow<std::uint32_t>(it - tables.by_bytes.begin());
		}
		offsets[256] = core::narrow<std::uint32_t>(tables.by_bytes.size());
		return offsets;
	}

	[[nodiscard]] auto find_whole_fast(std::string_view raw) const -> std::optional<Id> {
		auto const first = std::bit_cast<std::uint8_t>(raw[0]);
		if (raw.size() == 1) {
			return tables_.byte_tokens.at(first);
		}
		auto const begin = first_byte_offsets_.at(first);
		auto const end = first_byte_offsets_.at(std::size_t{first} + 1);
		auto const range = std::span<Id const>{tables_.by_bytes}.subspan(begin, end - begin);
		auto const tail = raw.substr(1);
		auto const found = std::ranges::lower_bound(range, tail, std::less<>{},
		                                            [&](Id tok_id) { return tables_.token(tok_id).substr(1); });
		return found != range.end() && tables_.token(*found).substr(1) == tail ? std::optional{*found} : std::nullopt;
	}

	explicit Tokenizer(Tables tables)
	    : tables_{std::move(tables)}, fast_kinds_{build_fast_kinds(tables_.unicode)},
	      first_byte_offsets_{build_first_byte_offsets(tables_)} {}

	[[nodiscard]] auto append_run(EncodeScratch& scratch, std::string_view chunk) const -> std::optional<std::size_t> {
		if (chunk.empty()) {
			return std::nullopt;
		}
		scratch.run.reserve(scratch.run.size() + chunk.size());
		scratch.kinds.reserve(scratch.kinds.size() + chunk.size());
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
			scratch.encoding = RunEncoding::Utf8;
			at += scalar.length;
		}
		scratch.run_bytes.append(chunk);
		return std::nullopt;
	}

	auto flush(EncodeScratch& scratch) const -> void {
		if (scratch.run.empty()) {
			return;
		}
		auto const all_bytes = std::string_view{scratch.run_bytes};
		auto byte_pos = std::size_t{0};
		split(scratch.run, scratch.kinds, [&](std::size_t begin, std::size_t end) {
			auto raw = std::string_view{};
			if (scratch.encoding == RunEncoding::Ascii) {
				raw = all_bytes.substr(begin, end - begin);
			} else {
				auto byte_len = std::size_t{0};
				for (auto i = begin; i < end; ++i) {
					byte_len += utf8_length(scratch.run[i]);
				}
				raw = all_bytes.substr(byte_pos, byte_len);
				byte_pos += byte_len;
			}
			// Qwen4 (`tiktoken` / `ignore_merges: true`) emits a pretokenized piece directly if it is in the vocabulary.
			if (raw.size() <= max_token_bytes) {
				if (auto const direct = find_whole_fast(raw)) {
					scratch.bpe.ids.push_back(*direct);
					return;
				}
			}
			scratch.word.clear();
			scratch.word.reserve(raw.size());
			for (auto const byte : raw) {
				scratch.word.push_back(tables_.byte_tokens.at(std::bit_cast<std::uint8_t>(byte)));
			}
			merge_word(tables_.merges, scratch.bpe, scratch.word);
		});
		if (scratch.encoding == RunEncoding::Utf8) {
			core::invariant(byte_pos == scratch.run_bytes.size());
		}
		scratch.run_bytes.clear();
		scratch.run.clear();
		scratch.kinds.clear();
		scratch.encoding = RunEncoding::Ascii;
	}

	Tables tables_;
	std::array<Kind, 256> fast_kinds_;
	std::array<std::uint32_t, 257> first_byte_offsets_;
};

export [[nodiscard]] auto load() -> core::Result<Tokenizer, LoadError> {
	return Tokenizer::parse(tokenizer_image::bytes());
}

[[nodiscard]] auto drain_utf8(std::string_view view, std::string& out) -> std::size_t {
	auto at = std::size_t{0};
	while (at < view.size()) {
		auto const byte = std::bit_cast<std::uint8_t>(view[at]);
		if (byte < 0x80U) [[likely]] {
			auto const start = at;
			++at;
			while (at < view.size() && std::bit_cast<std::uint8_t>(view[at]) < 0x80U) {
				++at;
			}
			out.append(view.substr(start, at - start));
			continue;
		}
		auto const consumed = core::match(
		    core::utf8::step(view.substr(at)),
		    [&](core::utf8::Scalar scalar) -> std::size_t {
			    out.append(view.substr(at, scalar.length));
			    return scalar.length;
		    },
		    [&](core::utf8::Invalid invalid) -> std::size_t {
			    out.append(core::utf8::replacement);
			    return invalid.length;
		    },
		    [](core::utf8::Incomplete) -> std::size_t { return 0; });
		if (consumed == 0) {
			break;
		}
		at += consumed;
	}
	return at;
}

/** Streams token ids to valid UTF-8 chunks, holding at most three trailing bytes of an incomplete scalar. */
export class Detokenizer {
public:
	[[nodiscard]] auto push(Tokenizer const& tokenizer, Id id) -> core::Result<std::string, DecodeError> {
		auto const bytes = tokenizer.token(id);
		if (!bytes) {
			return std::unexpected(DecodeError{.id = id});
		}
		if (pending_.empty() && is_all_ascii(*bytes)) [[likely]] {
			return std::string{*bytes};
		}
		pending_.append(*bytes);
		auto out = std::string{};
		auto const consumed = drain_utf8(pending_, out);
		pending_.erase(0, consumed);
		core::invariant(pending_.size() < 4);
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
		if (pending.empty() && is_all_ascii(*bytes)) [[likely]] {
			out.append(*bytes);
			continue;
		}
		pending.append(*bytes);
		pending.erase(0, drain_utf8(pending, out));
		core::invariant(pending.size() < 4);
	}
	if (!pending.empty()) {
		out.append(core::utf8::replacement);
	}
	return out;
}

}
