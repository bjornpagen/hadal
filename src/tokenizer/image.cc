// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tokenizer:image;

import std;
import engine.core;
import :added;
import :bpe;
import :split;

namespace engine::tokenizer {

/** What is wrong with a tokenizer image. Every defect is permanent: the image is built into the binary. */
export enum class Defect : std::uint8_t { Magic, Version, Shape, Bound, Size, Token, Merge, Runs };

export struct [[nodiscard]] LoadError {
	Defect defect;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (defect) {
		case Defect::Magic:
		case Defect::Version:
		case Defect::Shape:
		case Defect::Bound:
		case Defect::Size:
		case Defect::Token:
		case Defect::Merge:
		case Defect::Runs: return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(LoadError const&) const -> bool = default;
};

inline constexpr std::uint32_t image_version = 2;
inline constexpr std::string_view image_magic = "gzqwntok";
inline constexpr std::size_t header_size = image_magic.size() + (std::size_t{5} * 4);
inline constexpr std::size_t max_token_bytes = 256;
inline constexpr std::size_t max_class_runs = 8192;

[[nodiscard]] constexpr auto fail(Defect defect) -> std::unexpected<LoadError> { return std::unexpected(LoadError{.defect = defect}); }
[[nodiscard]] constexpr auto padded(std::size_t count) -> std::size_t { return (count + 3) / 4 * 4; }

/** Everything the tokenizer reads from its image, validated once at load time. */
struct Tables {
	std::string bytes;
	std::vector<std::uint32_t> ends;
	std::array<Id, 256> byte_tokens;
	/** BPE token ids sorted lexicographically by raw bytes for O(log V) `ignore_merges` whole-word lookup. */
	std::vector<Id> by_bytes;
	std::array<std::uint32_t, 257> first_byte_offsets;
	Merges merges;
	Unicode unicode;

	[[nodiscard]] auto token(Id id) const -> std::string_view {
		auto const begin = id == 0 ? std::uint32_t{0} : ends[id - 1];
		return std::string_view{bytes}.substr(begin, ends[id] - begin);
	}

	[[nodiscard]] auto find_whole(std::string_view raw) const -> std::optional<Id> {
		if (raw.empty() || raw.size() > max_token_bytes) {
			return std::nullopt;
		}
		auto const first = std::bit_cast<std::uint8_t>(raw.front());
		if (raw.size() == 1) {
			return byte_tokens.at(first);
		}
		auto const begin = first_byte_offsets.at(first);
		auto const end = first_byte_offsets.at(std::size_t{first} + 1);
		auto const range = std::span{by_bytes}.subspan(begin, end - begin);
		auto const tail = raw.substr(1);
		auto const found = std::ranges::lower_bound(range, tail, std::less<>{}, [&](Id id) {
			return token(id).substr(1);
		});
		return found != range.end() && token(*found).substr(1) == tail ? std::optional{*found} : std::nullopt;
	}
};

[[nodiscard]] auto take_words(std::span<std::byte const>& cursor, std::size_t count) -> std::vector<std::uint32_t> {
	auto out = core::decode_le_vec<std::uint32_t>(cursor.first(count * 4));
	cursor = cursor.subspan(count * 4);
	return out;
}

[[nodiscard]] auto take_text(std::span<std::byte const>& cursor, std::size_t count) -> std::string {
	auto out = std::string{};
	out.reserve(count);
	for (auto const byte : cursor.first(count)) {
		out.push_back(std::bit_cast<char>(byte));
	}
	cursor = cursor.subspan(padded(count));
	return out;
}

struct Header {
	std::uint32_t tokens;
	std::uint32_t token_bytes;
	std::uint32_t merges;
	std::uint32_t class_runs;

	[[nodiscard]] constexpr auto size() const -> std::size_t {
		return header_size + ((std::size_t{tokens} + (std::size_t{merges} * 3) + class_runs) * 4) + padded(token_bytes);
	}
};

[[nodiscard]] auto read_header(std::span<std::byte const> image) -> core::Result<Header, LoadError> {
	if (image.size() < header_size) {
		return fail(Defect::Size);
	}
	if (!std::ranges::equal(image.first(image_magic.size()), image_magic,
	                        [](std::byte b, char c) { return std::bit_cast<char>(b) == c; })) {
		return fail(Defect::Magic);
	}
	auto const field = [&](std::size_t idx) { return core::read_le<std::uint32_t>(image, image_magic.size() + (idx * 4)); };
	if (field(0) != image_version) {
		return fail(Defect::Version);
	}
	auto const header = Header{.tokens = field(1), .token_bytes = field(2), .merges = field(3), .class_runs = field(4)};
	if (header.tokens != bpe_vocabulary || header.merges != merge_count) {
		return fail(Defect::Shape);
	}
	if (header.token_bytes > std::size_t{bpe_vocabulary} * max_token_bytes || header.class_runs > max_class_runs) {
		return fail(Defect::Bound);
	}
	return image.size() == header.size() ? core::Result<Header, LoadError>{header} : fail(Defect::Size);
}

[[nodiscard]] auto read_tokens(std::vector<std::uint32_t> ends, std::string bytes) -> core::Result<Tables, LoadError> {
	auto tables = Tables{.bytes = std::move(bytes),
	                     .ends = std::move(ends),
	                     .byte_tokens = {},
	                     .by_bytes = {},
	                     .first_byte_offsets = {},
	                     .merges = {},
	                     .unicode = {}};
	auto seen = std::array<bool, 256>{};
	auto begin = std::uint32_t{0};
	for (auto id = Id{0}; id < bpe_vocabulary; ++id) {
		auto const end = tables.ends[id];
		if (end <= begin || end - begin > max_token_bytes || end > tables.bytes.size()) {
			return fail(Defect::Token);
		}
		auto const byte = std::bit_cast<std::uint8_t>(tables.bytes[begin]);
		++tables.first_byte_offsets.at(std::size_t{byte} + 1);
		if (end - begin == 1) {
			if (std::exchange(seen.at(byte), true)) {
				return fail(Defect::Token);
			}
			tables.byte_tokens.at(byte) = id;
		}
		begin = end;
	}
	if (begin != tables.bytes.size() || !std::ranges::all_of(seen, std::identity{})) {
		return fail(Defect::Token);
	}
	auto& offsets = tables.first_byte_offsets;
	std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
	tables.by_bytes.resize(bpe_vocabulary);
	std::ranges::iota(tables.by_bytes, Id{0});
	std::ranges::sort(tables.by_bytes, [&](Id l, Id r) { return std::pair{tables.token(l), l} < std::pair{tables.token(r), r}; });
	return tables;
}

[[nodiscard]] auto read_merges(Tables const& tables, std::vector<std::uint32_t> const& words) -> core::Result<Merges, LoadError> {
	auto merges = Merges{};
	merges.reserve(merge_count);
	for (auto rank = std::uint32_t{0}; rank < merge_count; ++rank) {
		auto const at = std::size_t{rank} * 3;
		auto const left = words[at];
		auto const right = words[at + 1];
		auto const result = words[at + 2];
		if (left >= bpe_vocabulary || right >= bpe_vocabulary || result >= bpe_vocabulary) {
			return fail(Defect::Merge);
		}
		auto const left_bytes = tables.token(left);
		auto const result_bytes = tables.token(result);
		if (!result_bytes.starts_with(left_bytes) || result_bytes.substr(left_bytes.size()) != tables.token(right) ||
		    !merges.try_emplace(pair_key(left, right), MergeResult{.result = result, .rank = rank}).second) {
			return fail(Defect::Merge);
		}
	}
	return merges;
}

/** Unpacks runs stored as `(start << 3) | class`, verifying coverage from 0, strict ascent, and valid class ids. */
[[nodiscard]] auto read_runs(std::vector<std::uint32_t> const& words) -> core::Result<Unicode, LoadError> {
	auto runs = std::vector<ClassRun>{};
	runs.reserve(words.size());
	for (auto const word : words) {
		auto const start = char32_t{word >> 3U};
		auto const value = word & 7U;
		if ((runs.empty() ? start != 0 : start <= runs.back().start) || start >= scalar_limit || value >= class_count) {
			return fail(Defect::Runs);
		}
		runs.push_back(ClassRun{.start = start, .value = static_cast<Class>(value)});
	}
	return runs.empty() ? fail(Defect::Runs) : core::Result<Unicode, LoadError>{Unicode{.classes = std::move(runs)}};
}

[[nodiscard]] auto read_image(std::span<std::byte const> image) -> core::Result<Tables, LoadError> {
	return read_header(image).and_then([image](Header const& header) -> core::Result<Tables, LoadError> {
		auto cursor = image.subspan(header_size);
		auto ends = take_words(cursor, header.tokens);
		auto bytes = take_text(cursor, header.token_bytes);
		return read_tokens(std::move(ends), std::move(bytes)).and_then([&](Tables tables) -> core::Result<Tables, LoadError> {
			auto merges = read_merges(tables, take_words(cursor, std::size_t{header.merges} * 3));
			auto unicode = merges ? read_runs(take_words(cursor, header.class_runs)) : std::unexpected(merges.error());
			if (!unicode) {
				return std::unexpected(unicode.error());
			}
			tables.merges = *std::move(merges);
			tables.unicode = *std::move(unicode);
			return tables;
		});
	});
}

}
