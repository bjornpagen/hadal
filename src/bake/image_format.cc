// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:image_format;

import std;
import engine.core;
import engine.sha256;
import :error;

namespace engine::bake {

export inline constexpr std::array<std::byte, 4> image_magic = {
    std::byte{'Q'},
    std::byte{'W'},
    std::byte{'4'},
    std::byte{'I'},
};

export inline constexpr std::uint32_t image_version = 1;

/**
 * Byte alignment of every tensor payload inside a baked `"QW4I"` weight image, matching the `sm_86` L2 cache line.
 * @limitKind published
 * @owner src/bake/image_format.cc
 * @unit bytes
 * @scope payload offset alignment in `encode_image` and `decode_image_manifest`
 * @constraint NVIDIA Ampere (`sm_86`) L2 cache-line width = 128 bytes (4x 32-byte sectors), satisfying 16-byte `cp.async`
 * @source NVIDIA Ampere Tuning Guide / CUDA C++ Programming Guide
 * @quote "Global memory accesses are cached in L2 with 128-byte cache lines."
 * @verified 2026-12-09
 */
export inline constexpr std::size_t tensor_alignment = 128;

/**
 * Fixed wire size of the `"QW4I"` image header: magic(4) + version(4) + tier(1) + dense(1) + card(1) + pad(1) +
 * tensor_count(4) + payload_offset(8) + total_bytes(8) + SHA-256 digest(32).
 * @limitKind derived
 * @owner src/bake/image_format.cc
 * @unit bytes
 * @scope fixed binary header width in `"QW4I"` files
 * @derivation `4 + 4 + 1 + 1 + 1 + 1 + 4 + 8 + 8 + sha256::digest_bytes` (`64`)
 * @from src/sha256/sha256.cc engine::sha256::digest_bytes
 */
export inline constexpr std::size_t header_bytes = 32 + sha256::digest_bytes;

/**
 * Fixed wire size of one `"QW4I"` tensor directory entry: name_hash(8) + offset(8) + bytes(8) + rows(4) + cols(4) +
 * kind(1) + pad(3).
 * @limitKind derived
 * @owner src/bake/image_format.cc
 * @unit bytes
 * @scope per-entry directory record width in `"QW4I"` files
 * @derivation `8 + 8 + 8 + 4 + 4 + 1 + 3` (`36`)
 * @from src/bake/image_format.cc engine::bake::TensorEntry
 */
export inline constexpr std::size_t directory_entry_bytes = (3 * sizeof(std::uint64_t)) + (2 * sizeof(std::uint32_t)) + 4;

static_assert(header_bytes == 64 && directory_entry_bytes == 36);

/** Compile-time routed-expert precision tier encoded in a baked Qwen4 weight image. */
export enum class WeightTier : std::uint8_t {
	TierA_NvFp4 = 0,
	TierB_OfficialFp8 = 1,
};

/** Dense projection precision encoded in a baked Qwen4 weight image. */
export enum class DenseFormat : std::uint8_t {
	Int8PerChan = 0,
	Bf16 = 1,
};

/** Tensor-parallel GPU rank owning the baked image. */
export enum class Card : std::uint8_t {
	Zero = 0,
	One = 1,
};

/** Physical layout of a baked tensor payload inside the image. */
export enum class TensorKind : std::uint8_t {
	NvFp4G16 = 0,
	Fp8E4m3Block128 = 1,
	Int8PerChan = 2,
	Bf16Mma = 3,
	Bf16Raw = 4,
	Fp32Raw = 5,
	LmHeadPlaneHi4 = 6,
	LmHeadPlaneMid4 = 7,
	LmHeadPlaneLo8 = 8,
	LmHeadMeta = 9,
};

/** One directory entry describing a 128-byte-aligned tensor payload inside a `"QW4I"` image. */
export struct TensorEntry {
	std::uint64_t name_hash;
	std::uint64_t offset;
	std::uint64_t bytes;
	TensorKind kind;
	std::uint32_t rows;
	std::uint32_t cols;

	[[nodiscard]] constexpr auto operator==(TensorEntry const&) const -> bool = default;
};

/** Fixed 64-byte manifest header leading every baked `"QW4I"` weight image. */
export struct ImageHeader {
	std::array<std::byte, 4> magic;
	std::uint32_t version;
	WeightTier tier;
	DenseFormat dense_format;
	Card card;
	std::uint32_t tensor_count;
	std::uint64_t payload_offset;
	std::uint64_t total_bytes;
	sha256::Digest content_digest;

	[[nodiscard]] constexpr auto operator==(ImageHeader const&) const -> bool = default;
};

/** Decoded and SHA-256-verified image manifest. */
export struct ImageManifest {
	ImageHeader header;
	std::vector<TensorEntry> entries;

	[[nodiscard]] auto operator==(ImageManifest const&) const -> bool = default;
};

/** One tensor payload queued for serialization into a `"QW4I"` image. */
export struct NamedPayload {
	std::string name;
	TensorKind kind;
	std::uint32_t rows;
	std::uint32_t cols;
	std::vector<std::byte> payload;
};

[[nodiscard]] constexpr auto align_up(std::size_t value, std::size_t alignment) -> std::size_t {
	return ((value + alignment - 1) / alignment) * alignment;
}

/** Deterministic 64-bit hash of a canonical tensor name derived from the first 8 bytes of its SHA-256 digest. */
export [[nodiscard]] constexpr auto hash_tensor_name(std::string_view name) -> std::uint64_t {
	auto const full = sha256::digest(name);
	auto hash = std::uint64_t{0};
	for (auto index = std::size_t{0}; index < 8; ++index) {
		hash |= std::to_integer<std::uint64_t>(full.bytes.at(index)) << (std::size_t{8} * index);
	}
	return hash;
}

auto append_u32_le(std::vector<std::byte>& out, std::uint32_t value) -> void {
	for (auto index = std::size_t{0}; index < 4; ++index) {
		out.push_back(static_cast<std::byte>((value >> (std::size_t{8} * index)) & 0xffU));
	}
}

auto append_u64_le(std::vector<std::byte>& out, std::uint64_t value) -> void {
	for (auto index = std::size_t{0}; index < 8; ++index) {
		out.push_back(static_cast<std::byte>((value >> (std::size_t{8} * index)) & 0xffU));
	}
}

[[nodiscard]] auto read_u32_le(std::span<std::byte const> bytes, std::size_t at) -> std::uint32_t {
	auto value = std::uint32_t{0};
	for (auto index = std::size_t{0}; index < 4; ++index) {
		value |= std::to_integer<std::uint32_t>(bytes[at + index]) << (std::size_t{8} * index);
	}
	return value;
}

[[nodiscard]] auto read_u64_le(std::span<std::byte const> bytes, std::size_t at) -> std::uint64_t {
	auto value = std::uint64_t{0};
	for (auto index = std::size_t{0}; index < 8; ++index) {
		value |= std::to_integer<std::uint64_t>(bytes[at + index]) << (std::size_t{8} * index);
	}
	return value;
}

[[nodiscard]] constexpr auto decode_weight_tier(std::uint8_t raw) -> std::optional<WeightTier> {
	switch (raw) {
	case 0:
		return WeightTier::TierA_NvFp4;
	case 1:
		return WeightTier::TierB_OfficialFp8;
	default:
		return std::nullopt;
	}
}

[[nodiscard]] constexpr auto decode_dense_format(std::uint8_t raw) -> std::optional<DenseFormat> {
	switch (raw) {
	case 0:
		return DenseFormat::Int8PerChan;
	case 1:
		return DenseFormat::Bf16;
	default:
		return std::nullopt;
	}
}

[[nodiscard]] constexpr auto decode_card(std::uint8_t raw) -> std::optional<Card> {
	switch (raw) {
	case 0:
		return Card::Zero;
	case 1:
		return Card::One;
	default:
		return std::nullopt;
	}
}

[[nodiscard]] constexpr auto decode_tensor_kind(std::uint8_t raw) -> std::optional<TensorKind> {
	switch (raw) {
	case 0:
		return TensorKind::NvFp4G16;
	case 1:
		return TensorKind::Fp8E4m3Block128;
	case 2:
		return TensorKind::Int8PerChan;
	case 3:
		return TensorKind::Bf16Mma;
	case 4:
		return TensorKind::Bf16Raw;
	case 5:
		return TensorKind::Fp32Raw;
	case 6:
		return TensorKind::LmHeadPlaneHi4;
	case 7:
		return TensorKind::LmHeadPlaneMid4;
	case 8:
		return TensorKind::LmHeadPlaneLo8;
	case 9:
		return TensorKind::LmHeadMeta;
	default:
		return std::nullopt;
	}
}

/** Computes the manifest content digest over the 32-byte header prefix plus the directory and payload bytes. */
[[nodiscard]] auto compute_image_digest(std::span<std::byte const> image) -> sha256::Digest {
	auto hasher = sha256::Hasher{};
	hasher.update(image.first(32));
	hasher.update(image.subspan(header_bytes));
	return std::move(hasher).finish();
}

/**
 * Serializes `payloads` into a self-verifying `"QW4I"` binary image with every tensor payload 128-byte aligned and
 * covered by a SHA-256 content digest.
 */
export [[nodiscard]] auto encode_image(WeightTier tier, DenseFormat dense_format, Card card, std::span<NamedPayload const> payloads)
    -> core::Result<std::vector<std::byte>, BakeError> {
	auto seen = std::unordered_set<std::uint64_t>{};
	seen.reserve(payloads.size());
	auto entries = std::vector<TensorEntry>{};
	entries.reserve(payloads.size());
	auto const directory_bytes = payloads.size() * directory_entry_bytes;
	auto const payload_start = align_up(header_bytes + directory_bytes, tensor_alignment);
	auto cursor = payload_start;
	for (auto const& item : payloads) {
		auto const name_hash = hash_tensor_name(item.name);
		if (!seen.insert(name_hash).second) {
			return refuse(Failure::DuplicateTensor);
		}
		cursor = align_up(cursor, tensor_alignment);
		entries.push_back(TensorEntry{
		    .name_hash = name_hash,
		    .offset = core::narrow<std::uint64_t>(cursor),
		    .bytes = core::narrow<std::uint64_t>(item.payload.size()),
		    .kind = item.kind,
		    .rows = item.rows,
		    .cols = item.cols,
		});
		cursor += item.payload.size();
	}
	auto const total_bytes = align_up(cursor, tensor_alignment);
	auto out = std::vector<std::byte>{};
	out.reserve(total_bytes);
	// Fixed 32-byte header prefix: magic(4) | version(4) | tier(1) | dense(1) | card(1) | pad(1) | count(4) | payload_off(8) | total(8)
	out.insert(out.end(), image_magic.begin(), image_magic.end());
	append_u32_le(out, image_version);
	out.push_back(static_cast<std::byte>(std::to_underlying(tier)));
	out.push_back(static_cast<std::byte>(std::to_underlying(dense_format)));
	out.push_back(static_cast<std::byte>(std::to_underlying(card)));
	out.push_back(std::byte{0});
	append_u32_le(out, core::narrow<std::uint32_t>(entries.size()));
	append_u64_le(out, core::narrow<std::uint64_t>(payload_start));
	append_u64_le(out, core::narrow<std::uint64_t>(total_bytes));
	// Reserve 32 bytes for the SHA-256 content digest, filled once all bytes are written.
	out.insert(out.end(), sha256::digest_bytes, std::byte{0});
	core::invariant(out.size() == header_bytes);
	for (auto const& entry : entries) {
		append_u64_le(out, entry.name_hash);
		append_u64_le(out, entry.offset);
		append_u64_le(out, entry.bytes);
		append_u32_le(out, entry.rows);
		append_u32_le(out, entry.cols);
		out.push_back(static_cast<std::byte>(std::to_underlying(entry.kind)));
		out.insert(out.end(), 3, std::byte{0});
	}
	for (auto index = std::size_t{0}; index < payloads.size(); ++index) {
		auto const target_offset = core::narrow<std::size_t>(entries.at(index).offset);
		out.resize(target_offset, std::byte{0});
		auto const& bytes = payloads[index].payload;
		out.insert(out.end(), bytes.begin(), bytes.end());
	}
	out.resize(total_bytes, std::byte{0});
	auto const digest = compute_image_digest(out);
	std::ranges::copy(digest.bytes, std::span{out}.subspan(32, sha256::digest_bytes).begin());
	return out;
}

/** Validates magic, version, enum encodings, 128-byte alignments, non-overlapping bounds, and SHA-256 digest. */
export [[nodiscard]] auto decode_image_manifest(std::span<std::byte const> image) -> core::Result<ImageManifest, BakeError> {
	if (image.size() < header_bytes) {
		return refuse(Failure::TruncatedImage);
	}
	if (!std::ranges::equal(image.first(4), image_magic)) {
		return refuse(Failure::BadMagic);
	}
	auto const version = read_u32_le(image, 4);
	if (version != image_version) {
		return refuse(Failure::UnsupportedVersion);
	}
	auto const tier = decode_weight_tier(std::to_integer<std::uint8_t>(image[8]));
	auto const dense = decode_dense_format(std::to_integer<std::uint8_t>(image[9]));
	auto const card = decode_card(std::to_integer<std::uint8_t>(image[10]));
	auto const reserved = std::to_integer<std::uint8_t>(image[11]);
	if (!tier || !dense || !card || reserved != 0) {
		return refuse(Failure::CorruptHeader);
	}
	auto const tensor_count = read_u32_le(image, 12);
	auto const payload_offset = read_u64_le(image, 16);
	auto const total_bytes = read_u64_le(image, 24);
	if (total_bytes != image.size()) {
		return refuse(Failure::TruncatedImage);
	}
	if (payload_offset % tensor_alignment != 0 || payload_offset > total_bytes) {
		return refuse(Failure::MisalignedEntry);
	}
	auto const directory_bytes = std::uint64_t{tensor_count} * directory_entry_bytes;
	if (header_bytes + directory_bytes > payload_offset) {
		return refuse(Failure::CorruptHeader);
	}
	auto stored_digest = sha256::Digest{};
	std::ranges::copy(image.subspan(32, sha256::digest_bytes), stored_digest.bytes.begin());
	auto const computed_digest = compute_image_digest(image);
	if (stored_digest != computed_digest) {
		return refuse(Failure::DigestMismatch);
	}
	auto entries = std::vector<TensorEntry>{};
	entries.reserve(tensor_count);
	auto seen_hashes = std::unordered_set<std::uint64_t>{};
	seen_hashes.reserve(tensor_count);
	for (auto index = std::size_t{0}; index < tensor_count; ++index) {
		auto const base = header_bytes + (index * directory_entry_bytes);
		auto const name_hash = read_u64_le(image, base);
		auto const offset = read_u64_le(image, base + 8);
		auto const bytes = read_u64_le(image, base + 16);
		auto const rows = read_u32_le(image, base + 24);
		auto const cols = read_u32_le(image, base + 28);
		auto const kind = decode_tensor_kind(std::to_integer<std::uint8_t>(image[base + 32]));
		auto const pad0 = std::to_integer<std::uint8_t>(image[base + 33]);
		auto const pad1 = std::to_integer<std::uint8_t>(image[base + 34]);
		auto const pad2 = std::to_integer<std::uint8_t>(image[base + 35]);
		if (!kind || pad0 != 0 || pad1 != 0 || pad2 != 0) {
			return refuse(Failure::CorruptHeader);
		}
		if (!seen_hashes.insert(name_hash).second) {
			return refuse(Failure::DuplicateTensor);
		}
		if (offset < payload_offset || offset % tensor_alignment != 0) {
			return refuse(Failure::MisalignedEntry);
		}
		if (bytes > total_bytes - offset) {
			return refuse(Failure::OutOfBoundsEntry);
		}
		entries.push_back(TensorEntry{
		    .name_hash = name_hash,
		    .offset = offset,
		    .bytes = bytes,
		    .kind = *kind,
		    .rows = rows,
		    .cols = cols,
		});
	}
	auto ranges = std::vector<std::pair<std::uint64_t, std::uint64_t>>{};
	ranges.reserve(entries.size());
	for (auto const& entry : entries) {
		ranges.emplace_back(entry.offset, entry.offset + entry.bytes);
	}
	std::ranges::sort(ranges);
	for (auto index = std::size_t{1}; index < ranges.size(); ++index) {
		if (ranges.at(index).first < ranges.at(index - 1).second) {
			return refuse(Failure::OverlappingEntries);
		}
	}
	auto const header = ImageHeader{
	    .magic = image_magic,
	    .version = version,
	    .tier = *tier,
	    .dense_format = *dense,
	    .card = *card,
	    .tensor_count = tensor_count,
	    .payload_offset = payload_offset,
	    .total_bytes = total_bytes,
	    .content_digest = stored_digest,
	};
	return ImageManifest{.header = header, .entries = std::move(entries)};
}

/** Borrows the verified payload byte slice of `entry` inside `image`. */
export [[nodiscard]] auto tensor_bytes(std::span<std::byte const> image, TensorEntry const& entry)
    -> core::Result<std::span<std::byte const>, BakeError> {
	if (entry.offset % tensor_alignment != 0) {
		return refuse(Failure::MisalignedEntry);
	}
	if (entry.offset > image.size() || entry.bytes > image.size() - entry.offset) {
		return refuse(Failure::OutOfBoundsEntry);
	}
	return image.subspan(core::narrow<std::size_t>(entry.offset), core::narrow<std::size_t>(entry.bytes));
}

}
