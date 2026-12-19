// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:image_format;

import std;
import engine.core;
import engine.model;
import engine.model_card;
import engine.sha256;
import engine.tokenizer_image;
import :error;

namespace engine::bake {

export [[nodiscard]] constexpr auto budget_index(model::WeightTier t, model::DenseFormat d, model::KvFormat k) -> std::size_t {
	return (std::size_t{std::to_underlying(t)} << 2U) | (std::size_t{std::to_underlying(d)} << 1U) | std::to_underlying(k);
}

export inline constexpr auto budget_table = [] consteval {
	auto table = std::array<std::optional<model::VramBudget>, 8>{};
	for (auto const t : {model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8}) {
		for (auto const d : {model::DenseFormat::Int8PerChan, model::DenseFormat::Bf16}) {
			for (auto const k : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
				// Tier A has no compiled FP8 KV megakernel.
				if (t == model::WeightTier::TierA_NvFp4 && k != model::KvFormat::Bf16) { continue; }
				table.at(budget_index(t, d, k)) = model::vram_budget(t, d, k, model::slots);
			}
		}
	}
	return table;
}();

/** Per-card weights VMM slab size (routed experts + dense body + lm_head + DFlash2, excluding slot state). */
export [[nodiscard]] constexpr auto weights_vmm_bytes(model::VramBudget const& budget) -> model::Count {
	return budget.routed_experts + budget.dense_body + budget.lm_head + budget.dflash2;
}

export inline constexpr std::array<std::byte, 4> image_magic = {std::byte{'Q'}, std::byte{'W'}, std::byte{'4'}, std::byte{'I'}};
export inline constexpr std::uint32_t image_version = 3;

// A complete bake commits its manifest last. Every domain digest covers the profile, directory and all payload bytes.
export struct BundleMembers {
	sha256::Digest zero, one, host;
};

export using BundleManifest = std::array<std::byte, 2 * sha256::digest_bytes>;

export [[nodiscard]] auto bundle_manifest(BundleMembers const& members, sha256::Digest const& sources) -> BundleManifest {
	auto hash = sha256::Hasher{};
	// Domain headers already bind the image version, precision and rank. The manifest binds their serving contract.
	hash.update("QW4I/bundle/");
	hash.update(model_card::model_id);
	hash.update("/");
	hash.update(model_card::chat_revision);
	hash.update(tokenizer_image::bytes());
	hash.update(sources.bytes);
	hash.update(members.zero.bytes);
	hash.update(members.one.bytes);
	hash.update(members.host.bytes);
	auto bytes = BundleManifest{};
	std::ranges::copy(sources.bytes, bytes.begin());
	std::ranges::copy(std::move(hash).finish().bytes, std::span{bytes}.last<sha256::digest_bytes>().begin());
	return bytes;
}

export [[nodiscard]] auto verify_bundle(std::span<std::byte const> record, BundleMembers const& members) -> std::optional<sha256::Digest> {
	if (record.size() != std::tuple_size_v<BundleManifest>) { return std::nullopt; }
	auto sources = sha256::Digest{};
	std::ranges::copy(record.first(sha256::digest_bytes), sources.bytes.begin());
	if (!std::ranges::equal(record, bundle_manifest(members, sources))) { return std::nullopt; }
	return sources;
}

export inline constexpr std::string_view host_embed_tokens_name = "model.language_model.embed_tokens.weight";
export inline constexpr std::string_view host_ple_table_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight";
export inline constexpr std::string_view host_ple_scale_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
export inline constexpr std::string_view host_df2_pred_codebook_name = "candidate_selector.predecessor_codebook";

export inline constexpr std::size_t tensor_alignment = model::l2_line_bytes;
export inline constexpr std::size_t header_bytes = 32 + sha256::digest_bytes;
export inline constexpr std::size_t directory_entry_bytes = (3 * sizeof(std::uint64_t)) + (2 * sizeof(std::uint32_t)) + 4;
static_assert(tensor_alignment == 128 && header_bytes == 64 && directory_entry_bytes == 36);

/** Re-exported directly from `engine.model` so wire encodings and model budgets share one definition. */
export using model::DenseFormat;
export using model::WeightTier;

static_assert(std::to_underlying(WeightTier::TierA_NvFp4) == 0 && std::to_underlying(WeightTier::TierB_OfficialFp8) == 1);
static_assert(std::to_underlying(DenseFormat::Int8PerChan) == 0 && std::to_underlying(DenseFormat::Bf16) == 1);
static_assert(std::to_underlying(model::KvFormat::Bf16) == 0 && std::to_underlying(model::KvFormat::Fp8E4m3) == 1);

export enum class PleFormat : std::uint8_t { Bf16 = 0, Fp8E4m3 = 1 };
export enum class Card : std::uint8_t { Zero = 0, One = 1, Host = 2 };
export enum class TensorKind : std::uint8_t {
	NvFp4G16 = 0, Fp8E4m3Block128 = 1, Int8PerChan = 2, Bf16Mma = 3, Bf16Raw = 4, Fp32Raw = 5,
	LmHeadPlaneHi4 = 6, LmHeadPlaneMid4 = 7, LmHeadPlaneLo8 = 8, LmHeadMeta = 9, Fp8Raw = 10,
};

export struct TensorEntry {
	std::uint64_t name_hash;
	std::uint64_t offset;
	std::uint64_t bytes;
	TensorKind kind;
	std::uint32_t rows;
	std::uint32_t cols;
	[[nodiscard]] constexpr auto operator==(TensorEntry const&) const -> bool = default;
};

export struct ImageHeader {
	std::array<std::byte, 4> magic;
	std::uint32_t version;
	WeightTier tier;
	DenseFormat dense_format;
	Card card;
	model::KvFormat kv_format;
	PleFormat ple_format;
	std::uint32_t tensor_count;
	std::uint64_t payload_offset;
	std::uint64_t total_bytes;
	sha256::Digest content_digest;
	[[nodiscard]] constexpr auto operator==(ImageHeader const&) const -> bool = default;
};

export struct ImageManifest {
	ImageHeader header;
	std::vector<TensorEntry> entries;
	[[nodiscard]] auto operator==(ImageManifest const&) const -> bool = default;
};

export struct NamedPayload {
	std::string name;
	TensorKind kind;
	std::uint32_t rows;
	std::uint32_t cols;
	std::vector<std::byte> payload;
};

/** Ephemeral metadata view of one tensor for synchronous `"QW4I"` layout planning without copying payload bytes. */
export struct TensorMetaView {
	std::string_view name;
	TensorKind kind;
	std::uint32_t rows;
	std::uint32_t cols;
	std::uint64_t bytes;
};

template<class T> struct ExpectedError;
template<class E> struct ExpectedError<std::expected<void, E>> { using type = E; };

/** Positional byte sink accepting `sink.write(offset, bytes) -> core::Result<void, E>` (satisfied directly by `file_write::Output`). */
export template<class S>
concept WriteSink = requires(S& sink, std::uint64_t offset, std::span<std::byte const> bytes) {
	typename ExpectedError<decltype(sink.write(offset, bytes))>::type;
	requires core::Classified<typename ExpectedError<decltype(sink.write(offset, bytes))>::type>;
};

export template<WriteSink S>
using SinkError = ExpectedError<decltype(std::declval<S&>().write(std::uint64_t{}, std::span<std::byte const>{}))>::type;

[[nodiscard]] constexpr auto align_up_u64(std::uint64_t v, std::uint64_t a) -> std::uint64_t { return ((v + a - 1U) / a) * a; }

/** Encodes `(kv_format, ple_format)` into header byte 11: bits [1:0] = KV, bits [3:2] = PLE, upper 4 bits = 0. */
export [[nodiscard]] constexpr auto encode_header_flags(model::KvFormat kv, PleFormat ple) -> std::byte {
	return static_cast<std::byte>(std::uint32_t{std::to_underlying(kv)} | (std::uint32_t{std::to_underlying(ple)} << 2U));
}

/** Deterministic 64-bit hash of a canonical tensor name derived from the first 8 bytes of its SHA-256 digest. */
export [[nodiscard]] constexpr auto hash_tensor_name(std::string_view name) -> std::uint64_t {
	return core::read_le<std::uint64_t>(sha256::digest(name).bytes, 0);
}

/** Validates uniqueness and computes a planned `"QW4I"` manifest (128-byte-aligned offsets and `total_bytes`). */
export [[nodiscard]] auto plan_image_layout(WeightTier tier, DenseFormat dense_format, model::KvFormat kv_format, PleFormat ple_format,
                                            Card card, std::span<TensorMetaView const> metas) -> core::Result<ImageManifest, BakeError> {
	auto seen = std::unordered_set<std::uint64_t>{};
	seen.reserve(metas.size());
	auto entries = std::vector<TensorEntry>{};
	entries.reserve(metas.size());
	auto const payload_start = align_up_u64(header_bytes + (std::uint64_t{metas.size()} * directory_entry_bytes), tensor_alignment);
	auto cursor = payload_start;
	for (auto const& m : metas) {
		auto const name_hash = hash_tensor_name(m.name);
		if (!seen.insert(name_hash).second) { return refuse(Failure::DuplicateTensor); }
		cursor = align_up_u64(cursor, tensor_alignment);
		entries.push_back({.name_hash = name_hash, .offset = cursor, .bytes = m.bytes, .kind = m.kind, .rows = m.rows, .cols = m.cols});
		cursor += m.bytes;
	}
	return ImageManifest{
	    .header = {.magic = image_magic, .version = image_version, .tier = tier, .dense_format = dense_format, .card = card,
	               .kv_format = kv_format, .ple_format = ple_format, .tensor_count = core::narrow<std::uint32_t>(entries.size()),
	               .payload_offset = payload_start, .total_bytes = align_up_u64(cursor, tensor_alignment), .content_digest = {}},
	    .entries = std::move(entries),
	};
}

/** Convenience `plan_image_layout` overload for already-materialized `NamedPayload` buffers. */
export [[nodiscard]] auto plan_image_layout(WeightTier tier, DenseFormat dense_format, model::KvFormat kv_format, PleFormat ple_format,
                                            Card card, std::span<NamedPayload const> payloads) -> core::Result<ImageManifest, BakeError> {
	auto metas = std::vector<TensorMetaView>{};
	metas.reserve(payloads.size());
	for (auto const& p : payloads) {
		metas.push_back({.name = p.name, .kind = p.kind, .rows = p.rows, .cols = p.cols, .bytes = core::narrow<std::uint64_t>(p.payload.size())});
	}
	return plan_image_layout(tier, dense_format, kv_format, ple_format, card, metas);
}

/** Ephemeral synchronous chunk writer passed to tensor emitters by `write_image_to`; hashes and writes in lockstep. */
export template<WriteSink S>
class ChunkWriter {
public:
	ChunkWriter(S& sink, sha256::Hasher& hasher, std::uint64_t& cursor, std::uint64_t end_offset)
	    : sink_{sink}, hasher_{hasher}, cursor_{cursor}, end_offset_{end_offset} {}
	ChunkWriter(ChunkWriter const&) = delete;
	auto operator=(ChunkWriter const&) -> ChunkWriter& = delete;
	ChunkWriter(ChunkWriter&&) = delete;
	auto operator=(ChunkWriter&&) -> ChunkWriter& = delete;
	~ChunkWriter() = default;

	[[nodiscard]] auto write(std::span<std::byte const> bytes) -> core::Result<void, SinkError<S>> {
		if (bytes.empty()) { return {}; }
		core::invariant(bytes.size() <= end_offset_ - cursor_);
		hasher_.update(bytes);
		if (auto const ok = sink_.write(cursor_, bytes); !ok) { return std::unexpected(ok.error()); }
		cursor_ += core::narrow<std::uint64_t>(bytes.size());
		return {};
	}

private:
	S& sink_;
	sha256::Hasher& hasher_;
	std::uint64_t& cursor_;
	std::uint64_t end_offset_;
};

/**
 * Streams a complete `"QW4I"` v3 image into `sink`, invoking `emit_tensor(index, chunk_writer)` once per directory
 * entry, computing the SHA-256 content digest in one pass, and writing the finalized 64-byte header at offset 0.
 */
export template<WriteSink S, class EmitFn>
    requires requires(EmitFn& emit, std::size_t idx, ChunkWriter<S>& chunk) {
	    { emit(idx, chunk) } -> std::same_as<core::Result<void, SinkError<S>>>;
    }
[[nodiscard]] auto write_image_to(S& sink, ImageManifest const& layout, EmitFn emit_tensor)
    -> core::Result<ImageHeader, SinkError<S>> {
	auto const& h = layout.header;
	auto header = std::array<std::byte, header_bytes>{};
	std::ranges::copy(h.magic, header.begin());
	core::write_le<std::uint32_t>(header, 4, h.version);
	header[8] = static_cast<std::byte>(std::to_underlying(h.tier));
	header[9] = static_cast<std::byte>(std::to_underlying(h.dense_format));
	header[10] = static_cast<std::byte>(std::to_underlying(h.card));
	header[11] = encode_header_flags(h.kv_format, h.ple_format);
	core::write_le<std::uint32_t>(header, 12, h.tensor_count);
	core::write_le<std::uint64_t>(header, 16, h.payload_offset);
	core::write_le<std::uint64_t>(header, 24, h.total_bytes);

	auto dir = std::vector<std::byte>{};
	dir.reserve(layout.entries.size() * directory_entry_bytes);
	for (auto const& e : layout.entries) {
		core::append_le<std::uint64_t>(dir, e.name_hash);
		core::append_le<std::uint64_t>(dir, e.offset);
		core::append_le<std::uint64_t>(dir, e.bytes);
		core::append_le<std::uint32_t>(dir, e.rows);
		core::append_le<std::uint32_t>(dir, e.cols);
		dir.push_back(static_cast<std::byte>(std::to_underlying(e.kind)));
		dir.insert(dir.end(), 3, std::byte{0});
	}
	auto hasher = sha256::Hasher{};
	hasher.update(std::span{header}.first(32));
	hasher.update(dir);
	if (!dir.empty()) {
		if (auto const ok = sink.write(header_bytes, dir); !ok) { return std::unexpected(ok.error()); }
	}
	auto cursor = std::uint64_t{header_bytes} + core::narrow<std::uint64_t>(dir.size());
	auto constexpr zero_pad = std::array<std::byte, tensor_alignment>{};
	auto const write_zeros = [&](std::uint64_t target) -> core::Result<void, SinkError<S>> {
		core::invariant(target >= cursor);
		while (cursor < target) {
			auto const slice = std::span{zero_pad}.first(core::narrow<std::size_t>(std::min<std::uint64_t>(target - cursor, zero_pad.size())));
			hasher.update(slice);
			if (auto const ok = sink.write(cursor, slice); !ok) { return std::unexpected(ok.error()); }
			cursor += slice.size();
		}
		return {};
	};
	for (auto idx = std::size_t{0}; idx < layout.entries.size(); ++idx) {
		auto const& e = layout.entries.at(idx);
		if (auto const ok = write_zeros(e.offset); !ok) { return std::unexpected(ok.error()); }
		auto const end_off = e.offset + e.bytes;
		{
			auto chunk = ChunkWriter<S>{sink, hasher, cursor, end_off};
			if (auto const ok = emit_tensor(idx, chunk); !ok) { return std::unexpected(ok.error()); }
		}
		core::invariant(cursor == end_off);
	}
	if (auto const ok = write_zeros(h.total_bytes); !ok) { return std::unexpected(ok.error()); }
	auto finalized = h;
	finalized.content_digest = std::move(hasher).finish();
	std::ranges::copy(finalized.content_digest.bytes, std::span{header}.subspan(32).begin());
	if (auto const ok = sink.write(0, header); !ok) { return std::unexpected(ok.error()); }
	return finalized;
}

/** Streams materialized `payloads` directly into any `WriteSink` using a planned `ImageManifest`. */
export template<WriteSink S>
[[nodiscard]] auto encode_image_to(S& sink, ImageManifest const& layout, std::span<NamedPayload const> payloads)
    -> core::Result<ImageHeader, SinkError<S>> {
	core::invariant(payloads.size() == layout.entries.size());
	return write_image_to(sink, layout, [payloads](std::size_t idx, ChunkWriter<S>& chunk) { return chunk.write(payloads[idx].payload); });
}

struct VectorSink {
	std::vector<std::byte> bytes;
	[[nodiscard]] auto write(std::uint64_t offset, std::span<std::byte const> data) -> core::Result<void, BakeError> {
		auto const pos = core::narrow<std::size_t>(offset);
		core::invariant(pos <= bytes.size() && data.size() <= bytes.size() - pos);
		std::ranges::copy(data, bytes.begin() + core::narrow<std::ptrdiff_t>(pos));
		return {};
	}
};

/** Serializes `payloads` into an in-memory self-verifying `"QW4I"` image through the single streaming encoder. */
export [[nodiscard]] auto encode_image(WeightTier tier, DenseFormat dense_format, model::KvFormat kv_format, PleFormat ple_format,
                                       Card card, std::span<NamedPayload const> payloads)
    -> core::Result<std::vector<std::byte>, BakeError> {
	auto const layout = plan_image_layout(tier, dense_format, kv_format, ple_format, card, payloads);
	if (!layout) { return std::unexpected(layout.error()); }
	auto sink = VectorSink{.bytes = std::vector<std::byte>(core::narrow<std::size_t>(layout->header.total_bytes), std::byte{0})};
	auto const hdr = encode_image_to(sink, *layout, payloads);
	return hdr ? core::Result<std::vector<std::byte>, BakeError>{std::move(sink.bytes)} : std::unexpected(hdr.error());
}

/** Validates magic, version, enum encodings, 128-byte alignments, non-overlapping bounds, and SHA-256 digest. */
export [[nodiscard]] auto decode_image_manifest(std::span<std::byte const> image) -> core::Result<ImageManifest, BakeError> {
	if (image.size() < header_bytes) { return refuse(Failure::TruncatedImage); }
	if (!std::ranges::equal(image.first(4), image_magic)) { return refuse(Failure::BadMagic); }
	auto const version = core::read_le<std::uint32_t>(image, 4);
	if (version != image_version) { return refuse(Failure::UnsupportedVersion); }
	auto const tier = core::decode_enum<WeightTier, WeightTier::TierB_OfficialFp8>(std::to_integer<std::uint8_t>(image[8]));
	auto const dense = core::decode_enum<DenseFormat, DenseFormat::Bf16>(std::to_integer<std::uint8_t>(image[9]));
	auto const card = core::decode_enum<Card, Card::Host>(std::to_integer<std::uint8_t>(image[10]));
	auto const flags = std::to_integer<std::uint32_t>(image[11]);
	auto const kv = core::decode_enum<model::KvFormat, model::KvFormat::Fp8E4m3>(core::narrow<std::uint8_t>(flags & 0x3U));
	auto const ple = core::decode_enum<PleFormat, PleFormat::Fp8E4m3>(core::narrow<std::uint8_t>((flags >> 2U) & 0x3U));
	if (!tier || !dense || !card || !kv || !ple || (flags >> 4U) != 0) { return refuse(Failure::CorruptHeader); }
	auto const count = core::read_le<std::uint32_t>(image, 12);
	auto const payload_off = core::read_le<std::uint64_t>(image, 16);
	auto const total = core::read_le<std::uint64_t>(image, 24);
	if (total != image.size()) { return refuse(Failure::TruncatedImage); }
	if (payload_off % tensor_alignment != 0 || payload_off > total) { return refuse(Failure::MisalignedEntry); }
	if (header_bytes + (std::uint64_t{count} * directory_entry_bytes) > payload_off) { return refuse(Failure::CorruptHeader); }
	auto stored_digest = sha256::Digest{};
	std::ranges::copy(image.subspan(32, sha256::digest_bytes), stored_digest.bytes.begin());
	auto hasher = sha256::Hasher{};
	hasher.update(image.first(32));
	hasher.update(image.subspan(header_bytes));
	if (stored_digest != std::move(hasher).finish()) { return refuse(Failure::DigestMismatch); }
	auto entries = std::vector<TensorEntry>{};
	entries.reserve(count);
	auto seen = std::unordered_set<std::uint64_t>{};
	seen.reserve(count);
	auto ranges = std::vector<std::pair<std::uint64_t, std::uint64_t>>{};
	ranges.reserve(count);
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const b = header_bytes + (i * directory_entry_bytes);
		auto const hash = core::read_le<std::uint64_t>(image, b);
		auto const off = core::read_le<std::uint64_t>(image, b + 8);
		auto const bytes = core::read_le<std::uint64_t>(image, b + 16);
		auto const kind = core::decode_enum<TensorKind, TensorKind::Fp8Raw>(std::to_integer<std::uint8_t>(image[b + 32]));
		if (!kind || image[b + 33] != std::byte{0} || image[b + 34] != std::byte{0} || image[b + 35] != std::byte{0}) {
			return refuse(Failure::CorruptHeader);
		}
		if (!seen.insert(hash).second) { return refuse(Failure::DuplicateTensor); }
		if (off < payload_off || off % tensor_alignment != 0) { return refuse(Failure::MisalignedEntry); }
		if (off > total || bytes > total - off) { return refuse(Failure::OutOfBoundsEntry); }
		entries.push_back({.name_hash = hash, .offset = off, .bytes = bytes, .kind = *kind,
		                   .rows = core::read_le<std::uint32_t>(image, b + 24), .cols = core::read_le<std::uint32_t>(image, b + 28)});
		ranges.emplace_back(off, off + bytes);
	}
	std::ranges::sort(ranges);
	for (auto i = std::size_t{1}; i < ranges.size(); ++i) {
		if (ranges.at(i).first < ranges.at(i - 1).second) { return refuse(Failure::OverlappingEntries); }
	}
	return ImageManifest{
	    .header = {.magic = image_magic, .version = version, .tier = *tier, .dense_format = *dense, .card = *card, .kv_format = *kv,
	               .ple_format = *ple, .tensor_count = count, .payload_offset = payload_off, .total_bytes = total, .content_digest = stored_digest},
	    .entries = std::move(entries),
	};
}

/** Borrows the verified payload byte slice of `entry` inside `image`. */
export [[nodiscard]] auto tensor_bytes(std::span<std::byte const> image, TensorEntry const& entry)
    -> core::Result<std::span<std::byte const>, BakeError> {
	if (entry.offset % tensor_alignment != 0) { return refuse(Failure::MisalignedEntry); }
	if (entry.offset > image.size() || entry.bytes > image.size() - entry.offset) { return refuse(Failure::OutOfBoundsEntry); }
	return image.subspan(core::narrow<std::size_t>(entry.offset), core::narrow<std::size_t>(entry.bytes));
}

}
