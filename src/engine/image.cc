// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:image;

import std;
import engine.bake;
import engine.core;
import engine.driver;
import engine.file;
import engine.model;
import engine.sha256;
import :error;

namespace engine::engine {

/** Whether the RadixArk DFlash2 5-layer speculative drafter is included in the active profile/image. */
export enum class Dflash2Mode : std::uint8_t {
	Included,
	Omitted,
};

export using Header = bake::ImageHeader;
export using DirectoryEntry = bake::TensorEntry;

/** Half-open byte range `[offset, offset + bytes)` inside a mapped `"QW4I"` weight image. */
export struct ByteRange {
	std::uint64_t offset;
	std::uint64_t bytes;

	[[nodiscard]] constexpr auto end() const -> std::uint64_t {
		return offset + bytes;
	}

	[[nodiscard]] constexpr auto empty() const -> bool {
		return bytes == 0;
	}

	[[nodiscard]] constexpr auto operator==(ByteRange const&) const -> bool = default;
};

/** Exact compile-time precision and drafter profile required by a runtime instance. */
export struct ExpectedProfile {
	model::WeightTier weight_tier;
	model::DenseFormat dense_format;
	model::KvFormat kv_format;
	model::MtpMode mtp;
	Dflash2Mode dflash2;

	[[nodiscard]] constexpr auto operator==(ExpectedProfile const&) const -> bool = default;
};

/** Converts bake image enums to model description enums with exhaustive switch checks. */
export [[nodiscard]] constexpr auto to_model_tier(bake::WeightTier tier) -> model::WeightTier {
	switch (tier) {
	case bake::WeightTier::TierA_NvFp4:
		return model::WeightTier::TierA_NvFp4;
	case bake::WeightTier::TierB_OfficialFp8:
		return model::WeightTier::TierB_OfficialFp8;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto to_model_dense(bake::DenseFormat format) -> model::DenseFormat {
	switch (format) {
	case bake::DenseFormat::Int8PerChan:
		return model::DenseFormat::Int8PerChan;
	case bake::DenseFormat::Bf16:
		return model::DenseFormat::Bf16;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto to_model_card(bake::Card card) -> model::Card {
	switch (card) {
	case bake::Card::Zero:
		return model::Card::Zero;
	case bake::Card::One:
		return model::Card::One;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto tier_name(model::WeightTier tier) -> std::string_view {
	switch (tier) {
	case model::WeightTier::TierA_NvFp4:
		return "TierA_NvFp4";
	case model::WeightTier::TierB_OfficialFp8:
		return "TierB_OfficialFp8";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto dense_name(model::DenseFormat format) -> std::string_view {
	switch (format) {
	case model::DenseFormat::Int8PerChan:
		return "Int8PerChan";
	case model::DenseFormat::Bf16:
		return "Bf16";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto kv_format_name(model::KvFormat format) -> std::string_view {
	switch (format) {
	case model::KvFormat::Bf16:
		return "Bf16";
	case model::KvFormat::Fp8E4m3:
		return "Fp8E4m3";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto mtp_mode_name(model::MtpMode mode) -> std::string_view {
	switch (mode) {
	case model::MtpMode::Included:
		return "Included";
	case model::MtpMode::Omitted:
		return "Omitted";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto dflash2_mode_name(Dflash2Mode mode) -> std::string_view {
	switch (mode) {
	case Dflash2Mode::Included:
		return "Included";
	case Dflash2Mode::Omitted:
		return "Omitted";
	}
	std::unreachable();
}

// Compile-time per-card VRAM budget table across every supported (WeightTier, DenseFormat, KvFormat, MtpMode) tuple.
inline constexpr model::VramBudget budget_tier_a_i8_bf16_mtp = model::tier_a_budget;
inline constexpr model::VramBudget budget_tier_a_i8_bf16_nomtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierA_NvFp4,
    .dense_format = model::DenseFormat::Int8PerChan,
    .kv_format = model::KvFormat::Bf16,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Omitted,
    .slot_count = model::slots,
});
inline constexpr model::VramBudget budget_tier_a_bf16_bf16_mtp = model::tier_a_bf16_dense_budget;
inline constexpr model::VramBudget budget_tier_a_bf16_bf16_nomtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierA_NvFp4,
    .dense_format = model::DenseFormat::Bf16,
    .kv_format = model::KvFormat::Bf16,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Omitted,
    .slot_count = model::slots,
});
inline constexpr model::VramBudget budget_tier_b_i8_bf16_mtp = model::tier_b_bf16_kv_budget;
inline constexpr model::VramBudget budget_tier_b_i8_bf16_nomtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierB_OfficialFp8,
    .dense_format = model::DenseFormat::Int8PerChan,
    .kv_format = model::KvFormat::Bf16,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Omitted,
    .slot_count = model::slots,
});
inline constexpr model::VramBudget budget_tier_b_i8_fp8_mtp = model::tier_b_fp8_kv_budget;
inline constexpr model::VramBudget budget_tier_b_i8_fp8_nomtp = model::tier_b_no_mtp_budget;
inline constexpr model::VramBudget budget_tier_b_bf16_bf16_mtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierB_OfficialFp8,
    .dense_format = model::DenseFormat::Bf16,
    .kv_format = model::KvFormat::Bf16,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Included,
    .slot_count = model::slots,
});
inline constexpr model::VramBudget budget_tier_b_bf16_bf16_nomtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierB_OfficialFp8,
    .dense_format = model::DenseFormat::Bf16,
    .kv_format = model::KvFormat::Bf16,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Omitted,
    .slot_count = model::slots,
});
inline constexpr model::VramBudget budget_tier_b_bf16_fp8_mtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierB_OfficialFp8,
    .dense_format = model::DenseFormat::Bf16,
    .kv_format = model::KvFormat::Fp8E4m3,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Included,
    .slot_count = model::slots,
});
inline constexpr model::VramBudget budget_tier_b_bf16_fp8_nomtp = model::vram_budget(model::VramConfig{
    .weight_tier = model::WeightTier::TierB_OfficialFp8,
    .dense_format = model::DenseFormat::Bf16,
    .kv_format = model::KvFormat::Fp8E4m3,
    .gdn_state_format = model::GdnStateFormat::Fp32,
    .mtp = model::MtpMode::Omitted,
    .slot_count = model::slots,
});

/**
 * Compile-time per-card VRAM budget for `profile`, or `std::nullopt` when the tier/KV pair has no compiled kernel
 * (`TierA_NvFp4` strictly pairs with lossless `KvFormat::Bf16`).
 */
export [[nodiscard]] constexpr auto budget_for(ExpectedProfile profile) -> std::optional<model::VramBudget> {
	auto const with_mtp = profile.mtp == model::MtpMode::Included;
	switch (profile.weight_tier) {
	case model::WeightTier::TierA_NvFp4:
		// Tier A has only `hadal_mega_step_tier_a_bf16kv`; FP8 KV is unserved on Tier A.
		if (profile.kv_format != model::KvFormat::Bf16) {
			return std::nullopt;
		}
		switch (profile.dense_format) {
		case model::DenseFormat::Int8PerChan:
			return with_mtp ? budget_tier_a_i8_bf16_mtp : budget_tier_a_i8_bf16_nomtp;
		case model::DenseFormat::Bf16:
			return with_mtp ? budget_tier_a_bf16_bf16_mtp : budget_tier_a_bf16_bf16_nomtp;
		}
		std::unreachable();
	case model::WeightTier::TierB_OfficialFp8:
		switch (profile.dense_format) {
		case model::DenseFormat::Int8PerChan:
			switch (profile.kv_format) {
			case model::KvFormat::Bf16:
				return with_mtp ? budget_tier_b_i8_bf16_mtp : budget_tier_b_i8_bf16_nomtp;
			case model::KvFormat::Fp8E4m3:
				return with_mtp ? budget_tier_b_i8_fp8_mtp : budget_tier_b_i8_fp8_nomtp;
			}
			std::unreachable();
		case model::DenseFormat::Bf16:
			switch (profile.kv_format) {
			case model::KvFormat::Bf16:
				return with_mtp ? budget_tier_b_bf16_bf16_mtp : budget_tier_b_bf16_bf16_nomtp;
			case model::KvFormat::Fp8E4m3:
				return with_mtp ? budget_tier_b_bf16_fp8_mtp : budget_tier_b_bf16_fp8_nomtp;
			}
			std::unreachable();
		}
		std::unreachable();
	}
	std::unreachable();
}

static_assert(budget_for(ExpectedProfile{.weight_tier = model::WeightTier::TierA_NvFp4,
                                         .dense_format = model::DenseFormat::Int8PerChan,
                                         .kv_format = model::KvFormat::Bf16,
                                         .mtp = model::MtpMode::Included,
                                         .dflash2 = Dflash2Mode::Included})
                  .has_value());
static_assert(!budget_for(ExpectedProfile{.weight_tier = model::WeightTier::TierA_NvFp4,
                                          .dense_format = model::DenseFormat::Int8PerChan,
                                          .kv_format = model::KvFormat::Fp8E4m3,
                                          .mtp = model::MtpMode::Included,
                                          .dflash2 = Dflash2Mode::Included})
                   .has_value(),
              "Tier A refuses FP8 KV at compile time");

/** Total VMM slab bytes allocated per card (weights + slot_state + kv_pool + workspace), excluding driver reserve. */
export [[nodiscard]] constexpr auto vmm_slab_bytes(model::VramBudget const& budget) -> model::Count {
	auto const weights = budget.routed_experts + budget.dense_body + budget.lm_head + budget.dflash2 + budget.slot_state;
	auto const kv_pool = model::allocated(budget.pool_blocks * budget.kv_block_bytes);
	return weights + kv_pool + budget.workspace;
}

static_assert(vmm_slab_bytes(budget_tier_a_i8_bf16_mtp) + model::driver_reserve_bytes <= model::card_memory_bytes);
static_assert(vmm_slab_bytes(budget_tier_b_i8_fp8_mtp) + model::driver_reserve_bytes <= model::card_memory_bytes);
static_assert(vmm_slab_bytes(budget_tier_b_i8_bf16_mtp) + model::driver_reserve_bytes <= model::card_memory_bytes);

/** Verified read-only summary of a `"QW4I"` file returned by `BakedImage::inspect`. */
export struct ImageSummary {
	Header header;
	model::WeightTier weight_tier;
	model::DenseFormat dense_format;
	model::KvFormat default_kv_format;
	model::Card card;
	model::MtpMode mtp;
	Dflash2Mode dflash2;
	std::size_t tensor_count;
	std::uint64_t file_bytes;
	std::array<ByteRange, model::cards> card_shards;
	std::optional<ByteRange> ple_table;
	std::optional<ByteRange> embed_tokens;
	sha256::Digest content_digest;

	[[nodiscard]] auto operator==(ImageSummary const&) const -> bool = default;
};

struct ParsedLayout {
	model::MtpMode mtp;
	Dflash2Mode dflash2;
	std::array<ByteRange, model::cards> card_shards;
	std::optional<ByteRange> ple_table;
	std::optional<ByteRange> embed_tokens;
};

[[nodiscard]] auto analyze_entries(Header const& header, std::span<DirectoryEntry const> entries) -> ParsedLayout {
	auto const ple_hash = bake::hash_tensor_name("model.layers.1.ple.embed.weight");
	auto const embed_hash = bake::hash_tensor_name("model.embed_tokens.weight");
	auto const mtp_fc_hash = bake::hash_tensor_name("mtp.fc.weight");
	auto const mtp_attn_hash = bake::hash_tensor_name("mtp.layers.0.self_attn.q_proj.weight");
	auto const df2_fc_hash = bake::hash_tensor_name("dflash.fc.weight");
	auto const df2_attn_hash = bake::hash_tensor_name("dflash.layers.0.self_attn.q_proj.weight");

	auto has_mtp = false;
	auto has_df2 = false;
	auto ple_table = std::optional<ByteRange>{};
	auto embed_tokens = std::optional<ByteRange>{};
	auto device_min = std::optional<std::uint64_t>{};
	auto device_max = std::uint64_t{0};

	for (auto const& entry : entries) {
		if (entry.name_hash == ple_hash) {
			ple_table = ByteRange{.offset = entry.offset, .bytes = entry.bytes};
			continue;
		}
		if (entry.name_hash == embed_hash) {
			embed_tokens = ByteRange{.offset = entry.offset, .bytes = entry.bytes};
			continue;
		}
		if (entry.name_hash == mtp_fc_hash || entry.name_hash == mtp_attn_hash) {
			has_mtp = true;
		}
		if (entry.name_hash == df2_fc_hash || entry.name_hash == df2_attn_hash) {
			has_df2 = true;
		}
		if (!device_min || entry.offset < *device_min) {
			device_min = entry.offset;
		}
		device_max = std::max(device_max, entry.offset + entry.bytes);
	}

	auto shards = std::array<ByteRange, model::cards>{
	    ByteRange{.offset = 0, .bytes = 0},
	    ByteRange{.offset = 0, .bytes = 0},
	};
	if (device_min && device_max >= *device_min) {
		auto const card_index = std::size_t{std::to_underlying(to_model_card(header.card))};
		shards[card_index] = ByteRange{.offset = *device_min, .bytes = device_max - *device_min};
	}

	return ParsedLayout{
	    .mtp = has_mtp ? model::MtpMode::Included : model::MtpMode::Omitted,
	    .dflash2 = has_df2 ? Dflash2Mode::Included : Dflash2Mode::Omitted,
	    .card_shards = shards,
	    .ple_table = ple_table,
	    .embed_tokens = embed_tokens,
	};
}

/**
 * RAII owner of a mapped, SHA-256-verified `"QW4I"` baked Qwen4-35B-A3B weight image. Satisfies `driver::HostBytes`
 * so the runtime can pin and DMA shards directly without copying.
 */
export class BakedImage {
public:
	/** Maps, verifies, and matches a `"QW4I"` file against `expected`, failing closed on any defect or mismatch. */
	[[nodiscard]] static auto open(std::string_view path, ExpectedProfile expected) -> core::Result<BakedImage, EngineError> {
		if (!budget_for(expected).has_value()) {
			return refuse(EngineFault::TierMismatch,
			              std::format("unsupported precision combination ({}, {}, {})", tier_name(expected.weight_tier),
			                          dense_name(expected.dense_format), kv_format_name(expected.kv_format)));
		}
		auto mapping = file::Mapping::open(std::filesystem::path{path});
		if (!mapping) {
			return std::unexpected(from_file_error(path, mapping.error()));
		}
		auto manifest = bake::decode_image_manifest(mapping->bytes());
		if (!manifest) {
			return std::unexpected(from_bake_error(path, manifest.error()));
		}
		if (manifest->entries.empty()) {
			return refuse(EngineFault::ImageInvalid, std::format("QW4I image '{}' contains zero tensor entries", path));
		}

		auto const actual_tier = to_model_tier(manifest->header.tier);
		auto const actual_dense = to_model_dense(manifest->header.dense_format);
		if (actual_tier != expected.weight_tier) {
			return refuse(EngineFault::TierMismatch,
			              std::format("image '{}' has weight tier {}, expected {}", path, tier_name(actual_tier),
			                          tier_name(expected.weight_tier)));
		}
		if (actual_dense != expected.dense_format) {
			return refuse(EngineFault::TierMismatch,
			              std::format("image '{}' has dense format {}, expected {}", path, dense_name(actual_dense),
			                          dense_name(expected.dense_format)));
		}

		auto const layout = analyze_entries(manifest->header, manifest->entries);
		if (expected.mtp == model::MtpMode::Included && layout.mtp != model::MtpMode::Included) {
			return refuse(EngineFault::TierMismatch, std::format("image '{}' omits Native MTP weights required by profile", path));
		}
		if (expected.dflash2 == Dflash2Mode::Included && layout.dflash2 != Dflash2Mode::Included) {
			return refuse(EngineFault::TierMismatch, std::format("image '{}' omits DFlash2 weights required by profile", path));
		}

		auto const total_size = std::uint64_t{mapping->bytes().size()};
		for (auto const& shard : layout.card_shards) {
			if (shard.end() > total_size) {
				return refuse(EngineFault::ImageInvalid, std::format("image '{}' shard range exceeds file size", path));
			}
		}

		return BakedImage{std::move(*mapping), manifest->header, std::move(manifest->entries), expected, layout};
	}

	/** Verifies a `"QW4I"` file locally without requiring a target runtime profile (used by `hadal inspect`). */
	[[nodiscard]] static auto inspect(std::string_view path) -> core::Result<ImageSummary, EngineError> {
		auto mapping = file::Mapping::open(std::filesystem::path{path});
		if (!mapping) {
			return std::unexpected(from_file_error(path, mapping.error()));
		}
		auto manifest = bake::decode_image_manifest(mapping->bytes());
		if (!manifest) {
			return std::unexpected(from_bake_error(path, manifest.error()));
		}
		auto const tier = to_model_tier(manifest->header.tier);
		auto const dense = to_model_dense(manifest->header.dense_format);
		auto const default_kv = tier == model::WeightTier::TierA_NvFp4 ? model::KvFormat::Bf16 : model::KvFormat::Fp8E4m3;
		auto const layout = analyze_entries(manifest->header, manifest->entries);
		return ImageSummary{
		    .header = manifest->header,
		    .weight_tier = tier,
		    .dense_format = dense,
		    .default_kv_format = default_kv,
		    .card = to_model_card(manifest->header.card),
		    .mtp = layout.mtp,
		    .dflash2 = layout.dflash2,
		    .tensor_count = manifest->entries.size(),
		    .file_bytes = mapping->bytes().size(),
		    .card_shards = layout.card_shards,
		    .ple_table = layout.ple_table,
		    .embed_tokens = layout.embed_tokens,
		    .content_digest = manifest->header.content_digest,
		};
	}

	BakedImage(BakedImage const&) = delete;
	auto operator=(BakedImage const&) -> BakedImage& = delete;
	BakedImage(BakedImage&&) noexcept = default;
	auto operator=(BakedImage&&) noexcept -> BakedImage& = default;
	~BakedImage() = default;

	/** Whole mapped file bytes (`driver::HostBytes`). */
	[[nodiscard]] auto bytes() const -> std::span<std::byte const> {
		return mapping_.bytes();
	}

	[[nodiscard]] auto header() const -> Header const& {
		return header_;
	}

	[[nodiscard]] auto entries() const -> std::span<DirectoryEntry const> {
		return entries_;
	}

	[[nodiscard]] auto profile() const -> ExpectedProfile {
		return profile_;
	}

	[[nodiscard]] auto weight_tier() const -> model::WeightTier {
		return profile_.weight_tier;
	}

	[[nodiscard]] auto dense_format() const -> model::DenseFormat {
		return profile_.dense_format;
	}

	[[nodiscard]] auto kv_format() const -> model::KvFormat {
		return profile_.kv_format;
	}

	[[nodiscard]] auto mtp_mode() const -> model::MtpMode {
		return profile_.mtp;
	}

	[[nodiscard]] auto dflash2_mode() const -> Dflash2Mode {
		return profile_.dflash2;
	}

	[[nodiscard]] auto card_shard(model::Card card) const -> ByteRange {
		return card_shards_[std::size_t{std::to_underlying(card)}];
	}

	[[nodiscard]] auto ple_range() const -> std::optional<ByteRange> {
		return ple_table_;
	}

	[[nodiscard]] auto embed_range() const -> std::optional<ByteRange> {
		return embed_tokens_;
	}

	[[nodiscard]] auto ple_bytes() const -> std::span<std::byte const> {
		if (!ple_table_) {
			return {};
		}
		return mapping_.bytes().subspan(core::narrow<std::size_t>(ple_table_->offset), core::narrow<std::size_t>(ple_table_->bytes));
	}

	[[nodiscard]] auto find_tensor(std::string_view name) const -> std::optional<DirectoryEntry> {
		auto const hash = bake::hash_tensor_name(name);
		auto const found = std::ranges::find(entries_, hash, &DirectoryEntry::name_hash);
		if (found == entries_.end()) {
			return std::nullopt;
		}
		return *found;
	}

	[[nodiscard]] auto slice(DirectoryEntry const& entry) const -> std::span<std::byte const> {
		auto const bytes = bake::tensor_bytes(mapping_.bytes(), entry);
		core::invariant(bytes.has_value());
		return bytes.value();
	}

private:
	BakedImage(file::Mapping mapping, Header header, std::vector<DirectoryEntry> entries, ExpectedProfile profile, ParsedLayout layout)
	    : mapping_{std::move(mapping)},
	      header_{header},
	      entries_{std::move(entries)},
	      profile_{profile},
	      card_shards_{layout.card_shards},
	      ple_table_{layout.ple_table},
	      embed_tokens_{layout.embed_tokens} {}

	file::Mapping mapping_;
	Header header_;
	std::vector<DirectoryEntry> entries_;
	ExpectedProfile profile_;
	std::array<ByteRange, model::cards> card_shards_;
	std::optional<ByteRange> ple_table_;
	std::optional<ByteRange> embed_tokens_;
};

static_assert(driver::HostBytes<BakedImage>, "BakedImage satisfies driver::HostBytes for pinned DMA");

}
