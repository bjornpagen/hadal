// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:image;

import std;
import engine.bake;
import engine.core;
import engine.file;
import engine.model;
import engine.ple;
import engine.sha256;
import :error;

namespace engine::engine {

/** Whether the RadixArk DFlash2 5-layer speculative drafter is included in the active profile/bundle. */
export enum class Dflash2Mode : std::uint8_t {
	Included,
	Omitted,
};

export using Header = bake::ImageHeader;
export using DirectoryEntry = bake::TensorEntry;

/** Half-open byte range `[offset, offset + bytes)` inside a mapped `"QW4I"` file. */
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

/** Resolved filesystem paths for a 3-file `"QW4I"` v2 bundle (`<stem>.{card0,card1,host}.qw4i`). */
export struct BundlePaths {
	std::filesystem::path stem;
	std::filesystem::path card0;
	std::filesystem::path card1;
	std::filesystem::path host;

	[[nodiscard]] auto operator==(BundlePaths const&) const -> bool = default;
};

constexpr auto tier_names = core::EnumMap<model::WeightTier, 2>{{{
    {"TierA_NvFp4", model::WeightTier::TierA_NvFp4},
    {"TierB_OfficialFp8", model::WeightTier::TierB_OfficialFp8},
}}};
constexpr auto dense_names = core::EnumMap<model::DenseFormat, 2>{{{
    {"Int8PerChan", model::DenseFormat::Int8PerChan},
    {"Bf16", model::DenseFormat::Bf16},
}}};
constexpr auto kv_names = core::EnumMap<model::KvFormat, 2>{{{
    {"Bf16", model::KvFormat::Bf16},
    {"Fp8E4m3", model::KvFormat::Fp8E4m3},
}}};
constexpr auto ple_names = core::EnumMap<ple::PleFormat, 2>{{{
    {"Bf16", ple::PleFormat::Bf16},
    {"Fp8E4m3", ple::PleFormat::Fp8E4m3},
}}};
constexpr auto mtp_names = core::EnumMap<model::MtpMode, 2>{{{
    {"Included", model::MtpMode::Included},
    {"Omitted", model::MtpMode::Omitted},
}}};
constexpr auto df2_names = core::EnumMap<Dflash2Mode, 2>{{{
    {"Included", Dflash2Mode::Included},
    {"Omitted", Dflash2Mode::Omitted},
}}};

static_assert(tier_names.valid_unique() && dense_names.valid_unique() && kv_names.valid_unique() && ple_names.valid_unique() &&
              mtp_names.valid_unique() && df2_names.valid_unique());

export [[nodiscard]] constexpr auto to_ple_format(bake::PleFormat format) -> ple::PleFormat {
	switch (format) {
	case bake::PleFormat::Bf16:
		return ple::PleFormat::Bf16;
	case bake::PleFormat::Fp8E4m3:
		return ple::PleFormat::Fp8E4m3;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto to_model_card(bake::Card card) -> std::optional<model::Card> {
	switch (card) {
	case bake::Card::Zero:
		return model::Card::Zero;
	case bake::Card::One:
		return model::Card::One;
	case bake::Card::Host:
		return std::nullopt;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto tier_name(model::WeightTier tier) -> std::string_view {
	return tier_names.name(tier);
}

export [[nodiscard]] constexpr auto dense_name(model::DenseFormat format) -> std::string_view {
	return dense_names.name(format);
}

export [[nodiscard]] constexpr auto kv_format_name(model::KvFormat format) -> std::string_view {
	return kv_names.name(format);
}

export [[nodiscard]] constexpr auto ple_format_name(ple::PleFormat format) -> std::string_view {
	return ple_names.name(format);
}

export [[nodiscard]] constexpr auto mtp_mode_name(model::MtpMode mode) -> std::string_view {
	return mtp_names.name(mode);
}

export [[nodiscard]] constexpr auto dflash2_mode_name(Dflash2Mode mode) -> std::string_view {
	return df2_names.name(mode);
}

[[nodiscard]] consteval auto make_budget_table() -> std::array<std::optional<model::VramBudget>, 16> {
	auto table = std::array<std::optional<model::VramBudget>, 16>{};
	for (auto const t : {model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8}) {
		for (auto const d : {model::DenseFormat::Int8PerChan, model::DenseFormat::Bf16}) {
			for (auto const k : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
				for (auto const m : {model::MtpMode::Included, model::MtpMode::Omitted}) {
					auto const idx = (std::size_t{std::to_underlying(t)} << 3U) | (std::size_t{std::to_underlying(d)} << 2U) |
					                 (std::size_t{std::to_underlying(k)} << 1U) | std::size_t{std::to_underlying(m)};
					// Tier A has no compiled FP8 KV megakernel; refuse at compile time and boundary.
					if (t == model::WeightTier::TierA_NvFp4 && k != model::KvFormat::Bf16) {
						continue;
					}
					table.at(idx) = model::vram_budget(model::VramConfig{
					    .weight_tier = t,
					    .dense_format = d,
					    .kv_format = k,
					    .gdn_state_format = model::GdnStateFormat::Fp32,
					    .mtp = m,
					    .slot_count = model::slots,
					});
				}
			}
		}
	}
	return table;
}

inline constexpr auto budget_table = make_budget_table();

/** Compile-time per-card VRAM budget for `profile`, or `std::nullopt` when `(tier, kv)` has no compiled kernel. */
export [[nodiscard]] constexpr auto budget_for(ExpectedProfile profile) -> std::optional<model::VramBudget> {
	auto const idx = (std::size_t{std::to_underlying(profile.weight_tier)} << 3U) |
	                 (std::size_t{std::to_underlying(profile.dense_format)} << 2U) |
	                 (std::size_t{std::to_underlying(profile.kv_format)} << 1U) |
	                 std::size_t{std::to_underlying(profile.mtp)};
	return budget_table.at(idx);
}

/** Per-card weights VMM slab size (routed experts + dense body + lm_head + DFlash2, excluding slot state). */
export [[nodiscard]] constexpr auto weights_vmm_bytes(model::VramBudget const& budget) -> model::Count {
	return budget.routed_experts + budget.dense_body + budget.lm_head + budget.dflash2;
}

/** Total VMM slab bytes allocated per card (weights + slot_state + kv_pool + workspace), excluding driver reserve. */
export [[nodiscard]] constexpr auto vmm_slab_bytes(model::VramBudget const& budget) -> model::Count {
	return weights_vmm_bytes(budget) + budget.slot_state + model::allocated(budget.pool_blocks * budget.kv_block_bytes) +
	       budget.workspace;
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
                   .has_value());
static_assert(vmm_slab_bytes(model::tier_a_budget) + model::driver_reserve_bytes <= model::card_memory_bytes);
static_assert(vmm_slab_bytes(model::tier_b_fp8_kv_budget) + model::driver_reserve_bytes <= model::card_memory_bytes);
static_assert(vmm_slab_bytes(model::tier_b_bf16_kv_budget) + model::driver_reserve_bytes <= model::card_memory_bytes);

/** Derives `<stem>.{card0,card1,host}.qw4i` from `<stem>`, `<stem>.qw4i`, or any of the three sibling filenames. */
export [[nodiscard]] auto resolve_bundle_paths(std::string_view input) -> core::Result<BundlePaths, EngineError> {
	if (input.empty()) {
		return refuse(EngineFault::ImageInvalid, "bundle path must be non-empty");
	}
	auto stem = input;
	for (auto const suffix : std::array<std::string_view, 4>{".card0.qw4i", ".card1.qw4i", ".host.qw4i", ".qw4i"}) {
		if (stem.ends_with(suffix)) {
			stem.remove_suffix(suffix.size());
			break;
		}
	}
	if (stem.empty() || stem.ends_with('/')) {
		return refuse(EngineFault::ImageInvalid, std::format("bundle path '{}' has empty stem", input));
	}
	return BundlePaths{
	    .stem = std::filesystem::path{stem},
	    .card0 = std::filesystem::path{std::format("{}.card0.qw4i", stem)},
	    .card1 = std::filesystem::path{std::format("{}.card1.qw4i", stem)},
	    .host = std::filesystem::path{std::format("{}.host.qw4i", stem)},
	};
}

/** Verified metadata summary of one `"QW4I"` file (`card0`, `card1`, or `host`). */
export struct FileSummary {
	std::filesystem::path path;
	Header header;
	std::size_t tensor_count;
	std::uint64_t file_bytes;
	std::uint64_t payload_bytes;
	sha256::Digest content_digest;

	[[nodiscard]] auto operator==(FileSummary const&) const -> bool = default;
};

/** Verified metadata summary of a complete 3-file `"QW4I"` v2 bundle returned by `BakedBundle::inspect`. */
export struct BundleSummary {
	std::filesystem::path stem;
	model::WeightTier weight_tier;
	model::DenseFormat dense_format;
	model::KvFormat default_kv_format;
	ple::PleFormat ple_format;
	float ple_weight_scale;
	model::MtpMode mtp;
	Dflash2Mode dflash2;
	std::array<FileSummary, model::cards> cards;
	FileSummary host;
	ByteRange ple_table;
	ByteRange embed_tokens;
	std::optional<ByteRange> df2_pred_codebook;

	[[nodiscard]] auto operator==(BundleSummary const&) const -> bool = default;
};

struct MappedFile {
	std::filesystem::path path;
	file::Mapping mapping;
	Header header;
	std::vector<DirectoryEntry> entries;
	std::unordered_map<std::uint64_t, std::size_t> index;
};

[[nodiscard]] auto open_verified_file(std::filesystem::path const& path, bake::Card expected_card)
    -> core::Result<MappedFile, EngineError> {
	auto const path_str = path.string();
	auto mapping = file::Mapping::open(path);
	if (!mapping) {
		return std::unexpected(from_file_error(path_str, mapping.error()));
	}
	auto manifest = bake::decode_image_manifest(mapping->bytes());
	if (!manifest) {
		return std::unexpected(from_bake_error(path_str, manifest.error()));
	}
	if (manifest->entries.empty()) {
		return refuse(EngineFault::ImageInvalid, std::format("QW4I file '{}' contains zero tensor entries", path_str));
	}
	if (manifest->header.card != expected_card) {
		return refuse(EngineFault::ImageInvalid,
		              std::format("QW4I file '{}' has card domain {}, expected {}", path_str, std::to_underlying(manifest->header.card),
		                          std::to_underlying(expected_card)));
	}
	auto index = std::unordered_map<std::uint64_t, std::size_t>{};
	index.reserve(manifest->entries.size());
	for (auto i = std::size_t{0}; i < manifest->entries.size(); ++i) {
		index.emplace(manifest->entries[i].name_hash, i);
	}
	return MappedFile{
	    .path = path,
	    .mapping = std::move(*mapping),
	    .header = manifest->header,
	    .entries = std::move(manifest->entries),
	    .index = std::move(index),
	};
}

[[nodiscard]] auto make_file_summary(MappedFile const& file) -> FileSummary {
	return FileSummary{
	    .path = file.path,
	    .header = file.header,
	    .tensor_count = file.entries.size(),
	    .file_bytes = file.header.total_bytes,
	    .payload_bytes = file.header.total_bytes - file.header.payload_offset,
	    .content_digest = file.header.content_digest,
	};
}

[[nodiscard]] auto lookup_entry(std::unordered_map<std::uint64_t, std::size_t> const& index,
                                std::span<DirectoryEntry const> entries, std::string_view name)
    -> std::optional<DirectoryEntry> {
	auto const found = index.find(bake::hash_tensor_name(name));
	return found == index.end() ? std::nullopt : std::optional{entries[found->second]};
}

struct VerifiedHostAssets {
	ByteRange embed_tokens;
	ByteRange ple_table;
	std::optional<ByteRange> df2_pred_codebook;
	float ple_weight_scale;
	model::MtpMode mtp;
	Dflash2Mode dflash2;
};

[[nodiscard]] auto verify_bundle_files(MappedFile const& card0, MappedFile const& card1, MappedFile const& host)
    -> core::Result<VerifiedHostAssets, EngineError> {
	auto const& h0 = card0.header;
	auto const& h1 = card1.header;
	auto const& hh = host.header;
	if (h0.tier != h1.tier || h0.tier != hh.tier || h0.dense_format != h1.dense_format || h0.dense_format != hh.dense_format ||
	    h0.kv_format != h1.kv_format || h0.kv_format != hh.kv_format || h0.ple_format != h1.ple_format ||
	    h0.ple_format != hh.ple_format) {
		return refuse(EngineFault::ImageInvalid, "QW4I bundle files disagree on precision tier, dense, KV, or PLE format");
	}

	auto const embed = lookup_entry(host.index, host.entries, bake::host_embed_tokens_name);
	if (!embed || embed->kind != bake::TensorKind::Bf16Raw || embed->bytes == 0) {
		return refuse(EngineFault::ImageInvalid, "host QW4I image missing valid embed_tokens BF16 table");
	}
	auto const expected_ple_kind = hh.ple_format == bake::PleFormat::Fp8E4m3 ? bake::TensorKind::Fp8Raw : bake::TensorKind::Bf16Raw;
	auto const ple = lookup_entry(host.index, host.entries, bake::host_ple_table_name);
	if (!ple || ple->kind != expected_ple_kind || ple->bytes == 0) {
		return refuse(EngineFault::ImageInvalid, "host QW4I image missing Layer-2 PLE table matching header PLE format");
	}
	auto const scale_entry = lookup_entry(host.index, host.entries, bake::host_ple_scale_name);
	if (!scale_entry || scale_entry->kind != bake::TensorKind::Fp32Raw || scale_entry->bytes != sizeof(float)) {
		return refuse(EngineFault::ImageInvalid, "host QW4I image missing 4-byte FP32 ple.weight_scale");
	}
	auto const scale_slice = bake::tensor_bytes(host.mapping.bytes(), *scale_entry);
	if (!scale_slice) {
		return std::unexpected(from_bake_error(host.path.string(), scale_slice.error()));
	}
	auto const ple_scale = core::read_le<float>(*scale_slice, 0);
	if (!std::isfinite(ple_scale) || ple_scale <= 0.0F) {
		return refuse(EngineFault::ImageInvalid, std::format("host QW4I ple.weight_scale ({}) must be finite and positive", ple_scale));
	}

	auto const has_entry = [](MappedFile const& file, std::string_view name) {
		return file.index.contains(bake::hash_tensor_name(name));
	};
	auto const c0_mtp = has_entry(card0, "mtp.fc_embedding.weight");
	auto const c1_mtp = has_entry(card1, "mtp.fc_embedding.weight");
	if (c0_mtp != c1_mtp) {
		return refuse(EngineFault::ImageInvalid, "card0 and card1 disagree on Native MTP presence");
	}
	auto const c0_df2 = has_entry(card0, "fc.weight");
	auto const c1_df2 = has_entry(card1, "fc.weight");
	auto const df2_pred = lookup_entry(host.index, host.entries, bake::host_df2_pred_codebook_name);
	if (c0_df2 != c1_df2 || c0_df2 != df2_pred.has_value()) {
		return refuse(EngineFault::ImageInvalid, "card0, card1, and host disagree on DFlash2 presence");
	}
	if (df2_pred && (df2_pred->kind != bake::TensorKind::Bf16Raw || df2_pred->bytes == 0)) {
		return refuse(EngineFault::ImageInvalid, "host QW4I DFlash2 predecessor codebook has invalid kind or empty size");
	}

	return VerifiedHostAssets{
	    .embed_tokens = ByteRange{.offset = embed->offset, .bytes = embed->bytes},
	    .ple_table = ByteRange{.offset = ple->offset, .bytes = ple->bytes},
	    .df2_pred_codebook = df2_pred ? std::optional{ByteRange{.offset = df2_pred->offset, .bytes = df2_pred->bytes}} : std::nullopt,
	    .ple_weight_scale = ple_scale,
	    .mtp = c0_mtp ? model::MtpMode::Included : model::MtpMode::Omitted,
	    .dflash2 = c0_df2 ? Dflash2Mode::Included : Dflash2Mode::Omitted,
	};
}

/**
 * RAII owner of a verified 3-file `"QW4I"` v2 bundle (`<stem>.{card0,card1,host}.qw4i`). Keeps `<stem>.host.qw4i`
 * mapped for zero-copy Layer-2 PLE table reads while releasing the ~20 GB card mappings immediately after VRAM DMA.
 */
export class BakedBundle {
public:
	/** Maps, SHA-256-verifies, and cross-checks all 3 sibling files against `expected`, failing closed on any defect. */
	[[nodiscard]] static auto open(std::string_view path, ExpectedProfile expected) -> core::Result<BakedBundle, EngineError> {
		if (!budget_for(expected).has_value()) {
			return refuse(EngineFault::TierMismatch,
			              std::format("unsupported precision combination ({}, {}, {})", tier_name(expected.weight_tier),
			                          dense_name(expected.dense_format), kv_format_name(expected.kv_format)));
		}
		auto paths = resolve_bundle_paths(path);
		if (!paths) {
			return std::unexpected(paths.error());
		}
		auto card0 = open_verified_file(paths->card0, bake::Card::Zero);
		if (!card0) {
			return std::unexpected(card0.error());
		}
		auto card1 = open_verified_file(paths->card1, bake::Card::One);
		if (!card1) {
			return std::unexpected(card1.error());
		}
		auto host = open_verified_file(paths->host, bake::Card::Host);
		if (!host) {
			return std::unexpected(host.error());
		}
		auto verified = verify_bundle_files(*card0, *card1, *host);
		if (!verified) {
			return std::unexpected(verified.error());
		}
		if (card0->header.tier != expected.weight_tier) {
			return refuse(EngineFault::TierMismatch,
			              std::format("bundle '{}' has weight tier {}, expected {}", paths->stem.string(),
			                          tier_name(card0->header.tier), tier_name(expected.weight_tier)));
		}
		if (card0->header.dense_format != expected.dense_format) {
			return refuse(EngineFault::TierMismatch,
			              std::format("bundle '{}' has dense format {}, expected {}", paths->stem.string(),
			                          dense_name(card0->header.dense_format), dense_name(expected.dense_format)));
		}
		if (expected.mtp == model::MtpMode::Included && verified->mtp != model::MtpMode::Included) {
			return refuse(EngineFault::TierMismatch, std::format("bundle '{}' omits Native MTP weights required by profile", paths->stem.string()));
		}
		if (expected.dflash2 == Dflash2Mode::Included && verified->dflash2 != Dflash2Mode::Included) {
			return refuse(EngineFault::TierMismatch, std::format("bundle '{}' omits DFlash2 weights required by profile", paths->stem.string()));
		}
		auto summary = BundleSummary{
		    .stem = paths->stem,
		    .weight_tier = card0->header.tier,
		    .dense_format = card0->header.dense_format,
		    .default_kv_format = card0->header.kv_format,
		    .ple_format = to_ple_format(host->header.ple_format),
		    .ple_weight_scale = verified->ple_weight_scale,
		    .mtp = verified->mtp,
		    .dflash2 = verified->dflash2,
		    .cards = {make_file_summary(*card0), make_file_summary(*card1)},
		    .host = make_file_summary(*host),
		    .ple_table = verified->ple_table,
		    .embed_tokens = verified->embed_tokens,
		    .df2_pred_codebook = verified->df2_pred_codebook,
		};
		return BakedBundle{std::move(*card0), std::move(*card1), std::move(*host), expected, std::move(summary)};
	}

	/** Verifies all 3 files of a `"QW4I"` v2 bundle without requiring a target profile (used by `hadal-server` / `hadal inspect`). */
	[[nodiscard]] static auto inspect(std::string_view path) -> core::Result<BundleSummary, EngineError> {
		auto paths = resolve_bundle_paths(path);
		if (!paths) {
			return std::unexpected(paths.error());
		}
		auto card0 = open_verified_file(paths->card0, bake::Card::Zero);
		if (!card0) {
			return std::unexpected(card0.error());
		}
		auto card1 = open_verified_file(paths->card1, bake::Card::One);
		if (!card1) {
			return std::unexpected(card1.error());
		}
		auto host = open_verified_file(paths->host, bake::Card::Host);
		if (!host) {
			return std::unexpected(host.error());
		}
		auto verified = verify_bundle_files(*card0, *card1, *host);
		if (!verified) {
			return std::unexpected(verified.error());
		}
		return BundleSummary{
		    .stem = paths->stem,
		    .weight_tier = card0->header.tier,
		    .dense_format = card0->header.dense_format,
		    .default_kv_format = card0->header.kv_format,
		    .ple_format = to_ple_format(host->header.ple_format),
		    .ple_weight_scale = verified->ple_weight_scale,
		    .mtp = verified->mtp,
		    .dflash2 = verified->dflash2,
		    .cards = {make_file_summary(*card0), make_file_summary(*card1)},
		    .host = make_file_summary(*host),
		    .ple_table = verified->ple_table,
		    .embed_tokens = verified->embed_tokens,
		    .df2_pred_codebook = verified->df2_pred_codebook,
		};
	}

	/** Verifies one standalone `.qw4i` file's header, alignment, bounds, and SHA-256 digest. */
	[[nodiscard]] static auto inspect_file(std::string_view path) -> core::Result<FileSummary, EngineError> {
		auto const fs_path = std::filesystem::path{path};
		auto mapping = file::Mapping::open(fs_path);
		if (!mapping) {
			return std::unexpected(from_file_error(path, mapping.error()));
		}
		auto manifest = bake::decode_image_manifest(mapping->bytes());
		if (!manifest) {
			return std::unexpected(from_bake_error(path, manifest.error()));
		}
		return FileSummary{
		    .path = fs_path,
		    .header = manifest->header,
		    .tensor_count = manifest->entries.size(),
		    .file_bytes = manifest->header.total_bytes,
		    .payload_bytes = manifest->header.total_bytes - manifest->header.payload_offset,
		    .content_digest = manifest->header.content_digest,
		};
	}

	BakedBundle(BakedBundle const&) = delete;
	auto operator=(BakedBundle const&) -> BakedBundle& = delete;
	BakedBundle(BakedBundle&&) noexcept = default;
	auto operator=(BakedBundle&&) noexcept -> BakedBundle& = default;
	~BakedBundle() = default;

	[[nodiscard]] auto profile() const -> ExpectedProfile { return profile_; }
	[[nodiscard]] auto weight_tier() const -> model::WeightTier { return profile_.weight_tier; }
	[[nodiscard]] auto dense_format() const -> model::DenseFormat { return profile_.dense_format; }
	[[nodiscard]] auto kv_format() const -> model::KvFormat { return profile_.kv_format; }
	[[nodiscard]] auto mtp_mode() const -> model::MtpMode { return profile_.mtp; }
	[[nodiscard]] auto dflash2_mode() const -> Dflash2Mode { return profile_.dflash2; }
	[[nodiscard]] auto ple_format() const -> ple::PleFormat { return summary_.ple_format; }
	[[nodiscard]] auto bake_ple_format() const -> bake::PleFormat { return host_header_.ple_format; }
	[[nodiscard]] auto ple_weight_scale() const -> float { return summary_.ple_weight_scale; }
	[[nodiscard]] auto summary() const -> BundleSummary const& { return summary_; }

	[[nodiscard]] auto card_header(model::Card card) const -> Header const& {
		return card_headers_[std::size_t{std::to_underlying(card)}];
	}

	[[nodiscard]] auto host_header() const -> Header const& { return host_header_; }

	[[nodiscard]] auto card_entries(model::Card card) const -> std::span<DirectoryEntry const> {
		return card_entries_[std::size_t{std::to_underlying(card)}];
	}

	[[nodiscard]] auto host_entries() const -> std::span<DirectoryEntry const> { return host_entries_; }

	[[nodiscard]] auto find_card_tensor(model::Card card, std::string_view name) const -> std::optional<DirectoryEntry> {
		auto const idx = std::size_t{std::to_underlying(card)};
		return lookup_entry(card_indices_[idx], card_entries_[idx], name);
	}

	[[nodiscard]] auto find_host_tensor(std::string_view name) const -> std::optional<DirectoryEntry> {
		return lookup_entry(host_index_, host_entries_, name);
	}

	/** Contiguous mapped payload `[payload_offset, total_bytes)` for `card`, or empty after `release_card_mappings()`. */
	[[nodiscard]] auto card_payload_bytes(model::Card card) const -> std::span<std::byte const> {
		auto const idx = std::size_t{std::to_underlying(card)};
		auto const& mapping = card_mappings_[idx];
		if (!mapping) {
			return {};
		}
		auto const off = core::narrow<std::size_t>(card_headers_[idx].payload_offset);
		return mapping->bytes().subspan(off);
	}

	/** Unmaps both card `.qw4i` files immediately after DMA upload to VRAM while keeping `<stem>.host.qw4i` resident. */
	auto release_card_mappings() -> void {
		card_mappings_[0].reset();
		card_mappings_[1].reset();
	}

	[[nodiscard]] auto card_mappings_released() const -> bool {
		return !card_mappings_[0].has_value() && !card_mappings_[1].has_value();
	}

	[[nodiscard]] auto ple_bytes() const -> std::span<std::byte const> {
		return host_slice(summary_.ple_table);
	}

	[[nodiscard]] auto embed_bytes() const -> std::span<std::byte const> {
		return host_slice(summary_.embed_tokens);
	}

	[[nodiscard]] auto df2_pred_codebook_bytes() const -> std::span<std::byte const> {
		return summary_.df2_pred_codebook ? host_slice(*summary_.df2_pred_codebook) : std::span<std::byte const>{};
	}

private:
	BakedBundle(MappedFile card0, MappedFile card1, MappedFile host, ExpectedProfile profile, BundleSummary summary)
	    : card_mappings_{std::move(card0.mapping), std::move(card1.mapping)},
	      card_headers_{card0.header, card1.header},
	      card_entries_{std::move(card0.entries), std::move(card1.entries)},
	      card_indices_{std::move(card0.index), std::move(card1.index)},
	      host_mapping_{std::move(host.mapping)},
	      host_header_{host.header},
	      host_entries_{std::move(host.entries)},
	      host_index_{std::move(host.index)},
	      profile_{profile},
	      summary_{std::move(summary)} {}

	[[nodiscard]] auto host_slice(ByteRange range) const -> std::span<std::byte const> {
		return host_mapping_.bytes().subspan(core::narrow<std::size_t>(range.offset), core::narrow<std::size_t>(range.bytes));
	}

	std::array<std::optional<file::Mapping>, model::cards> card_mappings_;
	std::array<Header, model::cards> card_headers_;
	std::array<std::vector<DirectoryEntry>, model::cards> card_entries_;
	std::array<std::unordered_map<std::uint64_t, std::size_t>, model::cards> card_indices_;
	file::Mapping host_mapping_;
	Header host_header_;
	std::vector<DirectoryEntry> host_entries_;
	std::unordered_map<std::uint64_t, std::size_t> host_index_;
	ExpectedProfile profile_;
	BundleSummary summary_;
};

}
