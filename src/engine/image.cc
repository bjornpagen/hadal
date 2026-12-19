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
	Dflash2Mode dflash2;

	[[nodiscard]] constexpr auto operator==(ExpectedProfile const&) const -> bool = default;
};

/** Resolved filesystem paths for a sealed `"QW4I"` v3 bundle (`<stem>.{card0,card1,host}.qw4i`). */
export struct BundlePaths {
	std::filesystem::path stem;
	std::filesystem::path card0;
	std::filesystem::path card1;
	std::filesystem::path host;
	std::filesystem::path manifest;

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

export using bake::weights_vmm_bytes;
using bake::budget_index;
using bake::budget_table;

/** Compile-time per-card VRAM budget for `profile`, or `std::nullopt` when `(tier, kv)` has no compiled kernel. */
export [[nodiscard]] constexpr auto budget_for(ExpectedProfile profile) -> std::optional<model::VramBudget> {
	return budget_table.at(budget_index(profile.weight_tier, profile.dense_format, profile.kv_format));
}

/** Total VMM slab bytes allocated per card (weights + slot_state + kv_pool + workspace), excluding driver reserve. */
export [[nodiscard]] constexpr auto vmm_slab_bytes(model::VramBudget const& budget) -> model::Count {
	return weights_vmm_bytes(budget) + budget.slot_state + model::allocated(budget.pool_blocks * budget.kv_block_bytes) +
	       budget.workspace;
}

export inline constexpr std::string_view server_precision = "Tier A NVFP4 W4A16 g16, INT8 dense, BF16 KV, FP8 PLE and DFlash2";
inline constexpr auto server_profile = ExpectedProfile{.weight_tier = model::WeightTier::TierA_NvFp4,
                                                       .dense_format = model::DenseFormat::Int8PerChan,
                                                       .kv_format = model::KvFormat::Bf16,
                                                       .dflash2 = Dflash2Mode::Included};
static_assert(model::nvfp4_scale_group == 16 && budget_for(server_profile).has_value());
static_assert(!budget_for(ExpectedProfile{.weight_tier = model::WeightTier::TierA_NvFp4,
                                          .dense_format = model::DenseFormat::Int8PerChan,
                                          .kv_format = model::KvFormat::Fp8E4m3,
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
	for (auto const suffix : std::array<std::string_view, 5>{".bundle.qw4i", ".card0.qw4i", ".card1.qw4i", ".host.qw4i", ".qw4i"}) {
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
	    .manifest = std::filesystem::path{std::format("{}.bundle.qw4i", stem)},
	};
}

export struct FileSummary {
	std::filesystem::path path;
	Header header;
	[[nodiscard]] auto operator==(FileSummary const&) const -> bool = default;
};

export struct BundleSummary {
	std::filesystem::path stem;
	sha256::Digest sources;
	std::array<FileSummary, model::cards> cards;
	FileSummary host;
	std::array<std::size_t, model::cards> resident_bytes;
	model::MtpMode mtp;
	float ple_weight_scale;
	ByteRange ple_table;
	ByteRange embed_tokens;
	std::optional<ByteRange> df2_pred_codebook;

	[[nodiscard]] auto dflash2_mode() const -> Dflash2Mode {
		return df2_pred_codebook ? Dflash2Mode::Included : Dflash2Mode::Omitted;
	}

	[[nodiscard]] auto profile(model::KvFormat kv) const -> ExpectedProfile {
		return {.weight_tier = host.header.tier, .dense_format = host.header.dense_format, .kv_format = kv, .dflash2 = dflash2_mode()};
	}

	[[nodiscard]] auto operator==(BundleSummary const&) const -> bool = default;
};

struct MappedFile {
	FileSummary file;
	file::Mapping mapping;
	std::vector<DirectoryEntry> entries;
};

[[nodiscard]] auto map_image(std::filesystem::path const& path) -> core::Result<MappedFile, EngineError> {
	auto mapping = file::Mapping::open(path);
	if (!mapping) { return std::unexpected(from_file_error(path.string(), mapping.error())); }
	auto manifest = bake::decode_image_manifest(mapping->bytes());
	if (!manifest) { return std::unexpected(from_bake_error(path.string(), manifest.error())); }
	return MappedFile{.file = {.path = path, .header = manifest->header}, .mapping = std::move(*mapping), .entries = std::move(manifest->entries)};
}

[[nodiscard]] auto map_sibling(std::filesystem::path const& path, bake::Card domain, Header const& first)
    -> core::Result<MappedFile, EngineError> {
	auto sibling = map_image(path);
	if (!sibling) { return std::unexpected(sibling.error()); }
	auto const& h = sibling->file.header;
	if (h.card != domain || h.tier != first.tier || h.dense_format != first.dense_format ||
	    h.kv_format != first.kv_format || h.ple_format != first.ple_format) {
		return refuse(EngineFault::ImageInvalid, std::format("QW4I '{}' has the wrong domain or precision profile", path.string()));
	}
	return sibling;
}

struct CardImage {
	file::Mapping mapping;
	bake::ResidentLayout layout;
};

[[nodiscard]] auto prepare_card(MappedFile const& card, std::span<bake::ExpectedBakedEntry const> expected, std::size_t capacity)
    -> core::Result<bake::ResidentLayout, EngineError> {
	auto layout = bake::plan_resident(card.entries, expected);
	if (!layout) {
		return refuse(EngineFault::ImageInvalid, std::format("QW4I '{}' has the wrong Qwen4 tensor inventory", card.file.path.string()));
	}
	// Variable LM escapes count against the slab even when all fixed tensor shapes match.
	if (layout->bytes > capacity) {
		return refuse(EngineFault::AllocationFailed, std::format("QW4I '{}' needs {} resident bytes, card has {}", card.file.path.string(),
		                                                        layout->bytes, capacity));
	}
	return std::move(*layout);
}

struct QwenInventory {
	[[nodiscard]] static auto card(Header const& header, bake::DraftInclusion drafts) {
		return bake::expected_baked_card_entries(header.tier, header.dense_format, drafts);
	}
	[[nodiscard]] static auto host(Header const& header, bake::DraftInclusion drafts) {
		return bake::expected_baked_host_entries(header.ple_format, drafts);
	}
};

export template<class I>
concept Inventory = requires(Header const& header, bake::DraftInclusion drafts) {
	{ I::card(header, drafts) } -> std::same_as<std::vector<bake::ExpectedBakedEntry>>;
	{ I::host(header, drafts) } -> std::same_as<std::vector<bake::ExpectedBakedEntry>>;
};

/** The two card mappings and both relocation tables expire together after DMA. The host table stays mapped for PLE. */
export template<Inventory I>
class BasicBakedBundle {
	using Cards = std::array<CardImage, model::cards>;
	enum class Use : std::uint8_t { Serve, Inspect };

	template<Use use>
	[[nodiscard]] static auto load(std::string_view path)
	    -> core::Result<std::conditional_t<use == Use::Serve, BasicBakedBundle, BundleSummary>, EngineError> {
		auto paths = resolve_bundle_paths(path);
		if (!paths) { return std::unexpected(paths.error()); }
		auto first = map_image(paths->card0);
		if (!first) { return std::unexpected(first.error()); }
		auto const& h = first->file.header;
		if (h.card != bake::Card::Zero) { return refuse(EngineFault::ImageInvalid, "QW4I card zero has the wrong domain"); }
		// QW4I v3 encodes draft availability in the directory. Both ranks still need a complete inventory match.
		auto const drafts = bake::card_drafts(first->entries);
		auto const has_df2 = drafts == bake::DraftInclusion::WithMtpAndDflash2;
		if constexpr (use == Use::Serve) {
			auto const found = ExpectedProfile{.weight_tier = h.tier, .dense_format = h.dense_format, .kv_format = h.kv_format,
			                                   .dflash2 = has_df2 ? Dflash2Mode::Included : Dflash2Mode::Omitted};
			if (found != server_profile || h.ple_format != bake::PleFormat::Fp8E4m3) {
				return refuse(EngineFault::TierMismatch, std::format(
				    "serving requires {}. Bundle '{}' has {}, {} dense, {} KV, {} PLE, DFlash2 {}", server_precision,
				    paths->stem.string(), tier_name(h.tier), dense_name(h.dense_format), kv_format_name(h.kv_format),
				    ple_format_name(to_ple_format(h.ple_format)), dflash2_mode_name(found.dflash2)));
			}
		}
		auto const& budget = budget_table.at(budget_index(h.tier, h.dense_format, h.kv_format));
		if (!budget) {
			return refuse(EngineFault::TierMismatch, std::format("unsupported {} KV for {}", kv_format_name(h.kv_format), tier_name(h.tier)));
		}
		auto const expected = I::card(h, drafts);
		auto const capacity = weights_vmm_bytes(*budget);
		auto card0 = prepare_card(*first, expected, capacity);
		if (!card0) { return std::unexpected(card0.error()); }
		auto second = map_sibling(paths->card1, bake::Card::One, h);
		if (!second) { return std::unexpected(second.error()); }
		auto card1 = prepare_card(*second, expected, capacity);
		if (!card1) { return std::unexpected(card1.error()); }
		auto host = map_sibling(paths->host, bake::Card::Host, h);
		if (!host) { return std::unexpected(host.error()); }
		if (!bake::matches_inventory(host->entries, I::host(h, drafts))) {
			return refuse(EngineFault::ImageInvalid, "QW4I host tensor inventory does not match the selected Qwen4 weights");
		}
		auto manifest = file::Mapping::open(paths->manifest);
		if (!manifest) { return std::unexpected(from_file_error(paths->manifest.string(), manifest.error())); }
		auto const sources = bake::verify_bundle(manifest->bytes(), {.zero = h.content_digest, .one = second->file.header.content_digest,
		                                                           .host = host->file.header.content_digest});
		if (!sources) { return refuse(EngineFault::ImageInvalid, "QW4I bundle membership or tokenizer mismatch"); }
		auto const asset = [&](std::string_view name) {
			auto const entry = std::ranges::find(host->entries, bake::hash_tensor_name(name), &DirectoryEntry::name_hash);
			core::invariant(entry != host->entries.end());
			return ByteRange{.offset = entry->offset, .bytes = entry->bytes};
		};
		auto const scale = core::read_le<float>(host->mapping.bytes(), asset(bake::host_ple_scale_name).offset);
		if (!std::isfinite(scale) || scale <= 0.0F) {
			return refuse(EngineFault::ImageInvalid, std::format("host QW4I ple.weight_scale ({}) must be finite and positive", scale));
		}
		auto summary = BundleSummary{
		    .stem = std::move(paths->stem),
		    .sources = *sources,
		    .cards = {std::move(first->file), std::move(second->file)},
		    .host = std::move(host->file),
		    .resident_bytes = {card0->bytes, card1->bytes},
		    .mtp = drafts == bake::DraftInclusion::CoreOnly ? model::MtpMode::Omitted : model::MtpMode::Included,
		    .ple_weight_scale = scale,
		    .ple_table = asset(bake::host_ple_table_name),
		    .embed_tokens = asset(bake::host_embed_tokens_name),
		    .df2_pred_codebook = has_df2 ? std::optional{asset(bake::host_df2_pred_codebook_name)} : std::nullopt,
		};
		if constexpr (use == Use::Inspect) {
			return summary;
		} else {
			auto images = Cards{CardImage{.mapping = std::move(first->mapping), .layout = std::move(*card0)},
			                   CardImage{.mapping = std::move(second->mapping), .layout = std::move(*card1)}};
			return BasicBakedBundle{std::move(images), std::move(host->mapping), std::move(summary)};
		}
	}

public:
	[[nodiscard]] static auto open(std::string_view path) -> core::Result<BasicBakedBundle, EngineError> { return load<Use::Serve>(path); }
	[[nodiscard]] static auto inspect(std::string_view path) -> core::Result<BundleSummary, EngineError> { return load<Use::Inspect>(path); }

	[[nodiscard]] static auto inspect_file(std::string_view path) -> core::Result<FileSummary, EngineError> {
		return map_image(std::filesystem::path{path}).transform([](MappedFile image) { return std::move(image.file); });
	}

	BasicBakedBundle(BasicBakedBundle const&) = delete;
	auto operator=(BasicBakedBundle const&) -> BasicBakedBundle& = delete;
	BasicBakedBundle(BasicBakedBundle&&) noexcept = default;
	auto operator=(BasicBakedBundle&&) noexcept -> BasicBakedBundle& = default;
	~BasicBakedBundle() = default;

	[[nodiscard]] auto weight_tier() const -> model::WeightTier { return summary_.host.header.tier; }
	[[nodiscard]] auto dense_format() const -> model::DenseFormat { return summary_.host.header.dense_format; }
	[[nodiscard]] auto kv_format() const -> model::KvFormat { return summary_.host.header.kv_format; }
	[[nodiscard]] auto dflash2_mode() const -> Dflash2Mode { return summary_.dflash2_mode(); }
	[[nodiscard]] auto ple_format() const -> ple::PleFormat { return to_ple_format(summary_.host.header.ple_format); }
	[[nodiscard]] auto ple_weight_scale() const -> float { return summary_.ple_weight_scale; }
	[[nodiscard]] auto summary() const -> BundleSummary const& { return summary_; }

	[[nodiscard]] auto resident(model::Card card) const -> bake::ResidentLayout const& {
		return cards_.value().at(std::to_underlying(card)).layout;
	}

	[[nodiscard]] auto card_bytes(model::Card card) const -> std::span<std::byte const> {
		return cards_.value().at(std::to_underlying(card)).mapping.bytes();
	}

	auto release_card_mappings() -> void { cards_.reset(); }
	[[nodiscard]] auto card_mappings_released() const -> bool { return !cards_; }
	[[nodiscard]] auto ple_bytes() const -> std::span<std::byte const> { return host_slice(summary_.ple_table); }
	[[nodiscard]] auto embed_bytes() const -> std::span<std::byte const> { return host_slice(summary_.embed_tokens); }

	[[nodiscard]] auto df2_pred_codebook_bytes() const -> std::span<std::byte const> {
		return host_slice(summary_.df2_pred_codebook.value());
	}

private:
	BasicBakedBundle(Cards cards, file::Mapping host, BundleSummary summary)
	    : cards_{std::move(cards)}, host_mapping_{std::move(host)}, summary_{std::move(summary)} {}

	[[nodiscard]] auto host_slice(ByteRange range) const -> std::span<std::byte const> {
		return host_mapping_.bytes().subspan(core::narrow<std::size_t>(range.offset), core::narrow<std::size_t>(range.bytes));
	}

	std::optional<Cards> cards_;
	file::Mapping host_mapping_;
	BundleSummary summary_;
};

export using BakedBundle = BasicBakedBundle<QwenInventory>;

}
