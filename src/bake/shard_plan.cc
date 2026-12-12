// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:shard_plan;

import std;
import engine.core;
import engine.model;
import engine.safetensors;
import :error;
import :image_format;

namespace engine::bake {

export inline constexpr std::uint32_t qwen4_layers = core::narrow<std::uint32_t>(model::layers);
export inline constexpr std::uint32_t qwen4_hidden = core::narrow<std::uint32_t>(model::hidden);
export inline constexpr std::uint32_t qwen4_vocab = core::narrow<std::uint32_t>(model::vocab);
export inline constexpr std::uint32_t qwen4_ple_layer = core::narrow<std::uint32_t>(model::ple_layer_idx);
export inline constexpr std::uint32_t qwen4_ple_rows = core::narrow<std::uint32_t>(model::ple_total_rows);
export inline constexpr std::uint32_t qwen4_ple_shards = core::narrow<std::uint32_t>(model::ple_shard_count);
export inline constexpr std::uint32_t qwen4_ple_head_dim = core::narrow<std::uint32_t>(model::ple_head_dim);
export inline constexpr std::uint32_t qwen4_num_experts = core::narrow<std::uint32_t>(model::num_experts);
export inline constexpr std::uint32_t qwen4_moe_inter = core::narrow<std::uint32_t>(model::moe_inter);
export inline constexpr std::uint32_t qwen4_df2_sel_rank = core::narrow<std::uint32_t>(model::df2_sel_rank);

static_assert(model::cards == 2, "TP2 shard planner splits across exactly two cards");

export enum class DraftInclusion : std::uint8_t { CoreOnly, WithMtp, WithMtpAndDflash2 };
export enum class Placement : std::uint8_t { HostPinned, ValidateMetadata, Replicated, SplitRows, SplitCols, SplitGdnQkv, Excluded };
export using model::LayerKind;

export [[nodiscard]] constexpr auto layer_kind(std::uint32_t layer_index) -> LayerKind {
	return model::layer_kind(core::narrow<int>(layer_index));
}

export struct AxisSlice {
	std::uint32_t begin;
	std::uint32_t length;
	[[nodiscard]] constexpr auto operator==(AxisSlice const&) const -> bool = default;
};

export struct TensorSpec {
	std::string name;
	safetensors::Dtype expected_dtype;
	std::vector<std::size_t> expected_shape;
	Placement placement;
	TensorKind target_kind;
	[[nodiscard]] auto operator==(TensorSpec const&) const -> bool = default;
};

export struct CardSlice {
	std::string name;
	Placement placement;
	TensorKind target_kind;
	std::uint8_t split_axis;
	std::uint8_t slice_count;
	std::array<AxisSlice, 3> slices;
	std::uint32_t card_rows;
	std::uint32_t card_cols;
	[[nodiscard]] auto operator==(CardSlice const&) const -> bool = default;
};

export enum class Residency : std::uint8_t { FileOnly, Device };

export struct ExpectedBakedEntry {
	std::uint64_t name_hash;
	TensorKind kind;
	std::size_t rows;
	std::size_t cols;
	std::size_t bytes;
	Residency residency = Residency::FileOnly;
	[[nodiscard]] constexpr auto operator==(ExpectedBakedEntry const&) const -> bool = default;

	[[nodiscard]] constexpr auto matches(TensorEntry const& entry) const -> bool {
		if (kind != entry.kind || rows != entry.rows) { return false; }
		// The metadata wire field counts escapes in the projection, at most one per weight.
		if (kind == TensorKind::LmHeadMeta) {
			return entry.cols <= rows * cols && entry.bytes == bytes + entry.cols * sizeof(model::LmHeadException);
		}
		return cols == entry.cols && bytes == entry.bytes;
	}
};

export struct ShardPlan {
	WeightTier tier;
	DenseFormat dense_format;
	PleFormat ple_format;
	std::vector<CardSlice> card_zero;
	std::vector<CardSlice> card_one;
	std::vector<std::string> host_tensors;
	std::vector<std::string> metadata_tensors;
	std::vector<std::string> excluded_tensors;
	[[nodiscard]] auto operator==(ShardPlan const&) const -> bool = default;
};

enum class KindRule : std::uint8_t { Dense, Bf16Mma, Bf16Raw, Fp32Raw };
enum class ExpertLayout : std::uint8_t { SplitPerExpert, FusedBf16Mtp };

struct TensorTemplate {
	std::string_view suffix;
	safetensors::Dtype dtype;
	std::uint8_t rank;
	std::array<std::size_t, 3> shape;
	Placement placement;
	KindRule kind;
};

struct ExpertProjSpec { std::string_view name; std::size_t rows; std::size_t cols; Placement placement; };

using safetensors::Dtype;
[[nodiscard]] consteval auto s1(std::string_view n, std::size_t d0, Placement p, KindRule k) -> TensorTemplate {
	return {.suffix = n, .dtype = Dtype::Bf16, .rank = 1, .shape = {d0}, .placement = p, .kind = k};
}
[[nodiscard]] consteval auto s2(std::string_view n, std::size_t d0, std::size_t d1, Placement p, KindRule k) -> TensorTemplate {
	return {.suffix = n, .dtype = Dtype::Bf16, .rank = 2, .shape = {d0, d1}, .placement = p, .kind = k};
}
[[nodiscard]] consteval auto s3(std::string_view n, std::size_t d0, std::size_t d1, std::size_t d2, Placement p, KindRule k) -> TensorTemplate {
	return {.suffix = n, .dtype = Dtype::Bf16, .rank = 3, .shape = {d0, d1, d2}, .placement = p, .kind = k};
}
[[nodiscard]] consteval auto i64(std::string_view n, std::size_t d0) -> TensorTemplate {
	return {.suffix = n, .dtype = Dtype::I64, .rank = 1, .shape = {d0}, .placement = Placement::ValidateMetadata, .kind = KindRule::Fp32Raw};
}

inline constexpr std::size_t idx_total_rows = (model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim;
inline constexpr std::size_t df2_kv_dim = model::df2_kv_heads * model::df2_head_dim;

// First 3 entries form an HC mixer; all 4 form a per-layer HC block.
inline constexpr auto hc_block_templates = std::array<TensorTemplate, 4>{{
    s1("hc_norm.weight", model::hc_hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("input_mix_weight_down.weight", model::hc_lowrank, model::hc_hidden, Placement::Replicated, KindRule::Dense),
    s2("input_mix_weight_up.weight", model::hc_hidden, model::hc_lowrank, Placement::Replicated, KindRule::Dense),
    s2("block_inject_weight.weight", model::hc_count, model::hc_hidden, Placement::Replicated, KindRule::Bf16Raw),
}};
inline constexpr std::size_t hc_mixer_count = 3;

inline constexpr auto qsa_templates = std::array<TensorTemplate, 9>{{
    s2("self_attn.q_proj.weight", model::qsa_q_heads * 2 * model::qsa_head_dim, model::hidden, Placement::SplitRows, KindRule::Dense),
    s2("self_attn.k_proj.weight", model::qsa_kv_heads * model::qsa_head_dim, model::hidden, Placement::SplitRows, KindRule::Dense),
    s2("self_attn.v_proj.weight", model::qsa_kv_heads * model::qsa_head_dim, model::hidden, Placement::SplitRows, KindRule::Dense),
    s1("self_attn.q_norm.weight", model::qsa_head_dim, Placement::Replicated, KindRule::Bf16Raw),
    s1("self_attn.k_norm.weight", model::qsa_head_dim, Placement::Replicated, KindRule::Bf16Raw),
    s2("self_attn.o_proj.weight", model::hidden, model::qsa_q_heads * model::qsa_head_dim, Placement::SplitCols, KindRule::Dense),
    s2("self_attn.indexer.index_qk_proj.weight", idx_total_rows, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s1("self_attn.indexer.q_layernorm.weight", model::idx_head_dim, Placement::Replicated, KindRule::Bf16Raw),
    s1("self_attn.indexer.k_layernorm.weight", model::idx_head_dim, Placement::Replicated, KindRule::Bf16Raw),
}};

inline constexpr auto gdn_templates = std::array<TensorTemplate, 9>{{
    s2("linear_attn.in_proj_qkv.weight", model::gdn_conv_channels, model::hidden, Placement::SplitGdnQkv, KindRule::Dense),
    s2("linear_attn.in_proj_z.weight", model::gdn_v_dim, model::hidden, Placement::SplitRows, KindRule::Dense),
    s2("linear_attn.in_proj_a.weight", model::gdn_v_heads, model::hidden, Placement::SplitRows, KindRule::Bf16Mma),
    s2("linear_attn.in_proj_b.weight", model::gdn_v_heads, model::hidden, Placement::SplitRows, KindRule::Bf16Mma),
    s3("linear_attn.conv1d.weight", model::gdn_conv_channels, 1, model::gdn_conv_k, Placement::SplitGdnQkv, KindRule::Bf16Raw),
    // Real Qwen4 checkpoints store GDN A_log and dt_bias in BF16 [32]; widened to FP32 at bake time for exact decay math.
    s1("linear_attn.A_log", model::gdn_v_heads, Placement::SplitRows, KindRule::Fp32Raw),
    s1("linear_attn.dt_bias", model::gdn_v_heads, Placement::SplitRows, KindRule::Fp32Raw),
    s1("linear_attn.norm.weight", model::gdn_head_dim, Placement::Replicated, KindRule::Bf16Raw),
    s2("linear_attn.out_proj.weight", model::hidden, model::gdn_v_dim, Placement::SplitCols, KindRule::Dense),
}};

inline constexpr auto moe_shared_templates = std::array<TensorTemplate, 5>{{
    s2("mlp.gate.weight", model::num_experts, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("mlp.shared_expert_gate.weight", 1, model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("mlp.shared_expert.gate_proj.weight", model::shared_inter, model::hidden, Placement::SplitRows, KindRule::Dense),
    s2("mlp.shared_expert.up_proj.weight", model::shared_inter, model::hidden, Placement::SplitRows, KindRule::Dense),
    s2("mlp.shared_expert.down_proj.weight", model::hidden, model::shared_inter, Placement::SplitCols, KindRule::Dense),
}};

inline constexpr auto ple_templates = std::array<TensorTemplate, 9>{{
    s2("key_proj.weight", model::hc_hidden, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("value_proj.weight", model::hidden, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s1("norm_key.weight", model::hc_hidden, Placement::Replicated, KindRule::Bf16Raw),
    s1("norm_query.weight", model::hc_hidden, Placement::Replicated, KindRule::Bf16Raw),
    s1("norm_conv.weight", model::hc_hidden, Placement::Replicated, KindRule::Bf16Raw),
    s3("conv1d.weight", model::hc_hidden, 1, model::ple_conv_k, Placement::Replicated, KindRule::Bf16Raw),
    i64("ple_embedding.layer_multipliers", model::ple_ngram_size),
    i64("ple_embedding.ngram_heads_offsets", model::ple_num_heads),
    i64("ple_embedding.ngram_heads_vocab_sizes", model::ple_num_heads),
}};

inline constexpr auto mtp_top_templates = std::array<TensorTemplate, 4>{{
    s1("mtp.pre_fc_norm_embedding.weight", model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s1("mtp.pre_fc_norm_hidden.weight", model::hc_hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("mtp.fc_embedding.weight", model::hidden, model::hidden, Placement::Replicated, KindRule::Dense),
    s2("mtp.fc_hidden.weight", model::hidden, model::hidden, Placement::Replicated, KindRule::Dense),
}};

inline constexpr auto df2_top_templates = std::array<TensorTemplate, 6>{{
    s2("fc.weight", model::hidden, model::df2_layers * model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s1("hidden_norm.weight", model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s1("norm.weight", model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("candidate_selector.hidden_projection.weight", model::df2_sel_rank, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2(host_df2_pred_codebook_name, model::vocab, model::df2_sel_rank, Placement::HostPinned, KindRule::Bf16Raw),
    s2("candidate_selector.successor_codebook", model::vocab, model::df2_sel_rank, Placement::SplitRows, KindRule::Bf16Raw),
}};

/** Selects the candidate inventory only. A complete match must follow before using either card. */
export [[nodiscard]] auto card_drafts(std::span<TensorEntry const> entries) -> DraftInclusion {
	constexpr auto df2 = hash_tensor_name(df2_top_templates.front().suffix);
	constexpr auto mtp = hash_tensor_name(mtp_top_templates.front().suffix);
	if (std::ranges::contains(entries, df2, &TensorEntry::name_hash)) { return DraftInclusion::WithMtpAndDflash2; }
	return std::ranges::contains(entries, mtp, &TensorEntry::name_hash) ? DraftInclusion::WithMtp : DraftInclusion::CoreOnly;
}

inline constexpr auto df2_layer_templates = std::array<TensorTemplate, 15>{{
    s1("input_layernorm.weight", model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s1("post_attention_layernorm.weight", model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("self_attn.q_proj.weight", model::hidden, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("self_attn.k_proj.weight", df2_kv_dim, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("self_attn.v_proj.weight", df2_kv_dim, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("self_attn.o_proj.weight", model::hidden, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s1("self_attn.q_norm.weight", model::df2_head_dim, Placement::Replicated, KindRule::Bf16Raw),
    s1("self_attn.k_norm.weight", model::df2_head_dim, Placement::Replicated, KindRule::Bf16Raw),
    s2("mlp.gate_proj.weight", model::df2_inter, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("mlp.up_proj.weight", model::df2_inter, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s2("mlp.down_proj.weight", model::hidden, model::df2_inter, Placement::Replicated, KindRule::Bf16Mma),
    s3("attention_conv.base_kernel", 2, model::df2_conv_k, model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("attention_conv.kernel_projection.weight", model::df2_conv_proj_rows, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
    s3("mlp_conv.base_kernel", 2, model::df2_conv_k, model::hidden, Placement::Replicated, KindRule::Bf16Raw),
    s2("mlp_conv.kernel_projection.weight", model::df2_conv_proj_rows, model::hidden, Placement::Replicated, KindRule::Bf16Mma),
}};

inline constexpr auto expert_projs = std::array<ExpertProjSpec, 3>{{
    {.name = "gate_proj", .rows = model::moe_inter, .cols = model::hidden, .placement = Placement::SplitRows},
    {.name = "up_proj", .rows = model::moe_inter, .cols = model::hidden, .placement = Placement::SplitRows},
    {.name = "down_proj", .rows = model::hidden, .cols = model::moe_inter, .placement = Placement::SplitCols},
}};

[[nodiscard]] constexpr auto resolve_kind(KindRule rule, DenseFormat dense) -> TensorKind {
	switch (rule) {
	case KindRule::Dense: return dense == DenseFormat::Int8PerChan ? TensorKind::Int8PerChan : TensorKind::Bf16Mma;
	case KindRule::Bf16Mma: return TensorKind::Bf16Mma;
	case KindRule::Bf16Raw: return TensorKind::Bf16Raw;
	case KindRule::Fp32Raw: return TensorKind::Fp32Raw;
	}
	std::unreachable();
}

auto push_spec(std::vector<TensorSpec>& out, std::string name, Dtype dtype, std::initializer_list<std::size_t> shape,
               Placement placement, TensorKind kind) -> void {
	out.push_back({.name = std::move(name), .expected_dtype = dtype, .expected_shape = {shape}, .placement = placement, .target_kind = kind});
}

auto append_templates(std::vector<TensorSpec>& out, std::string_view prefix, std::span<TensorTemplate const> specs, DenseFormat dense) -> void {
	for (auto const& s : specs) {
		auto name = std::string{};
		name.reserve(prefix.size() + s.suffix.size());
		name.append(prefix).append(s.suffix);
		auto const dims = std::span{s.shape}.first(s.rank);
		out.push_back({.name = std::move(name), .expected_dtype = s.dtype, .expected_shape = {dims.begin(), dims.end()},
		               .placement = s.placement, .target_kind = resolve_kind(s.kind, dense)});
	}
}

auto append_routed_experts(std::vector<TensorSpec>& out, std::string_view prefix, WeightTier tier, ExpertLayout layout) -> void {
	auto const exp_kind = tier == WeightTier::TierA_NvFp4 ? TensorKind::NvFp4G16 : TensorKind::Fp8E4m3Block128;
	if (layout == ExpertLayout::FusedBf16Mtp) {
		// Qwen4-35B-A3B-NVFP4 keeps MTP experts in fused 3D BF16; the baker slices and quantizes them to NVFP4 g16.
		push_spec(out, std::format("{}mlp.experts.gate_up_proj", prefix), Dtype::Bf16,
		          {model::num_experts, std::size_t{2} * model::moe_inter, model::hidden}, Placement::Replicated, exp_kind);
		push_spec(out, std::format("{}mlp.experts.down_proj", prefix), Dtype::Bf16, {model::num_experts, model::hidden, model::moe_inter},
		          Placement::Replicated, exp_kind);
		return;
	}
	for (auto expert = std::uint32_t{0}; expert < model::num_experts; ++expert) {
		for (auto const& p : expert_projs) {
			auto const base = std::format("{}mlp.experts.{}.{}", prefix, expert, p.name);
			if (tier == WeightTier::TierA_NvFp4) {
				push_spec(out, std::format("{}.weight", base), Dtype::U8, {p.rows, p.cols / 2}, p.placement, exp_kind);
				push_spec(out, std::format("{}.weight_scale", base), Dtype::F8E4M3, {p.rows, p.cols / model::nvfp4_scale_group}, p.placement, exp_kind);
				push_spec(out, std::format("{}.weight_scale_2", base), Dtype::F32, {}, Placement::Replicated, TensorKind::Fp32Raw);
			} else {
				push_spec(out, std::format("{}.weight", base), Dtype::F8E4M3, {p.rows, p.cols}, p.placement, exp_kind);
				push_spec(out, std::format("{}.weight_scale_inv", base), Dtype::F32,
				          {model::divide_up(p.rows, model::fp8_scale_block), model::divide_up(p.cols, model::fp8_scale_block)}, p.placement,
				          TensorKind::Fp32Raw);
			}
		}
	}
}

/** Exact compile-time tensor count derived directly from the declarative template tables and `engine.model`. */
export [[nodiscard]] constexpr auto expected_tensor_count(WeightTier tier, PleFormat ple_format, DraftInclusion drafts) -> std::size_t {
	auto const ple = ple_templates.size() + model::ple_shard_count + (ple_format == PleFormat::Fp8E4m3 ? std::size_t{1} : std::size_t{0});
	auto const trunk_moe =
	    moe_shared_templates.size() + (model::num_experts * expert_projs.size() * (tier == WeightTier::TierA_NvFp4 ? std::size_t{3} : std::size_t{2}));
	auto total = std::size_t{2} + hc_mixer_count + ple + (model::layers * ((2 * hc_block_templates.size()) + trunk_moe)) +
	             (model::qsa_layers * qsa_templates.size()) + (model::gdn_layers * gdn_templates.size());
	if (drafts != DraftInclusion::CoreOnly) {
		auto const mtp_moe = tier == WeightTier::TierA_NvFp4 ? (moe_shared_templates.size() + std::size_t{2}) : trunk_moe;
		total += model::mtp_layers * (mtp_top_templates.size() + hc_mixer_count + (2 * hc_block_templates.size()) + qsa_templates.size() + mtp_moe);
	}
	if (drafts == DraftInclusion::WithMtpAndDflash2) { total += df2_top_templates.size() + (model::df2_layers * df2_layer_templates.size()); }
	return total;
}

static_assert(expected_tensor_count(WeightTier::TierA_NvFp4, PleFormat::Fp8E4m3, DraftInclusion::WithMtp) == 93'214);
static_assert(expected_tensor_count(WeightTier::TierA_NvFp4, PleFormat::Fp8E4m3, DraftInclusion::WithMtpAndDflash2) == 93'295);
static_assert(expected_tensor_count(WeightTier::TierB_OfficialFp8, PleFormat::Fp8E4m3, DraftInclusion::WithMtp) == 64'028);
static_assert(expected_tensor_count(WeightTier::TierB_OfficialFp8, PleFormat::Fp8E4m3, DraftInclusion::WithMtpAndDflash2) == 64'109);
static_assert(expected_tensor_count(WeightTier::TierB_OfficialFp8, PleFormat::Fp8E4m3, DraftInclusion::CoreOnly) == 62'463);

enum class Inventory : std::uint8_t { Checkpoint, Baked };

template<Inventory Form>
[[nodiscard]] auto tensor_specs(WeightTier tier, DenseFormat dense_format, PleFormat ple_format, DraftInclusion drafts)
    -> std::vector<TensorSpec> {
	auto const hc_mixer = std::span<TensorTemplate const>{hc_block_templates}.first(hc_mixer_count);
	auto out = std::vector<TensorSpec>{};
	if constexpr (Form == Inventory::Checkpoint) { out.reserve(expected_tensor_count(tier, ple_format, drafts)); }
	push_spec(out, std::string{host_embed_tokens_name}, Dtype::Bf16, {model::vocab, model::hidden}, Placement::HostPinned, TensorKind::Bf16Raw);
	append_templates(out, "model.language_model.hyper_connection_mixer.", hc_mixer, dense_format);
	push_spec(out, "lm_head.weight", Dtype::Bf16, {model::vocab, model::hidden}, Placement::SplitRows, TensorKind::LmHeadPlaneHi4);
	auto const ple_prefix = std::format("model.language_model.layers.{}.ple.", model::ple_layer_idx);
	append_templates(out, ple_prefix, ple_templates, dense_format);
	auto const ple_dtype = ple_format == PleFormat::Fp8E4m3 ? Dtype::F8E4M3 : Dtype::Bf16;
	auto const ple_kind = ple_format == PleFormat::Fp8E4m3 ? TensorKind::Fp8Raw : TensorKind::Bf16Raw;
	for (auto shard = std::uint32_t{0}; shard < model::ple_shard_count; ++shard) {
		push_spec(out, std::format("{}ple_embedding.ngram_embedding.shard_{}.weight", ple_prefix, shard), ple_dtype,
		          {model::ple_shard_rows, model::ple_head_dim}, Placement::HostPinned, ple_kind);
	}
	if (ple_format == PleFormat::Fp8E4m3) {
		push_spec(out, std::string{host_ple_scale_name}, tier == WeightTier::TierA_NvFp4 ? Dtype::F32 : Dtype::Bf16, {1},
		          Placement::HostPinned, TensorKind::Fp32Raw);
	}
	auto const append_block = [&](std::string_view prefix, LayerKind kind, ExpertLayout layout) {
		append_templates(out, std::format("{}attn_hyper_connection.", prefix), hc_block_templates, dense_format);
		append_templates(out, std::format("{}mlp_hyper_connection.", prefix), hc_block_templates, dense_format);
		append_templates(out, prefix, kind == LayerKind::Qsa ? std::span<TensorTemplate const>{qsa_templates} : gdn_templates, dense_format);
		append_templates(out, prefix, moe_shared_templates, dense_format);
		// Each baked projection already groups the experts, so its directory never needs the individual source names.
		if constexpr (Form == Inventory::Checkpoint) { append_routed_experts(out, prefix, tier, layout); }
	};
	for (auto layer = std::uint32_t{0}; layer < model::layers; ++layer) {
		append_block(std::format("model.language_model.layers.{}.", layer), layer_kind(layer), ExpertLayout::SplitPerExpert);
	}
	if (drafts != DraftInclusion::CoreOnly) {
		append_templates(out, "", mtp_top_templates, dense_format);
		append_templates(out, "mtp.hyper_connection_mixer.", hc_mixer, dense_format);
		append_block("mtp.layers.0.", LayerKind::Qsa, tier == WeightTier::TierA_NvFp4 ? ExpertLayout::FusedBf16Mtp : ExpertLayout::SplitPerExpert);
	}
	if (drafts == DraftInclusion::WithMtpAndDflash2) {
		append_templates(out, "", df2_top_templates, dense_format);
		for (auto layer = std::uint32_t{0}; layer < model::df2_layers; ++layer) {
			append_templates(out, std::format("layers.{}.", layer), df2_layer_templates, dense_format);
		}
	}
	return out;
}

export [[nodiscard]] auto expected_inventory(WeightTier tier, DenseFormat dense_format, PleFormat ple_format, DraftInclusion drafts)
    -> std::vector<TensorSpec> {
	auto out = tensor_specs<Inventory::Checkpoint>(tier, dense_format, ple_format, drafts);
	core::invariant(out.size() == expected_tensor_count(tier, ple_format, drafts));
	return out;
}

export [[nodiscard]] auto is_routed_expert_source(std::string_view name) -> bool { return name.find(".mlp.experts.") != std::string_view::npos; }

[[nodiscard]] auto slice_for_card(TensorSpec const& spec, Card card) -> core::Result<CardSlice, BakeError>;

/** Exact canonical directory entries written into one GPU card's `"QW4I"` file (`card0` or `card1`). */
export [[nodiscard]] auto expected_baked_card_entries(WeightTier tier, DenseFormat dense_format, DraftInclusion drafts)
    -> std::vector<ExpectedBakedEntry> {
	auto const inventory = tensor_specs<Inventory::Baked>(tier, dense_format, PleFormat::Fp8E4m3, drafts);
	auto out = std::vector<ExpectedBakedEntry>{};
	out.reserve(inventory.size());
	auto const emit = [&](std::string_view name, TensorKind kind, std::size_t rows, std::size_t cols, std::size_t bytes) {
		out.push_back({.name_hash = hash_tensor_name(name), .kind = kind, .rows = rows, .cols = cols, .bytes = bytes,
		               .residency = name.starts_with("mtp.") ? Residency::FileOnly : Residency::Device});
	};
	for (auto const& s : inventory) {
		if (s.placement == Placement::HostPinned || s.placement == Placement::ValidateMetadata || s.placement == Placement::Excluded) { continue; }
		// TP2 slices differ in origin only. The third dimension of a convolution is carried in its byte count.
		auto const slice = slice_for_card(s, Card::Zero);
		core::invariant(slice.has_value());
		auto const rows = std::size_t{slice->card_rows};
		auto const cols = std::size_t{slice->card_cols};
		auto const elements = rows * cols * (s.expected_shape.size() == 3 ? s.expected_shape.back() : 1UZ);
		if (s.target_kind == TensorKind::Int8PerChan) {
			emit(s.name, s.target_kind, rows, cols, elements);
			emit(std::format("{}.row_scales", s.name), TensorKind::Fp32Raw, rows, 1, rows * sizeof(float));
		} else if (s.target_kind == TensorKind::LmHeadPlaneHi4) {
			emit(s.name + ".hi4", s.target_kind, rows, cols, elements / 2);
			emit(s.name + ".mid4", TensorKind::LmHeadPlaneMid4, rows, cols, elements / 2);
			emit(s.name + ".lo8", TensorKind::LmHeadPlaneLo8, rows, cols, elements);
			emit(s.name + ".meta", TensorKind::LmHeadMeta, rows, cols, rows * sizeof(model::LmHeadRowMeta));
		} else {
			emit(s.name, s.target_kind, rows, cols, elements * (s.target_kind == TensorKind::Fp32Raw ? sizeof(float) : sizeof(std::uint16_t)));
		}
	}
	auto const emit_experts = [&](std::string_view prefix) {
		for (auto const& p : expert_projs) {
			auto const base = std::format("{}mlp.experts.{}", prefix, p.name);
			auto const rows = p.placement == Placement::SplitRows ? p.rows / model::cards : p.rows;
			auto const cols = p.placement == Placement::SplitCols ? p.cols / model::cards : p.cols;
			auto const packed = model::num_experts * rows;
			if (tier == WeightTier::TierA_NvFp4) {
				auto const groups = cols / model::nvfp4_scale_group;
				emit(base + ".weight", TensorKind::NvFp4G16, packed, cols, packed * cols / 2);
				emit(base + ".weight_scale", TensorKind::NvFp4G16, packed, groups, packed * groups);
				emit(base + ".weight_scale_2", TensorKind::Fp32Raw, model::num_experts, 1, model::num_experts * sizeof(float));
			} else {
				auto const sr = model::num_experts * model::divide_up(rows, model::fp8_scale_block);
				auto const sc = model::divide_up(cols, model::fp8_scale_block);
				emit(base + ".weight", TensorKind::Fp8E4m3Block128, packed, cols, packed * cols);
				emit(base + ".weight_scale_inv", TensorKind::Fp32Raw, sr, sc, sr * sc * sizeof(float));
			}
		}
	};
	for (auto layer = std::uint32_t{0}; layer < model::layers; ++layer) { emit_experts(std::format("model.language_model.layers.{}.", layer)); }
	if (drafts != DraftInclusion::CoreOnly) { emit_experts("mtp.layers.0."); }
	return out;
}

/** Exact canonical directory entries written into the host-pinned `<stem>.host.qw4i` file. */
export [[nodiscard]] auto expected_baked_host_entries(PleFormat ple_format, DraftInclusion drafts) -> std::vector<ExpectedBakedEntry> {
	auto const fp8 = ple_format == PleFormat::Fp8E4m3;
	auto out = std::vector<ExpectedBakedEntry>{
	    {.name_hash = hash_tensor_name(host_embed_tokens_name), .kind = TensorKind::Bf16Raw, .rows = model::vocab,
	     .cols = model::hidden, .bytes = model::embed_host_bytes},
	    {.name_hash = hash_tensor_name(host_ple_table_name), .kind = fp8 ? TensorKind::Fp8Raw : TensorKind::Bf16Raw,
	     .rows = model::ple_total_rows, .cols = model::ple_head_dim, .bytes = fp8 ? model::ple_host_bytes_fp8 : model::ple_host_bytes_bf16},
	    {.name_hash = hash_tensor_name(host_ple_scale_name), .kind = TensorKind::Fp32Raw, .rows = 1, .cols = 1, .bytes = sizeof(float)},
	};
	if (drafts == DraftInclusion::WithMtpAndDflash2) {
		out.push_back({.name_hash = hash_tensor_name(host_df2_pred_codebook_name), .kind = TensorKind::Bf16Raw, .rows = model::vocab,
		               .cols = model::df2_sel_rank, .bytes = model::vocab * model::df2_sel_rank * 2});
	}
	return out;
}

export struct ResidentTensor { std::size_t offset; TensorKind kind; };
export struct WeightCopy { std::size_t source, destination, bytes; };
export struct ResidentLayout {
	std::unordered_map<std::uint64_t, ResidentTensor> tensors;
	std::vector<WeightCopy> copies;
	std::size_t bytes;
};

/** File offsets are absolute. Device offsets start at zero and need no space for file-only tensors. */
export [[nodiscard]] auto plan_resident(std::span<TensorEntry const> entries, std::span<ExpectedBakedEntry const> expected)
    -> std::optional<ResidentLayout> {
	if (entries.size() != expected.size()) { return std::nullopt; }
	auto lookup = std::unordered_map<std::uint64_t, ExpectedBakedEntry>{};
	lookup.reserve(expected.size());
	for (auto const& item : expected) { lookup.emplace(item.name_hash, item); }
	auto retained = std::vector<TensorEntry>{};
	retained.reserve(entries.size());
	for (auto const& e : entries) {
		auto const item = lookup.extract(e.name_hash);
		if (item.empty() || !item.mapped().matches(e)) { return std::nullopt; }
		if (item.mapped().residency == Residency::Device) { retained.push_back(e); }
	}
	// QW4I permits any directory order, interleaved tensors and holes in the payload.
	std::ranges::sort(retained, {}, &TensorEntry::offset);
	auto plan = ResidentLayout{};
	plan.tensors.reserve(retained.size());
	auto cursor = model::BumpCursor{};
	for (auto const& e : retained) {
		auto const dst = cursor.reserve(e.bytes);
		plan.tensors.emplace(e.name_hash, ResidentTensor{.offset = dst, .kind = e.kind});
		// Equal displacements permit copying alignment padding, but never assume padding after the last tensor.
		if (plan.copies.empty() || e.offset - plan.copies.back().source != dst - plan.copies.back().destination) {
			plan.copies.push_back({.source = e.offset, .destination = dst, .bytes = e.bytes});
		} else {
			plan.copies.back().bytes = cursor.offset - plan.copies.back().destination;
		}
	}
	plan.bytes = cursor.total_bytes();
	return plan;
}

export [[nodiscard]] auto matches_inventory(std::span<TensorEntry const> entries, std::span<ExpectedBakedEntry const> expected) -> bool {
	return plan_resident(entries, expected).has_value();
}

[[nodiscard]] auto is_excluded(safetensors::Tensor const& t, WeightTier tier, DraftInclusion drafts) -> bool {
	return t.name.starts_with("model.visual.") || t.name.starts_with("visual.") ||
	       (drafts == DraftInclusion::CoreOnly && t.name.starts_with("mtp.")) ||
	       (tier == WeightTier::TierA_NvFp4 && t.name.starts_with("model.language_model.layers.") && is_routed_expert_source(t.name) &&
	        t.name.ends_with(".input_scale") && t.dtype == Dtype::F32 && t.shape.empty());
}

[[nodiscard]] auto slice_for_card(TensorSpec const& spec, Card card) -> core::Result<CardSlice, BakeError> {
	core::invariant(card == Card::Zero || card == Card::One);
	auto const rows = !spec.expected_shape.empty() ? core::narrow<std::uint32_t>(spec.expected_shape.at(0)) : std::uint32_t{1};
	auto const cols = spec.expected_shape.size() >= 2 ? core::narrow<std::uint32_t>(spec.expected_shape.at(1)) : std::uint32_t{1};
	auto const ci = card == Card::Zero ? std::uint32_t{0} : std::uint32_t{1};
	auto constexpr tp = core::narrow<std::uint32_t>(model::cards);
	auto const single = [&](std::uint8_t axis, std::uint32_t begin, std::uint32_t len, std::uint32_t cr, std::uint32_t cc) {
		return CardSlice{.name = spec.name, .placement = spec.placement, .target_kind = spec.target_kind, .split_axis = axis, .slice_count = 1,
		                 .slices = {AxisSlice{.begin = begin, .length = len}, {}, {}}, .card_rows = cr, .card_cols = cc};
	};
	switch (spec.placement) {
	case Placement::Replicated: return single(0, 0, rows, rows, cols);
	case Placement::SplitRows:
		return rows % tp == 0 ? core::Result<CardSlice, BakeError>{single(0, ci * (rows / tp), rows / tp, rows / tp, cols)} : refuse(Failure::InvalidShape);
	case Placement::SplitCols:
		return cols % tp == 0 ? core::Result<CardSlice, BakeError>{single(1, ci * (cols / tp), cols / tp, rows, cols / tp)} : refuse(Failure::InvalidShape);
	case Placement::SplitGdnQkv: {
		// Q (2048) | K (2048) | V (4096): each card receives its TP2 slice of Q, K, and V.
		auto constexpr kd = core::narrow<std::uint32_t>(model::gdn_k_dim);
		auto constexpr vd = core::narrow<std::uint32_t>(model::gdn_v_dim);
		return CardSlice{.name = spec.name, .placement = spec.placement, .target_kind = spec.target_kind, .split_axis = 0, .slice_count = 3,
		                 .slices = {AxisSlice{.begin = ci * (kd / tp), .length = kd / tp},
		                            AxisSlice{.begin = kd + (ci * (kd / tp)), .length = kd / tp},
		                            AxisSlice{.begin = (2U * kd) + (ci * (vd / tp)), .length = vd / tp}},
		                 .card_rows = rows / tp, .card_cols = cols};
	}
	case Placement::HostPinned: case Placement::ValidateMetadata: case Placement::Excluded: return refuse(Failure::CorruptHeader);
	}
	std::unreachable();
}

/** Validates checkpoint tensors against the Qwen4-35B-A3B inventory and computes balanced TP2 Card 0 / Card 1 slices. */
export [[nodiscard]] auto plan_shards(std::span<safetensors::Tensor const> available, WeightTier tier, DenseFormat dense_format,
                                      PleFormat ple_format, DraftInclusion drafts) -> core::Result<ShardPlan, BakeError> {
	auto const inventory = expected_inventory(tier, dense_format, ple_format, drafts);
	auto by_name = std::unordered_map<std::string_view, std::size_t>{};
	by_name.reserve(inventory.size());
	for (auto i = std::size_t{0}; i < inventory.size(); ++i) { by_name.emplace(inventory.at(i).name, i); }
	auto present = std::vector<bool>(inventory.size(), false);
	auto excluded = std::vector<std::string>{};
	auto seen_excluded = std::unordered_set<std::string_view>{};
	for (auto const& t : available) {
		if (is_excluded(t, tier, drafts)) {
			if (!seen_excluded.insert(t.name).second) { return refuse(Failure::DuplicateTensor); }
			excluded.push_back(t.name);
			continue;
		}
		auto const it = by_name.find(t.name);
		if (it == by_name.end()) { return refuse(Failure::UnknownTensor); }
		if (present.at(it->second)) { return refuse(Failure::DuplicateTensor); }
		auto const& spec = inventory.at(it->second);
		if (t.dtype != spec.expected_dtype) { return refuse(Failure::DtypeMismatch); }
		if (t.shape != spec.expected_shape) { return refuse(Failure::ShapeMismatch); }
		present.at(it->second) = true;
	}
	if (std::ranges::contains(present, false)) { return refuse(Failure::MissingTensor); }
	auto plan = ShardPlan{.tier = tier, .dense_format = dense_format, .ple_format = ple_format, .card_zero = {}, .card_one = {},
	                      .host_tensors = {}, .metadata_tensors = {}, .excluded_tensors = std::move(excluded)};
	plan.card_zero.reserve(inventory.size());
	plan.card_one.reserve(inventory.size());
	for (auto const& spec : inventory) {
		if (spec.placement == Placement::HostPinned) { plan.host_tensors.push_back(spec.name); continue; }
		if (spec.placement == Placement::ValidateMetadata) { plan.metadata_tensors.push_back(spec.name); continue; }
		auto s0 = slice_for_card(spec, Card::Zero);
		auto s1 = slice_for_card(spec, Card::One);
		if (!s0) { return std::unexpected(s0.error()); }
		if (!s1) { return std::unexpected(s1.error()); }
		plan.card_zero.push_back(std::move(*s0));
		plan.card_one.push_back(std::move(*s1));
	}
	return plan;
}

}
