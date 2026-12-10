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
export inline constexpr std::uint32_t qwen4_vocab_per_card = core::narrow<std::uint32_t>(model::vocab_per_card);
export inline constexpr std::uint32_t qwen4_hc_count = core::narrow<std::uint32_t>(model::hc_count);
export inline constexpr std::uint32_t qwen4_hc_hidden = core::narrow<std::uint32_t>(model::hc_hidden);
export inline constexpr std::uint32_t qwen4_hc_lowrank = core::narrow<std::uint32_t>(model::hc_lowrank);
export inline constexpr std::uint32_t qwen4_ple_layer = core::narrow<std::uint32_t>(model::ple_layer_idx);
export inline constexpr std::uint32_t qwen4_ple_rows = core::narrow<std::uint32_t>(model::ple_total_rows);
export inline constexpr std::uint32_t qwen4_ple_head_dim = core::narrow<std::uint32_t>(model::ple_head_dim);
export inline constexpr std::uint32_t qwen4_gdn_k_heads = core::narrow<std::uint32_t>(model::gdn_k_heads);
export inline constexpr std::uint32_t qwen4_gdn_v_heads = core::narrow<std::uint32_t>(model::gdn_v_heads);
export inline constexpr std::uint32_t qwen4_gdn_head_dim = core::narrow<std::uint32_t>(model::gdn_head_dim);
export inline constexpr std::uint32_t qwen4_gdn_qkv = core::narrow<std::uint32_t>(model::gdn_conv_channels);
export inline constexpr std::uint32_t qwen4_gdn_conv_k = core::narrow<std::uint32_t>(model::gdn_conv_k);
export inline constexpr std::uint32_t qwen4_ple_conv_k = core::narrow<std::uint32_t>(model::ple_conv_k);
export inline constexpr std::uint32_t qwen4_qsa_q_heads = core::narrow<std::uint32_t>(model::qsa_q_heads);
export inline constexpr std::uint32_t qwen4_qsa_kv_heads = core::narrow<std::uint32_t>(model::qsa_kv_heads);
export inline constexpr std::uint32_t qwen4_qsa_head_dim = core::narrow<std::uint32_t>(model::qsa_head_dim);
export inline constexpr std::uint32_t qwen4_idx_heads = core::narrow<std::uint32_t>(model::idx_q_heads + model::idx_kv_heads);
export inline constexpr std::uint32_t qwen4_idx_head_dim = core::narrow<std::uint32_t>(model::idx_head_dim);
export inline constexpr std::uint32_t qwen4_num_experts = core::narrow<std::uint32_t>(model::num_experts);
export inline constexpr std::uint32_t qwen4_moe_inter = core::narrow<std::uint32_t>(model::moe_inter);
export inline constexpr std::uint32_t qwen4_shared_inter = core::narrow<std::uint32_t>(model::shared_inter);
export inline constexpr std::uint32_t qwen4_df2_layers = core::narrow<std::uint32_t>(model::df2_layers);
export inline constexpr std::uint32_t qwen4_df2_kv_dim = core::narrow<std::uint32_t>(model::df2_kv_heads * model::df2_head_dim);
export inline constexpr std::uint32_t qwen4_df2_inter = core::narrow<std::uint32_t>(model::df2_inter);
export inline constexpr std::uint32_t qwen4_df2_sel_rank = core::narrow<std::uint32_t>(model::df2_sel_rank);

static_assert(qwen4_gdn_qkv == 8192);
static_assert(qwen4_vocab_per_card == 124'160);
static_assert(model::cards == 2, "TP2 shard planner splits across exactly two cards");

/** Which speculative drafter weights a checkpoint bake includes alongside the 40-layer Qwen4 trunk. */
export enum class DraftInclusion : std::uint8_t {
	CoreOnly,
	WithMtp,
	WithMtpAndDflash2,
};

/** How a checkpoint tensor distributes across the two tensor-parallel RTX 3090 cards and host RAM. */
export enum class Placement : std::uint8_t {
	HostPinned,
	Replicated,
	SplitRows,
	SplitCols,
	SplitGdnQkv,
	Excluded,
};

/** Decoder token-mixer kind for each Qwen4 layer (`layer % 4 == 3` is QSA, otherwise GDN). */
export enum class LayerKind : std::uint8_t {
	Gdn,
	Qsa,
};

export [[nodiscard]] constexpr auto layer_kind(std::uint32_t layer_index) -> LayerKind {
	return model::is_qsa_layer(core::narrow<int>(layer_index)) ? LayerKind::Qsa : LayerKind::Gdn;
}

/** One half-open slice `[begin, begin + length)` along a tensor's split axis. */
export struct AxisSlice {
	std::uint32_t begin;
	std::uint32_t length;

	[[nodiscard]] constexpr auto operator==(AxisSlice const&) const -> bool = default;
};

/** Expected specification of one checkpoint tensor for a given tier and dense format. */
export struct TensorSpec {
	std::string name;
	safetensors::Dtype expected_dtype;
	std::vector<std::size_t> expected_shape;
	Placement placement;
	TensorKind target_kind;

	[[nodiscard]] auto operator==(TensorSpec const&) const -> bool = default;
};

/** One card's slice of a checkpoint tensor in the TP2 shard plan. */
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

/** Complete, validated TP2 shard plan for both GPUs plus host-pinned tables and excluded ViT tensors. */
export struct ShardPlan {
	WeightTier tier;
	DenseFormat dense_format;
	std::vector<CardSlice> card_zero;
	std::vector<CardSlice> card_one;
	std::vector<std::string> host_tensors;
	std::vector<std::string> excluded_tensors;

	[[nodiscard]] auto operator==(ShardPlan const&) const -> bool = default;
};

[[nodiscard]] constexpr auto dense_target_kind(DenseFormat dense_format) -> TensorKind {
	switch (dense_format) {
	case DenseFormat::Int8PerChan:
		return TensorKind::Int8PerChan;
	case DenseFormat::Bf16:
		return TensorKind::Bf16Mma;
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto expert_target_kind(WeightTier tier) -> TensorKind {
	switch (tier) {
	case WeightTier::TierA_NvFp4:
		return TensorKind::NvFp4G16;
	case WeightTier::TierB_OfficialFp8:
		return TensorKind::Fp8E4m3Block128;
	}
	std::unreachable();
}

auto push_spec(std::vector<TensorSpec>& out, std::string name, safetensors::Dtype dtype, std::initializer_list<std::size_t> shape,
               Placement placement, TensorKind target_kind) -> void {
	out.push_back(TensorSpec{
	    .name = std::move(name),
	    .expected_dtype = dtype,
	    .expected_shape = std::vector<std::size_t>(shape),
	    .placement = placement,
	    .target_kind = target_kind,
	});
}

auto append_qsa_tensors(std::vector<TensorSpec>& out, std::string_view prefix, TensorKind dense_kind) -> void {
	using safetensors::Dtype;
	auto constexpr q_proj_rows = std::size_t{qwen4_qsa_q_heads} * 2 * qwen4_qsa_head_dim;
	auto constexpr kv_proj_rows = std::size_t{qwen4_qsa_kv_heads} * qwen4_qsa_head_dim;
	auto constexpr o_proj_cols = std::size_t{qwen4_qsa_q_heads} * qwen4_qsa_head_dim;
	auto constexpr idx_rows = std::size_t{qwen4_idx_heads} * qwen4_idx_head_dim;
	push_spec(out, std::format("{}self_attn.q_proj.weight", prefix), Dtype::Bf16, {q_proj_rows, qwen4_hidden}, Placement::SplitRows,
	          dense_kind);
	push_spec(out, std::format("{}self_attn.k_proj.weight", prefix), Dtype::Bf16, {kv_proj_rows, qwen4_hidden}, Placement::SplitRows,
	          dense_kind);
	push_spec(out, std::format("{}self_attn.v_proj.weight", prefix), Dtype::Bf16, {kv_proj_rows, qwen4_hidden}, Placement::SplitRows,
	          dense_kind);
	push_spec(out, std::format("{}self_attn.q_norm.weight", prefix), Dtype::Bf16, {qwen4_qsa_head_dim}, Placement::Replicated,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}self_attn.k_norm.weight", prefix), Dtype::Bf16, {qwen4_qsa_head_dim}, Placement::Replicated,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}self_attn.o_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, o_proj_cols}, Placement::SplitCols,
	          dense_kind);
	push_spec(out, std::format("{}self_attn.indexer.qk_proj.weight", prefix), Dtype::Bf16, {idx_rows, qwen4_hidden}, Placement::Replicated,
	          TensorKind::Bf16Mma);
	push_spec(out, std::format("{}self_attn.indexer.q_norm.weight", prefix), Dtype::Bf16, {qwen4_idx_head_dim}, Placement::Replicated,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}self_attn.indexer.k_norm.weight", prefix), Dtype::Bf16, {qwen4_idx_head_dim}, Placement::Replicated,
	          TensorKind::Bf16Raw);
}

auto append_gdn_tensors(std::vector<TensorSpec>& out, std::string_view prefix, TensorKind dense_kind) -> void {
	using safetensors::Dtype;
	auto constexpr v_features = std::size_t{qwen4_gdn_v_heads} * qwen4_gdn_head_dim;
	push_spec(out, std::format("{}linear_attn.in_proj_qkv.weight", prefix), Dtype::Bf16, {qwen4_gdn_qkv, qwen4_hidden},
	          Placement::SplitGdnQkv, dense_kind);
	push_spec(out, std::format("{}linear_attn.in_proj_z.weight", prefix), Dtype::Bf16, {v_features, qwen4_hidden}, Placement::SplitRows,
	          dense_kind);
	push_spec(out, std::format("{}linear_attn.in_proj_a.weight", prefix), Dtype::Bf16, {qwen4_gdn_v_heads, qwen4_hidden},
	          Placement::SplitRows, TensorKind::Bf16Mma);
	push_spec(out, std::format("{}linear_attn.in_proj_b.weight", prefix), Dtype::Bf16, {qwen4_gdn_v_heads, qwen4_hidden},
	          Placement::SplitRows, TensorKind::Bf16Mma);
	push_spec(out, std::format("{}linear_attn.conv1d.weight", prefix), Dtype::Bf16, {qwen4_gdn_qkv, 1, qwen4_gdn_conv_k},
	          Placement::SplitGdnQkv, TensorKind::Bf16Raw);
	push_spec(out, std::format("{}linear_attn.A_log", prefix), Dtype::F32, {qwen4_gdn_v_heads}, Placement::SplitRows, TensorKind::Fp32Raw);
	push_spec(out, std::format("{}linear_attn.dt_bias", prefix), Dtype::F32, {qwen4_gdn_v_heads}, Placement::SplitRows,
	          TensorKind::Fp32Raw);
	push_spec(out, std::format("{}linear_attn.norm.weight", prefix), Dtype::Bf16, {qwen4_gdn_head_dim}, Placement::Replicated,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}linear_attn.out_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, v_features}, Placement::SplitCols,
	          dense_kind);
}

auto append_hc_tensors(std::vector<TensorSpec>& out, std::string_view prefix, TensorKind dense_kind) -> void {
	using safetensors::Dtype;
	push_spec(out, std::format("{}norm.weight", prefix), Dtype::Bf16, {qwen4_hc_count, qwen4_hidden}, Placement::Replicated,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}down_proj.weight", prefix), Dtype::Bf16, {qwen4_hc_lowrank, qwen4_hc_hidden}, Placement::Replicated,
	          dense_kind);
	push_spec(out, std::format("{}up_proj.weight", prefix), Dtype::Bf16, {qwen4_hc_hidden, qwen4_hc_lowrank}, Placement::Replicated,
	          dense_kind);
	push_spec(out, std::format("{}inj_proj.weight", prefix), Dtype::Bf16, {qwen4_hc_count, qwen4_hc_hidden}, Placement::Replicated,
	          TensorKind::Bf16Raw);
}

auto append_moe_tensors(std::vector<TensorSpec>& out, std::string_view prefix, WeightTier tier, TensorKind dense_kind) -> void {
	using safetensors::Dtype;
	push_spec(out, std::format("{}mlp.gate.weight", prefix), Dtype::Bf16, {qwen4_num_experts, qwen4_hidden}, Placement::Replicated,
	          TensorKind::Bf16Mma);
	push_spec(out, std::format("{}mlp.shared_expert_gate.weight", prefix), Dtype::Bf16, {1, qwen4_hidden}, Placement::Replicated,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}mlp.shared_expert.gate_proj.weight", prefix), Dtype::Bf16, {qwen4_shared_inter, qwen4_hidden},
	          Placement::SplitRows, dense_kind);
	push_spec(out, std::format("{}mlp.shared_expert.up_proj.weight", prefix), Dtype::Bf16, {qwen4_shared_inter, qwen4_hidden},
	          Placement::SplitRows, dense_kind);
	push_spec(out, std::format("{}mlp.shared_expert.down_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, qwen4_shared_inter},
	          Placement::SplitCols, dense_kind);

	auto const exp_kind = expert_target_kind(tier);
	auto const append_expert_proj = [&](std::uint32_t expert, std::string_view proj, std::size_t rows, std::size_t cols,
	                                    Placement placement) {
		auto const base = std::format("{}mlp.experts.{}.{}", prefix, expert, proj);
		if (tier == WeightTier::TierA_NvFp4) {
			push_spec(out, std::format("{}.weight", base), Dtype::U8, {rows, cols / 2}, placement, exp_kind);
			push_spec(out, std::format("{}.weight_scale", base), Dtype::F8E4M3, {rows, cols / model::nvfp4_scale_group}, placement,
			          exp_kind);
			push_spec(out, std::format("{}.weight_scale_2", base), Dtype::F32, {}, Placement::Replicated, TensorKind::Fp32Raw);
		} else {
			push_spec(out, std::format("{}.weight", base), Dtype::F8E4M3, {rows, cols}, placement, exp_kind);
			push_spec(out, std::format("{}.weight_scale_inv", base), Dtype::F32,
			          {model::divide_up(rows, model::fp8_scale_block), model::divide_up(cols, model::fp8_scale_block)}, placement,
			          TensorKind::Fp32Raw);
		}
	};
	for (auto expert = std::uint32_t{0}; expert < qwen4_num_experts; ++expert) {
		append_expert_proj(expert, "gate_proj", qwen4_moe_inter, qwen4_hidden, Placement::SplitRows);
		append_expert_proj(expert, "up_proj", qwen4_moe_inter, qwen4_hidden, Placement::SplitRows);
		append_expert_proj(expert, "down_proj", qwen4_hidden, qwen4_moe_inter, Placement::SplitCols);
	}
}

/**
 * Exact compile-time tensor count of the Qwen4-35B-A3B checkpoint inventory for `tier` and `drafts`.
 * @limitKind derived
 * @owner src/bake/shard_plan.cc
 * @unit tensors
 * @scope exact capacity reserved by `expected_inventory`
 * @derivation Sum of global (5) + PLE (7) + `model::layers` * (2 HC * 4 + mixer * 9 + MoE) + optional MTP + optional DFlash2
 * @from device/model.h engine::model::{layers, qsa_layers, gdn_layers, num_experts, mtp_layers, df2_layers}
 */
export [[nodiscard]] constexpr auto expected_tensor_count(WeightTier tier, DraftInclusion drafts) -> std::size_t {
	constexpr auto global_tensors = std::size_t{5};
	constexpr auto ple_tensors = std::size_t{7};
	constexpr auto hc_tensors = std::size_t{4};
	constexpr auto qsa_tensors = std::size_t{9};
	constexpr auto gdn_tensors = std::size_t{9};
	constexpr auto shared_moe_tensors = std::size_t{5};
	constexpr auto expert_projections = std::size_t{3};
	auto const tensors_per_expert_proj = tier == WeightTier::TierA_NvFp4 ? std::size_t{3} : std::size_t{2};
	auto const moe_tensors = shared_moe_tensors + (model::num_experts * expert_projections * tensors_per_expert_proj);

	auto total = global_tensors + ple_tensors + (model::layers * 2 * hc_tensors) + (model::qsa_layers * qsa_tensors) +
	             (model::gdn_layers * gdn_tensors) + (model::layers * moe_tensors);
	if (drafts == DraftInclusion::WithMtp || drafts == DraftInclusion::WithMtpAndDflash2) {
		constexpr auto mtp_head_tensors = std::size_t{4};
		total += model::mtp_layers * (mtp_head_tensors + qsa_tensors + moe_tensors);
	}
	if (drafts == DraftInclusion::WithMtpAndDflash2) {
		constexpr auto df2_top_tensors = std::size_t{6};
		constexpr auto df2_layer_tensors = std::size_t{11};
		total += df2_top_tensors + (model::df2_layers * df2_layer_tensors);
	}
	return total;
}

static_assert(expected_tensor_count(WeightTier::TierA_NvFp4, DraftInclusion::WithMtpAndDflash2) == 95'435);
static_assert(expected_tensor_count(WeightTier::TierB_OfficialFp8, DraftInclusion::CoreOnly) == 62'332);

/** Builds the complete Qwen4-35B-A3B checkpoint tensor inventory for the chosen precision tier and drafter set. */
export [[nodiscard]] auto expected_inventory(WeightTier tier, DenseFormat dense_format, DraftInclusion drafts) -> std::vector<TensorSpec> {
	using safetensors::Dtype;
	auto const dense_kind = dense_target_kind(dense_format);
	auto const expected_count = expected_tensor_count(tier, drafts);
	auto out = std::vector<TensorSpec>{};
	out.reserve(expected_count);

	push_spec(out, "model.embed_tokens.weight", Dtype::Bf16, {qwen4_vocab, qwen4_hidden}, Placement::HostPinned, TensorKind::Bf16Raw);
	push_spec(out, "model.final_hc.norm.weight", Dtype::Bf16, {qwen4_hc_count, qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
	push_spec(out, "model.final_hc.down_proj.weight", Dtype::Bf16, {qwen4_hc_lowrank, qwen4_hc_hidden}, Placement::Replicated, dense_kind);
	push_spec(out, "model.final_hc.up_proj.weight", Dtype::Bf16, {qwen4_hc_hidden, qwen4_hc_lowrank}, Placement::Replicated, dense_kind);
	push_spec(out, "lm_head.weight", Dtype::Bf16, {qwen4_vocab, qwen4_hidden}, Placement::SplitRows, TensorKind::LmHeadPlaneHi4);

	// Layer-2 PLE / N-gram Engram weights (layer_idx == model::ple_layer_idx).
	auto const ple_table_dtype = (tier == WeightTier::TierB_OfficialFp8) ? Dtype::F8E4M3 : Dtype::Bf16;
	auto const ple_prefix = std::format("model.layers.{}.ple.", qwen4_ple_layer);
	push_spec(out, std::format("{}embed.weight", ple_prefix), ple_table_dtype, {qwen4_ple_rows, qwen4_ple_head_dim}, Placement::HostPinned,
	          TensorKind::Bf16Raw);
	push_spec(out, std::format("{}key_proj.weight", ple_prefix), Dtype::Bf16, {qwen4_hc_hidden, qwen4_hidden}, Placement::Replicated,
	          TensorKind::Bf16Mma);
	push_spec(out, std::format("{}val_proj.weight", ple_prefix), Dtype::Bf16, {qwen4_hidden, qwen4_hidden}, Placement::Replicated,
	          TensorKind::Bf16Mma);
	push_spec(out, std::format("{}key_norm.weight", ple_prefix), Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
	push_spec(out, std::format("{}query_norm.weight", ple_prefix), Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
	push_spec(out, std::format("{}conv_norm.weight", ple_prefix), Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
	push_spec(out, std::format("{}conv1d.weight", ple_prefix), Dtype::Bf16, {qwen4_hc_hidden, 1, qwen4_ple_conv_k}, Placement::Replicated,
	          TensorKind::Bf16Raw);

	for (auto layer = std::uint32_t{0}; layer < qwen4_layers; ++layer) {
		auto const prefix = std::format("model.layers.{}.", layer);
		append_hc_tensors(out, std::format("{}attn_hc.", prefix), dense_kind);
		append_hc_tensors(out, std::format("{}moe_hc.", prefix), dense_kind);
		if (layer_kind(layer) == LayerKind::Qsa) {
			append_qsa_tensors(out, prefix, dense_kind);
		} else {
			append_gdn_tensors(out, prefix, dense_kind);
		}
		append_moe_tensors(out, prefix, tier, dense_kind);
	}

	if (drafts == DraftInclusion::WithMtp || drafts == DraftInclusion::WithMtpAndDflash2) {
		push_spec(out, "mtp.fc.weight", Dtype::Bf16, {qwen4_hidden, std::size_t{2} * qwen4_hidden}, Placement::SplitCols, dense_kind);
		push_spec(out, "mtp.pre_fc_norm_embedding.weight", Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
		push_spec(out, "mtp.pre_fc_norm_hidden.weight", Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
		push_spec(out, "mtp.norm.weight", Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
		append_qsa_tensors(out, "mtp.layers.0.", dense_kind);
		append_moe_tensors(out, "mtp.layers.0.", tier, dense_kind);
	}

	if (drafts == DraftInclusion::WithMtpAndDflash2) {
		// DFlash2 5-layer body stays BF16 unconditionally (quantizing it degrades code acceptance).
		auto constexpr df2_fc_cols = std::size_t{qwen4_df2_layers} * qwen4_hidden;
		push_spec(out, "dflash.fc.weight", Dtype::Bf16, {qwen4_hidden, df2_fc_cols}, Placement::Replicated, TensorKind::Bf16Mma);
		push_spec(out, "dflash.norm.weight", Dtype::Bf16, {qwen4_hidden}, Placement::Replicated, TensorKind::Bf16Raw);
		push_spec(out, "dflash.lm_head.weight", Dtype::Bf16, {qwen4_vocab, qwen4_hidden}, Placement::SplitRows, TensorKind::LmHeadPlaneHi4);
		push_spec(out, "dflash.selector.hidden_proj.weight", Dtype::Bf16, {qwen4_df2_sel_rank, qwen4_hidden}, Placement::Replicated,
		          TensorKind::Bf16Mma);
		push_spec(out, "dflash.selector.pred_embed.weight", Dtype::Bf16, {qwen4_vocab, qwen4_df2_sel_rank}, Placement::Replicated,
		          TensorKind::Bf16Raw);
		push_spec(out, "dflash.selector.succ_embed.weight", Dtype::Bf16, {qwen4_vocab, qwen4_df2_sel_rank}, Placement::Replicated,
		          TensorKind::Bf16Raw);
		for (auto layer = std::uint32_t{0}; layer < qwen4_df2_layers; ++layer) {
			auto const prefix = std::format("dflash.layers.{}.", layer);
			push_spec(out, std::format("{}input_layernorm.weight", prefix), Dtype::Bf16, {qwen4_hidden}, Placement::Replicated,
			          TensorKind::Bf16Raw);
			push_spec(out, std::format("{}post_attention_layernorm.weight", prefix), Dtype::Bf16, {qwen4_hidden}, Placement::Replicated,
			          TensorKind::Bf16Raw);
			push_spec(out, std::format("{}self_attn.q_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, qwen4_hidden},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}self_attn.k_proj.weight", prefix), Dtype::Bf16, {qwen4_df2_kv_dim, qwen4_hidden},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}self_attn.v_proj.weight", prefix), Dtype::Bf16, {qwen4_df2_kv_dim, qwen4_hidden},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}self_attn.o_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, qwen4_hidden},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}self_attn.delta_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, qwen4_hidden},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}mlp.gate_proj.weight", prefix), Dtype::Bf16, {qwen4_df2_inter, qwen4_hidden},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}mlp.up_proj.weight", prefix), Dtype::Bf16, {qwen4_df2_inter, qwen4_hidden}, Placement::Replicated,
			          TensorKind::Bf16Mma);
			push_spec(out, std::format("{}mlp.down_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, qwen4_df2_inter},
			          Placement::Replicated, TensorKind::Bf16Mma);
			push_spec(out, std::format("{}mlp.delta_proj.weight", prefix), Dtype::Bf16, {qwen4_hidden, qwen4_hidden}, Placement::Replicated,
			          TensorKind::Bf16Mma);
		}
	}
	core::invariant(out.size() == expected_count);
	return out;
}

[[nodiscard]] auto is_excluded_visual(std::string_view name) -> bool {
	return name.starts_with("model.visual.") || name.starts_with("visual.");
}

[[nodiscard]] auto slice_for_card(TensorSpec const& spec, Card card) -> core::Result<CardSlice, BakeError> {
	auto const rank = spec.expected_shape.size();
	auto const rows = rank >= 1 ? core::narrow<std::uint32_t>(spec.expected_shape.at(0)) : std::uint32_t{1};
	auto const cols = rank >= 2 ? core::narrow<std::uint32_t>(spec.expected_shape.at(1)) : std::uint32_t{1};
	auto const card_idx = card == Card::Zero ? std::uint32_t{0} : std::uint32_t{1};
	auto constexpr tp_cards = core::narrow<std::uint32_t>(model::cards);

	switch (spec.placement) {
	case Placement::Replicated:
		return CardSlice{
		    .name = spec.name,
		    .placement = spec.placement,
		    .target_kind = spec.target_kind,
		    .split_axis = 0,
		    .slice_count = 1,
		    .slices = {AxisSlice{.begin = 0, .length = rows}, AxisSlice{}, AxisSlice{}},
		    .card_rows = rows,
		    .card_cols = cols,
		};
	case Placement::SplitRows: {
		if (rows % tp_cards != 0) {
			return refuse(Failure::InvalidShape);
		}
		auto const half = rows / tp_cards;
		return CardSlice{
		    .name = spec.name,
		    .placement = spec.placement,
		    .target_kind = spec.target_kind,
		    .split_axis = 0,
		    .slice_count = 1,
		    .slices = {AxisSlice{.begin = card_idx * half, .length = half}, AxisSlice{}, AxisSlice{}},
		    .card_rows = half,
		    .card_cols = cols,
		};
	}
	case Placement::SplitCols: {
		if (cols % tp_cards != 0) {
			return refuse(Failure::InvalidShape);
		}
		auto const half = cols / tp_cards;
		return CardSlice{
		    .name = spec.name,
		    .placement = spec.placement,
		    .target_kind = spec.target_kind,
		    .split_axis = 1,
		    .slice_count = 1,
		    .slices = {AxisSlice{.begin = card_idx * half, .length = half}, AxisSlice{}, AxisSlice{}},
		    .card_rows = rows,
		    .card_cols = half,
		};
	}
	case Placement::SplitGdnQkv: {
		// Q (2048) | K (2048) | V (4096): each card receives its TP2 slice of Q, K, and V.
		auto constexpr q_len = qwen4_gdn_k_heads * qwen4_gdn_head_dim;
		auto constexpr k_len = qwen4_gdn_k_heads * qwen4_gdn_head_dim;
		auto constexpr v_len = qwen4_gdn_v_heads * qwen4_gdn_head_dim;
		auto const s0 = AxisSlice{.begin = card_idx * (q_len / tp_cards), .length = q_len / tp_cards};
		auto const s1 = AxisSlice{.begin = q_len + (card_idx * (k_len / tp_cards)), .length = k_len / tp_cards};
		auto const s2 = AxisSlice{.begin = q_len + k_len + (card_idx * (v_len / tp_cards)), .length = v_len / tp_cards};
		return CardSlice{
		    .name = spec.name,
		    .placement = spec.placement,
		    .target_kind = spec.target_kind,
		    .split_axis = 0,
		    .slice_count = 3,
		    .slices = {s0, s1, s2},
		    .card_rows = rows / tp_cards,
		    .card_cols = cols,
		};
	}
	case Placement::HostPinned:
	case Placement::Excluded:
		return refuse(Failure::CorruptHeader);
	}
	std::unreachable();
}

/**
 * Validates every tensor from a Qwen4 safetensors checkpoint against the exact Qwen4-35B-A3B inventory and computes
 * balanced TP2 Card 0 / Card 1 slices, host-pinned tables, and excluded ViT tensors. Fails closed on missing,
 * duplicate, unknown, wrong-dtype, or wrong-shape tensors.
 */
export [[nodiscard]] auto plan_shards(std::span<safetensors::Tensor const> available, WeightTier tier, DenseFormat dense_format,
                                      DraftInclusion drafts) -> core::Result<ShardPlan, BakeError> {
	auto const inventory = expected_inventory(tier, dense_format, drafts);
	auto index_by_name = std::unordered_map<std::string_view, std::size_t>{};
	index_by_name.reserve(inventory.size());
	for (auto index = std::size_t{0}; index < inventory.size(); ++index) {
		index_by_name.emplace(inventory.at(index).name, index);
	}

	auto present = std::vector<bool>(inventory.size(), false);
	auto excluded = std::vector<std::string>{};
	auto seen_excluded = std::unordered_set<std::string_view>{};

	for (auto const& tensor : available) {
		if (is_excluded_visual(tensor.name)) {
			if (!seen_excluded.insert(tensor.name).second) {
				return refuse(Failure::DuplicateTensor);
			}
			excluded.push_back(tensor.name);
			continue;
		}
		auto const found = index_by_name.find(tensor.name);
		if (found == index_by_name.end()) {
			return refuse(Failure::UnknownTensor);
		}
		auto const spec_index = found->second;
		if (present.at(spec_index)) {
			return refuse(Failure::DuplicateTensor);
		}
		auto const& spec = inventory.at(spec_index);
		if (tensor.dtype != spec.expected_dtype) {
			return refuse(Failure::DtypeMismatch);
		}
		if (tensor.shape != spec.expected_shape) {
			return refuse(Failure::ShapeMismatch);
		}
		present.at(spec_index) = true;
	}

	for (auto const hit : present) {
		if (!hit) {
			return refuse(Failure::MissingTensor);
		}
	}

	auto plan = ShardPlan{
	    .tier = tier,
	    .dense_format = dense_format,
	    .card_zero = {},
	    .card_one = {},
	    .host_tensors = {},
	    .excluded_tensors = std::move(excluded),
	};
	plan.card_zero.reserve(inventory.size());
	plan.card_one.reserve(inventory.size());

	for (auto const& spec : inventory) {
		if (spec.placement == Placement::HostPinned) {
			plan.host_tensors.push_back(spec.name);
			continue;
		}
		auto slice0 = slice_for_card(spec, Card::Zero);
		auto slice1 = slice_for_card(spec, Card::One);
		if (!slice0) {
			return std::unexpected(slice0.error());
		}
		if (!slice1) {
			return std::unexpected(slice1.error());
		}
		plan.card_zero.push_back(std::move(*slice0));
		plan.card_one.push_back(std::move(*slice1));
	}
	return plan;
}

}
