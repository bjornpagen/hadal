// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:weights;

import std;
import engine.bake;
import engine.core;
import engine.driver;
import engine.hugepage;
import engine.model;
import engine.qwen4_draft;
import engine.qwen4_mega;
import engine.qwen4_prefill;
import engine.sampling;
import :error;
import :image;

namespace engine::engine {

/** Reinterprets a CUDA `CUdeviceptr` into a matching-width pointer field of a foreign POD kernel parameter struct. */
export template<class Dst>
auto bind_device(Dst& field, driver::CUdeviceptr address) -> void {
	static_assert(sizeof(Dst) == sizeof(driver::CUdeviceptr));
	field = std::bit_cast<Dst>(address);
}

/** Extracts the raw `CUdeviceptr` from a matching-width pointer field of a foreign POD kernel parameter struct. */
export template<class Src>
[[nodiscard]] auto device_address_of(Src field) -> driver::CUdeviceptr {
	static_assert(sizeof(Src) == sizeof(driver::CUdeviceptr));
	return std::bit_cast<driver::CUdeviceptr>(field);
}

export inline constexpr std::size_t presence_card_words = qwen4_mega::lm_head_mask_words_u32;
export inline constexpr std::size_t presence_full_words = 2 * presence_card_words;
export inline constexpr std::size_t weight_upload_chunk_bytes = std::size_t{16} * 1024 * 1024;

/** Compile-time 128-byte-aligned layout of all per-card persistent state, tables, masks, and weight descriptors inside `state_slabs[c]`. */
export struct DeviceStateLayout {
	std::size_t gdn_states;
	std::size_t gdn_conv_states;
	std::size_t ple_conv_states;
	std::size_t dflash2_rings;
	std::size_t dflash2_ws;
	std::size_t idx_k_tail;
	std::size_t block_tables;
	std::size_t token_ids;
	std::size_t row_slots;
	std::size_t row_positions;
	std::size_t sampling_rules;
	std::size_t presence_penalties;
	std::size_t presence_bitsets;
	std::size_t prefill_presence_bitset;
	std::size_t grammar_mask;
	std::size_t mega_weights;
	std::size_t dflash2_weights;
	std::size_t total_bytes;
};

[[nodiscard]] consteval auto make_device_state_layout() -> DeviceStateLayout {
	auto bump = model::BumpCursor{};
	constexpr auto u32 = sizeof(std::uint32_t);
	auto l = DeviceStateLayout{};
	l.gdn_states = bump.reserve(model::slots * model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32));
	l.gdn_conv_states = bump.reserve(model::slots * model::gdn_conv_bytes_per_slot());
	l.ple_conv_states = bump.reserve(model::slots * model::ple_conv_bytes_per_slot());
	l.dflash2_rings = bump.reserve(model::slots * model::df2_ring_bytes_per_slot());
	l.dflash2_ws = bump.reserve(qwen4_draft::df2_workspace.total_bytes);
	l.idx_k_tail = bump.reserve(model::slots * model::idx_k_tail_bytes_per_slot());
	l.block_tables = bump.reserve(model::slots * model::kv_table_blocks * u32);
	l.token_ids = bump.reserve(qwen4_prefill::default_max_chunk_tokens * u32);
	l.row_slots = bump.reserve(model::max_verify_rows * u32);
	l.row_positions = bump.reserve(model::max_verify_rows * u32);
	l.sampling_rules = bump.reserve(model::slots * sizeof(sampling::Rule));
	l.presence_penalties = bump.reserve(model::slots * sizeof(float));
	l.presence_bitsets = bump.reserve(model::slots * presence_card_words * u32);
	l.prefill_presence_bitset = bump.reserve(presence_full_words * u32);
	l.grammar_mask = bump.reserve(model::max_verify_rows * presence_card_words * u32);
	l.mega_weights = bump.reserve(sizeof(qwen4_mega::MegaWeights));
	l.dflash2_weights = bump.reserve(sizeof(qwen4_draft::Dflash2Weights));
	l.total_bytes = bump.total_bytes();
	return l;
}

export inline constexpr DeviceStateLayout device_state_layout = make_device_state_layout();
static_assert(model::allocated(device_state_layout.total_bytes) == model::tier_a_budget.slot_state,
              "every persistent slot state, DFlash2 workspace, table, mask, and weight table fits in slot_state");
static_assert(device_state_layout.dflash2_ws % model::l2_line_bytes == 0 &&
              device_state_layout.mega_weights % model::l2_line_bytes == 0);

/** Resolved host-cached weight tables for one GPU card (mirrored into device `state_slabs[c]` for kernel reads). */
export struct CardWeightTables {
	qwen4_mega::MegaWeights mega{};
	std::optional<qwen4_draft::Dflash2Weights> dflash2;
};

struct TensorResolver {
	BakedBundle const& bundle;
	model::Card card;
	driver::CUdeviceptr slab_base;
	std::uint64_t payload_offset;
	bake::TensorKind dense_kind;

	[[nodiscard]] auto require(std::string_view name, bake::TensorKind kind) const
	    -> core::Result<std::pair<driver::CUdeviceptr, DirectoryEntry>, EngineError> {
		auto const entry = bundle.find_card_tensor(card, name);
		if (!entry) {
			return refuse(EngineFault::ImageInvalid,
			              std::format("card {} QW4I image missing required tensor '{}'", std::to_underlying(card), name));
		}
		if (entry->kind != kind) {
			return refuse(EngineFault::ImageInvalid,
			              std::format("card {} tensor '{}' has kind {}, expected {}", std::to_underlying(card), name,
			                          std::to_underlying(entry->kind), std::to_underlying(kind)));
		}
		return std::pair{slab_base + (entry->offset - payload_offset), *entry};
	}

	template<class Ptr>
	[[nodiscard]] auto bind_one(Ptr& dst, std::string_view name, bake::TensorKind kind) const -> core::Result<void, EngineError> {
		auto const got = require(name, kind);
		if (!got) {
			return std::unexpected(got.error());
		}
		bind_device(dst, got->first);
		return {};
	}

	template<class WPtr, class SPtr>
	[[nodiscard]] auto bind_dense(WPtr& w_dst, SPtr& s_dst, std::string_view name) const -> core::Result<void, EngineError> {
		if (auto const ok = bind_one(w_dst, name, dense_kind); !ok) {
			return ok;
		}
		if (dense_kind == bake::TensorKind::Int8PerChan) {
			return bind_one(s_dst, std::format("{}.row_scales", name), bake::TensorKind::Fp32Raw);
		}
		bind_device(s_dst, 0);
		return {};
	}

	template<class WPtr, class SPtr, class S2Ptr>
	[[nodiscard]] auto bind_expert(WPtr& w_dst, SPtr& s_dst, S2Ptr& s2_dst, std::string_view base) const
	    -> core::Result<void, EngineError> {
		if (bundle.weight_tier() == model::WeightTier::TierA_NvFp4) {
			if (auto const ok = bind_one(w_dst, std::format("{}.weight", base), bake::TensorKind::NvFp4G16); !ok) { return ok; }
			if (auto const ok = bind_one(s_dst, std::format("{}.weight_scale", base), bake::TensorKind::NvFp4G16); !ok) { return ok; }
			return bind_one(s2_dst, std::format("{}.weight_scale_2", base), bake::TensorKind::Fp32Raw);
		}
		if (auto const ok = bind_one(w_dst, std::format("{}.weight", base), bake::TensorKind::Fp8E4m3Block128); !ok) { return ok; }
		if (auto const ok = bind_one(s_dst, std::format("{}.weight_scale_inv", base), bake::TensorKind::Fp32Raw); !ok) { return ok; }
		bind_device(s2_dst, 0);
		return {};
	}
};

enum class HcKind : std::uint8_t { Block, Mixer };

[[nodiscard]] auto resolve_hc(TensorResolver const& r, std::string_view prefix, HcKind kind, qwen4_mega::HcWeights& out)
    -> core::Result<void, EngineError> {
	if (auto const ok = r.bind_one(out.norm, std::format("{}hc_norm.weight", prefix), bake::TensorKind::Bf16Raw); !ok) { return ok; }
	if (auto const ok = r.bind_dense(out.w_down, out.w_down_scales, std::format("{}input_mix_weight_down.weight", prefix)); !ok) {
		return ok;
	}
	if (auto const ok = r.bind_dense(out.w_up, out.w_up_scales, std::format("{}input_mix_weight_up.weight", prefix)); !ok) {
		return ok;
	}
	if (kind == HcKind::Block) {
		return r.bind_one(out.w_inj, std::format("{}block_inject_weight.weight", prefix), bake::TensorKind::Bf16Raw);
	}
	bind_device(out.w_inj, 0);
	return {};
}

[[nodiscard]] auto resolve_lm_head(TensorResolver const& r, qwen4_mega::LmHeadWeights& out) -> core::Result<void, EngineError> {
	if (auto const ok = r.bind_one(out.hi4, "lm_head.weight.hi4", bake::TensorKind::LmHeadPlaneHi4); !ok) { return ok; }
	if (auto const ok = r.bind_one(out.mid4, "lm_head.weight.mid4", bake::TensorKind::LmHeadPlaneMid4); !ok) { return ok; }
	if (auto const ok = r.bind_one(out.lo8, "lm_head.weight.lo8", bake::TensorKind::LmHeadPlaneLo8); !ok) { return ok; }
	auto const meta = r.require("lm_head.weight.meta", bake::TensorKind::LmHeadMeta);
	if (!meta) {
		return std::unexpected(meta.error());
	}
	bind_device(out.row_meta, meta->first);
	// `lm_head.weight.meta` stores `row_meta[rows]` (24 B each) immediately followed by `exceptions[cols]` (4 B each).
	bind_device(out.exceptions, meta->first + (std::uint64_t{meta->second.rows} * sizeof(qwen4_mega::LmHeadRowMeta)));
	return {};
}

[[nodiscard]] auto make_screened_shard(qwen4_mega::LmHeadWeights const& head, model::Card card) -> qwen4_draft::LmHeadPlanes {
	auto shard = qwen4_draft::LmHeadPlanes{};
	bind_device(shard.hi4, device_address_of(head.hi4));
	bind_device(shard.mid4, device_address_of(head.mid4));
	bind_device(shard.lo8, device_address_of(head.lo8));
	bind_device(shard.row_meta, device_address_of(head.row_meta));
	bind_device(shard.exceptions, device_address_of(head.exceptions));
	shard.row_offset = card == model::Card::One ? core::narrow<unsigned>(model::vocab_per_card) : 0U;
	return shard;
}

/** Resolves and validates every device weight pointer for `card`, failing closed on any missing or corrupt tensor. */
export [[nodiscard]] auto resolve_card_weights(BakedBundle const& bundle, model::Card card, driver::CUdeviceptr weights_slab_base,
                                               std::size_t weights_slab_bytes, driver::CUdeviceptr host_embed_addr,
                                               driver::CUdeviceptr host_df2_pred_addr)
    -> core::Result<CardWeightTables, EngineError> {
	// The manifest bounds every tensor inside its payload. A smaller allocation cannot hold that payload.
	if (bundle.card_payload_bytes(card).size() > weights_slab_bytes) {
		return refuse(EngineFault::AllocationFailed, "card payload exceeds its allocated weight slab");
	}
	auto const& hdr = bundle.card_header(card);
	auto const r = TensorResolver{
	    .bundle = bundle,
	    .card = card,
	    .slab_base = weights_slab_base,
	    .payload_offset = hdr.payload_offset,
	    .dense_kind = bundle.dense_format() == model::DenseFormat::Int8PerChan ? bake::TensorKind::Int8PerChan
	                                                                           : bake::TensorKind::Bf16Mma,
	};

	auto tables = CardWeightTables{};
	auto& mega = tables.mega;
	if (auto const ok = resolve_hc(r, "model.language_model.hyper_connection_mixer.", HcKind::Mixer, mega.final_hc); !ok) {
		return std::unexpected(ok.error());
	}
	auto const ple_prefix = std::format("model.language_model.layers.{}.ple.", model::ple_layer_idx);
	if (auto const ok = r.bind_one(mega.ple.w_key, std::format("{}key_proj.weight", ple_prefix), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
	if (auto const ok = r.bind_one(mega.ple.w_val, std::format("{}value_proj.weight", ple_prefix), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
	if (auto const ok = r.bind_one(mega.ple.k_norm, std::format("{}norm_key.weight", ple_prefix), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
	if (auto const ok = r.bind_one(mega.ple.q_norm, std::format("{}norm_query.weight", ple_prefix), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
	if (auto const ok = r.bind_one(mega.ple.conv_norm, std::format("{}norm_conv.weight", ple_prefix), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
	if (auto const ok = r.bind_one(mega.ple.conv_weight, std::format("{}conv1d.weight", ple_prefix), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }

	for (auto layer = std::size_t{0}; layer < model::layers; ++layer) {
		auto const lp = std::format("model.language_model.layers.{}.", layer);
		if (auto const ok = resolve_hc(r, std::format("{}attn_hyper_connection.", lp), HcKind::Block, mega.attn_hc[layer]); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = resolve_hc(r, std::format("{}mlp_hyper_connection.", lp), HcKind::Block, mega.moe_hc[layer]); !ok) { return std::unexpected(ok.error()); }

		if (model::is_gdn_layer(core::narrow<int>(layer))) {
			auto& g = mega.gdn[model::gdn_layer_index(layer)];
			if (auto const ok = r.bind_dense(g.qkv_proj, g.qkv_scales, std::format("{}linear_attn.in_proj_qkv.weight", lp)); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_dense(g.z_proj, g.z_scales, std::format("{}linear_attn.in_proj_z.weight", lp)); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(g.a_proj, std::format("{}linear_attn.in_proj_a.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(g.b_proj, std::format("{}linear_attn.in_proj_b.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(g.conv_weight, std::format("{}linear_attn.conv1d.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(g.a_log, std::format("{}linear_attn.A_log", lp), bake::TensorKind::Fp32Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(g.dt_bias, std::format("{}linear_attn.dt_bias", lp), bake::TensorKind::Fp32Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(g.out_norm, std::format("{}linear_attn.norm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_dense(g.out_proj, g.out_scales, std::format("{}linear_attn.out_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
		} else {
			auto& q = mega.qsa[model::qsa_layer_index(layer)];
			if (auto const ok = r.bind_dense(q.q_gate_proj, q.q_gate_scales, std::format("{}self_attn.q_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_dense(q.k_proj, q.k_scales, std::format("{}self_attn.k_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_dense(q.v_proj, q.v_scales, std::format("{}self_attn.v_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(q.q_norm, std::format("{}self_attn.q_norm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(q.k_norm, std::format("{}self_attn.k_norm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(q.idx_qk_proj, std::format("{}self_attn.indexer.index_qk_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(q.idx_q_norm, std::format("{}self_attn.indexer.q_layernorm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(q.idx_k_norm, std::format("{}self_attn.indexer.k_layernorm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_dense(q.o_proj, q.o_scales, std::format("{}self_attn.o_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
		}

		auto& m = mega.moe[layer];
		if (auto const ok = r.bind_one(m.router_weight, std::format("{}mlp.gate.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_one(m.shared_gate_vec, std::format("{}mlp.shared_expert_gate.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_dense(m.shared_gate_w, m.shared_gate_scales, std::format("{}mlp.shared_expert.gate_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_dense(m.shared_up_w, m.shared_up_scales, std::format("{}mlp.shared_expert.up_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_dense(m.shared_down_w, m.shared_down_scales, std::format("{}mlp.shared_expert.down_proj.weight", lp)); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_expert(m.expert_gate_w, m.expert_gate_scales, m.expert_gate_scale2, std::format("{}mlp.experts.gate_proj", lp)); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_expert(m.expert_up_w, m.expert_up_scales, m.expert_up_scale2, std::format("{}mlp.experts.up_proj", lp)); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_expert(m.expert_down_w, m.expert_down_scales, m.expert_down_scale2, std::format("{}mlp.experts.down_proj", lp)); !ok) { return std::unexpected(ok.error()); }
	}

	if (auto const ok = resolve_lm_head(r, mega.lm_head); !ok) {
		return std::unexpected(ok.error());
	}

	if (bundle.dflash2_mode() == Dflash2Mode::Included) {
		auto df2 = qwen4_draft::Dflash2Weights{};
		bind_device(df2.embed_tokens, host_embed_addr);
		if (auto const ok = r.bind_one(df2.tap_fc, "fc.weight", bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_one(df2.hidden_norm, "hidden_norm.weight", bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
		if (auto const ok = r.bind_one(df2.final_norm, "norm.weight", bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
		for (auto l = std::size_t{0}; l < model::df2_layers; ++l) {
			auto& dl = df2.layers[l];
			auto const lp = std::format("layers.{}.", l);
			if (auto const ok = r.bind_one(dl.input_layernorm, std::format("{}input_layernorm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.post_attention_layernorm, std::format("{}post_attention_layernorm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.q_norm, std::format("{}self_attn.q_norm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.k_norm, std::format("{}self_attn.k_norm.weight", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.q_proj, std::format("{}self_attn.q_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.k_proj, std::format("{}self_attn.k_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.v_proj, std::format("{}self_attn.v_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.o_proj, std::format("{}self_attn.o_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.attn_base_kernel, std::format("{}attention_conv.base_kernel", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.attn_kernel_proj, std::format("{}attention_conv.kernel_projection.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.mlp_gate_proj, std::format("{}mlp.gate_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.mlp_up_proj, std::format("{}mlp.up_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.mlp_down_proj, std::format("{}mlp.down_proj.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.mlp_base_kernel, std::format("{}mlp_conv.base_kernel", lp), bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
			if (auto const ok = r.bind_one(dl.mlp_kernel_proj, std::format("{}mlp_conv.kernel_projection.weight", lp), bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
		}
		df2.screened_head = make_screened_shard(mega.lm_head, card);
		if (auto const ok = r.bind_one(df2.selector_hidden_proj, "candidate_selector.hidden_projection.weight", bake::TensorKind::Bf16Mma); !ok) { return std::unexpected(ok.error()); }
		bind_device(df2.selector_pred_embed, host_df2_pred_addr);
		if (auto const ok = r.bind_one(df2.selector_succ_embed, "candidate_selector.successor_codebook", bake::TensorKind::Bf16Raw); !ok) { return std::unexpected(ok.error()); }
		tables.dflash2 = df2;
	}

	return tables;
}

/**
 * Streams both cards' `.qw4i` payloads into `weights_slabs` via a bounded pinned bounce buffer, populates and uploads
 * `MegaWeights`/`Dflash2Weights` into `state_slabs`, zeroes persistent slot state, synchronizes DMA, and
 * unmaps `<stem>.card0.qw4i` and `<stem>.card1.qw4i` immediately.
 */
export [[nodiscard]] auto upload_bundle_weights(
    BakedBundle& bundle, std::array<driver::Context, model::cards> const& contexts,
    std::array<driver::Stream, model::cards> const& transfer_streams,
    std::array<driver::VmmBuffer, model::cards> const& weights_slabs,
    std::array<driver::VmmBuffer, model::cards> const& state_slabs, driver::MappedSlab& host_embed_slab,
    std::optional<driver::MappedSlab>& host_df2_pred_slab, hugepage::AllocationPolicy bounce_policy,
    std::chrono::milliseconds timeout) -> core::Result<std::array<CardWeightTables, model::cards>, EngineError> {
	auto const embed = bundle.embed_bytes();
	core::invariant(embed.size() <= host_embed_slab.host().size());
	std::ranges::copy(embed, host_embed_slab.host().begin());

	auto df2_pred_addr = driver::CUdeviceptr{0};
	if (bundle.dflash2_mode() == Dflash2Mode::Included) {
		core::invariant(host_df2_pred_slab.has_value());
		auto& pred_slab = host_df2_pred_slab.value();
		auto const pred = bundle.df2_pred_codebook_bytes();
		core::invariant(pred.size() <= pred_slab.host().size());
		std::ranges::copy(pred, pred_slab.host().begin());
		df2_pred_addr = pred_slab.device_address();
	}

	// Validate every required tensor and compute exact device pointers before issuing any PCIe DMA.
	auto resolved0 = resolve_card_weights(bundle, model::Card::Zero, weights_slabs[0].address(), weights_slabs[0].bytes(),
	                                      host_embed_slab.device_address(), df2_pred_addr);
	if (!resolved0) {
		return std::unexpected(resolved0.error());
	}
	auto resolved1 = resolve_card_weights(bundle, model::Card::One, weights_slabs[1].address(), weights_slabs[1].bytes(),
	                                      host_embed_slab.device_address(), df2_pred_addr);
	if (!resolved1) {
		return std::unexpected(resolved1.error());
	}
	auto tables = std::array<CardWeightTables, model::cards>{std::move(*resolved0), std::move(*resolved1)};

	static_assert(sizeof(qwen4_mega::MegaWeights) <= weight_upload_chunk_bytes &&
	              sizeof(qwen4_draft::Dflash2Weights) <= weight_upload_chunk_bytes);
	auto bounce = contexts[0].allocate_mapped_slab(weight_upload_chunk_bytes, bounce_policy);
	if (!bounce) {
		return std::unexpected(from_device_error(bounce.error()));
	}

	auto const deadline = std::chrono::steady_clock::now() + timeout;
	for (auto idx = std::size_t{0}; idx < model::cards; ++idx) {
		auto const card = idx == 0 ? model::Card::Zero : model::Card::One;
		auto const payload = bundle.card_payload_bytes(card);
		auto const& ctx = contexts[idx];
		auto const& stream = transfer_streams[idx];
		auto marker = ctx.create_event();
		if (!marker) { return std::unexpected(from_device_error(marker.error())); }
		// Completion releases the single pinned window for the next payload slice or descriptor.
		auto const upload = [&](driver::VmmBuffer const& dst, std::size_t offset, std::span<std::byte const> bytes)
		    -> core::Result<void, EngineError> {
			std::ranges::copy(bytes, bounce->host().begin());
			if (auto const copied = ctx.copy_htod_vmm(stream, dst, offset, *bounce, 0, bytes.size()); !copied) {
				return std::unexpected(from_device_error(copied.error()));
			}
			if (auto const rec = marker->record(stream); !rec) { return std::unexpected(from_device_error(rec.error())); }
			auto const done = marker->wait_until(deadline);
			if (!done) { return std::unexpected(from_device_error(done.error())); }
			if (*done != driver::EventState::Complete) {
				return refuse(EngineFault::RuntimeFailed, std::format("card {} weight upload timed out", idx));
			}
			return {};
		};
		for (auto off = std::size_t{0}; off < payload.size(); off += weight_upload_chunk_bytes) {
			auto const chunk = payload.subspan(off, std::min(weight_upload_chunk_bytes, payload.size() - off));
			if (auto const ok = upload(weights_slabs[idx], off, chunk); !ok) { return std::unexpected(ok.error()); }
		}
		auto const descriptor = [&]<driver::Wire T>(std::size_t offset, T const& value) {
			return upload(state_slabs[idx], offset, std::as_bytes(std::span<T const, 1>{&value, 1}));
		};
		if (auto const cleared = ctx.memset_vmm(stream, state_slabs[idx], 0, 0, device_state_layout.mega_weights); !cleared) {
			return std::unexpected(from_device_error(cleared.error()));
		}
		if (auto const ok = descriptor(device_state_layout.mega_weights, tables[idx].mega); !ok) {
			return std::unexpected(ok.error());
		}
		if (auto const& df2 = tables[idx].dflash2) {
			if (auto const ok = descriptor(device_state_layout.dflash2_weights, *df2); !ok) {
				return std::unexpected(ok.error());
			}
		}
	}

	// Both card DMA transfers have synchronized; release ~20 GB of host card mappings immediately.
	bundle.release_card_mappings();
	return tables;
}

}
