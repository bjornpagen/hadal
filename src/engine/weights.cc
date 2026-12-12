// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:weights;

import std;
import engine.bake;
import engine.core;
import engine.driver;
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
export inline constexpr std::size_t weight_upload_chunk_bytes = std::size_t{16} * 1024 * 1024;

// Decode and its replay finish before prefill reuses token_ids. Both ranks consume the same packet.
export struct DecodeControl {
	std::array<std::uint32_t, model::max_verify_rows> token_ids, row_slots, row_positions;
	std::array<sampling::Rule, model::slots> sampling_rules;
	std::array<float, model::slots> presence_penalties;
};
static_assert(driver::Wire<DecodeControl> && sizeof(DecodeControl) <= model::prefill_max_chunk_tokens * sizeof(std::uint32_t));

/** Compile-time 128-byte-aligned layout of all per-card persistent state, tables, masks, and weight descriptors inside `state_slabs[c]`. */
export struct DeviceStateLayout {
	std::size_t gdn_states;
	std::size_t gdn_conv_states;
	std::size_t ple_conv_states;
	std::size_t dflash2_rings;
	std::size_t idx_k_tail;
	std::size_t block_tables;
	std::size_t token_ids;
	std::size_t row_slots;
	std::size_t row_positions;
	std::size_t sampling_rules;
	std::size_t presence_penalties;
	std::size_t presence_bitsets;
	std::size_t grammar_mask;
	std::size_t mega_weights;
	std::size_t dflash2_weights;
	std::size_t total_bytes;

	// Prefill follows decode retirement and writes the same card-local slot slice.
	[[nodiscard]] constexpr auto presence(std::size_t slot) const -> std::size_t {
		return presence_bitsets + slot * presence_card_words * sizeof(std::uint32_t);
	}
};

constexpr DecodeControl decode_shape{};
[[nodiscard]] consteval auto make_device_state_layout() -> DeviceStateLayout {
	auto bump = model::BumpCursor{};
	constexpr auto u32 = sizeof(std::uint32_t);
	auto l = DeviceStateLayout{};
	l.gdn_states = bump.reserve(model::slots * model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32));
	l.gdn_conv_states = bump.reserve(model::slots * model::gdn_conv_bytes_per_slot());
	l.ple_conv_states = bump.reserve(model::slots * model::ple_conv_bytes_per_slot());
	l.dflash2_rings = bump.reserve(model::slots * model::df2_ring_bytes_per_slot());
	l.idx_k_tail = bump.reserve(model::slots * model::idx_k_tail_bytes_per_slot());
	l.block_tables = bump.reserve(model::slots * model::kv_table_blocks * u32);
	l.token_ids = bump.reserve(model::prefill_max_chunk_tokens * u32);
	l.row_slots = l.token_ids + std::span{decode_shape.token_ids}.size_bytes();
	l.row_positions = l.row_slots + std::span{decode_shape.row_slots}.size_bytes();
	l.sampling_rules = l.row_positions + std::span{decode_shape.row_positions}.size_bytes();
	l.presence_penalties = l.sampling_rules + std::span{decode_shape.sampling_rules}.size_bytes();
	l.presence_bitsets = bump.reserve(model::slots * presence_card_words * u32);
	l.grammar_mask = bump.reserve(model::max_verify_rows * presence_card_words * u32);
	l.mega_weights = bump.reserve(sizeof(qwen4_mega::MegaWeights));
	l.dflash2_weights = bump.reserve(sizeof(qwen4_draft::Dflash2Weights));
	l.total_bytes = bump.total_bytes();
	return l;
}

export inline constexpr DeviceStateLayout device_state_layout = make_device_state_layout();
static_assert(device_state_layout.presence(model::slots) <= device_state_layout.grammar_mask);
static_assert(device_state_layout.presence_penalties + std::span{decode_shape.presence_penalties}.size_bytes() ==
              device_state_layout.token_ids + sizeof(DecodeControl));
static_assert(std::ranges::all_of(std::array{device_state_layout.row_slots, device_state_layout.row_positions,
                                            device_state_layout.sampling_rules, device_state_layout.presence_penalties},
                                  [](auto offset) { return offset % model::l2_line_bytes == 0; }));
static_assert(model::allocated(device_state_layout.total_bytes) == model::tier_a_budget.slot_state);
static_assert(qwen4_mega::mega_workspace.total_bytes <= qwen4_draft::Dflash2WorkspaceLayout::scratch.offset);
static_assert(device_state_layout.mega_weights % model::l2_line_bytes == 0);

/** Resolved host-cached weight tables for one GPU card (mirrored into device `state_slabs[c]` for kernel reads). */
export struct CardWeightTables {
	qwen4_mega::MegaWeights mega{};
	qwen4_draft::Dflash2Weights dflash2{};
};

struct TensorResolver {
	bake::ResidentLayout const& layout;
	driver::CUdeviceptr slab_base;

	[[nodiscard]] auto address(std::string_view name, bake::TensorKind kind) const -> driver::CUdeviceptr {
		// The bundle proved the complete inventory. A mismatch here is a kernel binding error.
		auto const found = layout.tensors.find(bake::hash_tensor_name(name));
		core::invariant(found != layout.tensors.end() && found->second.kind == kind);
		return slab_base + found->second.offset;
	}

	auto bind_one(auto& dst, std::string_view name, bake::TensorKind kind) const -> void {
		bind_device(dst, address(name, kind));
	}

	auto bind_dense(auto& weight, auto& scales, std::string_view name) const -> void {
		bind_one(weight, name, bake::TensorKind::Int8PerChan);
		bind_one(scales, std::format("{}.row_scales", name), bake::TensorKind::Fp32Raw);
	}

	auto bind_expert(auto& weight, auto& scales, auto& scale2, std::string_view base) const -> void {
		bind_one(weight, std::format("{}.weight", base), bake::TensorKind::NvFp4G16);
		bind_one(scales, std::format("{}.weight_scale", base), bake::TensorKind::NvFp4G16);
		bind_one(scale2, std::format("{}.weight_scale_2", base), bake::TensorKind::Fp32Raw);
	}
};

enum class HcKind : std::uint8_t { Block, Mixer };

[[nodiscard]] auto resolve_hc(TensorResolver const& r, std::string_view prefix, HcKind kind) -> qwen4_mega::HcWeights {
	auto out = qwen4_mega::HcWeights{};
	r.bind_one(out.norm, std::format("{}hc_norm.weight", prefix), bake::TensorKind::Bf16Raw);
	r.bind_dense(out.w_down, out.w_down_scales, std::format("{}input_mix_weight_down.weight", prefix));
	r.bind_dense(out.w_up, out.w_up_scales, std::format("{}input_mix_weight_up.weight", prefix));
	if (kind == HcKind::Block) {
		r.bind_one(out.w_inj, std::format("{}block_inject_weight.weight", prefix), bake::TensorKind::Bf16Raw);
	}
	return out;
}

[[nodiscard]] auto resolve_lm_head(TensorResolver const& r) -> qwen4_mega::LmHeadWeights {
	auto out = qwen4_mega::LmHeadWeights{};
	r.bind_one(out.hi4, "lm_head.weight.hi4", bake::TensorKind::LmHeadPlaneHi4);
	r.bind_one(out.mid4, "lm_head.weight.mid4", bake::TensorKind::LmHeadPlaneMid4);
	r.bind_one(out.lo8, "lm_head.weight.lo8", bake::TensorKind::LmHeadPlaneLo8);
	auto const meta = r.address("lm_head.weight.meta", bake::TensorKind::LmHeadMeta);
	bind_device(out.row_meta, meta);
	// The variable-length exception array immediately follows the fixed row metadata in the same tensor.
	bind_device(out.exceptions, meta + model::vocab_per_card * sizeof(model::LmHeadRowMeta));
	return out;
}

[[nodiscard]] auto make_screened_shard(qwen4_mega::LmHeadWeights const& head, model::Card card) -> qwen4_draft::LmHeadPlanes {
	auto shard = qwen4_draft::LmHeadPlanes{};
	bind_device(shard.hi4, device_address_of(head.hi4));
	bind_device(shard.mid4, device_address_of(head.mid4));
	bind_device(shard.lo8, device_address_of(head.lo8));
	shard.row_meta = head.row_meta;
	shard.exceptions = head.exceptions;
	shard.row_offset = card == model::Card::One ? core::narrow<unsigned>(model::vocab_per_card) : 0U;
	return shard;
}

export [[nodiscard]] auto resolve_card_weights(BakedBundle const& bundle, model::Card card, driver::CUdeviceptr weights_slab_base,
                                               std::size_t weights_slab_bytes, driver::CUdeviceptr host_embed_addr,
                                               driver::CUdeviceptr host_df2_pred_addr)
    -> core::Result<CardWeightTables, EngineError> {
	auto const& layout = bundle.resident(card);
	if (layout.bytes > weights_slab_bytes) {
		return refuse(EngineFault::AllocationFailed, "resident weights exceed the allocated weight slab");
	}
	auto const r = TensorResolver{
	    .layout = layout,
	    .slab_base = weights_slab_base,
	};

	auto tables = CardWeightTables{};
	auto& mega = tables.mega;
	mega.final_hc = resolve_hc(r, "model.language_model.hyper_connection_mixer.", HcKind::Mixer);
	auto const ple_prefix = std::format("model.language_model.layers.{}.ple.", model::ple_layer_idx);
	r.bind_one(mega.ple.w_key, std::format("{}key_proj.weight", ple_prefix), bake::TensorKind::Bf16Mma);
	r.bind_one(mega.ple.w_val, std::format("{}value_proj.weight", ple_prefix), bake::TensorKind::Bf16Mma);
	r.bind_one(mega.ple.k_norm, std::format("{}norm_key.weight", ple_prefix), bake::TensorKind::Bf16Raw);
	r.bind_one(mega.ple.q_norm, std::format("{}norm_query.weight", ple_prefix), bake::TensorKind::Bf16Raw);
	r.bind_one(mega.ple.conv_norm, std::format("{}norm_conv.weight", ple_prefix), bake::TensorKind::Bf16Raw);
	r.bind_one(mega.ple.conv_weight, std::format("{}conv1d.weight", ple_prefix), bake::TensorKind::Bf16Raw);

	for (auto layer = std::size_t{0}; layer < model::layers; ++layer) {
		auto const lp = std::format("model.language_model.layers.{}.", layer);
		mega.attn_hc[layer] = resolve_hc(r, std::format("{}attn_hyper_connection.", lp), HcKind::Block);
		mega.moe_hc[layer] = resolve_hc(r, std::format("{}mlp_hyper_connection.", lp), HcKind::Block);

		if (model::is_gdn_layer(core::narrow<int>(layer))) {
			auto& g = mega.gdn[model::gdn_layer_index(layer)];
			r.bind_dense(g.qkv_proj, g.qkv_scales, std::format("{}linear_attn.in_proj_qkv.weight", lp));
			r.bind_dense(g.z_proj, g.z_scales, std::format("{}linear_attn.in_proj_z.weight", lp));
			r.bind_one(g.a_proj, std::format("{}linear_attn.in_proj_a.weight", lp), bake::TensorKind::Bf16Mma);
			r.bind_one(g.b_proj, std::format("{}linear_attn.in_proj_b.weight", lp), bake::TensorKind::Bf16Mma);
			r.bind_one(g.conv_weight, std::format("{}linear_attn.conv1d.weight", lp), bake::TensorKind::Bf16Raw);
			r.bind_one(g.a_log, std::format("{}linear_attn.A_log", lp), bake::TensorKind::Fp32Raw);
			r.bind_one(g.dt_bias, std::format("{}linear_attn.dt_bias", lp), bake::TensorKind::Fp32Raw);
			r.bind_one(g.out_norm, std::format("{}linear_attn.norm.weight", lp), bake::TensorKind::Bf16Raw);
			r.bind_dense(g.out_proj, g.out_scales, std::format("{}linear_attn.out_proj.weight", lp));
		} else {
			auto& q = mega.qsa[model::qsa_layer_index(layer)];
			r.bind_dense(q.q_gate_proj, q.q_gate_scales, std::format("{}self_attn.q_proj.weight", lp));
			r.bind_dense(q.k_proj, q.k_scales, std::format("{}self_attn.k_proj.weight", lp));
			r.bind_dense(q.v_proj, q.v_scales, std::format("{}self_attn.v_proj.weight", lp));
			r.bind_one(q.q_norm, std::format("{}self_attn.q_norm.weight", lp), bake::TensorKind::Bf16Raw);
			r.bind_one(q.k_norm, std::format("{}self_attn.k_norm.weight", lp), bake::TensorKind::Bf16Raw);
			r.bind_one(q.idx_qk_proj, std::format("{}self_attn.indexer.index_qk_proj.weight", lp), bake::TensorKind::Bf16Mma);
			r.bind_one(q.idx_q_norm, std::format("{}self_attn.indexer.q_layernorm.weight", lp), bake::TensorKind::Bf16Raw);
			r.bind_one(q.idx_k_norm, std::format("{}self_attn.indexer.k_layernorm.weight", lp), bake::TensorKind::Bf16Raw);
			r.bind_dense(q.o_proj, q.o_scales, std::format("{}self_attn.o_proj.weight", lp));
		}

		auto& m = mega.moe[layer];
		r.bind_one(m.router_weight, std::format("{}mlp.gate.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(m.shared_gate_vec, std::format("{}mlp.shared_expert_gate.weight", lp), bake::TensorKind::Bf16Raw);
		r.bind_dense(m.shared_gate_w, m.shared_gate_scales, std::format("{}mlp.shared_expert.gate_proj.weight", lp));
		r.bind_dense(m.shared_up_w, m.shared_up_scales, std::format("{}mlp.shared_expert.up_proj.weight", lp));
		r.bind_dense(m.shared_down_w, m.shared_down_scales, std::format("{}mlp.shared_expert.down_proj.weight", lp));
		r.bind_expert(m.expert_gate_w, m.expert_gate_scales, m.expert_gate_scale2, std::format("{}mlp.experts.gate_proj", lp));
		r.bind_expert(m.expert_up_w, m.expert_up_scales, m.expert_up_scale2, std::format("{}mlp.experts.up_proj", lp));
		r.bind_expert(m.expert_down_w, m.expert_down_scales, m.expert_down_scale2, std::format("{}mlp.experts.down_proj", lp));
	}

	mega.lm_head = resolve_lm_head(r);

	auto& df2 = tables.dflash2;
	bind_device(df2.embed_tokens, host_embed_addr);
	r.bind_one(df2.tap_fc, "fc.weight", bake::TensorKind::Bf16Mma);
	r.bind_one(df2.hidden_norm, "hidden_norm.weight", bake::TensorKind::Bf16Raw);
	r.bind_one(df2.final_norm, "norm.weight", bake::TensorKind::Bf16Raw);
	for (auto l = std::size_t{0}; l < model::df2_layers; ++l) {
		auto& dl = df2.layers[l];
		auto const lp = std::format("layers.{}.", l);
		r.bind_one(dl.input_layernorm, std::format("{}input_layernorm.weight", lp), bake::TensorKind::Bf16Raw);
		r.bind_one(dl.post_attention_layernorm, std::format("{}post_attention_layernorm.weight", lp), bake::TensorKind::Bf16Raw);
		r.bind_one(dl.q_norm, std::format("{}self_attn.q_norm.weight", lp), bake::TensorKind::Bf16Raw);
		r.bind_one(dl.k_norm, std::format("{}self_attn.k_norm.weight", lp), bake::TensorKind::Bf16Raw);
		r.bind_one(dl.q_proj, std::format("{}self_attn.q_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.k_proj, std::format("{}self_attn.k_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.v_proj, std::format("{}self_attn.v_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.o_proj, std::format("{}self_attn.o_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.attn_base_kernel, std::format("{}attention_conv.base_kernel", lp), bake::TensorKind::Bf16Raw);
		r.bind_one(dl.attn_kernel_proj, std::format("{}attention_conv.kernel_projection.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.mlp_gate_proj, std::format("{}mlp.gate_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.mlp_up_proj, std::format("{}mlp.up_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.mlp_down_proj, std::format("{}mlp.down_proj.weight", lp), bake::TensorKind::Bf16Mma);
		r.bind_one(dl.mlp_base_kernel, std::format("{}mlp_conv.base_kernel", lp), bake::TensorKind::Bf16Raw);
		r.bind_one(dl.mlp_kernel_proj, std::format("{}mlp_conv.kernel_projection.weight", lp), bake::TensorKind::Bf16Mma);
	}
	df2.screened_head = make_screened_shard(mega.lm_head, card);
	r.bind_one(df2.selector_hidden_proj, "candidate_selector.hidden_projection.weight", bake::TensorKind::Bf16Mma);
	bind_device(df2.selector_pred_embed, host_df2_pred_addr);
	r.bind_one(df2.selector_succ_embed, "candidate_selector.successor_codebook", bake::TensorKind::Bf16Raw);

	return tables;
}

/** Both card mappings and their copy plans must live through the final transfer. */
export [[nodiscard]] auto upload_bundle_weights(
    BakedBundle& bundle, std::array<driver::Context, model::cards> const& contexts,
    std::array<driver::Stream, model::cards> const& transfer_streams, std::array<driver::Event, model::cards> const& completions,
    std::array<driver::VmmBuffer, model::cards> const& weights_slabs,
    std::array<driver::VmmBuffer, model::cards> const& state_slabs, std::array<driver::VmmBuffer, model::cards> const& workspace_slabs,
    driver::MappedSlab& host_embed_slab, driver::MappedSlab& pred_slab, driver::MappedSlab& bounce,
    std::chrono::milliseconds timeout) -> core::Result<std::array<CardWeightTables, model::cards>, EngineError> {
	auto const embed = bundle.embed_bytes();
	core::invariant(embed.size() <= host_embed_slab.host().size());
	std::ranges::copy(embed, host_embed_slab.host().begin());

	auto const pred = bundle.df2_pred_codebook_bytes();
	core::invariant(pred.size() <= pred_slab.host().size());
	std::ranges::copy(pred, pred_slab.host().begin());
	auto const df2_pred_addr = pred_slab.device_address();

	// Neither card starts DMA until both tables fit their physical slabs.
	constexpr auto cards = std::array{model::Card::Zero, model::Card::One};
	auto tables = std::array<CardWeightTables, model::cards>{};
	for (auto const card : cards) {
		auto const idx = std::to_underlying(card);
		auto const& slab = weights_slabs[idx];
		auto resolved = resolve_card_weights(bundle, card, slab.address(), slab.bytes(), host_embed_slab.device_address(), df2_pred_addr);
		if (!resolved) { return std::unexpected(resolved.error()); }
		tables[idx] = std::move(*resolved);
	}

	static_assert(sizeof(qwen4_mega::MegaWeights) <= weight_upload_chunk_bytes &&
	              sizeof(qwen4_draft::Dflash2Weights) <= weight_upload_chunk_bytes);
	core::invariant(bounce.host().size() >= weight_upload_chunk_bytes);
	auto const deadline = std::chrono::steady_clock::now() + timeout;
	for (auto const card : cards) {
		auto const idx = std::to_underlying(card);
		auto const image = bundle.card_bytes(card);
		auto const& ctx = contexts[idx];
		auto const& stream = transfer_streams[idx];
		auto const& marker = completions[idx];
		// Staging can consume the remaining time. Once submitted, even a clear needs its own completion before the next fallible call.
		auto const fenced = [&](auto submit) -> core::Result<void, EngineError> {
			if (std::chrono::steady_clock::now() < deadline) {
				auto const done = submit().and_then([&] { return marker.record(stream); })
				                           .and_then([&] { return marker.wait_until(deadline); });
				if (!done) { return std::unexpected(from_device_error(done.error())); }
				if (*done == driver::EventState::Complete) { return {}; }
			}
			return refuse(EngineFault::RuntimeFailed, std::format("card {} weight upload timed out", idx));
		};
		auto const upload = [&](driver::VmmBuffer const& dst, std::size_t offset, std::span<std::byte const> bytes) {
			std::ranges::copy(bytes, bounce.host().begin());
			return fenced([&] { return ctx.copy_htod_vmm(stream, dst, offset, bounce, 0, bytes.size()); });
		};
		for (auto const& copy : bundle.resident(card).copies) {
			auto const bytes = image.subspan(copy.source, copy.bytes);
			for (auto off = std::size_t{0}; off < bytes.size(); off += weight_upload_chunk_bytes) {
				auto const chunk = bytes.subspan(off, std::min(weight_upload_chunk_bytes, bytes.size() - off));
				if (auto const ok = upload(weights_slabs[idx], copy.destination + off, chunk); !ok) {
					return std::unexpected(ok.error());
				}
			}
		}
		auto const descriptor = [&]<driver::Wire T>(std::size_t offset, T const& value) {
			return upload(state_slabs[idx], offset, std::as_bytes(std::span<T const, 1>{&value, 1}));
		};
		auto const clear = [&](driver::VmmBuffer const& dst, std::size_t offset, std::size_t bytes) {
			return fenced([&] { return ctx.memset_vmm(stream, dst, offset, 0, bytes); });
		};
		constexpr auto flags = model::prefill_workspace.reduction_flags.offset;
		constexpr auto end = qwen4_draft::Dflash2WorkspaceLayout::scratch.offset + qwen4_draft::df2_workspace.total_bytes;
		auto const initialized = clear(workspace_slabs[idx], flags, end - flags)
		                             .and_then([&] { return clear(state_slabs[idx], 0, device_state_layout.mega_weights); })
		                             .and_then([&] { return descriptor(device_state_layout.mega_weights, tables[idx].mega); })
		                             .and_then([&] { return descriptor(device_state_layout.dflash2_weights, tables[idx].dflash2); });
		if (!initialized) { return std::unexpected(initialized.error()); }
	}

	bundle.release_card_mappings();
	return tables;
}

}
