// SPDX-License-Identifier: AGPL-3.0-only
export module engine.glimmer:memory;

import std;
import engine.core;
import engine.json;
import engine.model;

namespace engine::glimmer {

export using Bytes = std::uint64_t;
export inline constexpr Bytes mib = Bytes{1} << 20U, gib = Bytes{1} << 30U;

// Verified from meta-models/Muse-Glimmer-1.5-30B(-INT4/-INT4-assistant) config/quant specs.
export inline constexpr Bytes tp_ranks = 2, card_vram_bytes = Bytes{model::card_memory_bytes}, vmm_page_bytes = Bytes{model::allocation_granularity};
export inline constexpr double rtx3090_peak_bw_gbs = 936.2;
export inline constexpr Bytes layers = 52, local_swa_layers = 39, global_nope_layers = 13, swa_window = 2048;
export inline constexpr Bytes hidden = 6656, inter = 19968, q_heads = 32, kv_heads = 2, head_dim = 128, vocab = 202'048, max_positions = 1'048'576;
export inline constexpr Bytes weight_group = 256, kv_group = 32;
export inline constexpr Bytes drafter_layers = 5, drafter_kv_heads = 8, drafter_block_size = 16, drafter_sel_rank = 256;

static_assert(layers == local_swa_layers + global_nope_layers && local_swa_layers == 3 * global_nope_layers);
static_assert(q_heads % tp_ranks == 0 && kv_heads % tp_ranks == 0 && inter % tp_ranks == 0 && vocab % tp_ranks == 0);
static_assert(hidden % weight_group == 0 && (q_heads * head_dim / tp_ranks) % weight_group == 0 && (inter / tp_ranks) % weight_group == 0);
static_assert(head_dim % kv_group == 0 && drafter_kv_heads % tp_ranks == 0);

export enum class Provenance : std::uint8_t { Known, TheoreticalLowerBound, RequiresMeasurement };
export enum class EmbedPlacement : std::uint8_t { DeviceTp2, HostPinned };
export enum class DrafterMode : std::uint8_t { Tp2Split, Replicated, Excluded };
export enum class VisionMode : std::uint8_t { Excluded, IncludedReplicated };

export inline constexpr auto provenance_names = core::EnumMap<Provenance, 3>{{{{"known", Provenance::Known},
    {"theoretical_lower_bound", Provenance::TheoreticalLowerBound}, {"requires_measurement", Provenance::RequiresMeasurement}}}};
export inline constexpr auto embed_names = core::EnumMap<EmbedPlacement, 2>{{{{"device-tp2", EmbedPlacement::DeviceTp2}, {"host-pinned", EmbedPlacement::HostPinned}}}};
export inline constexpr auto drafter_names = core::EnumMap<DrafterMode, 3>{{{{"tp2", DrafterMode::Tp2Split}, {"replicated", DrafterMode::Replicated}, {"excluded", DrafterMode::Excluded}}}};
export inline constexpr auto vision_names = core::EnumMap<VisionMode, 2>{{{{"excluded", VisionMode::Excluded}, {"included", VisionMode::IncludedReplicated}}}};
static_assert(provenance_names.valid_unique() && embed_names.valid_unique() && drafter_names.valid_unique() && vision_names.valid_unique());

export struct QuantBytes {
	Bytes packed = 0, metadata = 0;
	[[nodiscard]] constexpr auto total() const -> Bytes { return packed + metadata; }
	constexpr auto operator+=(QuantBytes rhs) -> QuantBytes& { packed += rhs.packed; metadata += rhs.metadata; return *this; }
	[[nodiscard]] constexpr auto operator==(QuantBytes const&) const -> bool = default;
};

/** Exact asymmetric INT4 fractional_q4 group-256 byte count: 4-bit codes plus FP16 scale and FP16 offset per group. */
export [[nodiscard]] constexpr auto q4_g256_bytes(Bytes rows, Bytes cols) -> QuantBytes {
	core::invariant(cols % weight_group == 0);
	return {.packed = rows * (cols / 2), .metadata = rows * (cols / weight_group) * 4};
}

export [[nodiscard]] consteval auto decoder_weights_total() -> QuantBytes {
	auto one = q4_g256_bytes(q_heads * head_dim, hidden);
	one += q4_g256_bytes(kv_heads * head_dim, hidden); one += q4_g256_bytes(kv_heads * head_dim, hidden);
	one += q4_g256_bytes(q_heads * head_dim, hidden); one += q4_g256_bytes(hidden, q_heads * head_dim);
	one += q4_g256_bytes(inter, hidden); one += q4_g256_bytes(inter, hidden); one += q4_g256_bytes(hidden, inter);
	return {.packed = one.packed * layers, .metadata = one.metadata * layers};
}

export [[nodiscard]] consteval auto drafter_quant_total() -> QuantBytes {
	auto total = q4_g256_bytes(hidden, drafter_layers * hidden);
	auto one = q4_g256_bytes(q_heads * head_dim, hidden);
	one += q4_g256_bytes(drafter_kv_heads * head_dim, hidden); one += q4_g256_bytes(drafter_kv_heads * head_dim, hidden);
	one += q4_g256_bytes(hidden, q_heads * head_dim); one += q4_g256_bytes(inter, hidden);
	one += q4_g256_bytes(inter, hidden); one += q4_g256_bytes(hidden, inter);
	total.packed += one.packed * drafter_layers; total.metadata += one.metadata * drafter_layers;
	return total;
}

export inline constexpr QuantBytes lm_decoder_total = decoder_weights_total(), lm_embed_total = q4_g256_bytes(vocab, hidden), lm_head_total = q4_g256_bytes(vocab, hidden);
export inline constexpr Bytes lm_norms_bf16_bytes = (4 * layers + 1) * hidden * 2;
export inline constexpr Bytes lm_checkpoint_bytes = lm_decoder_total.total() + lm_embed_total.total() + lm_head_total.total() + lm_norms_bf16_bytes;
export inline constexpr QuantBytes df2_quant_total = drafter_quant_total();
export inline constexpr Bytes df2_codebook_bf16_bytes = vocab * drafter_sel_rank * 2;
export inline constexpr Bytes df2_conv_norm_sel_bf16_bytes =
    (drafter_sel_rank * hidden + drafter_layers * (2 * (4 * hidden + 4 * (hidden / 16) * hidden) + 2 * hidden + 2 * head_dim) + 2 * hidden) * 2;
export inline constexpr Bytes df2_checkpoint_bytes = df2_quant_total.total() + 2 * df2_codebook_bf16_bytes + df2_conv_norm_sel_bf16_bytes;
export inline constexpr Bytes vision_int4_g32_bytes =
    Bytes{50} * ((Bytes{3} * ((Bytes{1536} * 768) + (Bytes{1536} * 48 * 4))) + ((Bytes{8960} * 768) + (Bytes{8960} * 48 * 4)));
export inline constexpr Bytes vision_int8_g32_bytes =
    Bytes{50} * (((Bytes{1536} * 1536) + (Bytes{1536} * 48 * 2)) + ((Bytes{1536} * 8960) + (Bytes{1536} * 280 * 2)));
export inline constexpr Bytes vision_bf16_bytes = 73'730'560ULL * 2;
export inline constexpr Bytes vision_checkpoint_bytes = vision_int4_g32_bytes + vision_int8_g32_bytes + vision_bf16_bytes;

static_assert(lm_checkpoint_bytes == 14'364'686'336ULL && df2_checkpoint_bytes == 1'750'399'488ULL);
static_assert(vision_checkpoint_bytes == 1'655'198'720ULL && lm_checkpoint_bytes + vision_checkpoint_bytes == 16'019'885'056ULL);

export [[nodiscard]] constexpr auto global_kv_packed_per_rank(Bytes seqs, Bytes ctx) -> Bytes { return seqs * global_nope_layers * 2 * (kv_heads / tp_ranks) * head_dim * ctx / 2; }
export [[nodiscard]] constexpr auto global_kv_meta_per_rank(Bytes seqs, Bytes ctx) -> Bytes { return seqs * global_nope_layers * 2 * (kv_heads / tp_ranks) * (head_dim / kv_group) * 4 * ctx; }
export [[nodiscard]] constexpr auto local_swa_bf16_per_rank(Bytes seqs) -> Bytes { return seqs * local_swa_layers * 2 * (kv_heads / tp_ranks) * head_dim * swa_window * 2; }
export [[nodiscard]] constexpr auto drafter_swa_bf16_per_rank(Bytes seqs, DrafterMode mode) -> Bytes {
	switch (mode) {
	case DrafterMode::Excluded: return 0;
	case DrafterMode::Tp2Split: return seqs * drafter_layers * 2 * (drafter_kv_heads / tp_ranks) * head_dim * swa_window * 2;
	case DrafterMode::Replicated: return seqs * drafter_layers * 2 * drafter_kv_heads * head_dim * swa_window * 2;
	}
	std::unreachable();
}

static_assert(global_kv_packed_per_rank(1, max_positions) == 1'744'830'464ULL && global_kv_packed_per_rank(1, max_positions) * 8 == 13 * gib);
static_assert(global_kv_meta_per_rank(1, max_positions) == 416 * mib && local_swa_bf16_per_rank(1) == 39 * mib);
static_assert(drafter_swa_bf16_per_rank(1, DrafterMode::Tp2Split) == 20 * mib && drafter_swa_bf16_per_rank(1, DrafterMode::Replicated) == 40 * mib);

export inline constexpr Bytes scratch_lower_bound_bytes =
    (swa_window * hidden * 2 * 3) + (swa_window * hidden) + (swa_window * (inter / tp_ranks) * 2 * 2) +
    (swa_window * ((q_heads + kv_heads) / tp_ranks) * head_dim * 2 * 2) + (8 * (max_positions / 64) * 4);

export struct WorksheetOptions {
	EmbedPlacement embed = EmbedPlacement::DeviceTp2;
	DrafterMode drafter = DrafterMode::Tp2Split;
	VisionMode vision = VisionMode::Excluded;
	Bytes driver_reserve_bytes = Bytes{model::driver_reserve_bytes};
	Bytes extra_measured_scratch_bytes = 0;
	[[nodiscard]] constexpr auto operator==(WorksheetOptions const&) const -> bool = default;
};

export struct ComponentEntry { std::string_view name; Bytes bytes_per_rank, bytes_host; Provenance provenance; std::string_view note; };
export struct GridCell {
	Bytes sequences, context_tokens, global_kv_packed_rank, global_kv_meta_rank, local_swa_rank, drafter_swa_rank;
	Bytes total_rank_lower_bound, total_rank_aligned, free_headroom_rank;
	bool fits_24gib;
};
export struct Worksheet {
	WorksheetOptions options;
	std::vector<ComponentEntry> fixed_components;
	Bytes fixed_known_rank, fixed_lower_bound_rank, fixed_measured_input_rank, fixed_total_rank, fixed_host_bytes, decode_step_read_rank;
	double decode_bw_floor_ms, decode_bw_ceiling_steps_s;
	std::vector<GridCell> grid;
};

export inline constexpr auto report_sequences = std::array<Bytes, 4>{1, 2, 4, 8};
export inline constexpr auto report_contexts = std::array<Bytes, 7>{2'048, 8'192, 32'768, 131'072, 262'144, 524'288, max_positions};

[[nodiscard]] constexpr auto align_vmm(Bytes n) -> Bytes { return ((n + vmm_page_bytes - 1) / vmm_page_bytes) * vmm_page_bytes; }

export [[nodiscard]] auto build_worksheet(WorksheetOptions opt) -> Worksheet {
	auto const dec_packed = lm_decoder_total.packed / tp_ranks, dec_meta = lm_decoder_total.metadata / tp_ranks;
	auto const head_rank = lm_head_total.total() / tp_ranks;
	auto const emb_rank = opt.embed == EmbedPlacement::DeviceTp2 ? lm_embed_total.total() / tp_ranks : Bytes{0};
	auto const emb_host = opt.embed == EmbedPlacement::HostPinned ? lm_embed_total.total() : Bytes{0};
	auto const df_rank =
	    opt.drafter == DrafterMode::Excluded
	        ? Bytes{0}
	        : (opt.drafter == DrafterMode::Replicated
	               ? df2_checkpoint_bytes
	               : (df2_quant_total.total() / tp_ranks) + ((2 * df2_codebook_bf16_bytes) / tp_ranks) + df2_conv_norm_sel_bf16_bytes);
	auto const df_host = Bytes{0};
	auto const vis_rank = opt.vision == VisionMode::IncludedReplicated ? vision_checkpoint_bytes : Bytes{0};
	auto items = std::vector<ComponentEntry>{
	    {.name = "lm_decoder_int4_packed_tp2", .bytes_per_rank = dec_packed, .bytes_host = 0, .provenance = Provenance::Known, .note = "52 dense layers x 8 linears (incl. attn gate_proj), TP2"},
	    {.name = "lm_decoder_g256_meta_tp2", .bytes_per_rank = dec_meta, .bytes_host = 0, .provenance = Provenance::Known, .note = "FP16 scale + FP16 fractional offset per 256 weights (+3.125%)"},
	    {.name = "lm_head_int4_g256_tp2", .bytes_per_rank = head_rank, .bytes_host = 0, .provenance = Provenance::Known, .note = "vocab-parallel [101024, 6656] packed + g256 meta"},
	    {.name = "lm_embeddings_int4_g256", .bytes_per_rank = emb_rank, .bytes_host = emb_host, .provenance = Provenance::Known, .note = "embed_tokens [202048, 6656] (TP2 VRAM or host-pinned)"},
	    {.name = "lm_norms_bf16_replicated", .bytes_per_rank = lm_norms_bf16_bytes, .bytes_host = 0, .provenance = Provenance::Known, .note = "209 RMSNorm vectors replicated per rank"},
	    {.name = "dflash2_drafter_weights", .bytes_per_rank = df_rank, .bytes_host = df_host, .provenance = Provenance::Known, .note = "5L W4A16 g256 drafter + 2x vocab codebooks + convs/norms"},
	    {.name = "vision_encoder_vit_g14", .bytes_per_rank = vis_rank, .bytes_host = 0, .provenance = Provenance::Known, .note = "optional 50L ViT-G/14 + adapter/proj (0 B text-only)"},
	    {.name = "scratch_activation_lower_bound", .bytes_per_rank = scratch_lower_bound_bytes, .bytes_host = 0, .provenance = Provenance::TheoreticalLowerBound, .note = "2048-tok chunk activations + SwiGLU + page tables floor"},
	    {.name = "driver_context_reserve", .bytes_per_rank = opt.driver_reserve_bytes, .bytes_host = 0, .provenance = Provenance::RequiresMeasurement, .note = "CUDA context/PTX/runtime reserve (Hadal baseline 360 MiB; measure)"},
	    {.name = "extra_runtime_scratch", .bytes_per_rank = opt.extra_measured_scratch_bytes, .bytes_host = 0, .provenance = Provenance::RequiresMeasurement, .note = "measured allocator/kernel/vision workspace above floor"},
	};
	auto known = Bytes{0}, lb = Bytes{0}, meas = Bytes{0}, host = Bytes{0};
	for (auto const& c : items) {
		host += c.bytes_host;
		if (c.provenance == Provenance::Known) { known += c.bytes_per_rank; }
		else if (c.provenance == Provenance::TheoreticalLowerBound) { lb += c.bytes_per_rank; }
		else { meas += c.bytes_per_rank; }
	}
	auto const fixed = known + lb + meas, step_read = dec_packed + dec_meta + head_rank + lm_norms_bf16_bytes;
	auto const floor_ms = (static_cast<double>(step_read) / (rtx3090_peak_bw_gbs * 1e9)) * 1000.0;
	auto grid = std::vector<GridCell>{};
	grid.reserve(report_sequences.size() * report_contexts.size());
	for (auto const seqs : report_sequences) {
		for (auto const ctx : report_contexts) {
			auto const gp = global_kv_packed_per_rank(seqs, ctx), gm = global_kv_meta_per_rank(seqs, ctx);
			auto const ls = local_swa_bf16_per_rank(seqs), ds = drafter_swa_bf16_per_rank(seqs, opt.drafter);
			auto const tot = fixed + gp + gm + ls + ds, aligned = align_vmm(fixed) + align_vmm(gp + gm) + align_vmm(ls + ds);
			grid.push_back({.sequences = seqs, .context_tokens = ctx, .global_kv_packed_rank = gp, .global_kv_meta_rank = gm,
			                .local_swa_rank = ls, .drafter_swa_rank = ds, .total_rank_lower_bound = tot, .total_rank_aligned = aligned,
			                .free_headroom_rank = aligned <= card_vram_bytes ? card_vram_bytes - aligned : 0, .fits_24gib = aligned <= card_vram_bytes});
		}
	}
	return {.options = opt, .fixed_components = std::move(items), .fixed_known_rank = known, .fixed_lower_bound_rank = lb,
	        .fixed_measured_input_rank = meas, .fixed_total_rank = fixed, .fixed_host_bytes = host, .decode_step_read_rank = step_read,
	        .decode_bw_floor_ms = floor_ms, .decode_bw_ceiling_steps_s = 1000.0 / floor_ms, .grid = std::move(grid)};
}

export [[nodiscard]] auto encode_worksheet_json(Worksheet const& w) -> std::string {
	return json::encode_object([&w]<class O>(json::Members<O>& r) {
		r.integer("schema_version", 1); r.string("model", "meta-models/Muse-Glimmer-1.5-30B-INT4");
		r.integer("tp_ranks", tp_ranks); r.integer("card_vram_bytes", card_vram_bytes);
		r.object("options", [&w](json::Members<O>& o) {
			o.string("embed", embed_names.name(w.options.embed)); o.string("drafter", drafter_names.name(w.options.drafter));
			o.string("vision", vision_names.name(w.options.vision)); o.integer("driver_reserve_bytes", w.options.driver_reserve_bytes);
			o.integer("extra_measured_scratch_bytes", w.options.extra_measured_scratch_bytes);
		});
		r.object("reference_proofs", [](json::Members<O>& p) {
			p.integer("global_1m_packed_bytes_per_rank", global_kv_packed_per_rank(1, max_positions));
			p.real("global_1m_packed_gib_per_rank", static_cast<double>(global_kv_packed_per_rank(1, max_positions)) / static_cast<double>(gib));
			p.integer("global_1m_g32_meta_bytes_per_rank", global_kv_meta_per_rank(1, max_positions));
			p.integer("local_swa2048_bf16_bytes_per_rank_per_seq", local_swa_bf16_per_rank(1));
			p.real("local_swa2048_bf16_mib_per_rank_per_seq", static_cast<double>(local_swa_bf16_per_rank(1)) / static_cast<double>(mib));
		});
		r.object("qwen4_tier_a_reference", [](json::Members<O>& q) {
			q.integer("fixed_total_per_rank_bytes", Bytes{model::tier_a_budget.fixed_total});
			q.integer("full_1m_kv_per_rank_bytes", Bytes{model::tier_a_budget.full_context_bytes});
			q.integer("free_for_kv_per_rank_bytes", Bytes{model::tier_a_budget.free_for_kv});
		});
		r.object("fixed_summary_per_rank", [&w](json::Members<O>& s) {
			s.integer("known_bytes", w.fixed_known_rank); s.integer("theoretical_lower_bound_bytes", w.fixed_lower_bound_rank);
			s.integer("requires_measurement_bytes", w.fixed_measured_input_rank); s.integer("total_bytes", w.fixed_total_rank);
			s.integer("host_bytes", w.fixed_host_bytes); s.integer("decode_step_weight_read_bytes", w.decode_step_read_rank);
			s.real("decode_bw_floor_ms_at_936gbs", w.decode_bw_floor_ms); s.real("decode_bw_ceiling_steps_per_s", w.decode_bw_ceiling_steps_s);
		});
		r.array("fixed_components", [&w](json::Elements<O>& a) {
			for (auto const& c : w.fixed_components) {
				a.object([&c](json::Members<O>& m) {
					m.string("name", c.name); m.integer("bytes_per_rank", c.bytes_per_rank); m.integer("bytes_host", c.bytes_host);
					m.string("provenance", provenance_names.name(c.provenance)); m.string("note", c.note);
				});
			}
		});
		r.array("grid", [&w](json::Elements<O>& a) {
			for (auto const& g : w.grid) {
				a.object([&g](json::Members<O>& m) {
					m.integer("sequences", g.sequences); m.integer("context_tokens", g.context_tokens);
					m.integer("global_kv_packed_rank", g.global_kv_packed_rank); m.integer("global_kv_meta_rank", g.global_kv_meta_rank);
					m.integer("local_swa_rank", g.local_swa_rank); m.integer("drafter_swa_rank", g.drafter_swa_rank);
					m.integer("total_rank_lower_bound", g.total_rank_lower_bound); m.integer("total_rank_aligned", g.total_rank_aligned);
					m.integer("free_headroom_rank", g.free_headroom_rank); m.boolean("fits_24gib", g.fits_24gib);
				});
			}
		});
	});
}

export [[nodiscard]] auto format_worksheet_table(Worksheet const& w) -> std::string {
	auto const gi = [](Bytes b) { return static_cast<double>(b) / static_cast<double>(gib); };
	auto const mi = [](Bytes b) { return static_cast<double>(b) / static_cast<double>(mib); };
	auto out = std::format(
	    "Muse-Glimmer-1.5-30B INT4 TP2 Memory Worksheet (2x 24 GiB RTX 3090) | embed={} drafter={} vision={}\n"
	    "Proofs: global 1M packed={:.3f} GiB/rank (+{:.0f} MiB g32 meta) | local BF16 SWA-2048={:.1f} MiB/rank/seq\n"
	    "Fixed/rank: known={:.3f} GiB | lb={:.3f} GiB | meas_input={:.3f} GiB | total={:.3f} GiB | host={:.3f} GiB\n"
	    "Decode BW floor (936.2 GB/s): {:.3f} GiB/step/rank -> {:.2f} ms/step ({:.1f} steps/s theoretical ceiling)\n"
	    "{:>4} {:>9} {:>10} {:>10} {:>10} {:>10} {:>11} {:>10} {:>5}\n",
	    embed_names.name(w.options.embed), drafter_names.name(w.options.drafter), vision_names.name(w.options.vision),
	    gi(global_kv_packed_per_rank(1, max_positions)), mi(global_kv_meta_per_rank(1, max_positions)), mi(local_swa_bf16_per_rank(1)),
	    gi(w.fixed_known_rank), gi(w.fixed_lower_bound_rank), gi(w.fixed_measured_input_rank), gi(w.fixed_total_rank),
	    gi(w.fixed_host_bytes), gi(w.decode_step_read_rank), w.decode_bw_floor_ms, w.decode_bw_ceiling_steps_s,
	    "seqs", "ctx_tok", "gkv_pack", "gkv_meta", "swa_bf16", "df2_swa", "rank_align", "headroom", "fit");
	for (auto const& g : w.grid) {
		out += std::format("{:>4} {:>9} {:>8.3f}Gi {:>8.3f}Gi {:>8.1f}Mi {:>8.1f}Mi {:>9.3f}Gi {:>8.3f}Gi {:>5}\n",
		                   g.sequences, g.context_tokens, gi(g.global_kv_packed_rank), gi(g.global_kv_meta_rank),
		                   mi(g.local_swa_rank), mi(g.drafter_swa_rank), gi(g.total_rank_aligned), gi(g.free_headroom_rank),
		                   g.fits_24gib ? "yes" : "NO");
	}
	return out;
}

}
