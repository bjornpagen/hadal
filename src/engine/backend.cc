// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:backend;

import std;
import engine.core;
import engine.driver;
import engine.json;
import engine.kv;
import engine.model;
import engine.qwen4_draft;
import engine.qwen4_mega;
import engine.qwen4_prefill;
import engine.sampling;
import engine.sched;
import engine.spec;
import engine.tokenizer;
import :error;
import :image;
import :weights;

namespace engine::engine {

/** Host-mapped mirror of `device::sampling::Settled` (`{accepted, token}`) written per slot by the persistent megakernel. */
export struct SettledSlot {
	int accepted;
	int token;
};

static_assert(sizeof(SettledSlot) == 8 && alignof(SettledSlot) == 4 && std::is_standard_layout_v<SettledSlot> &&
              std::is_trivially_copyable_v<SettledSlot>);

static_assert(qwen4_mega::lm_head_top_k == qwen4_prefill::lm_head_top_k && qwen4_mega::lm_head_top_k == sampling::top_k_bound);

export struct TokenScore {
	tokenizer::Id id;
	double logprob;
};

export struct RowScores {
	TokenScore emitted;
	std::array<TokenScore, json::max_top_logprobs> top;
	std::size_t count;
};

/** Scores are conditional on the merged row, before sampling filters. Only a suffix may be padding. */
export [[nodiscard]] auto score_row(std::span<sampling::Candidate const, sampling::top_k_bound> row, tokenizer::Id emitted)
    -> core::Result<RowScores, EngineError> {
	auto count = std::size_t{0};
	auto mass = 0.0;
	auto const gap = [peak = static_cast<double>(row.front().logit)](sampling::Candidate c) { return static_cast<double>(c.logit) - peak; };
	for (auto const [index, c] : std::views::enumerate(row)) {
		// Both kernels pad sparse grammar rows to a fixed transfer width.
		if (c.id == qwen4_mega::padding.id && c.logit == qwen4_mega::padding.logit) { continue; }
		auto const prefix = row.first(count);
		// A malformed device merge must fail before the scheduler commits any of its tokens.
		if (!std::cmp_equal(index, count) || c.id < 0 || std::cmp_greater_equal(c.id, model::sampled_vocabulary) || !std::isfinite(c.logit) ||
		    (!prefix.empty() && !sampling::ranks_before(prefix.back(), c)) || std::ranges::contains(prefix, c.id, &sampling::Candidate::id)) {
			return refuse(EngineFault::RuntimeFailed, "invalid merged token scores");
		}
		mass += std::exp(gap(c));
		++count;
	}
	auto const valid = row.first(count);
	auto const found = std::ranges::find(valid, core::narrow<int>(emitted), &sampling::Candidate::id);
	// An accepted draft and a sampled token both require positive probability in the target row.
	if (found == valid.end()) { return refuse(EngineFault::RuntimeFailed, "emitted token missing from merged scores"); }
	auto const score = [gap, log_mass = std::log(mass)](sampling::Candidate c) {
		return TokenScore{.id = core::narrow<tokenizer::Id>(c.id), .logprob = gap(c) - log_mass};
	};
	auto out = RowScores{.emitted = score(*found), .top = {}, .count = std::min<std::size_t>(count, json::max_top_logprobs)};
	std::ranges::transform(valid.first(out.count), out.top.begin(), score);
	return out;
}

export inline constexpr std::size_t verified_kernels_per_card =
    qwen4_mega::MegaProgram::kernel_count + qwen4_prefill::PrefillProgram::kernel_count + qwen4_draft::DraftProgram::kernel_count;
export inline constexpr int required_cuda_driver_version = 13030;
export inline constexpr std::uint32_t nvlink_links_per_card = 4;

/** Compile-time layout of one card's `host_control_slab` half used for pinned async HtoD staging. */
export struct ControlStagingLayout {
	std::size_t token_ids;
	std::size_t row_slots;
	std::size_t row_positions;
	std::size_t sampling_rules;
	std::size_t presence_penalties;
	std::size_t presence_bitsets;
	std::size_t prefill_presence_bitset;
	std::size_t grammar_mask;
	std::size_t table_entries;
	std::size_t bytes_per_card;
};

export inline constexpr std::size_t max_batched_table_entries = 4096;

[[nodiscard]] consteval auto make_control_staging_layout() -> ControlStagingLayout {
	auto bump = model::BumpCursor{};
	constexpr auto u32 = sizeof(std::uint32_t);
	auto l = ControlStagingLayout{};
	l.token_ids = bump.reserve(qwen4_prefill::default_max_chunk_tokens * u32);
	l.row_slots = bump.reserve(model::max_verify_rows * u32);
	l.row_positions = bump.reserve(model::max_verify_rows * u32);
	l.sampling_rules = bump.reserve(model::slots * sizeof(sampling::Rule));
	l.presence_penalties = bump.reserve(model::slots * sizeof(float));
	l.presence_bitsets = bump.reserve(model::slots * presence_card_words * u32);
	l.prefill_presence_bitset = bump.reserve(presence_full_words * u32);
	l.grammar_mask = bump.reserve(model::max_verify_rows * presence_card_words * u32);
	l.table_entries = bump.reserve(max_batched_table_entries * u32);
	l.bytes_per_card = bump.total_bytes();
	return l;
}

export inline constexpr ControlStagingLayout control_staging_layout = make_control_staging_layout();

/** The host slab stores one KV/indexer block pair per card for each logical block. */
export struct KvPoolLayout {
	model::KvFormat kv_format;
	std::size_t kv_block_kv_bytes;
	std::size_t kv_block_idx_bytes;
	std::size_t kv_block_total_bytes;
	std::size_t idx_pool_offset;
	std::size_t host_dma_total_bytes;
};

export template<kv::Geometry G>
[[nodiscard]] constexpr auto make_kv_pool_layout(model::KvFormat kv_format, std::size_t pool_blocks) -> KvPoolLayout {
	auto const kv_b = model::kv_block_tokens * model::kv_bytes_per_token_per_card(kv_format);
	auto const idx_b = model::kv_block_tokens * model::indexer_k_bytes_per_token_per_card();
	return KvPoolLayout{
	    .kv_format = kv_format,
	    .kv_block_kv_bytes = kv_b,
	    .kv_block_idx_bytes = idx_b,
	    .kv_block_total_bytes = kv_b + idx_b,
	    .idx_pool_offset = pool_blocks * kv_b,
	    .host_dma_total_bytes = model::cards * kv::host_dma_blocks(G) * (kv_b + idx_b),
	};
}

/**
 * Owning hardware resources for both RTX 3090 cards. `contexts` are declared before every stream, program, VMM slab,
 * and pinned host mapping so C++ reverse-order destruction releases every dependent resource before either context.
 */
export struct DeviceHardware {
	driver::ManagementSession management;
	std::array<driver::Context, model::cards> contexts;
	std::array<driver::Stream, model::cards> compute_streams;
	std::array<driver::Stream, model::cards> transfer_streams;
	std::array<qwen4_mega::MegaProgram, model::cards> mega_programs;
	std::array<qwen4_prefill::PrefillProgram, model::cards> prefill_programs;
	std::array<qwen4_draft::DraftProgram, model::cards> draft_programs;
	std::array<driver::VmmBuffer, model::cards> weights_slabs;
	std::array<driver::VmmBuffer, model::cards> state_slabs;
	std::array<driver::VmmBuffer, model::cards> kv_pool_slabs;
	std::array<driver::VmmBuffer, model::cards> workspace_slabs;
	driver::MappedSlab host_embed_slab;
	std::optional<driver::MappedSlab> host_df2_pred_slab;
	driver::MappedSlab ple_staging_slab;
	driver::MappedSlab host_dma_slab;
	driver::MappedSlab host_control_slab;
	driver::MappedArray<SettledSlot, model::slots> settled_out;
	driver::MappedArray<int, model::slots> prefill_settled_out;
	driver::MappedArray<int, model::max_verify_rows> draft_tokens_readback;
	driver::MappedArray<sampling::Candidate, model::max_verify_rows * qwen4_mega::lm_head_top_k> mega_top64_out;
	driver::MappedArray<sampling::Candidate, model::slots * qwen4_prefill::lm_head_top_k> prefill_top64_out;
	std::array<CardWeightTables, model::cards> weight_tables;
	KvPoolLayout kv_layout;
	qwen4_mega::PleStorageFormat ple_format;
	float ple_weight_scale;
	// Both ranks receive one generation per exchange. The three inboxes advance at different rates.
	std::uint32_t reduction = 0, merge = 0, draft = 0;
};

/** Whether a slot's current step runs on the 0-cost unconstrained fast path or under a grammar mask. */
export enum class StepConstraint : std::uint8_t {
	Unconstrained,
	Constrained,
};

// Masks are slot-relative even though the mapped verifier scores are packed across slots.
[[nodiscard]] auto read_row(auto const& input, std::size_t local, std::span<sampling::Candidate const> table,
                            std::size_t index, tokenizer::Id emitted) -> core::Result<std::optional<RowScores>, EngineError> {
	static_assert(model::vocab_per_card == 32 * presence_card_words);
	auto const open = input.constraint == StepConstraint::Unconstrained;
	auto const offset = local * presence_card_words;
	if (!open && std::ranges::any_of(input.grammar_masks, [&](auto const& card) { return card.size() < offset + presence_card_words; })) {
		return refuse(EngineFault::RuntimeFailed, "missing grammar mask for sampled row");
	}
	auto const word = [&](std::size_t i) { return input.grammar_masks.at(i / presence_card_words)[offset + i % presence_card_words]; };
	auto const allows = [&](tokenizer::Id id) { return id < model::sampled_vocabulary && (open || ((word(id / 32) >> (id % 32)) & 1U) != 0U); };
	if (!allows(emitted)) { return refuse(EngineFault::RuntimeFailed, "settled token outside the active vocabulary"); }
	if (input.logprobs == json::Logprobs::Off) { return std::nullopt; }

	auto const row = table.subspan(index * sampling::top_k_bound).first<sampling::top_k_bound>();
	if (!open && std::ranges::any_of(row, [&](auto c) {
		    return c.id != qwen4_mega::padding.id && (c.id < 0 || !allows(core::narrow<tokenizer::Id>(c.id)));
	    })) {
		return refuse(EngineFault::RuntimeFailed, "merged candidate outside the grammar mask");
	}
	// Only a sparse mask can justify padding. Count through the last tokenizer bit, excluding unused LM-head rows.
	if (row.back().id == qwen4_mega::padding.id) {
		if (open) { return refuse(EngineFault::RuntimeFailed, "truncated unconstrained scores"); }
		constexpr auto last = model::sampled_vocabulary - 1;
		auto const first_pad = std::ranges::find(row, qwen4_mega::padding.id, &sampling::Candidate::id);
		auto missing = (first_pad - row.begin()) - std::popcount(word(last / 32) & (~0U >> (31 - last % 32)));
		for (auto i = 0UZ; i < last / 32 && missing >= 0; ++i) { missing -= std::popcount(word(i)); }
		if (missing != 0) { return refuse(EngineFault::RuntimeFailed, "incomplete sparse token scores"); }
	}
	return score_row(row, emitted);
}

/** Owning descriptor of one prefill chunk handed to a `DeviceBackend`. */
export struct PrefillStepInput {
	ExpectedProfile profile;
	sched::Chunk chunk;
	double presence_penalty;
	StepConstraint constraint;
	std::vector<std::uint32_t> presence_bitset;
	std::array<std::vector<std::uint32_t>, model::cards> grammar_masks;
	std::chrono::steady_clock::time_point deadline;
	json::Logprobs logprobs = json::Logprobs::Off;
};

/** Outcome of one prefill chunk returned by a `DeviceBackend`. */
export struct PrefillStepOutput { sched::ChunkDone done; std::optional<RowScores> scores = std::nullopt; };

/** Owning per-row descriptor inside one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeRowInput {
	sched::Row row;
	spec::DraftSource source;
	double presence_penalty;
	StepConstraint constraint;
	std::array<std::vector<std::uint32_t>, model::cards> presence_bitsets;
	std::array<std::vector<std::uint32_t>, model::cards> grammar_masks;
	std::vector<tokenizer::Id> proposals;
	json::Logprobs logprobs = json::Logprobs::Off;
};

/** Owning descriptor of one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeStepInput {
	ExpectedProfile profile;
	std::vector<DecodeRowInput> rows;
	std::chrono::steady_clock::time_point deadline;
};

/** Per-row outcome returned by a `DeviceBackend` for one decode/verify cycle. */
export struct DecodeRowResult {
	spec::VerifiedOutcome spec_outcome;
	std::vector<RowScores> scores;
};

/** Outcome of one decode/verify batch returned by a `DeviceBackend`. */
export struct DecodeStepOutput {
	std::vector<DecodeRowResult> rows;
	std::chrono::nanoseconds took;
};

/**
 * Structural concept satisfied by both production `CudaBackend` (over `libcuda.so.1` / `driver::Driver`) and test
 * adapters over `foreign/driver_double/`. Zero virtual methods or inheritance.
 */
export template<class B>
concept DeviceBackend = requires(B& backend, DeviceHardware& hw, model::Card card, std::span<kv::Command const> ops,
                                 PrefillStepInput const& prefill_in, DecodeStepInput const& decode_in) {
	{ backend.open_driver() } -> std::same_as<core::Result<driver::Driver, driver::DeviceError>>;
	{ backend.apply_kv(hw, ops) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.launch_prefill(hw, prefill_in) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.complete_prefill(hw, prefill_in) } -> std::same_as<core::Result<PrefillStepOutput, EngineError>>;
	{ backend.launch_decode(hw, card, decode_in) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.complete_decode(hw, decode_in) } -> std::same_as<core::Result<DecodeStepOutput, EngineError>>;
};

/** Runs `fn(0)` then `fn(1)` across both RTX 3090 cards, short-circuiting on the first `EngineError`. */
export template<class Fn>
    requires std::invocable<Fn&, std::size_t> && std::same_as<std::invoke_result_t<Fn&, std::size_t>, core::Result<void, EngineError>>
[[nodiscard]] auto both_cards(Fn fn) -> core::Result<void, EngineError> {
	for (auto idx = std::size_t{0}; idx < model::cards; ++idx) {
		if (auto const res = std::invoke(fn, idx); !res) {
			return res;
		}
	}
	return {};
}

/** Records completion events on BOTH cards' streams first, and ONLY THEN waits on both (prevents NVLink4 peer deadlocks). */
export [[nodiscard]] auto wait_streams(DeviceHardware const& hw, std::array<driver::Stream, model::cards> const& streams,
                                       std::chrono::steady_clock::time_point deadline, std::string_view phase)
    -> core::Result<void, EngineError> {
	auto ev0 = hw.contexts[0].create_event();
	auto ev1 = hw.contexts[1].create_event();
	if (!ev0 || !ev1) {
		return std::unexpected(from_device_error(!ev0 ? ev0.error() : ev1.error()));
	}
	if (auto const r0 = ev0->record(streams[0]); !r0) {
		return std::unexpected(from_device_error(r0.error()));
	}
	if (auto const r1 = ev1->record(streams[1]); !r1) {
		return std::unexpected(from_device_error(r1.error()));
	}
	auto const w0 = ev0->wait_until(deadline);
	if (!w0) {
		return std::unexpected(from_device_error(w0.error()));
	}
	if (*w0 != driver::EventState::Complete) {
		return refuse(EngineFault::RuntimeFailed, std::format("{} timed out on card 0", phase));
	}
	auto const w1 = ev1->wait_until(deadline);
	if (!w1) {
		return std::unexpected(from_device_error(w1.error()));
	}
	if (*w1 != driver::EventState::Complete) {
		return refuse(EngineFault::RuntimeFailed, std::format("{} timed out on card 1", phase));
	}
	return {};
}

[[nodiscard]] auto stage_and_upload(DeviceHardware& hw, std::size_t card_idx, driver::Stream const& stream,
                                    std::size_t state_offset, std::size_t control_offset, std::span<std::byte const> data)
    -> core::Result<void, EngineError> {
	if (data.empty()) {
		return {};
	}
	auto const host_off = (card_idx * control_staging_layout.bytes_per_card) + control_offset;
	std::ranges::copy(data, hw.host_control_slab.host().subspan(host_off, data.size()).begin());
	if (auto const ok = hw.contexts[card_idx].copy_htod_vmm(stream, hw.state_slabs[card_idx], state_offset, hw.host_control_slab,
	                                                        host_off, data.size());
	    !ok) {
		return std::unexpected(from_device_error(ok.error()));
	}
	return {};
}

[[nodiscard]] constexpr auto slot_history(std::size_t slot, model::GdnStateFormat format) {
	auto const part = [slot](std::size_t base, std::size_t size) { return std::pair{base + slot * size, size}; };
	return std::array{part(device_state_layout.gdn_states, model::gdn_state_bytes_per_slot(format)),
	                  part(device_state_layout.gdn_conv_states, model::gdn_conv_bytes_per_slot()),
	                  part(device_state_layout.ple_conv_states, model::ple_conv_bytes_per_slot()),
	                  part(device_state_layout.idx_k_tail, model::idx_k_tail_bytes_per_slot())};
}

struct PrefillCardView {
	DeviceHardware& hw;
	PrefillStepInput const& input;
	std::size_t idx;
	driver::Context const& ctx = hw.contexts[idx];
	driver::Stream const& stream = hw.compute_streams[idx];
	qwen4_prefill::PrefillProgram const& prog = hw.prefill_programs[idx];
	qwen4_mega::MegaWeights const& mega_w = hw.weight_tables[idx].mega;
	driver::CUdeviceptr ws_base = hw.workspace_slabs[idx].address();
	driver::CUdeviceptr peer_ws = hw.workspace_slabs[1 - idx].address();
	driver::CUdeviceptr st_base = hw.state_slabs[idx].address();
	driver::CUdeviceptr kv_base = hw.kv_pool_slabs[idx].address();
	static constexpr auto& pws = qwen4_prefill::prefill_workspace;
	std::uint32_t chunk_tokens = core::narrow<std::uint32_t>(input.chunk.tokens.size());
	std::uint32_t pos0 = core::narrow<std::uint32_t>(input.chunk.from);
	std::uint32_t prompt_len = pos0 + chunk_tokens;
	std::uint32_t slot = core::narrow<std::uint32_t>(input.chunk.slot.index());
	std::uint32_t tap_count = std::min(chunk_tokens, core::narrow<std::uint32_t>(model::df2_window));

	enum class GemmPrecision : std::uint8_t { DenseProfile, ForcedBf16 };

	[[nodiscard]] auto launch_gemm(qwen4_prefill::GemmOp op, std::uint32_t m_tokens, driver::CUdeviceptr w_addr,
	                             driver::CUdeviceptr s_addr, driver::CUdeviceptr act_addr, driver::CUdeviceptr out_addr,
	                             GemmPrecision precision) const -> core::Result<void, EngineError> {
		auto p = qwen4_prefill::PrefillParams{};
		p.chunk_tokens = m_tokens;
		p.gemm_op = op;
		bind_device(p.weights, w_addr);
		bind_device(p.activations, act_addr);
		bind_device(p.output, out_addr);
		auto const use_bf16 = precision == GemmPrecision::ForcedBf16 || input.profile.dense_format == model::DenseFormat::Bf16;
		bind_device(p.epilogue_scales, use_bf16 ? driver::CUdeviceptr{0} : s_addr);
		auto const launched =
		    use_bf16 ? qwen4_prefill::launch_gemm_bf16(ctx, prog, stream, p)
		             : qwen4_prefill::launch_gemm_int8(ctx, prog, stream, p);
		return launched ? core::Result<void, EngineError>{} : std::unexpected(from_device_error(launched.error()));
	}

	[[nodiscard]] auto launch_hc_pre(qwen4_mega::HcWeights const& hc, qwen4_prefill::HcInjectMode inject_mode,
	                                   qwen4_prefill::PrefillHcLaneParams acc) const -> core::Result<void, EngineError> {
		auto norm = qwen4_prefill::PrefillHcNormParams{};
		norm.chunk_tokens = chunk_tokens;
		norm.inject_mode = inject_mode;
		bind_device(norm.hc_streams, ws_base + pws.hc_streams.offset);
		bind_device(norm.norm_weights, device_address_of(hc.norm));
		bind_device(norm.w_inj, inject_mode == qwen4_prefill::HcInjectMode::ComputeInject ? device_address_of(hc.w_inj) : 0);
		bind_device(norm.hc_norm_out, ws_base + pws.hc_norm_scratch.offset);
		bind_device(norm.hc_inj_out, ws_base + pws.hc_inj.offset);
		if (auto const ok = qwen4_prefill::launch_hc_pre_norm(ctx, prog, stream, norm); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
		if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::HcDown, chunk_tokens, device_address_of(hc.w_down),
		                                device_address_of(hc.w_down_scales), ws_base + pws.hc_norm_scratch.offset,
		                                ws_base + pws.hc_z_scratch.offset, GemmPrecision::DenseProfile);
		    !ok) {
			return ok;
		}
		auto z = qwen4_prefill::PrefillHcZParams{};
		z.chunk_tokens = chunk_tokens;
		bind_device(z.hc_z, ws_base + pws.hc_z_scratch.offset);
		if (auto const ok = qwen4_prefill::launch_hc_z_silu(ctx, prog, stream, z); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
		auto const w_lane_bytes =
		    model::hidden * model::hc_lowrank * (input.profile.dense_format == model::DenseFormat::Int8PerChan ? std::size_t{1} : std::size_t{2});
		auto const s_lane_bytes = model::hidden * sizeof(float);
		acc.chunk_tokens = chunk_tokens;
		acc.tap_start = chunk_tokens - tap_count;
		bind_device(acc.hc_norm, ws_base + pws.hc_norm_scratch.offset);
		bind_device(acc.lane, ws_base + pws.hidden_rows.offset);
		bind_device(acc.sub_in_f32, ws_base + pws.hc_sub_in_f32.offset);
		for (auto lane_c = std::uint32_t{0}; lane_c < model::hc_count; ++lane_c) {
			auto const w_addr = device_address_of(hc.w_up) + (std::uint64_t{lane_c} * w_lane_bytes);
			auto const s_addr = device_address_of(hc.w_up_scales) != 0
			                        ? device_address_of(hc.w_up_scales) + (std::uint64_t{lane_c} * s_lane_bytes)
			                        : driver::CUdeviceptr{0};
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::HcUpLane, chunk_tokens, w_addr, s_addr,
			                                ws_base + pws.hc_z_scratch.offset, ws_base + pws.hidden_rows.offset,
			                                GemmPrecision::DenseProfile);
			    !ok) {
				return ok;
			}
			acc.lane_c = lane_c;
			if (auto const ok = qwen4_prefill::launch_hc_accum_lane(ctx, prog, stream, acc); !ok) {
				return std::unexpected(from_device_error(ok.error()));
			}
		}
		return {};
	}

	[[nodiscard]] auto begin() const -> core::Result<void, EngineError> {
		// Only a new sequence starts at zero. Restored prefixes carry history, and DFlash2 never reads outside its prefix.
		if (pos0 == 0) {
			for (auto const& [offset, bytes] : slot_history(slot, model::GdnStateFormat::Fp32)) {
				auto const cleared = ctx.memset_vmm(stream, hw.state_slabs[idx], offset, 0, bytes);
				if (!cleared) { return std::unexpected(from_device_error(cleared.error())); }
			}
		}

		// Upload prompt chunk token IDs (and optional final-token masks) into this card's state slab.
		if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.token_ids, control_staging_layout.token_ids,
		                                     std::as_bytes(std::span{input.chunk.tokens}));
		    !ok) {
			return ok;
		}
		if (input.chunk.read == sched::Read::Last) {
			if (!input.presence_bitset.empty()) {
				if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.prefill_presence_bitset,
				                                     control_staging_layout.prefill_presence_bitset,
				                                     std::as_bytes(std::span{input.presence_bitset}));
				    !ok) {
					return ok;
				}
			}
			if (input.constraint == StepConstraint::Constrained && !input.grammar_masks[idx].empty()) {
				if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.grammar_mask,
				                                     control_staging_layout.grammar_mask,
				                                     std::as_bytes(std::span{input.grammar_masks[idx]}));
				    !ok) {
					return ok;
				}
			}
		}

		auto embed = qwen4_prefill::PrefillEmbedParams{};
		embed.chunk_tokens = chunk_tokens;
		bind_device(embed.embed_tokens, hw.host_embed_slab.device_address());
		bind_device(embed.token_ids, st_base + device_state_layout.token_ids);
		bind_device(embed.hc_streams, ws_base + pws.hc_streams.offset);
		if (auto const ok = qwen4_prefill::launch_embed_hc_init(ctx, prog, stream, embed); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
		return {};
	}

	[[nodiscard]] auto attention(std::uint32_t layer) const -> core::Result<void, EngineError> {
		if (layer == model::ple_layer_idx) {
			auto ple = qwen4_prefill::PrefillPleParams{};
			ple.chunk_tokens = chunk_tokens;
			ple.slot = slot;
			ple.ple_weight_scale = hw.ple_weight_scale;
			ple.ple_format = hw.ple_format;
			bind_device(ple.ple_staging_host, hw.ple_staging_slab.device_address());
			bind_device(ple.ple_staging_bf16, ws_base + pws.hidden_rows.offset);
			bind_device(ple.ple_k_and_conv_in, ws_base + pws.hc_norm_scratch.offset);
			bind_device(ple.ple_v, ws_base + pws.ple_v.offset);
			bind_device(ple.ple_sig_g, ws_base + pws.ple_sig_g.offset);
			bind_device(ple.k_norm, device_address_of(mega_w.ple.k_norm));
			bind_device(ple.q_norm, device_address_of(mega_w.ple.q_norm));
			bind_device(ple.conv_norm, device_address_of(mega_w.ple.conv_norm));
			bind_device(ple.conv_weight, device_address_of(mega_w.ple.conv_weight));
			bind_device(ple.ple_conv_states, st_base + device_state_layout.ple_conv_states);
			bind_device(ple.hc_streams, ws_base + pws.hc_streams.offset);
			if (auto const ok = qwen4_prefill::launch_ple_unpack(ctx, prog, stream, ple); !ok) { return std::unexpected(from_device_error(ok.error())); }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::PleKey, chunk_tokens, device_address_of(mega_w.ple.w_key), 0,
			                                ws_base + pws.hidden_rows.offset, ws_base + pws.hc_norm_scratch.offset, GemmPrecision::ForcedBf16); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::PleVal, chunk_tokens, device_address_of(mega_w.ple.w_val), 0,
			                                ws_base + pws.hidden_rows.offset, ws_base + pws.ple_v.offset, GemmPrecision::ForcedBf16); !ok) { return ok; }
			if (auto const ok = qwen4_prefill::launch_ple_gate_norm(ctx, prog, stream, ple); !ok) { return std::unexpected(from_device_error(ok.error())); }
			if (auto const ok = qwen4_prefill::launch_ple_conv(ctx, prog, stream, ple); !ok) { return std::unexpected(from_device_error(ok.error())); }
		}

		auto mix = qwen4_prefill::PrefillHcLaneParams{};
		// Only the five attention-mix layers feed DFlash2.
		if (auto const plane = model::df2_tap_slot(layer); input.profile.dflash2 == Dflash2Mode::Included && plane >= 0) {
			bind_device(mix.df2_tap_out, ws_base + pws.df2_prompt_taps.offset +
			                               core::narrow<std::size_t>(plane) * model::df2_window * model::hidden * 2);
		}
		if (auto const ok = launch_hc_pre(mega_w.attn_hc[layer], qwen4_prefill::HcInjectMode::ComputeInject, mix); !ok) {
			return ok;
		}

		if (model::is_gdn_layer(core::narrow<int>(layer))) {
			auto const gdn_idx = model::gdn_layer_index(layer);
			auto const& g = mega_w.gdn[gdn_idx];
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::GdnQkv, chunk_tokens, device_address_of(g.qkv_proj),
			                                device_address_of(g.qkv_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.proj_scratch.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::GdnZ, chunk_tokens, device_address_of(g.z_proj),
			                                device_address_of(g.z_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.gdn_z.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			auto ab = qwen4_prefill::PrefillGdnAbParams{};
			ab.chunk_tokens = chunk_tokens;
			bind_device(ab.sub_in, ws_base + pws.hidden_rows.offset);
			bind_device(ab.a_proj, device_address_of(g.a_proj));
			bind_device(ab.b_proj, device_address_of(g.b_proj));
			bind_device(ab.a_out, ws_base + pws.gdn_a_buf.offset);
			bind_device(ab.b_out, ws_base + pws.gdn_b_buf.offset);
			if (auto const ok = qwen4_prefill::launch_gdn_ab(ctx, prog, stream, ab); !ok) { return std::unexpected(from_device_error(ok.error())); }

			auto const gdn_layer_state_bytes = model::gdn_v_heads_per_card * model::gdn_head_dim * model::gdn_head_dim * sizeof(float);
			auto const gdn_layer_conv_bytes = (model::gdn_conv_k - 1) * model::gdn_conv_channels_per_card * sizeof(std::uint16_t);
			auto const gdn_slot_off = (slot * model::gdn_layers + gdn_idx) * gdn_layer_state_bytes;
			auto const conv_slot_off = (slot * model::gdn_layers + gdn_idx) * gdn_layer_conv_bytes;

			auto wy = qwen4_prefill::GdnWyParams{};
			wy.chunk_tokens = chunk_tokens;
			bind_device(wy.qkv, ws_base + pws.proj_scratch.offset);
			bind_device(wy.z, ws_base + pws.gdn_z.offset);
			bind_device(wy.a, ws_base + pws.gdn_a_buf.offset);
			bind_device(wy.b, ws_base + pws.gdn_b_buf.offset);
			bind_device(wy.conv_weight, device_address_of(g.conv_weight));
			bind_device(wy.conv_state, st_base + device_state_layout.gdn_conv_states + conv_slot_off);
			bind_device(wy.a_log, device_address_of(g.a_log));
			bind_device(wy.dt_bias, device_address_of(g.dt_bias));
			bind_device(wy.norm_weight, device_address_of(g.out_norm));
			bind_device(wy.recurrent_state, st_base + device_state_layout.gdn_states + gdn_slot_off);
			bind_device(wy.out, ws_base + pws.hidden_rows.offset);
			if (auto const ok = qwen4_prefill::launch_gdn_wy(ctx, prog, stream, wy); !ok) { return std::unexpected(from_device_error(ok.error())); }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::AttnOut, chunk_tokens, device_address_of(g.out_proj),
			                                device_address_of(g.out_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.local_out.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
		} else {
			auto const qsa_idx = model::qsa_layer_index(layer);
			auto const& q = mega_w.qsa[qsa_idx];
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaQGate, chunk_tokens, device_address_of(q.q_gate_proj),
			                                device_address_of(q.q_gate_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.proj_scratch.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaK, chunk_tokens, device_address_of(q.k_proj),
			                                device_address_of(q.k_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.qsa_k_buf.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaV, chunk_tokens, device_address_of(q.v_proj),
			                                device_address_of(q.v_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.qsa_v_buf.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaIdxQk, chunk_tokens, device_address_of(q.idx_qk_proj), 0,
			                                ws_base + pws.hidden_rows.offset, ws_base + pws.qsa_idx_qk_buf.offset,
			                                GemmPrecision::ForcedBf16); !ok) { return ok; }
			if (auto const cleared = ctx.memset_vmm(stream, hw.workspace_slabs[idx], pws.phase_sync_counter.offset, 0, sizeof(std::uint32_t));
			    !cleared) {
				return std::unexpected(from_device_error(cleared.error()));
			}
			auto fa2 = qwen4_prefill::QsaFa2Params{};
			fa2.chunk_tokens = chunk_tokens;
			fa2.pos0 = pos0;
			fa2.kv_len = prompt_len;
			fa2.qsa_layer = core::narrow<std::uint32_t>(qsa_idx);
			fa2.slot = slot;
			bind_device(fa2.q_gate, ws_base + pws.proj_scratch.offset);
			bind_device(fa2.k_in, ws_base + pws.qsa_k_buf.offset);
			bind_device(fa2.v_in, ws_base + pws.qsa_v_buf.offset);
			bind_device(fa2.q_norm_weight, device_address_of(q.q_norm));
			bind_device(fa2.k_norm_weight, device_address_of(q.k_norm));
			bind_device(fa2.idx_qk_in, ws_base + pws.qsa_idx_qk_buf.offset);
			bind_device(fa2.idx_q_norm_weight, device_address_of(q.idx_q_norm));
			bind_device(fa2.idx_k_norm_weight, device_address_of(q.idx_k_norm));
			bind_device(fa2.kv_pool, kv_base);
			bind_device(fa2.idx_k_pool, kv_base + hw.kv_layout.idx_pool_offset);
			bind_device(fa2.idx_k_tail, st_base + device_state_layout.idx_k_tail);
			bind_device(fa2.block_tables, st_base + device_state_layout.block_tables);
			bind_device(fa2.idx_scores_ws, ws_base + pws.qsa_idx_scores_ws.offset);
			bind_device(fa2.phase_sync_counter, ws_base + pws.phase_sync_counter.offset);
			bind_device(fa2.out, ws_base + pws.hidden_rows.offset);
			auto const qsa_ok = input.profile.kv_format == model::KvFormat::Bf16
			                        ? qwen4_prefill::launch_qsa_fa2_bf16kv(ctx, prog, stream, fa2)
			                        : qwen4_prefill::launch_qsa_fa2_fp8kv(ctx, prog, stream, fa2);
			if (!qsa_ok) { return std::unexpected(from_device_error(qsa_ok.error())); }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::AttnOut, chunk_tokens, device_address_of(q.o_proj),
			                                device_address_of(q.o_scales), ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.local_out.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
		}

		auto attn_inj = qwen4_prefill::PrefillHcInjectParams{};
		attn_inj.chunk_tokens = chunk_tokens;
		attn_inj.tok_offset = 0;
		attn_inj.nvlink_generation = hw.reduction;
		bind_device(attn_inj.local_sub_out, ws_base + pws.local_out.offset);
		bind_device(attn_inj.peer_sub_out_dst, peer_ws + pws.peer_rx.offset);
		bind_device(attn_inj.local_peer_rx, ws_base + pws.peer_rx.offset);
		bind_device(attn_inj.peer_flags, peer_ws + pws.reduction_flags.offset);
		bind_device(attn_inj.local_flags, ws_base + pws.reduction_flags.offset);
		bind_device(attn_inj.hc_inj, ws_base + pws.hc_inj.offset);
		bind_device(attn_inj.hc_streams, ws_base + pws.hc_streams.offset);
		if (auto const ok = qwen4_prefill::launch_hc_post_inject(ctx, prog, stream, attn_inj); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
		return {};
	}

	[[nodiscard]] auto experts(std::uint32_t layer, std::uint32_t sub_off) const -> core::Result<void, EngineError> {
		auto const& m = mega_w.moe[layer];
		auto const sub_n = std::min<std::uint32_t>(core::narrow<std::uint32_t>(qwen4_prefill::moe_max_subchunk_tokens), chunk_tokens - sub_off);
		auto const sub_in = ws_base + pws.hidden_rows.offset + (std::uint64_t{sub_off} * model::hidden * 2ULL);
		if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::Router, sub_n, device_address_of(m.router_weight), 0, sub_in,
		                                ws_base + pws.moe_router_logits.offset, GemmPrecision::ForcedBf16); !ok) { return ok; }
		auto route = qwen4_prefill::PrefillMoeRouteParams{};
		route.sub_tokens = sub_n;
		bind_device(route.router_logits, ws_base + pws.moe_router_logits.offset);
		bind_device(route.top8_ids, ws_base + pws.moe_top8_ids.offset);
		bind_device(route.top8_weights, ws_base + pws.moe_top8_weights.offset);
		bind_device(route.csr_offsets, ws_base + pws.moe_csr_offsets.offset);
		bind_device(route.csr_tile_prefix, ws_base + pws.moe_csr_tile_prefix.offset);
		bind_device(route.csr_rows, ws_base + pws.moe_csr_rows.offset);
		if (auto const ok = qwen4_prefill::launch_moe_route_csr(ctx, prog, stream, route); !ok) { return std::unexpected(from_device_error(ok.error())); }

		auto const launch_grouped = [&](qwen4_prefill::MoeProjKind kind, driver::CUdeviceptr w, driver::CUdeviceptr s,
		                                driver::CUdeviceptr s2, driver::CUdeviceptr act, driver::CUdeviceptr out) -> core::Result<void, EngineError> {
			auto gp = qwen4_prefill::PrefillMoeGroupedParams{};
			gp.sub_tokens = sub_n;
			gp.proj = kind;
			bind_device(gp.csr_offsets, ws_base + pws.moe_csr_offsets.offset);
			bind_device(gp.csr_tile_prefix, ws_base + pws.moe_csr_tile_prefix.offset);
			bind_device(gp.csr_rows, ws_base + pws.moe_csr_rows.offset);
			bind_device(gp.all_experts_w, w);
			bind_device(gp.all_experts_scales, s);
			bind_device(gp.all_experts_scale2, s2);
			bind_device(gp.activations, act);
			bind_device(gp.output, out);
			auto const ok = input.profile.weight_tier == model::WeightTier::TierA_NvFp4
			                    ? qwen4_prefill::launch_moe_grouped_nvfp4(ctx, prog, stream, gp)
			                    : qwen4_prefill::launch_moe_grouped_fp8(ctx, prog, stream, gp);
			return ok ? core::Result<void, EngineError>{} : std::unexpected(from_device_error(ok.error()));
		};
		if (auto const ok = launch_grouped(qwen4_prefill::MoeProjKind::Gate, device_address_of(m.expert_gate_w),
		                                   device_address_of(m.expert_gate_scales), device_address_of(m.expert_gate_scale2),
		                                   sub_in, ws_base + pws.moe_gate_buf.offset); !ok) { return ok; }
		if (auto const ok = launch_grouped(qwen4_prefill::MoeProjKind::Up, device_address_of(m.expert_up_w),
		                                   device_address_of(m.expert_up_scales), device_address_of(m.expert_up_scale2),
		                                   sub_in, ws_base + pws.moe_up_buf.offset); !ok) { return ok; }
		auto sw_routed = qwen4_prefill::PrefillSwigluParams{};
		sw_routed.total_elems = std::uint64_t{sub_n} * model::top_k_experts * model::moe_inter_per_card;
		bind_device(sw_routed.gate_in_out, ws_base + pws.moe_gate_buf.offset);
		bind_device(sw_routed.up_in, ws_base + pws.moe_up_buf.offset);
		if (auto const ok = qwen4_prefill::launch_swiglu(ctx, prog, stream, sw_routed); !ok) { return std::unexpected(from_device_error(ok.error())); }
		if (auto const ok = launch_grouped(qwen4_prefill::MoeProjKind::Down, device_address_of(m.expert_down_w),
		                                   device_address_of(m.expert_down_scales), device_address_of(m.expert_down_scale2),
		                                   ws_base + pws.moe_gate_buf.offset, ws_base + pws.moe_slot_out.offset); !ok) { return ok; }

		if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::SharedGate, sub_n, device_address_of(m.shared_gate_w),
		                                device_address_of(m.shared_gate_scales), sub_in, ws_base + pws.moe_shared_gate.offset,
		                                GemmPrecision::DenseProfile); !ok) { return ok; }
		if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::SharedUp, sub_n, device_address_of(m.shared_up_w),
		                                device_address_of(m.shared_up_scales), sub_in, ws_base + pws.moe_shared_up.offset,
		                                GemmPrecision::DenseProfile); !ok) { return ok; }
		auto sw_shared = qwen4_prefill::PrefillSwigluParams{};
		sw_shared.total_elems = std::uint64_t{sub_n} * model::shared_inter_per_card;
		bind_device(sw_shared.gate_in_out, ws_base + pws.moe_shared_gate.offset);
		bind_device(sw_shared.up_in, ws_base + pws.moe_shared_up.offset);
		if (auto const ok = qwen4_prefill::launch_swiglu(ctx, prog, stream, sw_shared); !ok) { return std::unexpected(from_device_error(ok.error())); }
		if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::SharedDown, sub_n, device_address_of(m.shared_down_w),
		                                device_address_of(m.shared_down_scales), ws_base + pws.moe_shared_gate.offset,
		                                ws_base + pws.moe_shared_out.offset, GemmPrecision::DenseProfile); !ok) { return ok; }

		auto comb = qwen4_prefill::PrefillMoeCombineParams{};
		comb.sub_tokens = sub_n;
		comb.tok_offset = sub_off;
		comb.nvlink_generation = hw.reduction;
		bind_device(comb.sub_in, sub_in);
		bind_device(comb.shared_gate_vec, device_address_of(m.shared_gate_vec));
		bind_device(comb.shared_out, ws_base + pws.moe_shared_out.offset);
		bind_device(comb.slot_out, ws_base + pws.moe_slot_out.offset);
		bind_device(comb.top8_weights, ws_base + pws.moe_top8_weights.offset);
		bind_device(comb.local_out, ws_base + pws.local_out.offset);
		bind_device(comb.peer_out_dst, peer_ws + pws.peer_rx.offset);
		bind_device(comb.local_peer_rx, ws_base + pws.peer_rx.offset);
		bind_device(comb.peer_flags, peer_ws + pws.reduction_flags.offset);
		bind_device(comb.local_flags, ws_base + pws.reduction_flags.offset);
		bind_device(comb.hc_inj, ws_base + pws.hc_inj.offset);
		bind_device(comb.hc_streams, ws_base + pws.hc_streams.offset);
		if (auto const ok = qwen4_prefill::launch_moe_combine(ctx, prog, stream, comb); !ok) { return std::unexpected(from_device_error(ok.error())); }
		return {};
	}

	[[nodiscard]] auto finish() const -> core::Result<void, EngineError> {
		auto const card = idx == 0 ? model::Card::Zero : model::Card::One;
		if (input.profile.dflash2 == Dflash2Mode::Included) {
			auto df2 = qwen4_draft::Dflash2InjectParams{};
			bind_device(df2.weights, st_base + device_state_layout.dflash2_weights);
			bind_device(df2.workspace, st_base + device_state_layout.dflash2_ws);
			bind_device(df2.target_taps.mix_hidden, ws_base + pws.df2_prompt_taps.offset);
			df2.target_taps.tap_stride_rows = core::narrow<unsigned>(model::df2_window);
			bind_device(df2.ring, st_base + device_state_layout.dflash2_rings + slot * model::df2_ring_bytes_per_slot());
			df2.inject_count = tap_count;
			df2.inject_start_pos = prompt_len - tap_count;
			if (auto const ok = qwen4_draft::launch_dflash2_inject(ctx, hw.draft_programs[idx], stream, df2); !ok) {
				return std::unexpected(from_device_error(ok.error()));
			}
		}

		if (input.chunk.read == sched::Read::Last) {
			if (auto const ok = launch_hc_pre(mega_w.final_hc, qwen4_prefill::HcInjectMode::SkipInject, {}); !ok) {
				return ok;
			}
			if (auto const cleared = ctx.memset_vmm(stream, hw.workspace_slabs[idx], pws.phase_sync_counter.offset, 0, sizeof(std::uint32_t));
			    !cleared) {
				return std::unexpected(from_device_error(cleared.error()));
			}
			auto lm = qwen4_prefill::PrefillLmHeadParams{};
			bind_device(lm.h_final, ws_base + pws.hidden_rows.offset + (std::uint64_t{chunk_tokens - 1U} * model::hidden * 2ULL));
			bind_device(lm.hi4, device_address_of(mega_w.lm_head.hi4));
			bind_device(lm.mid4, device_address_of(mega_w.lm_head.mid4));
			bind_device(lm.lo8, device_address_of(mega_w.lm_head.lo8));
			bind_device(lm.row_meta, device_address_of(mega_w.lm_head.row_meta));
			bind_device(lm.exceptions, device_address_of(mega_w.lm_head.exceptions));
			bind_device(lm.grammar_mask, input.constraint == StepConstraint::Constrained && !input.grammar_masks[idx].empty()
			                                 ? st_base + device_state_layout.grammar_mask
			                                 : driver::CUdeviceptr{0});
			bind_device(lm.presence_bitset, !input.presence_bitset.empty() && input.presence_penalty > 0.0
			                                    ? st_base + device_state_layout.prefill_presence_bitset
			                                    : driver::CUdeviceptr{0});
			lm.presence_penalty = static_cast<float>(input.presence_penalty);
			lm.card = card;
			lm.slot = slot;
			lm.position = prompt_len - 1U;
			lm.nvlink_generation = hw.merge;
			bind_device(lm.phase_sync_counter, ws_base + pws.phase_sync_counter.offset);
			bind_device(lm.row_approx, ws_base + pws.lm_head_approx.offset);
			bind_device(lm.row_upper, ws_base + pws.lm_head_upper.offset);
			bind_device(lm.cta_top64, ws_base + pws.lm_head_cta_top64.offset);
			auto const sampler = card == model::Card::One ? peer_ws : ws_base;
			bind_device(lm.sampler_inbox, sampler + pws.lm_head_peer_top64.offset);
			bind_device(lm.sampler_flag, sampler + pws.lm_head_peer_flag.offset);
			if (card == model::Card::Zero) {
				lm.rule = input.chunk.rule;
				bind_device(lm.settled_out, hw.prefill_settled_out.device_address());
				if (input.logprobs == json::Logprobs::On) { bind_device(lm.top64_out, hw.prefill_top64_out.device_address()); }
			}
			if (auto const ok = qwen4_prefill::launch_lm_head_last(ctx, prog, stream, lm); !ok) {
				return std::unexpected(from_device_error(ok.error()));
			}
		}
		return {};
	}
};

/** Both ranks need the same proposal IDs before PLE hashing, grammar expansion and verification. */
export [[nodiscard]] auto draft_tokens(DeviceHardware& hw, sched::Row const& row, spec::Dflash2Plan plan,
                                       std::array<std::vector<std::uint32_t>, model::cards> const& masks,
                                       std::chrono::steady_clock::time_point deadline)
    -> core::Result<std::vector<tokenizer::Id>, EngineError> {
	auto const count = std::size_t{plan.draft_depth};
	core::invariant(count > 0 && count < model::df2_block_size);
	++hw.draft;
	auto const enqueued = both_cards([&](std::size_t idx) -> core::Result<void, EngineError> {
		auto const& stream = hw.compute_streams[idx];
		auto const st = hw.state_slabs[idx].address();
		auto df2 = qwen4_draft::Dflash2DraftParams{};
		bind_device(df2.weights, st + device_state_layout.dflash2_weights);
		bind_device(df2.workspace, st + device_state_layout.dflash2_ws);
		bind_device(df2.peer_workspace, hw.state_slabs[1 - idx].address() + device_state_layout.dflash2_ws);
		bind_device(df2.ring, st + device_state_layout.dflash2_rings + row.slot.index() * model::df2_ring_bytes_per_slot());
		if (!masks[idx].empty()) {
			core::invariant(count == 1 && masks[idx].size() == presence_card_words);
			if (auto ok = stage_and_upload(hw, idx, stream, device_state_layout.grammar_mask, control_staging_layout.grammar_mask,
			                               std::as_bytes(std::span{masks[idx]})); !ok) { return ok; }
			bind_device(df2.grammar_mask, st + device_state_layout.grammar_mask);
		}
		bind_device(df2.draft_tokens_out, st + device_state_layout.token_ids);
		df2.anchor_token = row.token;
		df2.anchor_pos = core::narrow<unsigned>(row.position);
		df2.draft_k = plan.draft_depth;
		df2.nvlink_generation = hw.draft;
		auto const ok = qwen4_draft::launch_dflash2_draft(hw.contexts[idx], hw.draft_programs[idx], stream, df2);
		if (!ok) { return std::unexpected(from_device_error(ok.error())); }
		return {};
	});
	if (!enqueued) { return std::unexpected(enqueued.error()); }
	if (auto const copied = hw.contexts[0].copy_dtoh_vmm(hw.compute_streams[0], hw.draft_tokens_readback, 0, hw.state_slabs[0],
	                                                      device_state_layout.token_ids, count * sizeof(int)); !copied) {
		return std::unexpected(from_device_error(copied.error()));
	}
	if (auto const waited = wait_streams(hw, hw.compute_streams, deadline, "DFlash2"); !waited) { return std::unexpected(waited.error()); }
	auto tokens = std::vector<tokenizer::Id>{};
	tokens.reserve(count);
	for (auto const token : hw.draft_tokens_readback.host().first(count)) {
		if (token < 0 || std::cmp_greater_equal(token, model::sampled_vocabulary)) {
			return refuse(EngineFault::RuntimeFailed, "invalid DFlash2 proposal");
		}
		tokens.push_back(core::narrow<tokenizer::Id>(token));
	}
	return tokens;
}


export [[nodiscard]] auto launch_card_decode(DeviceHardware& hw, model::Card card, DecodeStepInput const& input)
    -> core::Result<void, EngineError> {
	auto const idx = std::size_t{std::to_underlying(card)};
	auto const peer_idx = idx == 0 ? std::size_t{1} : std::size_t{0};
	auto const& ctx = hw.contexts[idx];
	auto const& stream = hw.compute_streams[idx];
	auto const& mega_prog = hw.mega_programs[idx];
	auto const st_base = hw.state_slabs[idx].address();
	auto const ws_base = hw.workspace_slabs[idx].address();
	auto const peer_ws = hw.workspace_slabs[peer_idx].address();

	auto token_ids = std::vector<std::uint32_t>{};
	auto row_slots = std::vector<std::uint32_t>{};
	auto row_positions = std::vector<std::uint32_t>{};
	token_ids.reserve(model::max_verify_rows);
	row_slots.reserve(model::max_verify_rows);
	row_positions.reserve(model::max_verify_rows);

	auto rules = std::array<sampling::Rule, model::slots>{};
	auto penalties = std::array<float, model::slots>{};
	auto const masked = std::ranges::any_of(input.rows, [](auto const& r) { return r.constraint == StepConstraint::Constrained; });
	auto grammar = std::vector<std::uint32_t>{};
	if (masked) { grammar.reserve(model::max_verify_rows * presence_card_words); }
	auto any_presence = false;
	auto any_logprobs = json::Logprobs::Off;

	for (auto const& r : input.rows) {
		auto const slot = core::narrow<std::size_t>(r.row.slot.index());
		if (r.logprobs == json::Logprobs::On) { any_logprobs = json::Logprobs::On; }
		rules[slot] = r.row.rule;
		penalties[slot] = static_cast<float>(r.presence_penalty);
		if (r.presence_penalty > 0.0 && !r.presence_bitsets[idx].empty()) {
			any_presence = true;
			auto const off = slot * presence_card_words * sizeof(std::uint32_t);
			if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.presence_bitsets + off,
			                                     control_staging_layout.presence_bitsets + off,
			                                     std::as_bytes(std::span{r.presence_bitsets[idx]})); !ok) {
				return ok;
			}
		}

		auto const n = r.proposals.size() + 1;
		core::invariant(token_ids.size() + n <= model::max_verify_rows);
		token_ids.push_back(r.row.token);
		token_ids.append_range(r.proposals);
		row_slots.insert(row_slots.end(), n, core::narrow<std::uint32_t>(slot));
		for (auto k = 0UZ; k < n; ++k) { row_positions.push_back(core::narrow<std::uint32_t>(r.row.position + k)); }
		if (masked) {
			// A mixed launch has a mask pointer for the whole grid. Open rows must never inherit a previous request's mask.
			if (r.constraint == StepConstraint::Unconstrained) { grammar.insert(grammar.end(), n * presence_card_words, ~0U); }
			else {
				core::invariant(r.grammar_masks[idx].size() == n * presence_card_words);
				grammar.append_range(r.grammar_masks[idx]);
			}
		}
	}
	if (masked) {
		if (auto ok = stage_and_upload(hw, idx, stream, device_state_layout.grammar_mask, control_staging_layout.grammar_mask,
		                               std::as_bytes(std::span{grammar})); !ok) { return ok; }
	}

	auto const active_rows = core::narrow<unsigned>(token_ids.size());
	auto const active_mask =
	    active_rows >= 64U ? ~std::uint64_t{0} : (active_rows == 0U ? std::uint64_t{0} : ((std::uint64_t{1} << active_rows) - 1ULL));

	if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.token_ids, control_staging_layout.token_ids,
	                                     std::as_bytes(std::span{token_ids})); !ok) { return ok; }
	if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.row_slots, control_staging_layout.row_slots,
	                                     std::as_bytes(std::span{row_slots})); !ok) { return ok; }
	if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.row_positions, control_staging_layout.row_positions,
	                                     std::as_bytes(std::span{row_positions})); !ok) { return ok; }
	if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.sampling_rules, control_staging_layout.sampling_rules,
	                                     std::as_bytes(std::span{rules})); !ok) { return ok; }
	if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.presence_penalties,
	                                     control_staging_layout.presence_penalties, std::as_bytes(std::span{penalties})); !ok) { return ok; }

	auto mega = qwen4_mega::MegaParams{};
	bind_device(mega.weights, st_base + device_state_layout.mega_weights);
	bind_device(mega.workspace, ws_base);
	bind_device(mega.peer_workspace, peer_ws);
	bind_device(mega.embed_tokens, hw.host_embed_slab.device_address());
	bind_device(mega.ple_staging_host, hw.ple_staging_slab.device_address());
	bind_device(mega.gdn_states, st_base + device_state_layout.gdn_states);
	bind_device(mega.gdn_conv_states, st_base + device_state_layout.gdn_conv_states);
	bind_device(mega.ple_conv_states, st_base + device_state_layout.ple_conv_states);
	bind_device(mega.kv_pool, hw.kv_pool_slabs[idx].address());
	bind_device(mega.idx_k_pool, hw.kv_pool_slabs[idx].address() + hw.kv_layout.idx_pool_offset);
	bind_device(mega.idx_k_tail, st_base + device_state_layout.idx_k_tail);
	bind_device(mega.block_tables, st_base + device_state_layout.block_tables);
	bind_device(mega.token_ids, st_base + device_state_layout.token_ids);
	bind_device(mega.row_slots, st_base + device_state_layout.row_slots);
	bind_device(mega.row_positions, st_base + device_state_layout.row_positions);
	mega.active_row_mask = active_mask;
	mega.active_rows = active_rows;
	bind_device(mega.grammar_mask, masked ? st_base + device_state_layout.grammar_mask : driver::CUdeviceptr{0});
	bind_device(mega.presence_bitsets, any_presence ? st_base + device_state_layout.presence_bitsets : driver::CUdeviceptr{0});
	bind_device(mega.presence_penalties, st_base + device_state_layout.presence_penalties);
	bind_device(mega.sampling_rules, st_base + device_state_layout.sampling_rules);
	mega.ple_weight_scale = hw.ple_weight_scale;
	bind_device(mega.settled_out, hw.settled_out.device_address());
	bind_device(mega.top64_out, card == model::Card::Zero && any_logprobs == json::Logprobs::On ? hw.mega_top64_out.device_address() : driver::CUdeviceptr{0});
	mega.card = card;
	mega.ple_format = hw.ple_format;
	mega.gdn_state_format = model::GdnStateFormat::Fp32;

	auto const bf16_dense = input.profile.dense_format == model::DenseFormat::Bf16;
	auto const mega_ok = [&] -> core::Result<void, driver::DeviceError> {
		if (input.profile.weight_tier == model::WeightTier::TierA_NvFp4) {
			return bf16_dense ? qwen4_mega::launch_mega_step_tier_a_bf16dense_bf16kv(ctx, mega_prog, stream, mega)
			                  : qwen4_mega::launch_mega_step_tier_a_bf16kv(ctx, mega_prog, stream, mega);
		}
		if (input.profile.kv_format == model::KvFormat::Bf16) {
			return bf16_dense ? qwen4_mega::launch_mega_step_tier_b_bf16dense_bf16kv(ctx, mega_prog, stream, mega)
			                  : qwen4_mega::launch_mega_step_tier_b_bf16kv(ctx, mega_prog, stream, mega);
		}
		return bf16_dense ? qwen4_mega::launch_mega_step_tier_b_bf16dense_fp8kv(ctx, mega_prog, stream, mega)
		                  : qwen4_mega::launch_mega_step_tier_b_fp8kv(ctx, mega_prog, stream, mega);
	}();
	if (!mega_ok) {
		return std::unexpected(from_device_error(mega_ok.error()));
	}
	return {};
}

/** Launches `hadal_gdn_replay_commit` concurrently on BOTH cards with exact accepted row masks and waits for both. */
export [[nodiscard]] auto launch_and_wait_gdn_commit(DeviceHardware const& hw, std::uint64_t commit_row_mask,
                                                     unsigned accepted_rows, std::chrono::steady_clock::time_point deadline)
    -> core::Result<void, EngineError> {
	auto const enqueued = both_cards([&](std::size_t idx) -> core::Result<void, EngineError> {
		auto const st_base = hw.state_slabs[idx].address();
		auto commit = qwen4_mega::GdnCommitParams{};
		bind_device(commit.workspace, hw.workspace_slabs[idx].address());
		bind_device(commit.gdn_states, st_base + device_state_layout.gdn_states);
		bind_device(commit.gdn_conv_states, st_base + device_state_layout.gdn_conv_states);
		bind_device(commit.ple_conv_states, st_base + device_state_layout.ple_conv_states);
		bind_device(commit.idx_k_tail, st_base + device_state_layout.idx_k_tail);
		bind_device(commit.row_slots, st_base + device_state_layout.row_slots);
		bind_device(commit.row_positions, st_base + device_state_layout.row_positions);
		commit.active_row_mask = commit_row_mask;
		commit.accepted_rows = accepted_rows;
		commit.state_format = model::GdnStateFormat::Fp32;
		auto const ok = qwen4_mega::launch_gdn_replay_commit(hw.contexts[idx], hw.mega_programs[idx], hw.compute_streams[idx], commit);
		return ok ? core::Result<void, EngineError>{} : std::unexpected(from_device_error(ok.error()));
	});
	if (!enqueued) {
		return enqueued;
	}
	return wait_streams(hw, hw.compute_streams, deadline, "gdn_replay_commit");
}

enum class SnapshotTransferDir : std::uint8_t { SaveToBlocks, LoadFromBlocks };

[[nodiscard]] auto transfer_slot_snapshot_state(DeviceHardware const& hw, std::size_t card_idx, kv::Slot slot,
                                                std::span<kv::BlockIndex const> state_blocks, model::GdnStateFormat gdn_fmt,
                                                SnapshotTransferDir dir) -> core::Result<void, EngineError> {
	auto const idx = core::narrow<std::size_t>(slot.index());
	constexpr auto ring = model::df2_ring_bytes_per_slot();
	auto segments = std::views::concat(slot_history(idx, gdn_fmt), std::views::single(std::pair{device_state_layout.dflash2_rings + idx * ring, ring}));
	auto part = segments.begin();
	auto const& ctx = hw.contexts[card_idx];
	auto const& stream = hw.transfer_streams[card_idx];
	auto const& pool = hw.kv_pool_slabs[card_idx];
	auto const& state = hw.state_slabs[card_idx];
	auto const& lay = hw.kv_layout;
	for (std::size_t const block : state_blocks) {
		auto const slices = std::array{std::pair{block * lay.kv_block_kv_bytes, lay.kv_block_kv_bytes},
		                               std::pair{lay.idx_pool_offset + block * lay.kv_block_idx_bytes, lay.kv_block_idx_bytes}};
		for (auto [offset, space] : slices) {
			while (space > 0 && part != segments.end()) {
				auto& [pos, left] = *part;
				auto const n = std::min(space, left);
				auto const copied = dir == SnapshotTransferDir::SaveToBlocks ? ctx.copy_dtod_vmm(stream, pool, offset, state, pos, n)
				                                                            : ctx.copy_dtod_vmm(stream, state, pos, pool, offset, n);
				if (!copied) { return std::unexpected(from_device_error(copied.error())); }
				offset += n;
				space -= n;
				pos += n;
				left -= n;
				if (left == 0) { ++part; }
			}
		}
	}
	core::invariant(part == segments.end());
	return {};
}

enum class HostBlockDir : std::uint8_t { ParkDtoH, RestoreHtoD };

[[nodiscard]] auto transfer_vmm_block_host(DeviceHardware& hw, std::size_t card_idx, kv::BlockIndex vmm_block,
                                           std::size_t host_offset, HostBlockDir dir) -> core::Result<void, EngineError> {
	auto const& ctx = hw.contexts[card_idx];
	auto const& stream = hw.transfer_streams[card_idx];
	auto const& lay = hw.kv_layout;
	auto const kv_off = std::size_t{vmm_block} * lay.kv_block_kv_bytes;
	auto const idx_off = lay.idx_pool_offset + (std::size_t{vmm_block} * lay.kv_block_idx_bytes);
	auto const r1 = dir == HostBlockDir::ParkDtoH
	                    ? ctx.copy_dtoh_vmm(stream, hw.host_dma_slab, host_offset, hw.kv_pool_slabs[card_idx], kv_off, lay.kv_block_kv_bytes)
	                    : ctx.copy_htod_vmm(stream, hw.kv_pool_slabs[card_idx], kv_off, hw.host_dma_slab, host_offset, lay.kv_block_kv_bytes);
	if (!r1) {
		return std::unexpected(from_device_error(r1.error()));
	}
	auto const r2 =
	    dir == HostBlockDir::ParkDtoH
	        ? ctx.copy_dtoh_vmm(stream, hw.host_dma_slab, host_offset + lay.kv_block_kv_bytes, hw.kv_pool_slabs[card_idx], idx_off,
	                            lay.kv_block_idx_bytes)
	        : ctx.copy_htod_vmm(stream, hw.kv_pool_slabs[card_idx], idx_off, hw.host_dma_slab, host_offset + lay.kv_block_kv_bytes,
	                            lay.kv_block_idx_bytes);
	return r2 ? core::Result<void, EngineError>{} : std::unexpected(from_device_error(r2.error()));
}

/**
 * Production GPU backend dynamically loading `libcuda.so.1` and `libnvidia-ml.so.1` via `driver::load()`.
 * On macOS arm64 where neither vendor library exists, `open_driver()` fails closed with `DriverUnavailable`.
 */
export struct CudaBackend {
	[[nodiscard]] static constexpr auto accepts_geometry(kv::Geometry geometry, model::VramBudget const& budget) -> bool {
		return geometry == kv::geometry_for(budget);
	}

	[[nodiscard]] auto open_driver() const -> core::Result<driver::Driver, driver::DeviceError> {
		return driver::load();
	}

	/** Executes all 7 `kv::Command` variants on BOTH cards via VMM DMA/memset, then orders compute behind transfer streams. */
	[[nodiscard]] auto apply_kv(DeviceHardware& hw, std::span<kv::Command const> ops) const -> core::Result<void, EngineError> {
		if (ops.empty()) {
			return {};
		}
		auto const& lay = hw.kv_layout;
		auto const vec_bytes = model::qsa_head_dim * (lay.kv_format == model::KvFormat::Bf16 ? std::size_t{2} : std::size_t{1});
		auto const layer_kv_bytes = 2 * model::kv_block_tokens * vec_bytes;
		auto const sub_blocks = model::kv_block_tokens / model::idx_compress_ratio;
		auto const idx_sub_bytes = model::idx_head_dim * std::size_t{2};
		auto const layer_idx_bytes = sub_blocks * idx_sub_bytes;

		auto table_cursor = std::size_t{0};
		// Each card owns disjoint bytes and issues every read and reuse on the same ordered transfer stream.
		auto const transfer = [&](auto const& cmd, HostBlockDir direction) -> core::Result<void, EngineError> {
			auto const end = std::size_t{cmd.host_slot} + cmd.state_blocks.size() + cmd.kv_blocks.size();
			core::invariant(end <= lay.host_dma_total_bytes / (model::cards * lay.kv_block_total_bytes));
			return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
				auto block = std::size_t{cmd.host_slot};
				for (auto const indices : {std::span{cmd.state_blocks}, std::span{cmd.kv_blocks}}) {
					for (auto const index : indices) {
						auto const offset = (block * model::cards + c) * lay.kv_block_total_bytes;
						auto const copied = transfer_vmm_block_host(hw, c, index, offset, direction);
						if (!copied) { return copied; }
						++block;
					}
				}
				return {};
			});
		};

		for (auto const& op : ops) {
			auto const applied = core::match(
			    op,
			    [&](kv::ZeroBlock const& cmd) -> core::Result<void, EngineError> {
				    return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					    if (auto const r = hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
					                                                 std::size_t{cmd.block} * lay.kv_block_kv_bytes, 0,
					                                                 lay.kv_block_kv_bytes); !r) {
						    return std::unexpected(from_device_error(r.error()));
					    }
					    auto const r2 = hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
					                                              lay.idx_pool_offset + (std::size_t{cmd.block} * lay.kv_block_idx_bytes),
					                                              0, lay.kv_block_idx_bytes);
					    return r2 ? core::Result<void, EngineError>{} : std::unexpected(from_device_error(r2.error()));
				    });
			    },
			    [&](kv::CopyPrefix const& cmd) -> core::Result<void, EngineError> {
				    auto const pos = std::min<std::size_t>(core::narrow<std::size_t>(cmd.positions), model::kv_block_tokens);
				    auto const copy_kv = pos * vec_bytes;
				    auto const zero_kv = (model::kv_block_tokens - pos) * vec_bytes;
				    auto const done_sub = pos / model::idx_compress_ratio;
				    auto const copy_idx = done_sub * idx_sub_bytes;
				    auto const zero_idx = (sub_blocks - done_sub) * idx_sub_bytes;
				    return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					    auto const& ctx = hw.contexts[c];
					    auto const& stream = hw.transfer_streams[c];
					    for (auto l = std::size_t{0}; l < model::qsa_layers; ++l) {
						    for (auto is_v = std::size_t{0}; is_v < 2; ++is_v) {
							    auto const half_off = is_v * model::kv_block_tokens * vec_bytes;
							    auto const src_off = ((std::size_t{cmd.source} * model::qsa_layers + l) * layer_kv_bytes) + half_off;
							    auto const dst_off = ((std::size_t{cmd.target} * model::qsa_layers + l) * layer_kv_bytes) + half_off;
							    if (copy_kv > 0) {
								    if (auto const r = ctx.copy_dtod_vmm(stream, hw.kv_pool_slabs[c], dst_off, hw.kv_pool_slabs[c], src_off, copy_kv); !r) {
									    return std::unexpected(from_device_error(r.error()));
								    }
							    }
							    if (zero_kv > 0) {
								    if (auto const r = ctx.memset_vmm(stream, hw.kv_pool_slabs[c], dst_off + copy_kv, 0, zero_kv); !r) {
									    return std::unexpected(from_device_error(r.error()));
								    }
							    }
						    }
						    auto const isrc = lay.idx_pool_offset + ((std::size_t{cmd.source} * model::qsa_layers + l) * layer_idx_bytes);
						    auto const idst = lay.idx_pool_offset + ((std::size_t{cmd.target} * model::qsa_layers + l) * layer_idx_bytes);
						    if (copy_idx > 0) {
							    if (auto const r = ctx.copy_dtod_vmm(stream, hw.kv_pool_slabs[c], idst, hw.kv_pool_slabs[c], isrc, copy_idx); !r) {
								    return std::unexpected(from_device_error(r.error()));
							    }
						    }
						    if (zero_idx > 0) {
							    if (auto const r = ctx.memset_vmm(stream, hw.kv_pool_slabs[c], idst + copy_idx, 0, zero_idx); !r) {
								    return std::unexpected(from_device_error(r.error()));
							    }
						    }
					    }
					    return {};
				    });
			    },
			    [&](kv::SetTableEntry const& cmd) -> core::Result<void, EngineError> {
				    if (table_cursor >= max_batched_table_entries) {
					    if (auto const waited = wait_streams(hw, hw.transfer_streams,
					                                         std::chrono::steady_clock::now() + std::chrono::seconds{10}, "kv_table"); !waited) {
						    return waited;
					    }
					    table_cursor = 0;
				    }
				    auto const entry = std::array{cmd.block};
				    auto const table_off = ((core::narrow<std::size_t>(cmd.slot.index()) * model::kv_table_blocks) +
				                            core::narrow<std::size_t>(cmd.entry)) * sizeof(std::uint32_t);
				    auto const stage_off = control_staging_layout.table_entries + (table_cursor * sizeof(std::uint32_t));
				    ++table_cursor;
				    return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					    return stage_and_upload(hw, c, hw.transfer_streams[c], device_state_layout.block_tables + table_off,
					                            stage_off, std::as_bytes(std::span{entry}));
				    });
			    },
			    [&](kv::SaveSnapshot const& cmd) -> core::Result<void, EngineError> {
				    return both_cards([&](std::size_t c) {
					    return transfer_slot_snapshot_state(hw, c, cmd.slot, cmd.state_blocks, cmd.state.gdn_format,
					                                        SnapshotTransferDir::SaveToBlocks);
				    });
			    },
			    [&](kv::LoadSnapshot const& cmd) -> core::Result<void, EngineError> {
				    return both_cards([&](std::size_t c) {
					    return transfer_slot_snapshot_state(hw, c, cmd.slot, cmd.state_blocks, cmd.state.gdn_format,
					                                        SnapshotTransferDir::LoadFromBlocks);
				    });
			    },
			    [&](kv::ParkSnapshot const& cmd) { return transfer(cmd, HostBlockDir::ParkDtoH); },
			    [&](kv::RestoreSnapshot const& cmd) { return transfer(cmd, HostBlockDir::RestoreHtoD); });
			if (!applied) {
				return applied;
			}
		}

		// The CPU must not overwrite table staging while the transfer streams are reading it.
		auto const ordered = both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
			auto event = hw.contexts[c].create_event();
			if (!event) { return std::unexpected(from_device_error(event.error())); }
			if (auto const rec = event->record(hw.transfer_streams[c]); !rec) { return std::unexpected(from_device_error(rec.error())); }
			if (auto const w = hw.compute_streams[c].wait(*event); !w) { return std::unexpected(from_device_error(w.error())); }
			return {};
		});
		if (!ordered) {
			return ordered;
		}
		if (table_cursor > 0) {
			return wait_streams(hw, hw.transfer_streams, std::chrono::steady_clock::now() + std::chrono::seconds{30}, "apply_kv");
		}
		return {};
	}

	[[nodiscard]] auto launch_prefill(DeviceHardware& hw, PrefillStepInput const& input) const -> core::Result<void, EngineError> {
		auto const cards = std::array{PrefillCardView{.hw = hw, .input = input, .idx = 0}, PrefillCardView{.hw = hw, .input = input, .idx = 1}};
		if (auto ok = both_cards([&](std::size_t i) { return cards[i].begin(); }); !ok) { return ok; }
		// A full host launch queue can block behind a kernel waiting for its peer. Enqueue both ends before the next phase.
		for (auto layer = std::uint32_t{0}; layer < model::layers; ++layer) {
			++hw.reduction;
			if (auto ok = both_cards([&](std::size_t i) { return cards[i].attention(layer); }); !ok) { return ok; }
			auto const mixed = both_cards([&](std::size_t i) {
				return cards[i].launch_hc_pre(cards[i].mega_w.moe_hc[layer], qwen4_prefill::HcInjectMode::ComputeInject, {});
			});
			if (!mixed) { return mixed; }
			for (auto off = std::uint32_t{0}; off < cards[0].chunk_tokens; off += core::narrow<std::uint32_t>(qwen4_prefill::moe_max_subchunk_tokens)) {
				++hw.reduction;
				if (auto ok = both_cards([&](std::size_t i) { return cards[i].experts(layer, off); }); !ok) { return ok; }
			}
		}
		if (input.chunk.read == sched::Read::Last) { ++hw.merge; }
		return both_cards([&](std::size_t i) { return cards[i].finish(); });
	}

	[[nodiscard]] auto complete_prefill(DeviceHardware& hw, PrefillStepInput const& input) const
	    -> core::Result<PrefillStepOutput, EngineError> {
		auto const start = std::chrono::steady_clock::now();
		if (auto const waited = wait_streams(hw, hw.compute_streams, input.deadline, "prefill"); !waited) { return std::unexpected(waited.error()); }
		auto sampled = std::optional<tokenizer::Id>{};
		auto scores = std::optional<RowScores>{};
		if (input.chunk.read == sched::Read::Last) {
			auto const slot = core::narrow<std::size_t>(input.chunk.slot.index());
			auto const token = core::try_narrow<tokenizer::Id>(hw.prefill_settled_out.host()[slot]);
			if (!token) { return refuse(EngineFault::RuntimeFailed, "invalid prefill token"); }
			auto const checked = read_row(input, 0, hw.prefill_top64_out.host(), slot, *token);
			sampled = *token;
			if (!checked) { return std::unexpected(checked.error()); }
			scores = *checked;
		}
		auto const elapsed = std::max(std::chrono::nanoseconds{1}, std::chrono::steady_clock::now() - start);
		return PrefillStepOutput{.done = sched::ChunkDone{.sampled = sampled, .took = elapsed}, .scores = scores};
	}

	[[nodiscard]] auto launch_decode(DeviceHardware& hw, model::Card card, DecodeStepInput const& input) const
	    -> core::Result<void, EngineError> {
		return launch_card_decode(hw, card, input);
	}

	[[nodiscard]] auto complete_decode(DeviceHardware& hw, DecodeStepInput const& input) const
	    -> core::Result<DecodeStepOutput, EngineError> {
		auto const start = std::chrono::steady_clock::now();
		if (auto const waited = wait_streams(hw, hw.compute_streams, input.deadline, "decode"); !waited) { return std::unexpected(waited.error()); }
		auto results = std::vector<DecodeRowResult>{};
		results.reserve(input.rows.size());
		auto commit_mask = std::uint64_t{0};
		auto row_cursor = 0UZ;
		for (auto const& row_in : input.rows) {
			auto const slot = core::narrow<std::size_t>(row_in.row.slot.index());
			auto const& settled = hw.settled_out.host()[slot];
			auto const accepted = core::try_narrow<std::size_t>(settled.accepted);
			auto const token = core::try_narrow<tokenizer::Id>(settled.token);
			if (!accepted || *accepted > row_in.proposals.size() || !token) {
				return refuse(EngineFault::RuntimeFailed, std::format("invalid verifier outcome for slot {}", slot));
			}
			auto committed = std::vector<tokenizer::Id>{};
			committed.reserve(*accepted + 1);
			committed.append_range(std::span{row_in.proposals}.first(*accepted));
			auto const omit = !committed.empty() && sched::ends_turn(committed.back());
			if (!omit) { committed.push_back(*token); }
			else if (committed.back() != *token) { return refuse(EngineFault::RuntimeFailed, "accepted stop disagrees with verifier"); }

			auto scores = std::vector<RowScores>{};
			if (row_in.logprobs == json::Logprobs::On) { scores.reserve(committed.size()); }
			for (auto i = 0UZ; i < committed.size(); ++i) {
				if (i + 1 < committed.size() && sched::ends_turn(committed[i])) { return refuse(EngineFault::RuntimeFailed, "tokens after stop"); }
				auto const checked = read_row(row_in, i, hw.mega_top64_out.host(), row_cursor + i, committed[i]);
				if (!checked) { return std::unexpected(checked.error()); }
				if (*checked) { scores.push_back(**checked); }
				commit_mask |= std::uint64_t{1} << (row_cursor + i);
			}

			// The snapshot excludes the final token. An accepted stop occupies that position instead of a bonus.
			auto const committed_rows = committed.size();
			if (input.profile.dflash2 == Dflash2Mode::Included) {
				// The next cycle may reuse every tap row. Save just the accepted prefix into this slot's persistent ring now.
				auto const injected = both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					auto const st = hw.state_slabs[c].address();
					auto df2 = qwen4_draft::Dflash2InjectParams{};
					bind_device(df2.weights, st + device_state_layout.dflash2_weights);
					bind_device(df2.workspace, st + device_state_layout.dflash2_ws);
					bind_device(df2.ring, st + device_state_layout.dflash2_rings + slot * model::df2_ring_bytes_per_slot());
					bind_device(df2.target_taps.mix_hidden, hw.workspace_slabs[c].address() + qwen4_mega::mega_workspace.df2_mix_taps +
					                                        row_cursor * model::hidden * 2);
					df2.target_taps.tap_stride_rows = core::narrow<unsigned>(model::max_verify_rows);
					df2.inject_start_pos = core::narrow<unsigned>(row_in.row.position);
					df2.inject_count = core::narrow<unsigned>(committed_rows);
					auto const ok = qwen4_draft::launch_dflash2_inject(hw.contexts[c], hw.draft_programs[c], hw.compute_streams[c], df2);
					if (!ok) { return std::unexpected(from_device_error(ok.error())); }
					return {};
				});
				if (!injected) { return std::unexpected(injected.error()); }
			}
			row_cursor += 1 + row_in.proposals.size();
			results.push_back({
			    .spec_outcome = {.accepted_drafts = *accepted, .bonus = omit ? spec::BonusToken::OmittedOnStop : spec::BonusToken::Included,
			                     .committed_tokens = std::move(committed)},
			    .scores = std::move(scores),
			});
		}

		// The highest committed bit includes any holes left by shorter acceptances in previous slots.
		if (commit_mask != 0) {
			auto const committed = launch_and_wait_gdn_commit(hw, commit_mask, core::narrow<unsigned>(std::bit_width(commit_mask)), input.deadline);
			if (!committed) { return std::unexpected(committed.error()); }
		}
		auto const elapsed = std::max(std::chrono::nanoseconds{1}, std::chrono::steady_clock::now() - start);
		return DecodeStepOutput{.rows = std::move(results), .took = elapsed};
	}
};

static_assert(DeviceBackend<CudaBackend>, "CudaBackend satisfies DeviceBackend");

}
