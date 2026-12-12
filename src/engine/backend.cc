// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:backend;

import std;
import engine.core;
import engine.driver;
import engine.exec;
import engine.json;
import engine.kv;
import engine.model;
import engine.ple;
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

/** Top-64 sorted `(logit, token_id)` candidates merged across both cards for one lm_head row. */
export using Top64Candidates = std::array<sampling::Candidate, qwen4_mega::lm_head_top_k>;
static_assert(qwen4_mega::lm_head_top_k == qwen4_prefill::lm_head_top_k && qwen4_mega::lm_head_top_k == 64);

[[nodiscard]] auto copy_top64(std::span<sampling::Candidate const> table, std::size_t row) -> Top64Candidates {
	auto out = Top64Candidates{};
	std::ranges::copy(table.subspan(row * qwen4_mega::lm_head_top_k, qwen4_mega::lm_head_top_k), out.begin());
	return out;
}

/** Number of verified PTX 9.3 kernel entries loaded onto each card (`qwen4_mega`: 7, `qwen4_prefill`: 21, `qwen4_draft`: 8). */
export inline constexpr std::size_t verified_kernels_per_card = 7 + 21 + 8;
export inline constexpr int required_cuda_driver_version = 13030;
export inline constexpr std::uint32_t nvlink_links_per_card = 4;

static_assert(verified_kernels_per_card == 36);
static_assert(qwen4_prefill::prefill_workspace.pov_half_a_local.offset + qwen4_prefill::prefill_workspace.pov_half_a_local.bytes ==
                  qwen4_prefill::prefill_workspace.pov_half_b_local.offset &&
              qwen4_prefill::prefill_workspace.pov_half_a_peer_rx.offset + qwen4_prefill::prefill_workspace.pov_half_a_peer_rx.bytes ==
                  qwen4_prefill::prefill_workspace.pov_half_b_peer_rx.offset,
              "POV half-chunk local/peer buffers must be contiguous for full-chunk HC/MoE NVLink4 reductions");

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
	auto bump = LayoutBump{};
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
	l.table_entries = bump.reserve(max_batched_table_entries * 2 * u32);
	l.bytes_per_card = bump.total();
	return l;
}

export inline constexpr ControlStagingLayout control_staging_layout = make_control_staging_layout();

/** Geometry of `kv_pool_slabs[c]` (KV + Indexer K) and `host_dma_slab` (parked snapshots + host KV pool). */
export struct KvPoolLayout {
	model::KvFormat kv_format;
	std::size_t pool_blocks;
	std::size_t block_tokens;
	std::size_t kv_block_kv_bytes;
	std::size_t kv_block_idx_bytes;
	std::size_t kv_block_total_bytes;
	std::size_t idx_pool_offset;
	std::size_t host_slot_capacity;
	std::size_t host_snapshot_blocks;
	std::size_t host_state_slot_stride;
	std::size_t host_kv_pool_offset;
	std::size_t host_kv_pool_blocks;
	std::size_t host_dma_total_bytes;
};

export [[nodiscard]] constexpr auto make_kv_pool_layout(model::KvFormat kv_format, std::size_t pool_blocks,
                                                        std::size_t block_tokens, std::size_t host_slot_capacity,
                                                        std::size_t host_snapshot_blocks, std::size_t host_kv_pool_blocks)
    -> KvPoolLayout {
	auto const kv_b = model::kv_block_tokens * model::kv_bytes_per_token_per_card(kv_format);
	auto const idx_b = model::kv_block_tokens * model::indexer_k_bytes_per_token_per_card();
	auto const tot_b = kv_b + idx_b;
	auto const state_stride = host_snapshot_blocks * tot_b;
	auto const kv_pool_off = model::cards * host_slot_capacity * state_stride;
	auto const host_total = kv_pool_off + (model::cards * host_kv_pool_blocks * tot_b);
	return KvPoolLayout{
	    .kv_format = kv_format,
	    .pool_blocks = pool_blocks,
	    .block_tokens = block_tokens,
	    .kv_block_kv_bytes = kv_b,
	    .kv_block_idx_bytes = idx_b,
	    .kv_block_total_bytes = tot_b,
	    .idx_pool_offset = pool_blocks * kv_b,
	    .host_slot_capacity = host_slot_capacity,
	    .host_snapshot_blocks = host_snapshot_blocks,
	    .host_state_slot_stride = state_stride,
	    .host_kv_pool_offset = kv_pool_off,
	    .host_kv_pool_blocks = host_kv_pool_blocks,
	    .host_dma_total_bytes = host_total,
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
	driver::MappedArray<std::uint64_t, 1> ple_ready_flag;
	driver::MappedArray<std::uint64_t, 1> completion_flag;
	driver::MappedArray<SettledSlot, model::slots> settled_out;
	driver::MappedArray<int, model::slots> prefill_settled_out;
	driver::MappedArray<int, model::max_verify_rows> draft_tokens_readback;
	driver::MappedArray<sampling::Candidate, model::max_verify_rows * qwen4_mega::lm_head_top_k> mega_top64_out;
	driver::MappedArray<sampling::Candidate, model::slots * qwen4_prefill::lm_head_top_k> prefill_top64_out;
	std::array<CardWeightTables, model::cards> weight_tables;
	KvPoolLayout kv_layout;
	std::vector<std::uint32_t> host_kv_free_list;
	std::vector<std::vector<std::uint32_t>> parked_host_kv_blocks;
	qwen4_mega::PleStorageFormat ple_format;
	float ple_weight_scale;
	std::uint32_t nvlink_gen;
};

/** Whether a slot's current step runs on the 0-cost unconstrained fast path or under a grammar mask. */
export enum class StepConstraint : std::uint8_t {
	Unconstrained,
	Constrained,
};

/** Owning descriptor of one prefill chunk handed to a `DeviceBackend`. */
export struct PrefillStepInput {
	ExpectedProfile profile;
	sched::Chunk chunk;
	sampling::Rule sampling_rule;
	sampling::ReplyMode reply_mode;
	double presence_penalty;
	StepConstraint constraint;
	std::vector<std::uint32_t> presence_bitset;
	std::array<std::vector<std::uint32_t>, model::cards> grammar_masks;
	std::size_t ple_staging_offset;
	std::optional<tokenizer::Id> forced_first_token;
	std::uint64_t step_epoch;
	std::chrono::steady_clock::time_point deadline;
	json::Logprobs logprobs = json::Logprobs::Off;
};

/** Outcome of one prefill chunk returned by a `DeviceBackend`. */
export struct PrefillStepOutput { sched::ChunkDone done; std::optional<Top64Candidates> top64 = std::nullopt; };

/** Owning per-row descriptor inside one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeRowInput {
	sched::Row row;
	spec::PlannedStep planned_spec;
	sampling::Rule sampling_rule;
	sampling::ReplyMode reply_mode;
	double presence_penalty;
	StepConstraint constraint;
	std::array<std::vector<std::uint32_t>, model::cards> presence_bitsets;
	std::array<std::vector<std::uint32_t>, model::cards> grammar_masks;
	std::vector<tokenizer::Id> allowed_sample_hint;
	json::Logprobs logprobs = json::Logprobs::Off;
};

/** Owning descriptor of one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeStepInput {
	ExpectedProfile profile;
	sched::Batch batch;
	std::vector<DecodeRowInput> rows;
	std::size_t ple_staging_offset;
	std::uint64_t step_epoch;
	std::chrono::steady_clock::time_point deadline;
};

/** Per-row outcome returned by a `DeviceBackend` for one decode/verify cycle. */
export struct DecodeRowResult {
	sched::Accepted accepted;
	spec::VerifiedOutcome spec_outcome;
	std::vector<Top64Candidates> top64;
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
	{ backend.launch_prefill(hw, card, prefill_in) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.complete_prefill(hw, prefill_in) } -> std::same_as<core::Result<PrefillStepOutput, EngineError>>;
	{ backend.launch_decode(hw, card, decode_in) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.complete_decode(hw, decode_in) } -> std::same_as<core::Result<DecodeStepOutput, EngineError>>;
};

/** Lightweight per-card `engine.exec` scheduler dispatching non-blocking card submission work on the owner thread. */
export class CardScheduler {
public:
	using scheduler_concept = exec::scheduler_t;

	explicit constexpr CardScheduler(model::Card card) noexcept : card_{card} {}

	struct Sender {
		using sender_concept = exec::sender_t;
		using completion_signatures = exec::completion_signatures<exec::set_value_t()>;

		model::Card card;

		template<class Receiver>
		struct Operation {
			Receiver receiver;

			auto start() & noexcept -> void { exec::set_value(std::move(receiver)); }
		};

		template<class Receiver>
		[[nodiscard]] auto connect(Receiver receiver) const noexcept -> Operation<Receiver> {
			return Operation<Receiver>{.receiver = std::move(receiver)};
		}
	};

	[[nodiscard]] auto schedule() const noexcept -> Sender { return Sender{.card = card_}; }
	[[nodiscard]] constexpr auto card() const noexcept -> model::Card { return card_; }
	[[nodiscard]] constexpr auto operator==(CardScheduler const&) const noexcept -> bool = default;

private:
	model::Card card_;
};

static_assert(exec::scheduler<CardScheduler>, "CardScheduler satisfies engine::exec::scheduler");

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

/** Non-blocking full 40-layer prefill launch on `card`; caller enqueues both cards before waiting in `complete_prefill`. */
export [[nodiscard]] auto launch_card_prefill(DeviceHardware& hw, model::Card card, PrefillStepInput const& input)
    -> core::Result<void, EngineError> {
	auto const idx = std::size_t{std::to_underlying(card)};
	auto const peer_idx = idx == 0 ? std::size_t{1} : std::size_t{0};
	auto const& ctx = hw.contexts[idx];
	auto const& stream = hw.compute_streams[idx];
	auto const& prog = hw.prefill_programs[idx];
	auto const& mega_w = hw.weight_tables[idx].mega;
	auto const ws_base = hw.workspace_slabs[idx].address();
	auto const peer_ws = hw.workspace_slabs[peer_idx].address();
	auto const st_base = hw.state_slabs[idx].address();
	auto const kv_base = hw.kv_pool_slabs[idx].address();
	constexpr auto& pws = qwen4_prefill::prefill_workspace;

	auto const chunk_tokens = core::narrow<std::uint32_t>(input.chunk.tokens.size());
	auto const pos0 = core::narrow<std::uint32_t>(input.chunk.from);
	auto const prompt_len = pos0 + chunk_tokens;
	auto const slot = core::narrow<std::uint32_t>(input.chunk.slot.index());
	auto const mode = chunk_tokens >= qwen4_prefill::d3_min_prompt_tokens ? qwen4_prefill::PrefillMode::D3AlternatingChunk
	                                                                      : qwen4_prefill::PrefillMode::Tp2PipelinedPov;

	// Upload prompt chunk token IDs (and optional final-token masks) into this card's state slab.
	auto const tok_u32 = std::vector<std::uint32_t>(input.chunk.tokens.begin(), input.chunk.tokens.end());
	if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.token_ids, control_staging_layout.token_ids,
	                                     std::as_bytes(std::span{tok_u32}));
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

	auto nvlink_gen = core::narrow<std::uint32_t>((input.step_epoch & 0x00ff'ffffULL) << 8U);
	auto const next_gen = [&] { return ++nvlink_gen; };

	enum class GemmPrecision : std::uint8_t { DenseProfile, ForcedBf16 };
	enum class TapCapture : std::uint8_t { Skip, Capture };

	auto const launch_gemm = [&](qwen4_prefill::GemmOp op, std::uint32_t m_tokens, driver::CUdeviceptr w_addr,
	                             driver::CUdeviceptr s_addr, driver::CUdeviceptr act_addr, driver::CUdeviceptr out_addr,
	                             GemmPrecision precision) -> core::Result<void, EngineError> {
		auto p = qwen4_prefill::PrefillParams{};
		p.chunk_tokens = m_tokens;
		p.pos0 = pos0;
		p.handoff_epoch = input.step_epoch;
		p.card = card;
		p.mode = mode;
		p.gemm_op = op;
		p.epilogue = qwen4_prefill::EpilogueKind::Plain;
		p.residual_slot = qwen4_prefill::ResidualSlot::BufferA;
		p.pov_half = qwen4_prefill::PovHalf::FullChunk;
		bind_device(p.weights, w_addr);
		bind_device(p.activations, act_addr);
		bind_device(p.residual_a, ws_base + pws.residual_a.offset);
		bind_device(p.residual_b, ws_base + pws.residual_b.offset);
		bind_device(p.output, out_addr);
		auto const use_bf16 = precision == GemmPrecision::ForcedBf16 || input.profile.dense_format == model::DenseFormat::Bf16;
		bind_device(p.epilogue_scales, use_bf16 ? driver::CUdeviceptr{0} : s_addr);
		auto const launched =
		    use_bf16 ? qwen4_prefill::launch_gemm_bf16(ctx, prog, stream, p)
		             : qwen4_prefill::launch_gemm_int8(ctx, prog, stream, p);
		return launched ? core::Result<void, EngineError>{} : std::unexpected(from_device_error(launched.error()));
	};

	auto const launch_hc_pre = [&](qwen4_mega::HcWeights const& hc, std::uint32_t layer_idx,
	                               qwen4_prefill::HcInjectMode inject_mode, TapCapture capture_tap) -> core::Result<void, EngineError> {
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
		for (auto lane_c = std::uint32_t{0}; lane_c < model::hc_count; ++lane_c) {
			auto const w_addr = device_address_of(hc.w_up) + (std::uint64_t{lane_c} * w_lane_bytes);
			auto const s_addr = device_address_of(hc.w_up_scales) != 0
			                        ? device_address_of(hc.w_up_scales) + (std::uint64_t{lane_c} * s_lane_bytes)
			                        : driver::CUdeviceptr{0};
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::HcUpLane, chunk_tokens, w_addr, s_addr,
			                                ws_base + pws.hc_z_scratch.offset, ws_base + pws.hc_up_lane_scratch.offset,
			                                GemmPrecision::DenseProfile);
			    !ok) {
				return ok;
			}
			auto acc = qwen4_prefill::PrefillHcLaneParams{};
			acc.chunk_tokens = chunk_tokens;
			acc.pos0 = pos0;
			acc.prompt_len = prompt_len;
			acc.layer_idx = layer_idx;
			acc.lane_c = lane_c;
			bind_device(acc.hc_norm, ws_base + pws.hc_norm_scratch.offset);
			bind_device(acc.hc_up_lane, ws_base + pws.hc_up_lane_scratch.offset);
			bind_device(acc.sub_in_f32, ws_base + pws.hc_sub_in_f32.offset);
			bind_device(acc.sub_in_bf16, ws_base + pws.residual_a.offset);
			bind_device(acc.df2_tap_out, capture_tap == TapCapture::Capture ? ws_base + pws.df2_prompt_taps.offset : driver::CUdeviceptr{0});
			if (auto const ok = qwen4_prefill::launch_hc_accum_lane(ctx, prog, stream, acc); !ok) {
				return std::unexpected(from_device_error(ok.error()));
			}
		}
		return {};
	};

	auto embed = qwen4_prefill::PrefillEmbedParams{};
	embed.chunk_tokens = chunk_tokens;
	bind_device(embed.embed_tokens, hw.host_embed_slab.device_address());
	bind_device(embed.token_ids, st_base + device_state_layout.token_ids);
	bind_device(embed.hc_streams, ws_base + pws.hc_streams.offset);
	if (auto const ok = qwen4_prefill::launch_embed_hc_init(ctx, prog, stream, embed); !ok) {
		return std::unexpected(from_device_error(ok.error()));
	}

	for (auto layer = std::uint32_t{0}; layer < model::layers; ++layer) {
		if (layer == model::ple_layer_idx) {
			auto ple = qwen4_prefill::PrefillPleParams{};
			ple.chunk_tokens = chunk_tokens;
			ple.slot = slot;
			ple.ple_weight_scale = hw.ple_weight_scale;
			ple.ple_format = hw.ple_format;
			bind_device(ple.ple_staging_host, hw.ple_staging_slab.device_address() + input.ple_staging_offset);
			bind_device(ple.ple_staging_bf16, ws_base + pws.residual_a.offset);
			bind_device(ple.ple_k_and_conv_in, ws_base + pws.hc_norm_scratch.offset);
			bind_device(ple.ple_v, ws_base + pws.residual_b.offset);
			bind_device(ple.ple_sig_g, ws_base + pws.ple_sig_g.offset);
			bind_device(ple.k_norm, device_address_of(mega_w.ple.k_norm));
			bind_device(ple.q_norm, device_address_of(mega_w.ple.q_norm));
			bind_device(ple.conv_norm, device_address_of(mega_w.ple.conv_norm));
			bind_device(ple.conv_weight, device_address_of(mega_w.ple.conv_weight));
			bind_device(ple.ple_conv_states, st_base + device_state_layout.ple_conv_states);
			bind_device(ple.hc_streams, ws_base + pws.hc_streams.offset);
			if (auto const ok = qwen4_prefill::launch_ple_unpack(ctx, prog, stream, ple); !ok) { return std::unexpected(from_device_error(ok.error())); }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::PleKey, chunk_tokens, device_address_of(mega_w.ple.w_key), 0,
			                                ws_base + pws.residual_a.offset, ws_base + pws.hc_norm_scratch.offset, GemmPrecision::ForcedBf16); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::PleVal, chunk_tokens, device_address_of(mega_w.ple.w_val), 0,
			                                ws_base + pws.residual_a.offset, ws_base + pws.residual_b.offset, GemmPrecision::ForcedBf16); !ok) { return ok; }
			if (auto const ok = qwen4_prefill::launch_ple_gate_norm(ctx, prog, stream, ple); !ok) { return std::unexpected(from_device_error(ok.error())); }
			if (auto const ok = qwen4_prefill::launch_ple_conv(ctx, prog, stream, ple); !ok) { return std::unexpected(from_device_error(ok.error())); }
		}

		auto const tap_capture = input.profile.dflash2 == Dflash2Mode::Included && model::df2_tap_slot(layer) >= 0
		                             ? TapCapture::Capture
		                             : TapCapture::Skip;
		if (auto const ok = launch_hc_pre(mega_w.attn_hc[layer], layer, qwen4_prefill::HcInjectMode::ComputeInject, tap_capture); !ok) {
			return ok;
		}

		if (model::is_gdn_layer(core::narrow<int>(layer))) {
			auto const gdn_idx = model::gdn_layer_index(layer);
			auto const& g = mega_w.gdn[gdn_idx];
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::GdnQkv, chunk_tokens, device_address_of(g.qkv_proj),
			                                device_address_of(g.qkv_scales), ws_base + pws.residual_a.offset,
			                                ws_base + pws.proj_scratch.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::GdnZ, chunk_tokens, device_address_of(g.z_proj),
			                                device_address_of(g.z_scales), ws_base + pws.residual_a.offset,
			                                ws_base + pws.wy_w_scratch.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			auto ab = qwen4_prefill::PrefillGdnAbParams{};
			ab.chunk_tokens = chunk_tokens;
			bind_device(ab.sub_in, ws_base + pws.residual_a.offset);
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
			wy.pos0 = pos0;
			wy.layer_idx = layer;
			wy.handoff_epoch = input.step_epoch;
			wy.card = card;
			wy.mode = mode;
			bind_device(wy.qkv, ws_base + pws.proj_scratch.offset);
			bind_device(wy.z, ws_base + pws.wy_w_scratch.offset);
			bind_device(wy.a, ws_base + pws.gdn_a_buf.offset);
			bind_device(wy.b, ws_base + pws.gdn_b_buf.offset);
			bind_device(wy.conv_weight, device_address_of(g.conv_weight));
			bind_device(wy.conv_state, st_base + device_state_layout.gdn_conv_states + conv_slot_off);
			bind_device(wy.a_log, device_address_of(g.a_log));
			bind_device(wy.dt_bias, device_address_of(g.dt_bias));
			bind_device(wy.norm_weight, device_address_of(g.out_norm));
			bind_device(wy.recurrent_state, st_base + device_state_layout.gdn_states + gdn_slot_off);
			bind_device(wy.wy_t_workspace, ws_base + pws.wy_t_matrices.offset);
			bind_device(wy.out, ws_base + pws.wy_u_scratch.offset);
			if (auto const ok = qwen4_prefill::launch_gdn_wy(ctx, prog, stream, wy); !ok) { return std::unexpected(from_device_error(ok.error())); }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::AttnOut, chunk_tokens, device_address_of(g.out_proj),
			                                device_address_of(g.out_scales), ws_base + pws.wy_u_scratch.offset,
			                                ws_base + pws.pov_half_a_local.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
		} else {
			auto const qsa_idx = model::qsa_layer_index(layer);
			auto const& q = mega_w.qsa[qsa_idx];
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaQGate, chunk_tokens, device_address_of(q.q_gate_proj),
			                                device_address_of(q.q_gate_scales), ws_base + pws.residual_a.offset,
			                                ws_base + pws.proj_scratch.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaK, chunk_tokens, device_address_of(q.k_proj),
			                                device_address_of(q.k_scales), ws_base + pws.residual_a.offset,
			                                ws_base + pws.qsa_k_buf.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaV, chunk_tokens, device_address_of(q.v_proj),
			                                device_address_of(q.v_scales), ws_base + pws.residual_a.offset,
			                                ws_base + pws.qsa_v_buf.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::QsaIdxQk, chunk_tokens, device_address_of(q.idx_qk_proj), 0,
			                                ws_base + pws.residual_a.offset, ws_base + pws.qsa_idx_qk_buf.offset,
			                                GemmPrecision::ForcedBf16); !ok) { return ok; }
			if (auto const cleared = ctx.memset_vmm(stream, hw.workspace_slabs[idx], pws.phase_sync_counter.offset, 0, sizeof(std::uint32_t));
			    !cleared) {
				return std::unexpected(from_device_error(cleared.error()));
			}
			auto fa2 = qwen4_prefill::QsaFa2Params{};
			fa2.chunk_tokens = chunk_tokens;
			fa2.pos0 = pos0;
			fa2.prompt_len = prompt_len;
			fa2.kv_len = prompt_len;
			fa2.layer_idx = layer;
			fa2.qsa_layer = core::narrow<std::uint32_t>(qsa_idx);
			fa2.slot = slot;
			fa2.handoff_epoch = input.step_epoch;
			fa2.card = card;
			fa2.mode = mode;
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
			bind_device(fa2.out, ws_base + pws.wy_w_scratch.offset);
			auto const qsa_ok = input.profile.kv_format == model::KvFormat::Bf16
			                        ? qwen4_prefill::launch_qsa_fa2_bf16kv(ctx, prog, stream, fa2)
			                        : qwen4_prefill::launch_qsa_fa2_fp8kv(ctx, prog, stream, fa2);
			if (!qsa_ok) { return std::unexpected(from_device_error(qsa_ok.error())); }
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::AttnOut, chunk_tokens, device_address_of(q.o_proj),
			                                device_address_of(q.o_scales), ws_base + pws.wy_w_scratch.offset,
			                                ws_base + pws.pov_half_a_local.offset, GemmPrecision::DenseProfile); !ok) { return ok; }
		}

		auto attn_inj = qwen4_prefill::PrefillHcInjectParams{};
		attn_inj.chunk_tokens = chunk_tokens;
		attn_inj.tok_offset = 0;
		attn_inj.nvlink_generation = next_gen();
		attn_inj.use_nvlink_reduce = 1;
		bind_device(attn_inj.local_sub_out, ws_base + pws.pov_half_a_local.offset);
		bind_device(attn_inj.peer_sub_out_dst, peer_ws + pws.pov_half_a_peer_rx.offset);
		bind_device(attn_inj.local_peer_rx, ws_base + pws.pov_half_a_peer_rx.offset);
		bind_device(attn_inj.peer_flags, peer_ws + pws.pov_sentinels.offset);
		bind_device(attn_inj.local_flags, ws_base + pws.pov_sentinels.offset);
		bind_device(attn_inj.hc_inj, ws_base + pws.hc_inj.offset);
		bind_device(attn_inj.hc_streams, ws_base + pws.hc_streams.offset);
		if (auto const ok = qwen4_prefill::launch_hc_post_inject(ctx, prog, stream, attn_inj); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}

		if (auto const ok = launch_hc_pre(mega_w.moe_hc[layer], layer, qwen4_prefill::HcInjectMode::ComputeInject, TapCapture::Skip); !ok) {
			return ok;
		}
		auto const& m = mega_w.moe[layer];
		for (auto sub_off = std::uint32_t{0}; sub_off < chunk_tokens; sub_off += core::narrow<std::uint32_t>(qwen4_prefill::moe_max_subchunk_tokens)) {
			auto const sub_n = std::min<std::uint32_t>(core::narrow<std::uint32_t>(qwen4_prefill::moe_max_subchunk_tokens), chunk_tokens - sub_off);
			auto const sub_in = ws_base + pws.residual_a.offset + (std::uint64_t{sub_off} * model::hidden * 2ULL);
			if (auto const ok = launch_gemm(qwen4_prefill::GemmOp::Router, sub_n, device_address_of(m.router_weight), 0, sub_in,
			                                ws_base + pws.moe_router_logits.offset, GemmPrecision::ForcedBf16); !ok) { return ok; }
			auto route = qwen4_prefill::PrefillMoeRouteParams{};
			route.sub_tokens = sub_n;
			bind_device(route.router_logits, ws_base + pws.moe_router_logits.offset);
			bind_device(route.top8_ids, ws_base + pws.moe_top8_ids.offset);
			bind_device(route.top8_weights, ws_base + pws.moe_top8_weights.offset);
			bind_device(route.csr_offsets, ws_base + pws.moe_csr_offsets.offset);
			bind_device(route.csr_tile_prefix, ws_base + pws.moe_csr_tile_prefix.offset);
			bind_device(route.csr_tokens, ws_base + pws.moe_csr_tokens.offset);
			bind_device(route.csr_slots, ws_base + pws.moe_csr_slots.offset);
			bind_device(route.csr_weights, ws_base + pws.moe_csr_weights.offset);
			if (auto const ok = qwen4_prefill::launch_moe_route_csr(ctx, prog, stream, route); !ok) { return std::unexpected(from_device_error(ok.error())); }

			auto const launch_grouped = [&](qwen4_prefill::MoeProjKind kind, driver::CUdeviceptr w, driver::CUdeviceptr s,
			                                driver::CUdeviceptr s2, driver::CUdeviceptr act, driver::CUdeviceptr out) -> core::Result<void, EngineError> {
				auto gp = qwen4_prefill::PrefillMoeGroupedParams{};
				gp.sub_tokens = sub_n;
				gp.proj = kind;
				bind_device(gp.csr_offsets, ws_base + pws.moe_csr_offsets.offset);
				bind_device(gp.csr_tile_prefix, ws_base + pws.moe_csr_tile_prefix.offset);
				bind_device(gp.csr_tokens, ws_base + pws.moe_csr_tokens.offset);
				bind_device(gp.csr_slots, ws_base + pws.moe_csr_slots.offset);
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
			comb.nvlink_generation = next_gen();
			comb.use_nvlink_reduce = 1;
			bind_device(comb.sub_in, sub_in);
			bind_device(comb.shared_gate_vec, device_address_of(m.shared_gate_vec));
			bind_device(comb.shared_out, ws_base + pws.moe_shared_out.offset);
			bind_device(comb.slot_out, ws_base + pws.moe_slot_out.offset);
			bind_device(comb.top8_weights, ws_base + pws.moe_top8_weights.offset);
			bind_device(comb.local_out, ws_base + pws.pov_half_a_local.offset);
			bind_device(comb.peer_out_dst, peer_ws + pws.pov_half_a_peer_rx.offset);
			bind_device(comb.local_peer_rx, ws_base + pws.pov_half_a_peer_rx.offset);
			bind_device(comb.peer_flags, peer_ws + pws.pov_sentinels.offset);
			bind_device(comb.local_flags, ws_base + pws.pov_sentinels.offset);
			bind_device(comb.hc_inj, ws_base + pws.hc_inj.offset);
			bind_device(comb.hc_streams, ws_base + pws.hc_streams.offset);
			if (auto const ok = qwen4_prefill::launch_moe_combine(ctx, prog, stream, comb); !ok) { return std::unexpected(from_device_error(ok.error())); }
		}
	}

	if (mode == qwen4_prefill::PrefillMode::D3AlternatingChunk) {
		auto d3 = qwen4_prefill::D3HandoffParams{};
		d3.chunk_tokens = chunk_tokens;
		d3.pos0 = pos0;
		d3.handoff_epoch = input.step_epoch;
		d3.card = card;
		d3.mode = mode;
		d3.phase = qwen4_prefill::D3Phase::ExchangeBoth;
		d3.kv_format = input.profile.kv_format;
		bind_device(d3.peer_epoch_flags, peer_ws + pws.d3_epoch_flags.offset);
		bind_device(d3.local_epoch_flags, ws_base + pws.d3_epoch_flags.offset);
		if (auto const ok = qwen4_prefill::launch_d3_handoff(ctx, prog, stream, d3); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
	}

	if (input.profile.dflash2 == Dflash2Mode::Included && hw.weight_tables[idx].dflash2) {
		auto const inject_n = std::min<std::uint32_t>(chunk_tokens, core::narrow<std::uint32_t>(model::df2_window));
		auto df2 = qwen4_draft::Dflash2Params{};
		bind_device(df2.weights, st_base + device_state_layout.dflash2_weights);
		bind_device(df2.workspace, st_base + device_state_layout.dflash2_ws);
		bind_device(df2.peer_workspace, hw.state_slabs[peer_idx].address() + device_state_layout.dflash2_ws);
		bind_device(df2.target_taps.mix_hidden, ws_base + pws.df2_prompt_taps.offset);
		df2.target_taps.tap_stride_rows = core::narrow<unsigned>(model::df2_window);
		bind_device(df2.peer_sentinel, hw.state_slabs[peer_idx].address() + device_state_layout.draft_sentinels);
		bind_device(df2.local_sentinel, st_base + device_state_layout.draft_sentinels);
		df2.epoch_base = input.step_epoch;
		df2.ring_write_pos = pos0 % core::narrow<std::uint32_t>(model::df2_window);
		df2.ring_len = std::min<std::uint32_t>(prompt_len, core::narrow<std::uint32_t>(model::df2_window));
		df2.inject_count = inject_n;
		df2.inject_start_pos = prompt_len - inject_n;
		df2.nvlink_generation = next_gen();
		df2.card = card;
		df2.sampling_mode = qwen4_draft::DraftSamplingMode::Greedy;
		if (auto const ok = qwen4_draft::launch_dflash2_inject(ctx, hw.draft_programs[idx], stream, df2); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
	}

	if (input.chunk.read == sched::Read::Last) {
		if (auto const ok = launch_hc_pre(mega_w.final_hc, core::narrow<std::uint32_t>(model::layers),
		                                  qwen4_prefill::HcInjectMode::SkipInject, TapCapture::Skip); !ok) {
			return ok;
		}
		if (auto const cleared = ctx.memset_vmm(stream, hw.workspace_slabs[idx], pws.phase_sync_counter.offset, 0, sizeof(std::uint32_t));
		    !cleared) {
			return std::unexpected(from_device_error(cleared.error()));
		}
		auto lm = qwen4_prefill::PrefillLmHeadParams{};
		bind_device(lm.h_final, ws_base + pws.residual_a.offset + (std::uint64_t{chunk_tokens - 1U} * model::hidden * 2ULL));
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
		lm.vocab_row_offset = card == model::Card::One ? core::narrow<std::uint32_t>(model::vocab_per_card) : 0U;
		lm.slot = slot;
		lm.position = prompt_len - 1U;
		lm.nvlink_generation = next_gen();
		lm.use_nvlink_merge = 1;
		bind_device(lm.phase_sync_counter, ws_base + pws.phase_sync_counter.offset);
		bind_device(lm.row_approx, ws_base + pws.lm_head_approx.offset);
		bind_device(lm.row_upper, ws_base + pws.lm_head_upper.offset);
		bind_device(lm.cta_top64, ws_base + pws.lm_head_cta_top64.offset);
		bind_device(lm.local_top64, ws_base + pws.lm_head_local_top64.offset);
		bind_device(lm.peer_top64_dst, peer_ws + pws.lm_head_peer_top64.offset);
		bind_device(lm.local_peer_top64, ws_base + pws.lm_head_peer_top64.offset);
		bind_device(lm.peer_top64_flag, peer_ws + pws.lm_head_peer_flag.offset);
		bind_device(lm.local_top64_flag, ws_base + pws.lm_head_peer_flag.offset);
		bind_device(lm.merged_top64, ws_base + pws.lm_head_merged_top64.offset);
		lm.rule = input.sampling_rule;
		bind_device(lm.settled_out, hw.prefill_settled_out.device_address());
		bind_device(lm.top64_out, card == model::Card::Zero && input.logprobs == json::Logprobs::On ? hw.prefill_top64_out.device_address() : driver::CUdeviceptr{0});
		if (auto const ok = qwen4_prefill::launch_lm_head_last(ctx, prog, stream, lm); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
	}
	return {};
}

/** Non-blocking persistent decode + drafter launch on `card`; both cards enqueue before waiting in `complete_decode`. */
export [[nodiscard]] auto launch_card_decode(DeviceHardware& hw, model::Card card, DecodeStepInput const& input)
    -> core::Result<void, EngineError> {
	auto const idx = std::size_t{std::to_underlying(card)};
	auto const peer_idx = idx == 0 ? std::size_t{1} : std::size_t{0};
	auto const& ctx = hw.contexts[idx];
	auto const& stream = hw.compute_streams[idx];
	auto const& mega_prog = hw.mega_programs[idx];
	auto const& draft_prog = hw.draft_programs[idx];
	auto const st_base = hw.state_slabs[idx].address();
	auto const peer_st = hw.state_slabs[peer_idx].address();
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
	auto any_constrained = false;
	auto any_presence = false;
	auto any_logprobs = json::Logprobs::Off;
	auto needs_df2 = false;
	auto needs_df2_inject = false;
	auto df2_inject_tokens = std::uint32_t{0};
	auto df2_k = std::uint32_t{0};
	auto df2_anchor_tok = std::uint32_t{0};
	auto df2_anchor_pos = std::uint32_t{0};
	auto needs_mtp = false;
	auto mtp_k = std::uint32_t{0};
	auto mtp_slot = std::uint32_t{0};
	auto mtp_start_tok = std::uint32_t{0};
	auto mtp_start_pos = std::uint32_t{0};

	for (auto const& r : input.rows) {
		auto const slot = core::narrow<std::size_t>(r.row.slot.index());
		if (r.logprobs == json::Logprobs::On) { any_logprobs = json::Logprobs::On; }
		rules[slot] = r.sampling_rule;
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

		auto const row_begin = token_ids.size();
		auto const drafted = spec::draft_count(r.planned_spec.plan);
		auto const rows_for_slot = std::min<std::size_t>(1 + drafted, model::max_verify_rows - row_begin);
		auto const push_row = [&](std::uint32_t tok, std::size_t offset) {
			token_ids.push_back(tok);
			row_slots.push_back(core::narrow<std::uint32_t>(slot));
			row_positions.push_back(core::narrow<std::uint32_t>(r.row.position + offset));
		};
		push_row(r.row.token, 0);
		if (auto const jump = core::alternative<spec::JumpForwardPlan>(r.planned_spec.plan)) {
			for (auto i = std::size_t{0}; i + 1 < rows_for_slot && i < jump->tokens.size(); ++i) { push_row(jump->tokens[i], i + 1); }
		} else if (auto const wide = core::alternative<spec::SuffixWidePlan>(r.planned_spec.plan)) {
			for (auto i = std::size_t{0}; i + 1 < rows_for_slot && i < wide->tokens.size(); ++i) { push_row(wide->tokens[i], i + 1); }
		} else {
			// GPU drafter (DFlash2/MTP) writes draft tokens directly into `token_ids[1..draft_k]` before megakernel reads them.
			for (auto i = std::size_t{1}; i < rows_for_slot; ++i) { push_row(0U, i); }
		}

		if (r.constraint == StepConstraint::Constrained && !r.grammar_masks[idx].empty()) {
			any_constrained = true;
			for (auto row_i = row_begin; row_i < token_ids.size(); ++row_i) {
				auto const off = row_i * presence_card_words * sizeof(std::uint32_t);
				if (auto const ok = stage_and_upload(hw, idx, stream, device_state_layout.grammar_mask + off,
				                                     control_staging_layout.grammar_mask + off,
				                                     std::as_bytes(std::span{r.grammar_masks[idx]})); !ok) {
					return ok;
				}
			}
		}

		auto const src = spec::draft_source(r.planned_spec.plan);
		if (src == spec::DraftSource::Dflash2) {
			needs_df2 = true;
			df2_k = core::narrow<std::uint32_t>(drafted);
			df2_anchor_tok = r.row.token;
			df2_anchor_pos = core::narrow<std::uint32_t>(r.row.position);
			if (r.planned_spec.dflash_catchup.sync_mode != spec::RingSyncMode::Current) {
				needs_df2_inject = true;
				df2_inject_tokens = r.planned_spec.dflash_catchup.ring_inject_tokens;
			}
		} else if (src == spec::DraftSource::NativeMtp) {
			needs_mtp = true;
			mtp_k = core::narrow<std::uint32_t>(drafted);
			mtp_slot = core::narrow<std::uint32_t>(slot);
			mtp_start_tok = r.row.token;
			mtp_start_pos = core::narrow<std::uint32_t>(r.row.position);
		}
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

	auto const draft_tokens_dev = st_base + device_state_layout.token_ids + sizeof(std::uint32_t);
	auto const gen = core::narrow<std::uint32_t>(input.step_epoch);

	if (needs_df2 && input.profile.dflash2 == Dflash2Mode::Included && hw.weight_tables[idx].dflash2) {
		auto df2 = qwen4_draft::Dflash2Params{};
		bind_device(df2.weights, st_base + device_state_layout.dflash2_weights);
		bind_device(df2.workspace, st_base + device_state_layout.dflash2_ws);
		bind_device(df2.peer_workspace, peer_st + device_state_layout.dflash2_ws);
		bind_device(df2.target_taps.mix_hidden, ws_base + qwen4_mega::mega_workspace.df2_mix_taps);
		df2.target_taps.tap_stride_rows = core::narrow<unsigned>(model::max_verify_rows);
		bind_device(df2.grammar_mask, any_constrained ? st_base + device_state_layout.grammar_mask : driver::CUdeviceptr{0});
		bind_device(df2.draft_tokens_out, draft_tokens_dev);
		bind_device(df2.draft_candidates_out, st_base + device_state_layout.draft_candidates);
		bind_device(df2.peer_sentinel, peer_st + device_state_layout.draft_sentinels);
		bind_device(df2.local_sentinel, st_base + device_state_layout.draft_sentinels);
		df2.epoch_base = input.step_epoch;
		df2.anchor_token = df2_anchor_tok;
		df2.anchor_pos = df2_anchor_pos;
		df2.ring_write_pos = df2_anchor_pos % core::narrow<std::uint32_t>(model::df2_window);
		df2.ring_len = std::min<std::uint32_t>(df2_anchor_pos + 1U, core::narrow<std::uint32_t>(model::df2_window));
		df2.inject_count = df2_inject_tokens;
		df2.inject_start_pos = df2_anchor_pos >= df2_inject_tokens ? df2_anchor_pos - df2_inject_tokens : 0U;
		df2.draft_k = df2_k;
		df2.nvlink_generation = gen;
		df2.card = card;
		df2.sampling_mode = qwen4_draft::DraftSamplingMode::Greedy;
		if (needs_df2_inject) {
			if (auto const ok = qwen4_draft::launch_dflash2_inject(ctx, draft_prog, stream, df2); !ok) {
				return std::unexpected(from_device_error(ok.error()));
			}
		}
		if (auto const ok = qwen4_draft::launch_dflash2_draft(ctx, draft_prog, stream, df2); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
	}

	if (needs_mtp && input.profile.mtp == model::MtpMode::Included && hw.weight_tables[idx].mtp) {
		auto mtp = qwen4_draft::MtpParams{};
		bind_device(mtp.weights, st_base + device_state_layout.mtp_weights);
		bind_device(mtp.workspace, ws_base);
		bind_device(mtp.peer_workspace, peer_ws);
		bind_device(mtp.prev_hc_stream, ws_base + qwen4_mega::mega_workspace.hc_stream);
		bind_device(mtp.catchup_tokens, st_base + device_state_layout.token_ids);
		bind_device(mtp.catchup_hc_streams, ws_base + qwen4_mega::mega_workspace.hc_stream);
		bind_device(mtp.kv_pool, st_base + device_state_layout.mtp_kv_pool);
		bind_device(mtp.idx_k_pool, st_base + device_state_layout.mtp_idx_k_pool);
		bind_device(mtp.idx_k_tail, st_base + device_state_layout.mtp_idx_k_tail);
		bind_device(mtp.block_tables, st_base + device_state_layout.mtp_block_tables);
		bind_device(mtp.grammar_mask, any_constrained ? st_base + device_state_layout.grammar_mask : driver::CUdeviceptr{0});
		bind_device(mtp.draft_tokens_out, draft_tokens_dev);
		bind_device(mtp.draft_candidates_out, st_base + device_state_layout.draft_candidates);
		bind_device(mtp.peer_tile_flags, peer_st + device_state_layout.draft_sentinels);
		bind_device(mtp.local_tile_flags, st_base + device_state_layout.draft_sentinels);
		bind_device(mtp.peer_top64_sentinel, peer_st + device_state_layout.draft_sentinels + (std::size_t{32} * model::l2_line_bytes));
		bind_device(mtp.local_top64_sentinel, st_base + device_state_layout.draft_sentinels + (std::size_t{32} * model::l2_line_bytes));
		mtp.epoch_base = input.step_epoch;
		mtp.slot = mtp_slot;
		mtp.start_token = mtp_start_tok;
		mtp.start_pos = mtp_start_pos;
		mtp.catchup_count = 1;
		mtp.draft_k = mtp_k;
		mtp.nvlink_generation = gen;
		mtp.card = card;
		mtp.kv_format = input.profile.kv_format;
		mtp.sampling_mode = qwen4_draft::DraftSamplingMode::Greedy;
		auto const bf16_dense = input.profile.dense_format == model::DenseFormat::Bf16;
		auto const catchup_ok = bf16_dense ? qwen4_draft::launch_mtp_catchup_bf16dense(ctx, draft_prog, stream, mtp)
		                                   : qwen4_draft::launch_mtp_catchup(ctx, draft_prog, stream, mtp);
		if (!catchup_ok) {
			return std::unexpected(from_device_error(catchup_ok.error()));
		}
		auto const draft_ok = [&] {
			if (input.profile.weight_tier == model::WeightTier::TierA_NvFp4) {
				return bf16_dense ? qwen4_draft::launch_mtp_draft_tier_a_bf16dense(ctx, draft_prog, stream, mtp)
				                  : qwen4_draft::launch_mtp_draft_tier_a(ctx, draft_prog, stream, mtp);
			}
			return bf16_dense ? qwen4_draft::launch_mtp_draft_tier_b_bf16dense(ctx, draft_prog, stream, mtp)
			                  : qwen4_draft::launch_mtp_draft_tier_b(ctx, draft_prog, stream, mtp);
		}();
		if (!draft_ok) {
			return std::unexpected(from_device_error(draft_ok.error()));
		}
	}

	auto mega = qwen4_mega::MegaParams{};
	bind_device(mega.weights, st_base + device_state_layout.mega_weights);
	bind_device(mega.workspace, ws_base);
	bind_device(mega.peer_workspace, peer_ws);
	bind_device(mega.embed_tokens, hw.host_embed_slab.device_address());
	bind_device(mega.ple_staging_host, hw.ple_staging_slab.device_address() + input.ple_staging_offset);
	bind_device(mega.ple_ready_flag, hw.ple_ready_flag.device_address());
	mega.ple_ready_epoch = input.step_epoch;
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
	mega.step_epoch = gen;
	bind_device(mega.grammar_mask, any_constrained ? st_base + device_state_layout.grammar_mask : driver::CUdeviceptr{0});
	bind_device(mega.presence_bitsets, any_presence ? st_base + device_state_layout.presence_bitsets : driver::CUdeviceptr{0});
	bind_device(mega.presence_penalties, st_base + device_state_layout.presence_penalties);
	bind_device(mega.sampling_rules, st_base + device_state_layout.sampling_rules);
	bind_device(mega.draft_tokens, input.batch.max_depth > 0 ? draft_tokens_dev : driver::CUdeviceptr{0});
	bind_device(mega.draft_candidates, (needs_df2 || needs_mtp) ? st_base + device_state_layout.draft_candidates : driver::CUdeviceptr{0});
	mega.draft_depth = core::narrow<unsigned>(input.batch.max_depth);
	mega.draft_candidate_stride = core::narrow<unsigned>(qwen4_draft::mtp_top_k_merge);
	mega.ple_weight_scale = hw.ple_weight_scale;
	bind_device(mega.settled_out, hw.settled_out.device_address());
	bind_device(mega.top64_out, card == model::Card::Zero && any_logprobs == json::Logprobs::On ? hw.mega_top64_out.device_address() : driver::CUdeviceptr{0});
	bind_device(mega.completion_flag, hw.completion_flag.device_address());
	mega.card = card;
	mega.ple_format = hw.ple_format;
	mega.lm_head_mode = any_constrained ? qwen4_mega::LmHeadMode::ConstrainedOrLogprobs : qwen4_mega::LmHeadMode::ScreenedFast;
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
		bind_device(commit.idx_k_pool, hw.kv_pool_slabs[idx].address() + hw.kv_layout.idx_pool_offset);
		bind_device(commit.idx_k_tail, st_base + device_state_layout.idx_k_tail);
		bind_device(commit.block_tables, st_base + device_state_layout.block_tables);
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
	auto const s_idx = core::narrow<std::size_t>(slot.index());
	auto const gdn_b = model::gdn_state_bytes_per_slot(gdn_fmt);
	auto const gconv_b = model::gdn_conv_bytes_per_slot();
	auto const pconv_b = model::ple_conv_bytes_per_slot();
	auto const df2_b = model::df2_ring_bytes_per_slot();
	auto const segments = std::array<std::pair<std::size_t, std::size_t>, 4>{{
	    {device_state_layout.gdn_states + (s_idx * gdn_b), gdn_b},
	    {device_state_layout.gdn_conv_states + (s_idx * gconv_b), gconv_b},
	    {device_state_layout.ple_conv_states + (s_idx * pconv_b), pconv_b},
	    {device_state_layout.dflash2_rings + (s_idx * df2_b), df2_b},
	}};

	auto const& ctx = hw.contexts[card_idx];
	auto const& stream = hw.transfer_streams[card_idx];
	auto const& lay = hw.kv_layout;
	auto seg_i = std::size_t{0};
	auto seg_off = std::size_t{0};

	// Stream the 4-state slot bytes across both the KV slice and Indexer-K slice of every allocated snapshot block.
	for (auto const blk : state_blocks) {
		auto const slices = std::array<std::pair<std::size_t, std::size_t>, 2>{{
		    {std::size_t{blk} * lay.kv_block_kv_bytes, lay.kv_block_kv_bytes},
		    {lay.idx_pool_offset + (std::size_t{blk} * lay.kv_block_idx_bytes), lay.kv_block_idx_bytes},
		}};
		for (auto const [blk_off, blk_len] : slices) {
			auto sl_off = std::size_t{0};
			while (sl_off < blk_len && seg_i < segments.size()) {
				auto const [st_off, st_len] = segments[seg_i];
				auto const chunk = std::min(blk_len - sl_off, st_len - seg_off);
				auto const res =
				    dir == SnapshotTransferDir::SaveToBlocks
				        ? ctx.copy_dtod_vmm(stream, hw.kv_pool_slabs[card_idx], blk_off + sl_off, hw.state_slabs[card_idx],
				                            st_off + seg_off, chunk)
				        : ctx.copy_dtod_vmm(stream, hw.state_slabs[card_idx], st_off + seg_off, hw.kv_pool_slabs[card_idx],
				                            blk_off + sl_off, chunk);
				if (!res) {
					return std::unexpected(from_device_error(res.error()));
				}
				sl_off += chunk;
				seg_off += chunk;
				if (seg_off == st_len) {
					++seg_i;
					seg_off = 0;
				}
			}
		}
	}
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
		auto reclaimed_host_kv = std::vector<std::uint32_t>{};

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
				    auto const vals = std::array<std::uint32_t, 2>{cmd.block, core::narrow<std::uint32_t>(cmd.block % mtp_pool_blocks)};
				    auto const table_off = ((core::narrow<std::size_t>(cmd.slot.index()) * model::kv_table_blocks) +
				                            core::narrow<std::size_t>(cmd.entry)) * sizeof(std::uint32_t);
				    auto const stage_off = control_staging_layout.table_entries + (table_cursor * 2 * sizeof(std::uint32_t));
				    ++table_cursor;
				    return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					    if (auto const ok = stage_and_upload(hw, c, hw.transfer_streams[c], device_state_layout.block_tables + table_off,
					                                         stage_off, std::as_bytes(std::span{vals}.first(1))); !ok) {
						    return ok;
					    }
					    return stage_and_upload(hw, c, hw.transfer_streams[c], device_state_layout.mtp_block_tables + table_off,
					                            stage_off + sizeof(std::uint32_t), std::as_bytes(std::span{vals}.subspan(1, 1)));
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
			    [&](kv::ParkSnapshot const& cmd) -> core::Result<void, EngineError> {
				    auto const hslot = core::narrow<std::size_t>(cmd.host_slot);
				    if (hslot >= lay.host_slot_capacity || cmd.state_blocks.size() > lay.host_snapshot_blocks) {
					    return refuse(EngineFault::AllocationFailed, "ParkSnapshot exceeds configured host_dma_slab capacity");
				    }
				    // LRU eviction reuses `host_slot` without a prior restore; reclaim its old host KV blocks first.
				    auto& slot_kv = hw.parked_host_kv_blocks[hslot];
				    hw.host_kv_free_list.insert(hw.host_kv_free_list.end(), slot_kv.begin(), slot_kv.end());
				    slot_kv.clear();
				    if (hw.host_kv_free_list.size() < cmd.kv_blocks.size()) {
					    return refuse(EngineFault::AllocationFailed, "host_dma_slab parked KV block pool exhausted");
				    }
				    slot_kv.reserve(cmd.kv_blocks.size());
				    for (auto i = std::size_t{0}; i < cmd.kv_blocks.size(); ++i) {
					    slot_kv.push_back(hw.host_kv_free_list.back());
					    hw.host_kv_free_list.pop_back();
				    }
				    return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					    auto const st_base = ((hslot * model::cards) + c) * lay.host_state_slot_stride;
					    for (auto i = std::size_t{0}; i < cmd.state_blocks.size(); ++i) {
						    if (auto const ok = transfer_vmm_block_host(hw, c, cmd.state_blocks[i],
						                                                st_base + (i * lay.kv_block_total_bytes), HostBlockDir::ParkDtoH); !ok) {
							    return ok;
						    }
					    }
					    for (auto i = std::size_t{0}; i < cmd.kv_blocks.size(); ++i) {
						    auto const host_off = lay.host_kv_pool_offset +
						                          (((std::size_t{slot_kv[i]} * model::cards) + c) * lay.kv_block_total_bytes);
						    if (auto const ok = transfer_vmm_block_host(hw, c, cmd.kv_blocks[i], host_off, HostBlockDir::ParkDtoH); !ok) {
							    return ok;
						    }
					    }
					    return {};
				    });
			    },
			    [&](kv::RestoreSnapshot const& cmd) -> core::Result<void, EngineError> {
				    auto const hslot = core::narrow<std::size_t>(cmd.host_slot);
				    if (hslot >= lay.host_slot_capacity || cmd.state_blocks.size() > lay.host_snapshot_blocks) {
					    return refuse(EngineFault::RuntimeFailed, "RestoreSnapshot references out-of-range host_slot");
				    }
				    auto& slot_kv = hw.parked_host_kv_blocks[hslot];
				    if (slot_kv.size() != cmd.kv_blocks.size()) {
					    return refuse(EngineFault::RuntimeFailed, "RestoreSnapshot KV block count disagrees with parked host slot");
				    }
				    auto const ok = both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
					    auto const st_base = ((hslot * model::cards) + c) * lay.host_state_slot_stride;
					    for (auto i = std::size_t{0}; i < cmd.state_blocks.size(); ++i) {
						    if (auto const r = transfer_vmm_block_host(hw, c, cmd.state_blocks[i],
						                                               st_base + (i * lay.kv_block_total_bytes), HostBlockDir::RestoreHtoD); !r) {
							    return r;
						    }
					    }
					    for (auto i = std::size_t{0}; i < cmd.kv_blocks.size(); ++i) {
						    auto const host_off = lay.host_kv_pool_offset +
						                          (((std::size_t{slot_kv[i]} * model::cards) + c) * lay.kv_block_total_bytes);
						    if (auto const r = transfer_vmm_block_host(hw, c, cmd.kv_blocks[i], host_off, HostBlockDir::RestoreHtoD); !r) {
							    return r;
						    }
					    }
					    return {};
				    });
				    if (!ok) {
					    return ok;
				    }
				    reclaimed_host_kv.insert(reclaimed_host_kv.end(), slot_kv.begin(), slot_kv.end());
				    slot_kv.clear();
				    return {};
			    });
			if (!applied) {
				return applied;
			}
		}

		// Order both compute streams behind their transfer streams; also wait host-side when staging/host slots are reused.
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
		if (table_cursor > 0 || !reclaimed_host_kv.empty()) {
			if (auto const synced = wait_streams(hw, hw.transfer_streams, std::chrono::steady_clock::now() + std::chrono::seconds{30},
			                                     "apply_kv"); !synced) {
				return synced;
			}
			hw.host_kv_free_list.insert(hw.host_kv_free_list.end(), reclaimed_host_kv.begin(), reclaimed_host_kv.end());
		}
		return {};
	}

	[[nodiscard]] auto launch_prefill(DeviceHardware& hw, model::Card card, PrefillStepInput const& input) const
	    -> core::Result<void, EngineError> {
		return launch_card_prefill(hw, card, input);
	}

	[[nodiscard]] auto complete_prefill(DeviceHardware& hw, PrefillStepInput const& input) const
	    -> core::Result<PrefillStepOutput, EngineError> {
		auto const start = std::chrono::steady_clock::now();
		if (auto const waited = wait_streams(hw, hw.compute_streams, input.deadline, "prefill"); !waited) {
			return std::unexpected(waited.error());
		}
		auto sampled = std::optional<tokenizer::Id>{};
		auto top64 = std::optional<Top64Candidates>{};
		if (input.chunk.read == sched::Read::Last) {
			auto const slot = core::narrow<std::size_t>(input.chunk.slot.index());
			auto const token = hw.prefill_settled_out.host()[slot];
			if (token < 0 || std::cmp_greater_equal(token, model::sampled_vocabulary)) {
				return refuse(EngineFault::RuntimeFailed,
				              std::format("device settled invalid prefill token id {} for slot {}", token, slot));
			}
			sampled = core::narrow<tokenizer::Id>(token);
			if (input.logprobs == json::Logprobs::On) { top64 = copy_top64(hw.prefill_top64_out.host(), slot); }
		}
		auto const elapsed = std::max(std::chrono::nanoseconds{1}, std::chrono::steady_clock::now() - start);
		return PrefillStepOutput{.done = sched::ChunkDone{.sampled = sampled, .took = elapsed}, .top64 = top64};
	}

	[[nodiscard]] auto launch_decode(DeviceHardware& hw, model::Card card, DecodeStepInput const& input) const
	    -> core::Result<void, EngineError> {
		return launch_card_decode(hw, card, input);
	}

	[[nodiscard]] auto complete_decode(DeviceHardware& hw, DecodeStepInput const& input) const
	    -> core::Result<DecodeStepOutput, EngineError> {
		auto const start = std::chrono::steady_clock::now();
		if (auto const waited = wait_streams(hw, hw.compute_streams, input.deadline, "decode"); !waited) {
			return std::unexpected(waited.error());
		}

		// Read back GPU-proposed draft tokens for DFlash2/MTP slots so accepted draft IDs match device verification exactly.
		auto max_gpu_draft = std::size_t{0};
		for (auto const& r : input.rows) {
			auto const src = spec::draft_source(r.planned_spec.plan);
			if (src == spec::DraftSource::Dflash2 || src == spec::DraftSource::NativeMtp) {
				max_gpu_draft = std::max(max_gpu_draft, spec::draft_count(r.planned_spec.plan));
			}
		}
		if (max_gpu_draft > 0) {
			if (auto const copied = hw.contexts[0].copy_dtoh_vmm(hw.compute_streams[0], hw.draft_tokens_readback, 0,
			                                                     hw.state_slabs[0],
			                                                     device_state_layout.token_ids + sizeof(std::uint32_t),
			                                                     max_gpu_draft * sizeof(int)); !copied) {
				return std::unexpected(from_device_error(copied.error()));
			}
			auto ev = hw.contexts[0].create_event();
			if (!ev) { return std::unexpected(from_device_error(ev.error())); }
			if (auto const rec = ev->record(hw.compute_streams[0]); !rec) { return std::unexpected(from_device_error(rec.error())); }
			auto const done = ev->wait_until(input.deadline);
			if (!done) { return std::unexpected(from_device_error(done.error())); }
			if (*done != driver::EventState::Complete) {
				return refuse(EngineFault::RuntimeFailed, "timed out reading back GPU draft tokens");
			}
		}

		auto results = std::vector<DecodeRowResult>{};
		results.reserve(input.rows.size());
		auto const settled_span = hw.settled_out.host();
		auto const gpu_drafts = hw.draft_tokens_readback.host();
		auto commit_mask = std::uint64_t{0};
		auto row_cursor = std::size_t{0};
		auto max_commit_rows = unsigned{0};

		for (auto const& row_in : input.rows) {
			auto const slot = core::narrow<std::size_t>(row_in.row.slot.index());
			auto const& settled = settled_span[slot];
			auto const drafted = spec::draft_count(row_in.planned_spec.plan);
			auto const slot_rows = std::min<std::size_t>(1 + drafted, model::max_verify_rows - row_cursor);
			if (settled.accepted < 0 || std::cmp_greater(settled.accepted, drafted) || settled.token < 0 ||
			    std::cmp_greater_equal(settled.token, model::sampled_vocabulary)) {
				return refuse(EngineFault::RuntimeFailed,
				              std::format("device settled invalid decode outcome for slot {} (accepted={}, token={})", slot,
				                          settled.accepted, settled.token));
			}
			auto const accepted_drafts = core::narrow<std::size_t>(settled.accepted);
			auto const bonus_tok = core::narrow<tokenizer::Id>(settled.token);
			auto committed = std::vector<tokenizer::Id>{};
			committed.reserve(accepted_drafts + 1);

			auto const append_host_drafts = [&](std::span<spec::Token const> draft_tokens) {
				for (auto i = std::size_t{0}; i < std::min(accepted_drafts, draft_tokens.size()); ++i) {
					committed.push_back(draft_tokens[i]);
				}
			};
			if (auto const jump = core::alternative<spec::JumpForwardPlan>(row_in.planned_spec.plan)) {
				append_host_drafts(jump->tokens);
			} else if (auto const wide = core::alternative<spec::SuffixWidePlan>(row_in.planned_spec.plan)) {
				append_host_drafts(wide->tokens);
			} else if (accepted_drafts > 0) {
				for (auto i = std::size_t{0}; i < accepted_drafts; ++i) {
					auto const dtok = gpu_drafts[i];
					if (dtok < 0 || std::cmp_greater_equal(dtok, model::sampled_vocabulary)) {
						return refuse(EngineFault::RuntimeFailed,
						              std::format("invalid GPU draft token {} at index {}", dtok, i));
					}
					committed.push_back(core::narrow<tokenizer::Id>(dtok));
				}
			}

			auto bonus = spec::BonusToken::Included;
			if ((!committed.empty() && sched::ends_turn(committed.back())) || committed.size() >= row_in.row.most) {
				bonus = spec::BonusToken::OmittedOnStop;
			} else {
				committed.push_back(bonus_tok);
			}
			if (committed.empty()) {
				committed.push_back(bonus_tok);
				bonus = spec::BonusToken::Included;
			}

			auto row_top64 = std::vector<Top64Candidates>{};
			if (row_in.logprobs == json::Logprobs::On) {
				row_top64.reserve(committed.size());
				for (auto k = std::size_t{0}; k < committed.size() && (row_cursor + k) < model::max_verify_rows; ++k) {
					row_top64.push_back(copy_top64(hw.mega_top64_out.host(), row_cursor + k));
				}
			}

			// Mark every accepted verify row (anchor + accepted drafts) for `hadal_gdn_replay_commit`.
			auto const committed_rows = std::min<std::size_t>(1 + accepted_drafts, slot_rows);
			for (auto k = std::size_t{0}; k < committed_rows; ++k) {
				commit_mask |= (std::uint64_t{1} << (row_cursor + k));
			}
			max_commit_rows = std::max(max_commit_rows, core::narrow<unsigned>(row_cursor + committed_rows));
			row_cursor += slot_rows;

			auto acc = sched::Accepted{.tokens = {}, .count = committed.size()};
			std::ranges::copy(committed, acc.tokens.begin());
			results.push_back(DecodeRowResult{
			    .accepted = acc,
			    .spec_outcome =
			        spec::VerifiedOutcome{
			            .source = spec::draft_source(row_in.planned_spec.plan),
			            .drafted_count = drafted,
			            .accepted_drafts = accepted_drafts,
			            .bonus = bonus,
			            .committed_tokens = std::move(committed),
			        },
			    .top64 = std::move(row_top64),
			});
		}

		// Commit accepted GDN recurrent/conv, PLE conv, and Indexer-K tail states on BOTH cards after verification settles.
		if (commit_mask != 0ULL) {
			if (auto const committed = launch_and_wait_gdn_commit(hw, commit_mask, max_commit_rows, input.deadline); !committed) {
				return std::unexpected(committed.error());
			}
		}

		auto const elapsed = std::max(std::chrono::nanoseconds{1}, std::chrono::steady_clock::now() - start);
		return DecodeStepOutput{.rows = std::move(results), .took = elapsed};
	}
};

static_assert(DeviceBackend<CudaBackend>, "CudaBackend satisfies DeviceBackend");

}
