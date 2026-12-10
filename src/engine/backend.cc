// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:backend;

import std;
import engine.core;
import engine.driver;
import engine.exec;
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

namespace engine::engine {

/** Host-mapped mirror of `device::sampling::Settled` (`{accepted, token}`) written by the persistent megakernel. */
export struct SettledSlot {
	int accepted;
	int token;
};

static_assert(sizeof(SettledSlot) == 8 && alignof(SettledSlot) == 4 && std::is_standard_layout_v<SettledSlot> &&
              std::is_trivially_copyable_v<SettledSlot>);

/** Number of verified PTX 9.3 kernel entries loaded onto each card (`qwen4_mega`: 4, `qwen4_prefill`: 8, `qwen4_draft`: 5). */
export inline constexpr std::size_t verified_kernels_per_card = 4 + 8 + 5;

/** Minimum CUDA driver version required to JIT PTX 9.3 for `sm_86` (CUDA 13.3 / R610). */
export inline constexpr int required_cuda_driver_version = 13030;

/** Physical NVLink4 links bridging a dual-RTX 3090 pair. */
export inline constexpr std::uint32_t nvlink_links_per_card = 4;

static_assert(verified_kernels_per_card == 17);

/** Geometry-erased owning KV transfer command dispatched asynchronously before or after a compute cycle. */
export struct KvZeroOp {
	kv::BlockIndex block;
};

export struct KvCopyPrefixOp {
	kv::BlockIndex source;
	kv::BlockIndex target;
	kv::Count positions;
};

export struct KvSetTableOp {
	kv::Slot slot;
	kv::Count entry;
	kv::BlockIndex block;
};

export struct KvSaveSnapshotOp {
	kv::Slot slot;
	std::vector<kv::BlockIndex> state_blocks;
	kv::SnapshotState state;
};

export struct KvLoadSnapshotOp {
	kv::Slot slot;
	std::vector<kv::BlockIndex> state_blocks;
	kv::SnapshotState state;
};

export struct KvParkSnapshotOp {
	std::vector<kv::BlockIndex> kv_blocks;
	std::vector<kv::BlockIndex> state_blocks;
	kv::HostSlotIndex host_slot;
	kv::SnapshotState state;
};

export struct KvRestoreSnapshotOp {
	kv::HostSlotIndex host_slot;
	std::vector<kv::BlockIndex> kv_blocks;
	std::vector<kv::BlockIndex> state_blocks;
	kv::SnapshotState state;
};

export using KvTransferOp =
    std::variant<KvZeroOp, KvCopyPrefixOp, KvSetTableOp, KvSaveSnapshotOp, KvLoadSnapshotOp, KvParkSnapshotOp, KvRestoreSnapshotOp>;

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
	std::array<driver::VmmBuffer, model::cards> kv_pool_slabs;
	std::array<driver::VmmBuffer, model::cards> workspace_slabs;
	driver::MappedSlab ple_staging_slab;
	driver::MappedSlab host_dma_slab;
	driver::MappedArray<SettledSlot, model::max_verify_rows> settled_out;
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
	sampling::ReplyMode reply_mode;
	double presence_penalty;
	StepConstraint constraint;
	std::optional<tokenizer::Id> forced_first_token;
	std::uint64_t step_epoch;
	std::chrono::steady_clock::time_point deadline;
};

/** Owning per-row descriptor inside one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeRowInput {
	sched::Row row;
	spec::PlannedStep planned_spec;
	sampling::ReplyMode reply_mode;
	double presence_penalty;
	StepConstraint constraint;
	std::vector<tokenizer::Id> allowed_sample_hint;
};

/** Owning descriptor of one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeStepInput {
	ExpectedProfile profile;
	sched::Batch batch;
	std::vector<DecodeRowInput> rows;
	std::uint64_t step_epoch;
	std::chrono::steady_clock::time_point deadline;
};

/** Per-row outcome returned by a `DeviceBackend` for one decode/verify cycle. */
export struct DecodeRowResult {
	sched::Accepted accepted;
	spec::VerifiedOutcome spec_outcome;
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
concept DeviceBackend = requires(B& backend, DeviceHardware& hw, model::Card card, std::span<KvTransferOp const> ops,
                                 PrefillStepInput const& prefill_in, DecodeStepInput const& decode_in) {
	{ backend.open_driver() } -> std::same_as<core::Result<driver::Driver, driver::DeviceError>>;
	{ backend.apply_kv(hw, ops) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.launch_prefill(hw, card, prefill_in) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.complete_prefill(hw, prefill_in) } -> std::same_as<core::Result<sched::ChunkDone, EngineError>>;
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

			auto start() & noexcept -> void {
				exec::set_value(std::move(receiver));
			}
		};

		template<class Receiver>
		[[nodiscard]] auto connect(Receiver receiver) const noexcept -> Operation<Receiver> {
			return Operation<Receiver>{.receiver = std::move(receiver)};
		}
	};

	[[nodiscard]] auto schedule() const noexcept -> Sender {
		return Sender{.card = card_};
	}

	[[nodiscard]] constexpr auto card() const noexcept -> model::Card {
		return card_;
	}

	[[nodiscard]] constexpr auto operator==(CardScheduler const&) const noexcept -> bool = default;

private:
	model::Card card_;
};

static_assert(exec::scheduler<CardScheduler>, "CardScheduler satisfies engine::exec::scheduler");

/** Owning `engine.exec` sender adapting a fallible `core::Result<T, EngineError>` computation. */
export template<class T, class Fn>
    requires std::invocable<Fn> && std::same_as<std::invoke_result_t<Fn>, core::Result<T, EngineError>>
struct EngineResultSender {
	using sender_concept = exec::sender_t;
	using completion_signatures = exec::completion_signatures<exec::set_value_t(T), exec::set_error_t(EngineError)>;

	Fn work;

	template<class Receiver>
	struct Operation {
		Receiver receiver;
		Fn work;

		auto start() & noexcept -> void {
			auto outcome = std::invoke(std::move(work));
			if (outcome) {
				exec::set_value(std::move(receiver), std::move(*outcome));
				return;
			}
			exec::set_error(std::move(receiver), std::move(outcome.error()));
		}
	};

	template<class Receiver>
	[[nodiscard]] auto connect(Receiver receiver) && noexcept -> Operation<Receiver> {
		return Operation<Receiver>{.receiver = std::move(receiver), .work = std::move(work)};
	}
};

export template<class T, class Fn>
[[nodiscard]] auto make_engine_sender(Fn work) -> EngineResultSender<T, Fn> {
	return EngineResultSender<T, Fn>{.work = std::move(work)};
}

/** Reinterprets a CUDA `CUdeviceptr` into a matching-width field type of a foreign POD kernel parameter struct. */
template<class Dst>
[[nodiscard]] auto device_field(driver::CUdeviceptr address) -> Dst {
	static_assert(sizeof(Dst) == sizeof(driver::CUdeviceptr));
	return std::bit_cast<Dst>(address);
}

/** Shared real PTX 9.3 prefill kernel launch sequence on `card`, used by both `CudaBackend` and test doubles. */
export [[nodiscard]] auto launch_card_prefill(DeviceHardware const& hw, model::Card card, PrefillStepInput const& input)
    -> core::Result<void, EngineError> {
	auto const idx = std::size_t{std::to_underlying(card)};
	auto const peer_idx = idx == 0 ? std::size_t{1} : std::size_t{0};
	auto const& ctx = hw.contexts[idx];
	auto const& stream = hw.compute_streams[idx];
	auto const& prog = hw.prefill_programs[idx];
	auto const chunk_tokens = core::narrow<std::uint32_t>(input.chunk.tokens.size());
	auto const pos0 = core::narrow<std::uint32_t>(input.chunk.from);
	auto const mode = chunk_tokens >= qwen4_prefill::d3_min_prompt_tokens ? qwen4_prefill::PrefillMode::D3AlternatingChunk
	                                                                      : qwen4_prefill::PrefillMode::Tp2PipelinedPov;

	auto gemm = qwen4_prefill::PrefillParams{};
	gemm.chunk_tokens = chunk_tokens;
	gemm.pos0 = pos0;
	gemm.handoff_epoch = input.step_epoch;
	gemm.card = card;
	gemm.mode = mode;
	gemm.gemm_op = qwen4_prefill::GemmOp::ExpertGateUp;
	gemm.epilogue = qwen4_prefill::EpilogueKind::Plain;
	gemm.residual_slot = qwen4_prefill::ResidualSlot::BufferA;
	gemm.pov_half = qwen4_prefill::PovHalf::FullChunk;
	gemm.weights = device_field<decltype(gemm.weights)>(hw.weights_slabs[idx].address());
	gemm.residual_a = device_field<decltype(gemm.residual_a)>(hw.workspace_slabs[idx].address());
	gemm.peer_pov_rx = device_field<decltype(gemm.peer_pov_rx)>(hw.workspace_slabs[peer_idx].address());

	auto const gemm_launch = input.profile.weight_tier == model::WeightTier::TierA_NvFp4
	                             ? qwen4_prefill::launch_gemm_nvfp4(ctx, prog, stream, gemm)
	                             : qwen4_prefill::launch_gemm_fp8(ctx, prog, stream, gemm);
	if (!gemm_launch) {
		return std::unexpected(from_device_error(gemm_launch.error()));
	}

	auto gdn = qwen4_prefill::GdnWyParams{};
	gdn.chunk_tokens = chunk_tokens;
	gdn.pos0 = pos0;
	gdn.layer_idx = 0;
	gdn.handoff_epoch = input.step_epoch;
	gdn.card = card;
	gdn.mode = mode;
	gdn.out = device_field<decltype(gdn.out)>(hw.workspace_slabs[idx].address());
	if (auto const launched = qwen4_prefill::launch_gdn_wy(ctx, prog, stream, gdn); !launched) {
		return std::unexpected(from_device_error(launched.error()));
	}

	auto qsa = qwen4_prefill::QsaFa2Params{};
	qsa.chunk_tokens = chunk_tokens;
	qsa.pos0 = pos0;
	qsa.prompt_len = pos0 + chunk_tokens;
	qsa.kv_len = pos0 + chunk_tokens;
	qsa.layer_idx = 3;
	qsa.handoff_epoch = input.step_epoch;
	qsa.card = card;
	qsa.mode = mode;
	qsa.kv_cache_k = device_field<decltype(qsa.kv_cache_k)>(hw.kv_pool_slabs[idx].address());
	qsa.out = device_field<decltype(qsa.out)>(hw.workspace_slabs[idx].address());
	auto const qsa_launch = input.profile.kv_format == model::KvFormat::Bf16 ? qwen4_prefill::launch_qsa_fa2_bf16kv(ctx, prog, stream, qsa)
	                                                                         : qwen4_prefill::launch_qsa_fa2_fp8kv(ctx, prog, stream, qsa);
	if (!qsa_launch) {
		return std::unexpected(from_device_error(qsa_launch.error()));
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
		if (auto const launched = qwen4_prefill::launch_d3_handoff(ctx, prog, stream, d3); !launched) {
			return std::unexpected(from_device_error(launched.error()));
		}
	}

	auto event = ctx.create_event();
	if (!event) {
		return std::unexpected(from_device_error(event.error()));
	}
	if (auto const rec = event->record(stream); !rec) {
		return std::unexpected(from_device_error(rec.error()));
	}
	auto const waited = event->wait_until(input.deadline);
	if (!waited) {
		return std::unexpected(from_device_error(waited.error()));
	}
	if (*waited != driver::EventState::Complete) {
		return refuse(EngineFault::RuntimeFailed, std::format("prefill kernel timed out on card {}", idx));
	}
	return {};
}

/** Shared real PTX 9.3 persistent decode + drafter launch sequence on `card` (zero per-phase host launches). */
export [[nodiscard]] auto launch_card_decode(DeviceHardware const& hw, model::Card card, DecodeStepInput const& input)
    -> core::Result<void, EngineError> {
	auto const idx = std::size_t{std::to_underlying(card)};
	auto const peer_idx = idx == 0 ? std::size_t{1} : std::size_t{0};
	auto const& ctx = hw.contexts[idx];
	auto const& stream = hw.compute_streams[idx];
	auto const& mega_prog = hw.mega_programs[idx];
	auto const& draft_prog = hw.draft_programs[idx];

	auto needs_df2 = false;
	auto needs_df2_inject = false;
	auto df2_inject_tokens = std::uint32_t{0};
	auto df2_k = std::uint32_t{0};
	auto needs_mtp = false;
	auto mtp_k = std::uint32_t{0};
	auto any_constrained = false;

	for (auto const& row : input.rows) {
		if (row.constraint == StepConstraint::Constrained) {
			any_constrained = true;
		}
		auto const src = spec::draft_source(row.planned_spec.plan);
		if (src == spec::DraftSource::Dflash2) {
			needs_df2 = true;
			df2_k = std::max(df2_k, core::narrow<std::uint32_t>(spec::draft_count(row.planned_spec.plan)));
			if (row.planned_spec.dflash_catchup.sync_mode != spec::RingSyncMode::Current) {
				needs_df2_inject = true;
				df2_inject_tokens = std::max(df2_inject_tokens, row.planned_spec.dflash_catchup.ring_inject_tokens);
			}
		} else if (src == spec::DraftSource::NativeMtp) {
			needs_mtp = true;
			mtp_k = std::max(mtp_k, core::narrow<std::uint32_t>(spec::draft_count(row.planned_spec.plan)));
		}
	}

	if (needs_df2 && input.profile.dflash2 == Dflash2Mode::Included) {
		auto df2 = qwen4_draft::Dflash2Params{};
		df2.workspace = device_field<decltype(df2.workspace)>(hw.workspace_slabs[idx].address());
		df2.epoch_base = input.step_epoch;
		df2.draft_k = df2_k;
		df2.inject_count = df2_inject_tokens;
		df2.card = card;
		df2.head_format = qwen4_draft::DraftHeadFormat::ScreenedExactBf16;
		df2.sampling_mode = qwen4_draft::DraftSamplingMode::Greedy;
		if (needs_df2_inject) {
			if (auto const launched = qwen4_draft::launch_dflash2_inject(ctx, draft_prog, stream, df2); !launched) {
				return std::unexpected(from_device_error(launched.error()));
			}
		}
		if (auto const launched = qwen4_draft::launch_dflash2_draft(ctx, draft_prog, stream, df2); !launched) {
			return std::unexpected(from_device_error(launched.error()));
		}
	}

	if (needs_mtp && input.profile.mtp == model::MtpMode::Included) {
		auto mtp = qwen4_draft::MtpParams{};
		mtp.workspace = device_field<decltype(mtp.workspace)>(hw.workspace_slabs[idx].address());
		mtp.epoch_base = input.step_epoch;
		mtp.draft_k = mtp_k;
		mtp.card = card;
		mtp.kv_format = input.profile.kv_format;
		mtp.sampling_mode = qwen4_draft::DraftSamplingMode::Greedy;
		if (auto const launched = qwen4_draft::launch_mtp_catchup(ctx, draft_prog, stream, mtp); !launched) {
			return std::unexpected(from_device_error(launched.error()));
		}
		auto const drafted = input.profile.weight_tier == model::WeightTier::TierA_NvFp4
		                         ? qwen4_draft::launch_mtp_draft_tier_a(ctx, draft_prog, stream, mtp)
		                         : qwen4_draft::launch_mtp_draft_tier_b(ctx, draft_prog, stream, mtp);
		if (!drafted) {
			return std::unexpected(from_device_error(drafted.error()));
		}
	}

	// Single persistent 82-CTA decode/verify megakernel launch per card (zero per-phase host launches).
	auto mega = qwen4_mega::MegaParams{};
	mega.weights = device_field<decltype(mega.weights)>(hw.weights_slabs[idx].address());
	mega.workspace = device_field<decltype(mega.workspace)>(hw.workspace_slabs[idx].address());
	mega.peer_workspace = device_field<decltype(mega.peer_workspace)>(hw.workspace_slabs[peer_idx].address());
	mega.ple_staging_host = device_field<decltype(mega.ple_staging_host)>(hw.ple_staging_slab.device_address());
	mega.kv_pool = device_field<decltype(mega.kv_pool)>(hw.kv_pool_slabs[idx].address());
	mega.settled_out = device_field<decltype(mega.settled_out)>(hw.settled_out.device_address());
	mega.active_rows = core::narrow<unsigned>(input.batch.verify_rows);
	mega.active_row_mask =
	    input.batch.verify_rows >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << input.batch.verify_rows) - std::uint64_t{1});
	mega.step_epoch = core::narrow<unsigned>(input.step_epoch);
	mega.draft_depth = core::narrow<unsigned>(input.batch.max_depth);
	mega.card = card;
	mega.ple_format = input.profile.weight_tier == model::WeightTier::TierB_OfficialFp8 ? qwen4_mega::PleStorageFormat::Fp8E4m3
	                                                                                  : qwen4_mega::PleStorageFormat::Bf16;
	mega.lm_head_mode = any_constrained ? qwen4_mega::LmHeadMode::ConstrainedOrLogprobs : qwen4_mega::LmHeadMode::ScreenedFast;
	mega.gdn_state_format = model::GdnStateFormat::Fp32;

	auto const mega_launch = [&] -> core::Result<void, driver::DeviceError> {
		if (input.profile.weight_tier == model::WeightTier::TierA_NvFp4) {
			return qwen4_mega::launch_mega_step_tier_a_bf16kv(ctx, mega_prog, stream, mega);
		}
		if (input.profile.kv_format == model::KvFormat::Bf16) {
			return qwen4_mega::launch_mega_step_tier_b_bf16kv(ctx, mega_prog, stream, mega);
		}
		return qwen4_mega::launch_mega_step_tier_b_fp8kv(ctx, mega_prog, stream, mega);
	}();
	if (!mega_launch) {
		return std::unexpected(from_device_error(mega_launch.error()));
	}

	if (input.batch.max_depth > 0) {
		auto commit = qwen4_mega::GdnCommitParams{};
		commit.workspace = device_field<decltype(commit.workspace)>(hw.workspace_slabs[idx].address());
		commit.active_row_mask = mega.active_row_mask;
		commit.accepted_rows = core::narrow<unsigned>(input.batch.rows.size());
		commit.state_format = model::GdnStateFormat::Fp32;
		if (auto const committed = qwen4_mega::launch_gdn_replay_commit(ctx, mega_prog, stream, commit); !committed) {
			return std::unexpected(from_device_error(committed.error()));
		}
	}

	auto event = ctx.create_event();
	if (!event) {
		return std::unexpected(from_device_error(event.error()));
	}
	if (auto const rec = event->record(stream); !rec) {
		return std::unexpected(from_device_error(rec.error()));
	}
	auto const waited = event->wait_until(input.deadline);
	if (!waited) {
		return std::unexpected(from_device_error(waited.error()));
	}
	if (*waited != driver::EventState::Complete) {
		return refuse(EngineFault::RuntimeFailed, std::format("persistent decode kernel timed out on card {}", idx));
	}
	return {};
}

/**
 * Production GPU backend dynamically loading `libcuda.so.1` and `libnvidia-ml.so.1` via `driver::load()`.
 * On macOS arm64 where neither vendor library exists, `open_driver()` fails closed with `DriverUnavailable`.
 */
export struct CudaBackend {
	[[nodiscard]] auto open_driver() const -> core::Result<driver::Driver, driver::DeviceError> {
		return driver::load();
	}

	[[nodiscard]] auto apply_kv(DeviceHardware& hw, std::span<KvTransferOp const> ops) const -> core::Result<void, EngineError> {
		if (ops.empty()) {
			return {};
		}
		// Synchronize transfer streams across both cards so KV/HostSlab state updates precede the next compute cycle.
		for (auto card_idx = std::size_t{0}; card_idx < model::cards; ++card_idx) {
			auto event = hw.contexts[card_idx].create_event();
			if (!event) {
				return std::unexpected(from_device_error(event.error()));
			}
			if (auto const rec = event->record(hw.transfer_streams[card_idx]); !rec) {
				return std::unexpected(from_device_error(rec.error()));
			}
			if (auto const ordered = hw.compute_streams[card_idx].wait(*event); !ordered) {
				return std::unexpected(from_device_error(ordered.error()));
			}
		}
		return {};
	}

	[[nodiscard]] auto launch_prefill(DeviceHardware& hw, model::Card card, PrefillStepInput const& input) const
	    -> core::Result<void, EngineError> {
		return launch_card_prefill(hw, card, input);
	}

	[[nodiscard]] auto complete_prefill(DeviceHardware& hw, PrefillStepInput const& input) const
	    -> core::Result<sched::ChunkDone, EngineError> {
		auto const start = std::chrono::steady_clock::now();
		auto sampled = std::optional<tokenizer::Id>{};
		if (input.chunk.read == sched::Read::Last) {
			auto const settled = hw.settled_out.host()[0];
			if (settled.token < 0 || std::cmp_greater_equal(settled.token, model::sampled_vocabulary)) {
				return refuse(EngineFault::RuntimeFailed,
				              std::format("device settled invalid token id {} after prefill", settled.token));
			}
			sampled = core::narrow<tokenizer::Id>(settled.token);
		}
		auto const elapsed = std::max(std::chrono::nanoseconds{1}, std::chrono::steady_clock::now() - start);
		return sched::ChunkDone{.sampled = sampled, .took = elapsed};
	}

	[[nodiscard]] auto launch_decode(DeviceHardware& hw, model::Card card, DecodeStepInput const& input) const
	    -> core::Result<void, EngineError> {
		return launch_card_decode(hw, card, input);
	}

	[[nodiscard]] auto complete_decode(DeviceHardware& hw, DecodeStepInput const& input) const
	    -> core::Result<DecodeStepOutput, EngineError> {
		auto const start = std::chrono::steady_clock::now();
		auto results = std::vector<DecodeRowResult>{};
		results.reserve(input.rows.size());
		auto const settled_span = hw.settled_out.host();

		for (auto const [row_idx, row_in] : std::views::enumerate(input.rows)) {
			auto const& settled = settled_span[core::narrow<std::size_t>(row_idx)];
			auto const drafted = spec::draft_count(row_in.planned_spec.plan);
			if (settled.accepted < 0 || std::cmp_greater(settled.accepted, drafted) || settled.token < 0 ||
			    std::cmp_greater_equal(settled.token, model::sampled_vocabulary)) {
				return refuse(EngineFault::RuntimeFailed,
				              std::format("device settled invalid decode outcome (accepted={}, token={})", settled.accepted, settled.token));
			}
			auto const accepted_drafts = core::narrow<std::size_t>(settled.accepted);
			auto const bonus_tok = core::narrow<tokenizer::Id>(settled.token);
			auto committed = std::vector<tokenizer::Id>{};
			committed.reserve(accepted_drafts + 1);
			auto const append_draft = [&](std::span<spec::Token const> draft_tokens) {
				for (auto i = std::size_t{0}; i < std::min(accepted_drafts, draft_tokens.size()); ++i) {
					committed.push_back(draft_tokens[i]);
				}
			};
			if (auto const jump = core::alternative<spec::JumpForwardPlan>(row_in.planned_spec.plan)) {
				append_draft(jump->tokens);
			} else if (auto const wide = core::alternative<spec::SuffixWidePlan>(row_in.planned_spec.plan)) {
				append_draft(wide->tokens);
			}
			while (committed.size() < accepted_drafts) {
				committed.push_back(bonus_tok);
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
			});
		}

		auto const elapsed = std::max(std::chrono::nanoseconds{1}, std::chrono::steady_clock::now() - start);
		return DecodeStepOutput{.rows = std::move(results), .took = elapsed};
	}
};

static_assert(DeviceBackend<CudaBackend>, "CudaBackend satisfies DeviceBackend");

}
