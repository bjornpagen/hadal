// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:runtime;

import std;
import engine.chat;
import engine.core;
import engine.driver;
import engine.exec;
import engine.grammar;
import engine.hugepage;
import engine.kv;
import engine.model;
import engine.openai;
import engine.ple;
import engine.prefix;
import engine.ptx;
import engine.qwen4_draft;
import engine.qwen4_mega;
import engine.qwen4_prefill;
import engine.sampling;
import engine.sched;
import engine.spec;
import engine.tokenizer;
import :error;
import :image;
import :backend;

namespace engine::engine {

/** Explicit runtime configuration supplied by the caller; carries zero hidden library defaults. */
export struct RuntimeConfig {
	ExpectedProfile profile;
	sampling::ReplyMode default_reply_mode;
	hugepage::AllocationPolicy ple_policy;
	hugepage::AllocationPolicy host_slab_policy;
	spec::SamConfig sam_config;
	std::chrono::milliseconds step_deadline;
};

/** Cumulative step counts per speculative tier. */
export struct SpecHistogram {
	std::uint64_t suffix_wide;
	std::uint64_t grammar_jump_forward;
	std::uint64_t dflash2;
	std::uint64_t native_mtp;
	std::uint64_t no_draft;

	[[nodiscard]] constexpr auto operator==(SpecHistogram const&) const -> bool = default;
};

/** Immutable runtime telemetry snapshot for `GET /status` and diagnostics. */
export struct RuntimeStatus {
	model::WeightTier weight_tier;
	model::DenseFormat dense_format;
	model::KvFormat kv_format;
	model::MtpMode mtp_mode;
	Dflash2Mode dflash2_mode;
	std::size_t loaded_kernels_per_card;
	std::size_t active_streams;
	std::size_t queued_requests;
	std::uint64_t vram_blocks_total;
	std::uint64_t vram_blocks_used;
	std::uint64_t vram_blocks_cached;
	std::uint64_t vram_blocks_free;
	std::uint64_t host_slab_parked;
	std::uint64_t host_slab_capacity;
	std::uint64_t host_slab_parks_total;
	std::uint64_t host_slab_restores_total;
	std::uint64_t cumulative_cycles;
	std::uint64_t cumulative_drafted_tokens;
	std::uint64_t cumulative_accepted_tokens;
	std::uint64_t prefix_cache_hits;
	std::uint64_t prefix_cache_misses;
	std::uint64_t prefix_cache_host_hits;
	SpecHistogram spec_histogram;

	[[nodiscard]] constexpr auto operator==(RuntimeStatus const&) const -> bool = default;
};

/** One request submitted to `BasicRuntime`. */
export struct RuntimeRequest {
	std::string tag;
	sched::Submission submission;
	std::optional<grammar::Matcher> grammar;
	std::optional<openai::Reply> reply;
	sampling::ReplyMode reply_mode;
	spec::RegimeHint regime;
};

/** One output emitted for a request during `BasicRuntime::step`. */
export struct RequestOutput {
	sched::RequestHandle request;
	openai::Output output;
};

export enum class StepProgress : std::uint8_t {
	Idle,
	RanCycle,
};

/** Result of one `BasicRuntime::step` execution. */
export struct StepOutcome {
	StepProgress progress;
	std::vector<RequestOutput> outputs;
	std::vector<sched::Event> events;
};

/** Complete result of running a single request synchronously to completion via `BasicRuntime::run_request`. */
export struct RequestResult {
	sched::RequestHandle request;
	std::vector<tokenizer::Id> generated_tokens;
	std::vector<openai::Output> outputs;
	sched::Ending ending;
	sched::Usage usage;
	RuntimeStatus status;
};

enum class PromptSync : std::uint8_t {
	Pending,
	Ingested,
};

/** Per-request runtime state owning its per-reply `PresenceSet`, `SpecController`, grammar matcher, and token-ID reply parser. */
struct SlotExecution {
	std::string tag;
	std::vector<tokenizer::Id> prompt_tokens;
	PromptSync prompt_sync;
	sampling::ReplyMode reply_mode;
	double presence_penalty;
	spec::RegimeHint regime;
	std::optional<grammar::Matcher> grammar;
	std::optional<openai::Reply> reply;
	std::unique_ptr<sampling::PresenceSet> presence;
	std::unique_ptr<spec::SpecController> spec_controller;
	ple::PleHistory ple_history;
};

/** Geometry-erased `kv::Device<G>` recorder capturing scheduler pool commands for async `engine.exec` dispatch. */
template<kv::Geometry G>
class KvCommandRecorder {
public:
	auto apply(kv::Command<G> const& command) -> void {
		struct Visitor {
			std::vector<KvTransferOp>& ops;

			auto operator()(kv::ZeroBlock const& cmd) const -> void {
				ops.emplace_back(KvZeroOp{.block = cmd.block});
			}

			auto operator()(kv::CopyPrefix const& cmd) const -> void {
				ops.emplace_back(KvCopyPrefixOp{.source = cmd.source, .target = cmd.target, .positions = cmd.positions});
			}

			auto operator()(kv::SetTableEntry const& cmd) const -> void {
				ops.emplace_back(KvSetTableOp{.slot = cmd.slot, .entry = cmd.entry, .block = cmd.block});
			}

			auto operator()(kv::SaveSnapshot<G> const& cmd) const -> void {
				ops.emplace_back(KvSaveSnapshotOp{
				    .slot = cmd.slot,
				    .state_blocks = std::vector<kv::BlockIndex>{cmd.blocks.begin(), cmd.blocks.end()},
				    .state = cmd.state,
				});
			}

			auto operator()(kv::LoadSnapshot<G> const& cmd) const -> void {
				ops.emplace_back(KvLoadSnapshotOp{
				    .slot = cmd.slot,
				    .state_blocks = std::vector<kv::BlockIndex>{cmd.blocks.begin(), cmd.blocks.end()},
				    .state = cmd.state,
				});
			}

			auto operator()(kv::ParkSnapshot<G> const& cmd) const -> void {
				ops.emplace_back(KvParkSnapshotOp{
				    .kv_blocks = cmd.kv_blocks,
				    .state_blocks = std::vector<kv::BlockIndex>{cmd.state_blocks.begin(), cmd.state_blocks.end()},
				    .host_slot = cmd.host_slot,
				    .state = cmd.state,
				});
			}

			auto operator()(kv::RestoreSnapshot<G> const& cmd) const -> void {
				ops.emplace_back(KvRestoreSnapshotOp{
				    .host_slot = cmd.host_slot,
				    .kv_blocks = cmd.kv_blocks,
				    .state_blocks = std::vector<kv::BlockIndex>{cmd.state_blocks.begin(), cmd.state_blocks.end()},
				    .state = cmd.state,
				});
			}
		};
		std::visit(Visitor{.ops = ops_}, command);
	}

	[[nodiscard]] auto take() && -> std::vector<KvTransferOp> {
		return std::move(ops_);
	}

private:
	std::vector<KvTransferOp> ops_;
};

[[nodiscard]] auto verify_machine(driver::Driver const& drv, model::VramBudget const& budget)
    -> core::Result<std::pair<driver::ManagementSession, std::array<driver::CardFacts, model::cards>>, EngineError> {
	auto const probed = driver::census(drv.cuda);
	if (!probed) {
		return std::unexpected(from_device_error(probed.error()));
	}
	if (probed->driver_version < required_cuda_driver_version) {
		return refuse(EngineFault::WrongMachine,
		              std::format("CUDA driver {} is older than required {}", probed->driver_version, required_cuda_driver_version));
	}
	if (probed->cards.size() != model::cards) {
		return refuse(EngineFault::WrongMachine,
		              std::format("expected {} sm_86 RTX 3090 GPUs, found {}", model::cards, probed->cards.size()));
	}

	constexpr auto expected_sm = ptx::abi.header.sm;
	constexpr auto expected_sms = core::narrow<int>(model::sm86_sms);
	auto const required_vram = vmm_slab_bytes(budget);
	for (auto const& card : probed->cards) {
		auto const cc = (card.compute_major * 10) + card.compute_minor;
		if (cc != expected_sm) {
			return refuse(EngineFault::WrongMachine,
			              std::format("GPU {} has compute capability sm_{}, expected sm_{}", card.ordinal, cc, expected_sm));
		}
		if (card.sm_count != expected_sms) {
			return refuse(EngineFault::WrongMachine,
			              std::format("GPU {} has {} SMs, expected {}", card.ordinal, card.sm_count, expected_sms));
		}
		if (card.memory_bytes < required_vram) {
			return refuse(EngineFault::WrongMachine,
			              std::format("GPU {} reports {} bytes VRAM, below required {} bytes", card.ordinal, card.memory_bytes,
			                          required_vram));
		}
	}

	auto const& c0 = probed->cards[0];
	auto const& c1 = probed->cards[1];
	auto const p01 = driver::can_access_peer(drv.cuda, c0.ordinal, c1.ordinal);
	auto const p10 = driver::can_access_peer(drv.cuda, c1.ordinal, c0.ordinal);
	if (!p01 || !p10) {
		return std::unexpected(from_device_error(!p01 ? p01.error() : p10.error()));
	}
	if (!*p01 || !*p10) {
		return refuse(EngineFault::PeerAccessFailed, "bidirectional P2P access between GPU 0 and GPU 1 is unavailable");
	}

	auto mgmt = driver::ManagementSession::open(drv.management);
	if (!mgmt) {
		return std::unexpected(from_device_error(mgmt.error()));
	}
	auto const verify_links = [&](driver::CardFacts const& local, driver::CardFacts const& remote) -> core::Result<void, EngineError> {
		for (auto link = std::uint32_t{0}; link < nvlink_links_per_card; ++link) {
			auto const reading = mgmt->link(local.pci, link);
			if (!reading) {
				return std::unexpected(from_device_error(reading.error()));
			}
			auto const up = core::alternative<driver::LinkUp>(*reading);
			if (!up || up->remote != remote.pci) {
				return refuse(EngineFault::PeerAccessFailed,
				              std::format("GPU {} NVLink {} is not active to peer GPU {}", local.ordinal, link, remote.ordinal));
			}
		}
		return {};
	};
	if (auto const ok0 = verify_links(c0, c1); !ok0) {
		return std::unexpected(ok0.error());
	}
	if (auto const ok1 = verify_links(c1, c0); !ok1) {
		return std::unexpected(ok1.error());
	}
	return std::pair{std::move(*mgmt), std::array{c0, c1}};
}

[[nodiscard]] auto bring_up_hardware(driver::Driver const& drv, RuntimeConfig const& config, model::VramBudget const& budget,
                                     ple::PleFormat ple_format) -> core::Result<DeviceHardware, EngineError> {
	auto verified = verify_machine(drv, budget);
	if (!verified) {
		return std::unexpected(verified.error());
	}
	auto& [mgmt, cards] = *verified;

	auto ctx0 = driver::Context::retain(drv.cuda, cards[0].ordinal);
	if (!ctx0) {
		return std::unexpected(from_device_error(ctx0.error()));
	}
	auto ctx1 = driver::Context::retain(drv.cuda, cards[1].ordinal);
	if (!ctx1) {
		return std::unexpected(from_device_error(ctx1.error()));
	}
	if (auto const lim0 = ctx0->set_stack_size_limit(0); !lim0) {
		return std::unexpected(from_device_error(lim0.error()));
	}
	if (auto const lim1 = ctx1->set_stack_size_limit(0); !lim1) {
		return std::unexpected(from_device_error(lim1.error()));
	}
	if (auto const p01 = ctx0->enable_peer_access(*ctx1); !p01) {
		return std::unexpected(from_device_error(p01.error()));
	}
	if (auto const p10 = ctx1->enable_peer_access(*ctx0); !p10) {
		return std::unexpected(from_device_error(p10.error()));
	}

	auto cs0 = ctx0->create_stream();
	auto cs1 = ctx1->create_stream();
	auto ts0 = ctx0->create_stream();
	auto ts1 = ctx1->create_stream();
	if (!cs0 || !cs1 || !ts0 || !ts1) {
		auto const& err = !cs0 ? cs0.error() : (!cs1 ? cs1.error() : (!ts0 ? ts0.error() : ts1.error()));
		return std::unexpected(from_device_error(err));
	}

	// Load all 3 embedded PTX 9.3 images (4 + 8 + 5 = 17 verified kernels) onto both cards.
	auto mega0 = qwen4_mega::load(*ctx0);
	auto mega1 = qwen4_mega::load(*ctx1);
	if (!mega0 || !mega1) {
		return std::unexpected(from_device_error(!mega0 ? mega0.error() : mega1.error()));
	}
	auto pref0 = qwen4_prefill::load(*ctx0);
	auto pref1 = qwen4_prefill::load(*ctx1);
	if (!pref0 || !pref1) {
		return std::unexpected(from_device_error(!pref0 ? pref0.error() : pref1.error()));
	}
	auto draft0 = qwen4_draft::load(*ctx0);
	auto draft1 = qwen4_draft::load(*ctx1);
	if (!draft0 || !draft1) {
		return std::unexpected(from_device_error(!draft0 ? draft0.error() : draft1.error()));
	}

	// Allocate exact 2 MiB-aligned VMM device slabs per card (`weights`, `kv_pool`, peer-mapped `workspace`).
	auto const weights_bytes = budget.routed_experts + budget.dense_body + budget.lm_head + budget.dflash2 + budget.slot_state;
	auto const kv_bytes = model::allocated(budget.pool_blocks * budget.kv_block_bytes);
	auto const ws_bytes = model::workspace_bytes;

	auto w0 = ctx0->allocate_vmm(weights_bytes);
	auto w1 = ctx1->allocate_vmm(weights_bytes);
	if (!w0 || !w1) {
		return std::unexpected(from_device_error(!w0 ? w0.error() : w1.error()));
	}
	auto kv0 = ctx0->allocate_vmm(kv_bytes);
	auto kv1 = ctx1->allocate_vmm(kv_bytes);
	if (!kv0 || !kv1) {
		return std::unexpected(from_device_error(!kv0 ? kv0.error() : kv1.error()));
	}
	auto ws0 = ctx0->allocate_vmm(ws_bytes, *ctx1);
	auto ws1 = ctx1->allocate_vmm(ws_bytes, *ctx0);
	if (!ws0 || !ws1) {
		return std::unexpected(from_device_error(!ws0 ? ws0.error() : ws1.error()));
	}

	auto const ple_stage_bytes = model::max_verify_rows * ple::token_bytes(ple_format);
	auto ple_slab = ctx0->allocate_mapped_slab(ple_stage_bytes, config.ple_policy);
	if (!ple_slab) {
		return std::unexpected(from_device_error(ple_slab.error()));
	}
	auto const host_dma_bytes = model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32);
	auto host_slab = ctx0->allocate_mapped_slab(host_dma_bytes, config.host_slab_policy);
	if (!host_slab) {
		return std::unexpected(from_device_error(host_slab.error()));
	}
	auto settled = ctx0->allocate_mapped<SettledSlot, model::max_verify_rows>(config.host_slab_policy);
	if (!settled) {
		return std::unexpected(from_device_error(settled.error()));
	}

	return DeviceHardware{
	    .management = std::move(mgmt),
	    .contexts = {std::move(*ctx0), std::move(*ctx1)},
	    .compute_streams = {std::move(*cs0), std::move(*cs1)},
	    .transfer_streams = {std::move(*ts0), std::move(*ts1)},
	    .mega_programs = {std::move(*mega0), std::move(*mega1)},
	    .prefill_programs = {std::move(*pref0), std::move(*pref1)},
	    .draft_programs = {std::move(*draft0), std::move(*draft1)},
	    .weights_slabs = {std::move(*w0), std::move(*w1)},
	    .kv_pool_slabs = {std::move(*kv0), std::move(*kv1)},
	    .workspace_slabs = {std::move(*ws0), std::move(*ws1)},
	    .ple_staging_slab = std::move(*ple_slab),
	    .host_dma_slab = std::move(*host_slab),
	    .settled_out = std::move(*settled),
	};
}

/** Collects up to `max_tokens` grammar-legal token IDs from a fresh mask for backend sampling hints. */
[[nodiscard]] auto sample_allowed_tokens(grammar::MaskView const& mask, std::size_t max_tokens) -> std::vector<tokenizer::Id> {
	auto allowed = std::vector<tokenizer::Id>{};
	allowed.reserve(max_tokens);
	for (auto word_idx = std::size_t{0}; word_idx < mask.tokens.size() && allowed.size() < max_tokens; ++word_idx) {
		auto word = mask.tokens[word_idx];
		while (word != 0ULL && allowed.size() < max_tokens) {
			auto const bit = static_cast<std::size_t>(std::countr_zero(word));
			auto const tok = core::narrow<tokenizer::Id>((word_idx * 64) + bit);
			if (tok < tokenizer::vocabulary) {
				allowed.push_back(tok);
			}
			word &= word - 1ULL;
		}
	}
	return allowed;
}

/**
 * Dual-RTX-3090 Qwen4-35B-A3B runtime coordinator parameterized over `DeviceBackend` and KV pool geometry `G`.
 * Owns verified hardware handles, the mapped `"QW4I"` image, scheduler, KV pool, two-tier prefix cache (`HostSlab`),
 * per-request `SpecController`, per-reply `PresenceSet`, grammar matchers, and token-ID reply parsers.
 */
export template<DeviceBackend Backend, kv::Geometry G>
class BasicRuntime {
public:
	using SchedulerType = sched::BasicScheduler<G, sched::max_verify_rows, sched::tuning>;

	[[nodiscard]] static auto open(Backend backend, BakedImage image, RuntimeConfig config)
	    -> core::Result<BasicRuntime, EngineError> {
		if (image.profile() != config.profile) {
			return refuse(EngineFault::TierMismatch, "mapped QW4I image profile disagrees with runtime configuration");
		}
		auto const budget = budget_for(config.profile);
		if (!budget) {
			return refuse(EngineFault::TierMismatch, "requested precision tier and KV format have no compiled kernel");
		}
		if (config.step_deadline <= std::chrono::milliseconds::zero()) {
			return refuse(EngineFault::CliInvalid, "step_deadline must be positive");
		}
		auto spec_cfg = spec::provisional_controller_config(config.sam_config);
		if (!spec_cfg) {
			return std::unexpected(from_spec_error(spec_cfg.error()));
		}
		// Fail closed on driver, machine identity, NVLink4, PTX load, and VMM slabs before loading CPU vocabulary tables.
		auto drv = backend.open_driver();
		if (!drv) {
			return std::unexpected(from_device_error(drv.error()));
		}
		auto const ple_fmt = config.profile.weight_tier == model::WeightTier::TierB_OfficialFp8 ? ple::PleFormat::Fp8E4m3
		                                                                                        : ple::PleFormat::Bf16;
		auto hw = bring_up_hardware(*drv, config, *budget, ple_fmt);
		if (!hw) {
			return std::unexpected(hw.error());
		}
		auto tok = tokenizer::load();
		if (!tok) {
			return refuse(EngineFault::RuntimeFailed,
			              std::format("embedded tokenizer failed to load (defect {})", std::to_underlying(tok.error().defect)));
		}
		auto vocab = grammar::engine_vocabulary(*tok);
		return BasicRuntime{std::move(backend),
		                    std::move(image),
		                    config,
		                    *spec_cfg,
		                    std::move(*hw),
		                    std::move(*tok),
		                    std::move(vocab),
		                    ple::Prefetcher{ple_fmt}};
	}

	BasicRuntime(BasicRuntime const&) = delete;
	auto operator=(BasicRuntime const&) -> BasicRuntime& = delete;
	BasicRuntime(BasicRuntime&&) noexcept = default;
	auto operator=(BasicRuntime&&) noexcept -> BasicRuntime& = default;
	~BasicRuntime() = default;

	[[nodiscard]] auto tokenizer() const -> tokenizer::Tokenizer const& {
		return tokenizer_;
	}

	[[nodiscard]] auto grammar_vocabulary() const -> grammar::Vocabulary const& {
		return grammar_vocab_;
	}

	[[nodiscard]] auto image() const -> BakedImage const& {
		return image_;
	}

	[[nodiscard]] auto config() const -> RuntimeConfig const& {
		return config_;
	}

	[[nodiscard]] auto scheduler() const -> SchedulerType const& {
		return *scheduler_;
	}

	[[nodiscard]] auto backend() -> Backend& {
		return backend_;
	}

	[[nodiscard]] auto backend() const -> Backend const& {
		return backend_;
	}

	[[nodiscard]] auto hardware() const -> DeviceHardware const& {
		return *hardware_;
	}

	[[nodiscard]] auto has_work() const -> bool {
		return !slots_.empty();
	}

	/** Submits a prepared request, allocating its fresh per-reply `PresenceSet` and `SpecController`. */
	[[nodiscard]] auto submit_request(RuntimeRequest request) -> core::Result<sched::Submitted, sched::SubmitError> {
		auto const penalty = sampling::presence_penalty_of(request.submission.sampling);
		auto prompt_copy = request.submission.prompt;
		auto submitted = scheduler_->submit(tokenizer_, std::move(request.submission));
		if (!submitted) {
			return std::unexpected(submitted.error());
		}
		auto controller = spec::SpecController::make(spec_config_);
		// `spec_config_` was validated at `BasicRuntime::open`.
		core::invariant(controller.has_value());
		slots_.emplace(submitted->request.bits,
		               SlotExecution{
		                   .tag = std::move(request.tag),
		                   .prompt_tokens = std::move(prompt_copy),
		                   .prompt_sync = PromptSync::Pending,
		                   .reply_mode = request.reply_mode,
		                   .presence_penalty = penalty,
		                   .regime = request.regime,
		                   .grammar = std::move(request.grammar),
		                   .reply = std::move(request.reply),
		                   .presence = std::make_unique<sampling::PresenceSet>(),
		                   .spec_controller = std::make_unique<spec::SpecController>(std::move(*controller)),
		                   .ple_history = ple::PleHistory{},
		               });
		return *submitted;
	}

	/** Cancels a live or queued request at the next cycle boundary. */
	auto cancel_request(sched::RequestHandle handle) -> void {
		scheduler_->cancel(handle);
	}

	/**
	 * Executes one scheduled cycle composed via `engine.exec` (`starts_on`, `when_all`, `let_value`, `then`,
	 * `wait<EngineError>`): KV/`HostSlab` transfer + async PLE host prefetch -> dual-card PTX launch -> settle.
	 */
	[[nodiscard]] auto step() -> core::Result<StepOutcome, EngineError> {
		auto pre_recorder = KvCommandRecorder<G>{};
		auto planned = scheduler_->plan(pre_recorder);
		auto pre_ops = std::move(pre_recorder).take();
		auto outputs = std::vector<RequestOutput>{};
		auto all_events = std::move(planned.events);

		record_kv_op_telemetry(pre_ops);
		for (auto const& ev : all_events) {
			if (auto const admitted = core::alternative<sched::Admitted>(ev)) {
				if (admitted->cached > 0) {
					prefix_cache_hits_ += 1;
				} else {
					prefix_cache_misses_ += 1;
				}
				if (auto found = slots_.find(admitted->request.bits); found != slots_.end()) {
					if (found->second.prompt_sync == PromptSync::Pending) {
						auto const ingested = found->second.spec_controller->ingest_prompt(
						    tokenizer_, found->second.prompt_tokens, spec::PromptRingState::Synced);
						if (!ingested) {
							return std::unexpected(from_spec_error(ingested.error()));
						}
						found->second.prompt_sync = PromptSync::Ingested;
					}
				}
			} else if (auto const finished = core::alternative<sched::Finished>(ev)) {
				emit_finished(*finished, outputs);
			}
		}

		if (!planned.cycle) {
			if (!pre_ops.empty()) {
				if (auto const applied = backend_.apply_kv(*hardware_, pre_ops); !applied) {
					return std::unexpected(applied.error());
				}
			}
			return StepOutcome{.progress = StepProgress::Idle, .outputs = std::move(outputs), .events = std::move(all_events)};
		}

		step_epoch_ += 1;
		auto const deadline = std::chrono::steady_clock::now() + config_.step_deadline;

		auto prefill_in = std::optional<PrefillStepInput>{};
		auto decode_in = std::optional<DecodeStepInput>{};
		auto ple_tokens = std::vector<std::uint32_t>{};
		auto ple_start_history = ple::PleHistory{};

		if (auto const chunk = core::alternative<sched::Chunk>(*planned.cycle)) {
			auto built = build_prefill_input(*chunk, deadline, outputs);
			if (!built) {
				return std::unexpected(built.error());
			}
			ple_tokens.assign(chunk->tokens.begin(), chunk->tokens.end());
			if (auto found = slots_.find(chunk->request.bits); found != slots_.end()) {
				ple_start_history = found->second.ple_history;
			}
			prefill_in = std::move(*built);
		} else if (auto const batch = core::alternative<sched::Batch>(*planned.cycle)) {
			auto built = build_decode_input(*batch, deadline, outputs);
			if (!built) {
				return std::unexpected(built.error());
			}
			for (auto const& r : batch->rows) {
				ple_tokens.push_back(r.token);
			}
			if (!batch->rows.empty()) {
				if (auto found = slots_.find(batch->rows.front().request.bits); found != slots_.end()) {
					ple_start_history = found->second.ple_history;
				}
			}
			decode_in = std::move(*built);
		} else {
			auto const& both = std::get<sched::Both>(*planned.cycle);
			auto built_dec = build_decode_input(both.batch, deadline, outputs);
			if (!built_dec) {
				return std::unexpected(built_dec.error());
			}
			auto built_pre = build_prefill_input(both.chunk, deadline, outputs);
			if (!built_pre) {
				cancel_in_flight_specs(*built_dec);
				return std::unexpected(built_pre.error());
			}
			for (auto const& r : both.batch.rows) {
				ple_tokens.push_back(r.token);
			}
			decode_in = std::move(*built_dec);
			prefill_in = std::move(*built_pre);
		}

		// Compose KV/HostSlab DMA + async PLE host prefetch + dual-card PTX launch via `engine.exec` (`stdexec`).
		struct CycleWorkOutcome {
			sched::Done done;
			std::optional<DecodeStepOutput> decode_out;
			ple::PleHistory next_ple_history;
		};

		auto const card0 = CardScheduler{model::Card::Zero};
		auto const card1 = CardScheduler{model::Card::One};

		auto kv_sender = exec::starts_on(card0, make_engine_sender<std::size_t>([this, ops = std::move(pre_ops)] {
			                                 return backend_.apply_kv(*hardware_, ops).transform([&] {
				                                 return ops.size();
			                                 });
		                                 }));

		auto ple_sender =
		    ple::hash_batch_sender(ple_start_history, std::move(ple_tokens)) |
		    exec::let_error([](auto const& err) {
			    if constexpr (requires { from_ple_error(err); }) {
				    return exec::just_error(from_ple_error(err));
			    } else {
				    core::invariant(false);
				    return exec::just_error(make_error(EngineFault::RuntimeFailed, "unexpected sender error channel"));
			    }
		    }) |
		    exec::let_value([this](ple::HashedBatch hashed) {
			    return make_engine_sender<ple::PleHistory>([this, batch = std::move(hashed)] -> core::Result<ple::PleHistory, EngineError> {
				    auto const table = image_.ple_bytes();
				    auto const count = std::min(batch.rows.size(), model::max_verify_rows);
				    if (table.size() >= ple::table_bytes(ple_prefetcher_.format()) && count > 0) {
					    auto const gathered = ple_prefetcher_.gather_rows(
					        table, std::span<ple::RowIds const>{batch.rows}.first(count), hardware_->ple_staging_slab.host());
					    if (!gathered) {
						    return std::unexpected(from_ple_error(gathered.error()));
					    }
				    }
				    return batch.next_history;
			    });
		    });

		auto pipeline =
		    exec::when_all(std::move(kv_sender), std::move(ple_sender)) |
		    exec::let_value([this, card0, card1, &prefill_in, &decode_in](std::size_t /*applied_ops*/, ple::PleHistory next_ple) {
			    auto launch_card = [this, &prefill_in, &decode_in](model::Card card) -> core::Result<int, EngineError> {
				    if (decode_in) {
					    if (auto const launched = backend_.launch_decode(*hardware_, card, *decode_in); !launched) {
						    return std::unexpected(launched.error());
					    }
				    }
				    if (prefill_in) {
					    if (auto const launched = backend_.launch_prefill(*hardware_, card, *prefill_in); !launched) {
						    return std::unexpected(launched.error());
					    }
				    }
				    return 0;
			    };
			    auto c0_sndr = exec::starts_on(card0, make_engine_sender<int>([launch_card] {
				                                   return launch_card(model::Card::Zero);
			                                   }));
			    auto c1_sndr = exec::starts_on(card1, make_engine_sender<int>([launch_card] {
				                                   return launch_card(model::Card::One);
			                                   }));
			    return exec::when_all(std::move(c0_sndr), std::move(c1_sndr)) |
			           exec::let_value([this, &prefill_in, &decode_in, next_ple](int, int) {
				           return make_engine_sender<CycleWorkOutcome>([this, &prefill_in, &decode_in, next_ple]
				                                                           -> core::Result<CycleWorkOutcome, EngineError> {
					           if (decode_in && prefill_in) {
						           auto dec = backend_.complete_decode(*hardware_, *decode_in);
						           if (!dec) {
							           return std::unexpected(dec.error());
						           }
						           auto pre = backend_.complete_prefill(*hardware_, *prefill_in);
						           if (!pre) {
							           return std::unexpected(pre.error());
						           }
						           auto batch_done = sched::BatchDone{.rows = {}, .took = dec->took};
						           batch_done.rows.reserve(dec->rows.size());
						           for (auto const& r : dec->rows) {
							           batch_done.rows.push_back(r.accepted);
						           }
						           return CycleWorkOutcome{
						               .done = sched::Done{sched::BothDone{.batch = std::move(batch_done), .chunk = *pre}},
						               .decode_out = std::move(*dec),
						               .next_ple_history = next_ple,
						           };
					           }
					           if (decode_in) {
						           auto dec = backend_.complete_decode(*hardware_, *decode_in);
						           if (!dec) {
							           return std::unexpected(dec.error());
						           }
						           auto batch_done = sched::BatchDone{.rows = {}, .took = dec->took};
						           batch_done.rows.reserve(dec->rows.size());
						           for (auto const& r : dec->rows) {
							           batch_done.rows.push_back(r.accepted);
						           }
						           return CycleWorkOutcome{
						               .done = sched::Done{std::move(batch_done)},
						               .decode_out = std::move(*dec),
						               .next_ple_history = next_ple,
						           };
					           }
					           core::invariant(prefill_in.has_value());
					           auto pre = backend_.complete_prefill(*hardware_, prefill_in.value());
					           if (!pre) {
						           return std::unexpected(pre.error());
					           }
					           return CycleWorkOutcome{
					               .done = sched::Done{*pre},
					               .decode_out = std::nullopt,
					               .next_ple_history = next_ple,
					           };
				           });
			           }) |
			           exec::then([](CycleWorkOutcome outcome) {
				           return outcome;
			           });
		    });

		auto waited = exec::wait<EngineError>(std::move(pipeline));
		if (!waited) {
			if (decode_in) {
				cancel_in_flight_specs(*decode_in);
			}
			return refuse(EngineFault::RuntimeFailed, "cycle execution sender stopped unexpectedly");
		}
		if (!*waited) {
			if (decode_in) {
				cancel_in_flight_specs(*decode_in);
			}
			return std::unexpected(waited->error());
		}

		auto outcome = std::get<0>(std::move(**waited));

		// Settle per-slot SpecControllers and update adaptive scheduler draft depths before settling scheduler state.
		if (decode_in && outcome.decode_out) {
			core::invariant(decode_in->rows.size() == outcome.decode_out->rows.size());
			for (auto const [row_in, row_res] : std::views::zip(decode_in->rows, outcome.decode_out->rows)) {
				if (auto found = slots_.find(row_in.row.request.bits); found != slots_.end()) {
					auto const settled = found->second.spec_controller->on_verified(tokenizer_, row_res.spec_outcome);
					if (!settled) {
						return std::unexpected(from_spec_error(settled.error()));
					}
					found->second.ple_history = outcome.next_ple_history;
					auto const next_depth = recommended_next_depth(*found->second.spec_controller, decode_in->rows.size());
					scheduler_->set_draft_depth(row_in.row.request, next_depth);
				}
			}
		} else if (prefill_in) {
			if (auto found = slots_.find(prefill_in->chunk.request.bits); found != slots_.end()) {
				found->second.ple_history = outcome.next_ple_history;
			}
		}

		auto post_recorder = KvCommandRecorder<G>{};
		auto settled_events = scheduler_->settle(post_recorder, outcome.done);
		auto post_ops = std::move(post_recorder).take();
		record_kv_op_telemetry(post_ops);
		if (!post_ops.empty()) {
			if (auto const applied = backend_.apply_kv(*hardware_, post_ops); !applied) {
				return std::unexpected(applied.error());
			}
		}

		for (auto const& ev : settled_events) {
			if (auto const generated = core::alternative<sched::Generated>(ev)) {
				handle_generated(*generated, outputs);
			} else if (auto const finished = core::alternative<sched::Finished>(ev)) {
				emit_finished(*finished, outputs);
			}
		}
		all_events.insert(all_events.end(), std::make_move_iterator(settled_events.begin()),
		                  std::make_move_iterator(settled_events.end()));

		return StepOutcome{.progress = StepProgress::RanCycle, .outputs = std::move(outputs), .events = std::move(all_events)};
	}

	/** Submits `request` and drives `step()` until the request finishes, returning its complete result and status. */
	[[nodiscard]] auto run_request(RuntimeRequest request) -> core::Result<RequestResult, EngineError> {
		auto const submitted = submit_request(std::move(request));
		if (!submitted) {
			auto const reason = std::holds_alternative<sched::Full>(submitted.error().cause) ? "scheduler request table full"
			                                                                                 : "prompt exceeds context window";
			return refuse(EngineFault::RuntimeFailed, reason);
		}
		auto const handle = submitted->request;
		auto generated = std::vector<tokenizer::Id>{};
		auto outputs = std::vector<openai::Output>{};
		auto final_ending = std::optional<sched::Ending>{};
		auto final_usage = sched::Usage{};

		while (!final_ending) {
			auto stepped = step();
			if (!stepped) {
				return std::unexpected(stepped.error());
			}
			for (auto& out : stepped->outputs) {
				if (out.request == handle) {
					outputs.push_back(std::move(out.output));
				}
			}
			for (auto const& ev : stepped->events) {
				if (auto const gen = core::alternative<sched::Generated>(ev); gen && gen->request == handle) {
					generated.insert(generated.end(), gen->tokens.begin(), gen->tokens.end());
				} else if (auto const fin = core::alternative<sched::Finished>(ev); fin && fin->request == handle) {
					final_ending = fin->ending;
					final_usage = fin->usage;
				}
			}
			if (stepped->progress == StepProgress::Idle && !final_ending) {
				return refuse(EngineFault::RuntimeFailed, "scheduler reached idle before request finished");
			}
		}
		return RequestResult{
		    .request = handle,
		    .generated_tokens = std::move(generated),
		    .outputs = std::move(outputs),
		    .ending = std::move(*final_ending),
		    .usage = final_usage,
		    .status = status(),
		};
	}

	/** Returns an immutable telemetry snapshot of this runtime. */
	[[nodiscard]] auto status() const -> RuntimeStatus {
		auto const facts = scheduler_->facts();
		auto active = std::size_t{0};
		for (auto const& slot : facts.slots) {
			if (!std::holds_alternative<sched::Vacant>(slot)) {
				active += 1;
			}
		}
		auto const& host_slab = scheduler_->cache().host_slab();
		return RuntimeStatus{
		    .weight_tier = config_.profile.weight_tier,
		    .dense_format = config_.profile.dense_format,
		    .kv_format = config_.profile.kv_format,
		    .mtp_mode = config_.profile.mtp,
		    .dflash2_mode = config_.profile.dflash2,
		    .loaded_kernels_per_card = verified_kernels_per_card,
		    .active_streams = active,
		    .queued_requests = facts.queued,
		    .vram_blocks_total = facts.pool.blocks,
		    .vram_blocks_used = facts.pool.used_blocks,
		    .vram_blocks_cached = facts.pool.cached_blocks,
		    .vram_blocks_free = scheduler_->pool().free_blocks(),
		    .host_slab_parked = host_slab.live_count(),
		    .host_slab_capacity = host_slab.capacity(),
		    .host_slab_parks_total = host_slab_parks_total_,
		    .host_slab_restores_total = host_slab_restores_total_,
		    .cumulative_cycles = facts.counters.cycles,
		    .cumulative_drafted_tokens = facts.counters.drafted_tokens,
		    .cumulative_accepted_tokens = facts.counters.accepted_tokens,
		    .prefix_cache_hits = prefix_cache_hits_,
		    .prefix_cache_misses = prefix_cache_misses_,
		    .prefix_cache_host_hits = prefix_cache_host_hits_,
		    .spec_histogram = spec_histogram_,
		};
	}

	/** Projects scheduler state into an `openai::Snapshot` for `GET /status`. */
	[[nodiscard]] auto openai_snapshot() const -> openai::Snapshot {
		auto const facts = scheduler_->facts();
		auto snap = openai::Snapshot{
		    .slots = {},
		    .queued = facts.queued,
		    .pool = facts.pool,
		    .counters = facts.counters,
		};
		auto const tag_of = [this](sched::RequestHandle handle) -> std::string {
			auto const found = slots_.find(handle.bits);
			return found != slots_.end() ? found->second.tag : std::string{"unknown"};
		};
		for (auto idx = std::size_t{0}; idx < model::slots; ++idx) {
			auto const& slot = facts.slots[idx];
			if (auto const pref = core::alternative<sched::Prefilling>(slot)) {
				snap.slots[idx] = openai::Prefilling<std::string>{
				    .tag = tag_of(pref->request),
				    .prompt_tokens = pref->prompt_tokens,
				    .cached_tokens = pref->cached_tokens,
				    .prefilled_tokens = pref->prefilled_tokens,
				};
			} else if (auto const dec = core::alternative<sched::Decoding>(slot)) {
				snap.slots[idx] = openai::Decoding<std::string>{
				    .tag = tag_of(dec->request),
				    .prompt_tokens = dec->prompt_tokens,
				    .cached_tokens = dec->cached_tokens,
				    .generated_tokens = dec->generated_tokens,
				};
			} else {
				snap.slots[idx] = openai::Vacant{};
			}
		}
		return snap;
	}

	/** Borrows the per-reply `PresenceSet` of a live request (for testing reply-scoped presence isolation). */
	[[nodiscard]] auto presence_of(sched::RequestHandle handle) const -> std::optional<sampling::PresenceSet const&> {
		auto const found = slots_.find(handle.bits);
		if (found == slots_.end() || !found->second.presence) {
			return std::nullopt;
		}
		return *found->second.presence;
	}

private:
	BasicRuntime(Backend backend, BakedImage image, RuntimeConfig config, spec::ControllerConfig spec_cfg, DeviceHardware hardware,
	             tokenizer::Tokenizer tokenizer, grammar::Vocabulary vocab, ple::Prefetcher prefetcher)
	    : backend_{std::move(backend)},
	      image_{std::move(image)},
	      config_{config},
	      spec_config_{spec_cfg},
	      hardware_{std::make_unique<DeviceHardware>(std::move(hardware))},
	      tokenizer_{std::move(tokenizer)},
	      grammar_vocab_{std::move(vocab)},
	      ple_prefetcher_{prefetcher},
	      scheduler_{std::make_unique<SchedulerType>()} {}

	auto record_kv_op_telemetry(std::span<KvTransferOp const> ops) -> void {
		for (auto const& op : ops) {
			if (std::holds_alternative<KvParkSnapshotOp>(op)) {
				host_slab_parks_total_ += 1;
			} else if (std::holds_alternative<KvRestoreSnapshotOp>(op)) {
				host_slab_restores_total_ += 1;
				prefix_cache_host_hits_ += 1;
			}
		}
	}

	auto record_spec_source(spec::DraftSource source) -> void {
		switch (source) {
		case spec::DraftSource::SuffixWide:
			spec_histogram_.suffix_wide += 1;
			return;
		case spec::DraftSource::GrammarJumpForward:
			spec_histogram_.grammar_jump_forward += 1;
			return;
		case spec::DraftSource::Dflash2:
			spec_histogram_.dflash2 += 1;
			return;
		case spec::DraftSource::NativeMtp:
			spec_histogram_.native_mtp += 1;
			return;
		case spec::DraftSource::None:
			spec_histogram_.no_draft += 1;
			return;
		}
		std::unreachable();
	}

	[[nodiscard]] auto recommended_next_depth(spec::SpecController const& controller, std::size_t active_streams) const -> sched::Count {
		auto const fair = sched::max_drafts_per_slot(active_streams, sched::max_verify_rows);
		if (active_streams == 1 && config_.profile.dflash2 == Dflash2Mode::Included) {
			return fair;
		}
		if (config_.profile.mtp == model::MtpMode::Included) {
			auto const rec = controller.tracker().recommended_mtp_depth(fair);
			return rec ? std::min<sched::Count>(*rec, fair) : sched::Count{0};
		}
		return 0;
	}

	[[nodiscard]] auto build_prefill_input(sched::Chunk const& chunk, std::chrono::steady_clock::time_point deadline,
	                                       std::vector<RequestOutput>& outputs) -> core::Result<PrefillStepInput, EngineError> {
		auto found = slots_.find(chunk.request.bits);
		core::invariant(found != slots_.end());
		auto& slot = found->second;
		auto constraint = StepConstraint::Unconstrained;
		auto forced_first = std::optional<tokenizer::Id>{};
		if (slot.grammar && chunk.read == sched::Read::Last) {
			constraint = StepConstraint::Constrained;
			auto const mask = slot.grammar->mask(grammar_vocab_);
			if (!mask) {
				if (openai::outgrown(mask.error())) {
					outputs.push_back(RequestOutput{.request = chunk.request, .output = openai::Overran{.fault = mask.error()}});
					scheduler_->cancel(chunk.request);
				} else {
					return refuse(EngineFault::RuntimeFailed, "grammar matcher failed building prefill mask");
				}
			} else {
				auto const allowed = sample_allowed_tokens(*mask, 1);
				if (!allowed.empty()) {
					forced_first = allowed.front();
				}
			}
		}
		return PrefillStepInput{
		    .profile = config_.profile,
		    .chunk = chunk,
		    .reply_mode = slot.reply_mode,
		    .presence_penalty = slot.presence_penalty,
		    .constraint = constraint,
		    .forced_first_token = forced_first,
		    .step_epoch = step_epoch_,
		    .deadline = deadline,
		};
	}

	[[nodiscard]] auto build_decode_input(sched::Batch const& batch, std::chrono::steady_clock::time_point deadline,
	                                      std::vector<RequestOutput>& outputs) -> core::Result<DecodeStepInput, EngineError> {
		auto rows = std::vector<DecodeRowInput>{};
		rows.reserve(batch.rows.size());
		auto const active_streams = batch.rows.size();
		for (auto const& row : batch.rows) {
			auto found = slots_.find(row.request.bits);
			core::invariant(found != slots_.end());
			auto& slot = found->second;
			auto constraint = StepConstraint::Unconstrained;
			auto allowed_hint = std::vector<tokenizer::Id>{};
			auto grammar_view = std::optional<spec::ActiveGrammarView>{};
			if (slot.grammar) {
				constraint = StepConstraint::Constrained;
				auto const mask = slot.grammar->mask(grammar_vocab_);
				if (!mask) {
					if (openai::outgrown(mask.error())) {
						outputs.push_back(RequestOutput{.request = row.request, .output = openai::Overran{.fault = mask.error()}});
						scheduler_->cancel(row.request);
					} else {
						return refuse(EngineFault::RuntimeFailed, "grammar matcher failed building decode mask");
					}
				} else {
					allowed_hint = sample_allowed_tokens(*mask, 16);
					grammar_view.emplace(spec::ActiveGrammarView{.matcher = *slot.grammar, .vocabulary = grammar_vocab_});
				}
			}
			auto const budget_rows = std::min<std::size_t>(1 + row.draft_depth, row.most);
			auto const step_ctx = spec::StepContext{
			    .active_streams = active_streams,
			    .verify_row_budget = std::clamp<std::size_t>(budget_rows, 1, model::max_verify_rows),
			    .regime = slot.regime,
			    .dflash2 = config_.profile.dflash2 == Dflash2Mode::Included ? spec::Dflash2Availability::Available
			                                                                : spec::Dflash2Availability::Unavailable,
			    .mtp = config_.profile.mtp,
			};
			auto planned_spec = slot.spec_controller->plan_step(tokenizer_, step_ctx, grammar_view);
			if (!planned_spec) {
				for (auto const& prev : rows) {
					if (auto prev_slot = slots_.find(prev.row.request.bits); prev_slot != slots_.end()) {
						prev_slot->second.spec_controller->cancel_in_flight();
					}
				}
				return std::unexpected(from_spec_error(planned_spec.error()));
			}
			record_spec_source(spec::draft_source(planned_spec->plan));
			rows.push_back(DecodeRowInput{
			    .row = row,
			    .planned_spec = std::move(*planned_spec),
			    .reply_mode = slot.reply_mode,
			    .presence_penalty = slot.presence_penalty,
			    .constraint = constraint,
			    .allowed_sample_hint = std::move(allowed_hint),
			});
		}
		return DecodeStepInput{
		    .profile = config_.profile,
		    .batch = batch,
		    .rows = std::move(rows),
		    .step_epoch = step_epoch_,
		    .deadline = deadline,
		};
	}

	auto cancel_in_flight_specs(DecodeStepInput const& decode_in) -> void {
		for (auto const& row : decode_in.rows) {
			if (auto found = slots_.find(row.row.request.bits); found != slots_.end()) {
				found->second.spec_controller->cancel_in_flight();
			}
		}
	}

	auto handle_generated(sched::Generated const& generated, std::vector<RequestOutput>& outputs) -> void {
		auto found = slots_.find(generated.request.bits);
		if (found == slots_.end()) {
			return;
		}
		auto& slot = found->second;
		for (auto const tok : generated.tokens) {
			slot.presence->record(tok);
			if (slot.grammar && !slot.grammar->ended()) {
				auto const stepped = slot.grammar->advance(grammar_vocab_, tok);
				if (!stepped && openai::outgrown(stepped.error())) {
					outputs.push_back(RequestOutput{.request = generated.request, .output = openai::Overran{.fault = stepped.error()}});
					scheduler_->cancel(generated.request);
					return;
				}
			}
			if (slot.reply) {
				auto produced = slot.reply->feed(tokenizer_, tok);
				for (auto& out : produced) {
					outputs.push_back(RequestOutput{.request = generated.request, .output = std::move(out)});
				}
			}
		}
	}

	auto emit_finished(sched::Finished const& finished, std::vector<RequestOutput>& outputs) -> void {
		auto found = slots_.find(finished.request.bits);
		if (found == slots_.end()) {
			return;
		}
		auto& slot = found->second;
		if (std::holds_alternative<sched::Cancelled>(finished.ending)) {
			outputs.push_back(RequestOutput{.request = finished.request, .output = openai::Cancelled{}});
		} else if (slot.reply) {
			auto ending = std::holds_alternative<sched::Stopped>(finished.ending)
			                  ? openai::Ending{std::get<sched::Stopped>(finished.ending)}
			                  : openai::Ending{std::get<sched::Truncated>(finished.ending)};
			auto produced = slot.reply->end(tokenizer_, openai::Finish{.ending = std::move(ending), .usage = finished.usage});
			for (auto& out : produced) {
				outputs.push_back(RequestOutput{.request = finished.request, .output = std::move(out)});
			}
		}
		// Destroying `SlotExecution` destroys its reply-scoped `PresenceSet`, preventing cross-turn leakage.
		slots_.erase(found);
	}

	Backend backend_;
	BakedImage image_;
	RuntimeConfig config_;
	spec::ControllerConfig spec_config_;
	std::unique_ptr<DeviceHardware> hardware_;
	tokenizer::Tokenizer tokenizer_;
	grammar::Vocabulary grammar_vocab_;
	ple::Prefetcher ple_prefetcher_;
	std::unique_ptr<SchedulerType> scheduler_;
	std::unordered_map<std::uint64_t, SlotExecution> slots_;
	std::uint64_t step_epoch_ = 0;
	std::uint64_t host_slab_parks_total_ = 0;
	std::uint64_t host_slab_restores_total_ = 0;
	std::uint64_t prefix_cache_hits_ = 0;
	std::uint64_t prefix_cache_misses_ = 0;
	std::uint64_t prefix_cache_host_hits_ = 0;
	SpecHistogram spec_histogram_{.suffix_wide = 0, .grammar_jump_forward = 0, .dflash2 = 0, .native_mtp = 0, .no_draft = 0};
};

/** Production runtime bound to `CudaBackend` (`libcuda.so.1`) and Qwen4's full model KV geometry. */
export using Runtime = BasicRuntime<CudaBackend, kv::model_geometry>;

}
