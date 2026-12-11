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
import :weights;
import :backend;

namespace engine::engine {

export inline constexpr std::size_t ple_ring_slots = 4;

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

enum class PromptSync : std::uint8_t { Pending, Ingested };
enum class GrammarState : std::uint8_t { Healthy, Faulted };

/** Per-request runtime state owning its per-reply `PresenceSet`, `SpecController`, grammar matcher, and PLE history. */
struct SlotExecution {
	std::string tag;
	std::vector<tokenizer::Id> prompt_tokens;
	PromptSync prompt_sync;
	sampling::Rule sampling_rule;
	sampling::ReplyMode reply_mode;
	double presence_penalty;
	spec::RegimeHint regime;
	std::optional<grammar::Matcher> grammar;
	GrammarState grammar_state;
	std::optional<openai::Reply> reply;
	std::unique_ptr<sampling::PresenceSet> presence;
	std::vector<std::uint32_t> presence_words;
	std::unique_ptr<spec::SpecController> spec_controller;
	ple::PleHistory ple_history;
};

/** Minimal `kv::Device` collector capturing geometry-independent `kv::Command` ops directly. */
struct KvCollector {
	std::vector<kv::Command> ops;
	auto apply(kv::Command const& command) -> void { ops.push_back(command); }
};

static_assert(kv::Device<KvCollector>);

/** Move-only RAII scope guard guaranteeing linear `ple::WriteLease`/`ple::InFlightLease` consumption on every exit path. */
class PleLeaseGuard {
public:
	explicit PleLeaseGuard(ple::StagingRing<ple_ring_slots>& ring) noexcept : ring_{ring} {}
	PleLeaseGuard(PleLeaseGuard const&) = delete;
	auto operator=(PleLeaseGuard const&) -> PleLeaseGuard& = delete;
	PleLeaseGuard(PleLeaseGuard&&) = delete;
	auto operator=(PleLeaseGuard&&) -> PleLeaseGuard& = delete;

	~PleLeaseGuard() {
		release();
	}

	auto hold(ple::WriteLease lease) -> void {
		core::invariant(!writing_ && !inflight_);
		writing_.emplace(std::move(lease));
	}

	[[nodiscard]] auto write_view(std::span<std::byte> backing) const -> std::span<std::byte> {
		core::invariant(writing_.has_value());
		return writing_.value().view(backing);
	}

	[[nodiscard]] auto commit(std::size_t bytes) -> std::size_t {
		core::invariant(writing_.has_value() && !inflight_);
		auto lease = std::move(writing_.value());
		writing_.reset();
		inflight_.emplace(ring_.commit_for_dma(std::move(lease), bytes));
		return inflight_.value().byte_offset();
	}

	auto release() -> void {
		if (writing_) {
			auto lease = std::move(writing_.value());
			writing_.reset();
			ring_.abort_write(std::move(lease));
		}
		if (inflight_) {
			auto lease = std::move(inflight_.value());
			inflight_.reset();
			ring_.complete_dma(std::move(lease));
		}
	}

private:
	ple::StagingRing<ple_ring_slots>& ring_;
	std::optional<ple::WriteLease> writing_;
	std::optional<ple::InFlightLease> inflight_;
};

[[nodiscard]] auto ple_history_from_tokens(std::span<tokenizer::Id const> tokens) -> ple::PleHistory {
	auto const kv_h = kv::PleHistory::from_tokens(tokens);
	return ple::PleHistory{.prev1 = kv_h.prev1, .prev2 = kv_h.prev2};
}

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
	if (auto const ok0 = verify_links(c0, c1); !ok0) { return std::unexpected(ok0.error()); }
	if (auto const ok1 = verify_links(c1, c0); !ok1) { return std::unexpected(ok1.error()); }
	return std::pair{std::move(*mgmt), std::array{c0, c1}};
}

template<kv::Geometry G>
[[nodiscard]] auto bring_up_hardware(driver::Driver const& drv, RuntimeConfig const& config, model::VramBudget const& budget,
                                     BakedBundle& bundle) -> core::Result<DeviceHardware, EngineError> {
	auto verified = verify_machine(drv, budget);
	if (!verified) {
		return std::unexpected(verified.error());
	}
	auto& [mgmt, cards] = *verified;

	auto ctx0 = driver::Context::retain(drv.cuda, cards[0].ordinal);
	auto ctx1 = driver::Context::retain(drv.cuda, cards[1].ordinal);
	if (!ctx0 || !ctx1) {
		return std::unexpected(from_device_error(!ctx0 ? ctx0.error() : ctx1.error()));
	}
	// Declared before every stream, program, VMM slab, and mapped slab so early-return teardown destroys contexts last.
	auto contexts = std::array{std::move(*ctx0), std::move(*ctx1)};
	if (auto const r = contexts[0].set_stack_size_limit(0); !r) { return std::unexpected(from_device_error(r.error())); }
	if (auto const r = contexts[1].set_stack_size_limit(0); !r) { return std::unexpected(from_device_error(r.error())); }
	if (auto const r = contexts[0].enable_peer_access(contexts[1]); !r) { return std::unexpected(from_device_error(r.error())); }
	if (auto const r = contexts[1].enable_peer_access(contexts[0]); !r) { return std::unexpected(from_device_error(r.error())); }

	auto cs0 = contexts[0].create_stream();
	auto cs1 = contexts[1].create_stream();
	auto ts0 = contexts[0].create_stream();
	auto ts1 = contexts[1].create_stream();
	if (!cs0 || !cs1 || !ts0 || !ts1) {
		auto const& err = !cs0 ? cs0.error() : (!cs1 ? cs1.error() : (!ts0 ? ts0.error() : ts1.error()));
		return std::unexpected(from_device_error(err));
	}
	auto compute_streams = std::array{std::move(*cs0), std::move(*cs1)};
	auto transfer_streams = std::array{std::move(*ts0), std::move(*ts1)};

	auto mega0 = qwen4_mega::load(contexts[0]);
	auto mega1 = qwen4_mega::load(contexts[1]);
	if (!mega0 || !mega1) { return std::unexpected(from_device_error(!mega0 ? mega0.error() : mega1.error())); }
	auto pref0 = qwen4_prefill::load(contexts[0]);
	auto pref1 = qwen4_prefill::load(contexts[1]);
	if (!pref0 || !pref1) { return std::unexpected(from_device_error(!pref0 ? pref0.error() : pref1.error())); }
	auto draft0 = qwen4_draft::load(contexts[0]);
	auto draft1 = qwen4_draft::load(contexts[1]);
	if (!draft0 || !draft1) { return std::unexpected(from_device_error(!draft0 ? draft0.error() : draft1.error())); }

	auto const w_bytes = weights_vmm_bytes(budget);
	auto const kv_bytes = model::allocated(budget.pool_blocks * budget.kv_block_bytes);
	auto w0 = contexts[0].allocate_vmm(w_bytes);
	auto w1 = contexts[1].allocate_vmm(w_bytes);
	if (!w0 || !w1) { return std::unexpected(from_device_error(!w0 ? w0.error() : w1.error())); }
	auto weights_slabs = std::array{std::move(*w0), std::move(*w1)};
	// Peer-map `state_slabs` so DFlash2 workspaces and NVLink4 draft sentinels are reachable across cards.
	auto st0 = contexts[0].allocate_vmm(budget.slot_state, contexts[1]);
	auto st1 = contexts[1].allocate_vmm(budget.slot_state, contexts[0]);
	if (!st0 || !st1) { return std::unexpected(from_device_error(!st0 ? st0.error() : st1.error())); }
	auto state_slabs = std::array{std::move(*st0), std::move(*st1)};
	auto kv0 = contexts[0].allocate_vmm(kv_bytes);
	auto kv1 = contexts[1].allocate_vmm(kv_bytes);
	if (!kv0 || !kv1) { return std::unexpected(from_device_error(!kv0 ? kv0.error() : kv1.error())); }
	auto ws0 = contexts[0].allocate_vmm(model::workspace_bytes, contexts[1]);
	auto ws1 = contexts[1].allocate_vmm(model::workspace_bytes, contexts[0]);
	if (!ws0 || !ws1) { return std::unexpected(from_device_error(!ws0 ? ws0.error() : ws1.error())); }

	auto const slab_2m = hugepage::AllocationPolicy{
	    .page_size = hugepage::PageSize::Size2MiB,
	    .numa = config.ple_policy.numa,
	    .lock = config.ple_policy.lock,
	};
	auto host_embed = contexts[0].allocate_mapped_slab(bundle.embed_bytes().size(), slab_2m);
	if (!host_embed) { return std::unexpected(from_device_error(host_embed.error())); }
	auto host_df2_pred = std::optional<driver::MappedSlab>{};
	if (bundle.dflash2_mode() == Dflash2Mode::Included) {
		auto pred = contexts[0].allocate_mapped_slab(bundle.df2_pred_codebook_bytes().size(), slab_2m);
		if (!pred) { return std::unexpected(from_device_error(pred.error())); }
		host_df2_pred.emplace(std::move(*pred));
	}

	auto const ple_fmt = bundle.ple_format();
	auto const ple_stage_bytes = ple_ring_slots * qwen4_prefill::default_max_chunk_tokens * ple::token_bytes(ple_fmt);
	auto ple_slab = contexts[0].allocate_mapped_slab(ple_stage_bytes, slab_2m);
	if (!ple_slab) { return std::unexpected(from_device_error(ple_slab.error())); }

	auto const host_kv_pool_blocks = std::min<std::size_t>(G.pool_blocks, std::size_t{2048});
	auto const kv_layout = make_kv_pool_layout(config.profile.kv_format, budget.pool_blocks, G.block_tokens,
	                                           G.host_slab_capacity, G.snapshot_blocks, host_kv_pool_blocks);
	auto host_dma = contexts[0].allocate_mapped_slab(kv_layout.host_dma_total_bytes, config.host_slab_policy);
	if (!host_dma) { return std::unexpected(from_device_error(host_dma.error())); }
	auto host_ctrl = contexts[0].allocate_mapped_slab(model::cards * control_staging_layout.bytes_per_card, config.host_slab_policy);
	if (!host_ctrl) { return std::unexpected(from_device_error(host_ctrl.error())); }

	auto ple_flag = contexts[0].allocate_mapped<std::uint64_t, 1>(config.host_slab_policy);
	auto comp_flag = contexts[0].allocate_mapped<std::uint64_t, 1>(config.host_slab_policy);
	auto settled = contexts[0].allocate_mapped<SettledSlot, model::slots>(config.host_slab_policy);
	auto pref_settled = contexts[0].allocate_mapped<int, model::slots>(config.host_slab_policy);
	auto draft_rb = contexts[0].allocate_mapped<int, model::max_verify_rows>(config.host_slab_policy);
	if (!ple_flag || !comp_flag || !settled || !pref_settled || !draft_rb) {
		auto const& err = !ple_flag     ? ple_flag.error()
		                  : !comp_flag  ? comp_flag.error()
		                  : !settled    ? settled.error()
		                  : !pref_settled ? pref_settled.error()
		                                : draft_rb.error();
		return std::unexpected(from_device_error(err));
	}

	auto weight_tables = upload_bundle_weights(bundle, contexts, transfer_streams, weights_slabs, state_slabs, *host_embed,
	                                           host_df2_pred, config.host_slab_policy, std::max(config.step_deadline, std::chrono::milliseconds{30000}));
	if (!weight_tables) {
		return std::unexpected(weight_tables.error());
	}

	auto free_list = std::vector<std::uint32_t>{};
	free_list.reserve(host_kv_pool_blocks);
	for (auto i = std::size_t{0}; i < host_kv_pool_blocks; ++i) {
		free_list.push_back(core::narrow<std::uint32_t>(host_kv_pool_blocks - 1 - i));
	}
	auto parked = std::vector<std::vector<std::uint32_t>>(G.host_slab_capacity);

	return DeviceHardware{
	    .management = std::move(mgmt),
	    .contexts = std::move(contexts),
	    .compute_streams = std::move(compute_streams),
	    .transfer_streams = std::move(transfer_streams),
	    .mega_programs = {std::move(*mega0), std::move(*mega1)},
	    .prefill_programs = {std::move(*pref0), std::move(*pref1)},
	    .draft_programs = {std::move(*draft0), std::move(*draft1)},
	    .weights_slabs = std::move(weights_slabs),
	    .state_slabs = std::move(state_slabs),
	    .kv_pool_slabs = {std::move(*kv0), std::move(*kv1)},
	    .workspace_slabs = {std::move(*ws0), std::move(*ws1)},
	    .host_embed_slab = std::move(*host_embed),
	    .host_df2_pred_slab = std::move(host_df2_pred),
	    .ple_staging_slab = std::move(*ple_slab),
	    .host_dma_slab = std::move(*host_dma),
	    .host_control_slab = std::move(*host_ctrl),
	    .ple_ready_flag = std::move(*ple_flag),
	    .completion_flag = std::move(*comp_flag),
	    .settled_out = std::move(*settled),
	    .prefill_settled_out = std::move(*pref_settled),
	    .draft_tokens_readback = std::move(*draft_rb),
	    .weight_tables = std::move(*weight_tables),
	    .kv_layout = kv_layout,
	    .host_kv_free_list = std::move(free_list),
	    .parked_host_kv_blocks = std::move(parked),
	    .ple_format = ple_fmt == ple::PleFormat::Fp8E4m3 ? qwen4_mega::PleStorageFormat::Fp8E4m3
	                                                     : qwen4_mega::PleStorageFormat::Bf16,
	    .ple_weight_scale = bundle.ple_weight_scale(),
	    .nvlink_gen = 0,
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
 * Owns verified hardware handles, the mapped `<stem>.host.qw4i` bundle, scheduler, KV pool, two-tier prefix cache,
 * per-request `SpecController`, per-reply `PresenceSet`, linear `ple::StagingRing<4>`, and token-ID reply parsers.
 */
export template<DeviceBackend Backend, kv::Geometry G>
class BasicRuntime {
public:
	using SchedulerType = sched::BasicScheduler<G, sched::max_verify_rows, sched::tuning>;

	[[nodiscard]] static auto open(Backend backend, BakedBundle bundle, RuntimeConfig config)
	    -> core::Result<BasicRuntime, EngineError> {
		if (bundle.profile() != config.profile) {
			return refuse(EngineFault::TierMismatch, "mapped QW4I bundle profile disagrees with runtime configuration");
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
		auto drv = backend.open_driver();
		if (!drv) {
			return std::unexpected(from_device_error(drv.error()));
		}
		auto hw = bring_up_hardware<G>(*drv, config, *budget, bundle);
		if (!hw) {
			return std::unexpected(hw.error());
		}
		auto tok = tokenizer::load();
		if (!tok) {
			return refuse(EngineFault::RuntimeFailed,
			              std::format("embedded tokenizer failed to load (defect {})", std::to_underlying(tok.error().defect)));
		}
		auto vocab = grammar::engine_vocabulary(*tok);
		auto const ple_fmt = bundle.ple_format();
		return BasicRuntime{std::move(backend), std::move(bundle), config, *spec_cfg,
		                    std::move(*hw),     std::move(*tok),   std::move(vocab), ple::Prefetcher{ple_fmt}};
	}

	BasicRuntime(BasicRuntime const&) = delete;
	auto operator=(BasicRuntime const&) -> BasicRuntime& = delete;
	BasicRuntime(BasicRuntime&&) noexcept = default;
	auto operator=(BasicRuntime&&) noexcept -> BasicRuntime& = default;
	~BasicRuntime() = default;

	[[nodiscard]] auto tokenizer() const -> tokenizer::Tokenizer const& { return tokenizer_; }
	[[nodiscard]] auto grammar_vocabulary() const -> grammar::Vocabulary const& { return grammar_vocab_; }
	[[nodiscard]] auto bundle() const -> BakedBundle const& { return bundle_; }
	[[nodiscard]] auto config() const -> RuntimeConfig const& { return config_; }
	[[nodiscard]] auto scheduler() const -> SchedulerType const& { return *scheduler_; }
	[[nodiscard]] auto backend() -> Backend& { return backend_; }
	[[nodiscard]] auto backend() const -> Backend const& { return backend_; }
	[[nodiscard]] auto hardware() -> DeviceHardware& { return *hardware_; }
	[[nodiscard]] auto hardware() const -> DeviceHardware const& { return *hardware_; }
	[[nodiscard]] auto has_work() const -> bool { return !slots_.empty(); }

	/** Submits a prepared request, allocating its fresh per-reply `PresenceSet` and `SpecController`. */
	[[nodiscard]] auto submit_request(RuntimeRequest request) -> core::Result<sched::Submitted, sched::SubmitError> {
		auto const penalty = sampling::presence_penalty_of(request.submission.sampling);
		auto const rule = sampling::rule(request.submission.sampling, 0);
		auto prompt_copy = request.submission.prompt;
		auto submitted = scheduler_->submit(tokenizer_, std::move(request.submission));
		if (!submitted) {
			return std::unexpected(submitted.error());
		}
		auto controller = spec::SpecController::make(spec_config_);
		core::invariant(controller.has_value());
		slots_.emplace(submitted->request.bits,
		               SlotExecution{
		                   .tag = std::move(request.tag),
		                   .prompt_tokens = std::move(prompt_copy),
		                   .prompt_sync = PromptSync::Pending,
		                   .sampling_rule = rule,
		                   .reply_mode = request.reply_mode,
		                   .presence_penalty = penalty,
		                   .regime = request.regime,
		                   .grammar = std::move(request.grammar),
		                   .grammar_state = GrammarState::Healthy,
		                   .reply = std::move(request.reply),
		                   .presence = std::make_unique<sampling::PresenceSet>(),
		                   .presence_words = {},
		                   .spec_controller = std::make_unique<spec::SpecController>(std::move(*controller)),
		                   .ple_history = ple::PleHistory{},
		               });
		return *submitted;
	}

	/** Cancels a live or queued request at the next cycle boundary. */
	auto cancel_request(sched::RequestHandle handle) -> void {
		scheduler_->cancel(handle);
	}

	/** Executes one scheduled cycle via `engine.exec`: KV DMA + linear PLE staging -> concurrent dual-card launch -> settle. */
	[[nodiscard]] auto step() -> core::Result<StepOutcome, EngineError> {
		auto pre_ops = KvCollector{};
		auto planned = scheduler_->plan(pre_ops);
		auto outputs = std::vector<RequestOutput>{};
		auto all_events = std::move(planned.events);

		record_kv_op_telemetry(pre_ops.ops);
		for (auto const& ev : all_events) {
			if (auto const admitted = core::alternative<sched::Admitted>(ev)) {
				if (admitted->cached > 0) {
					prefix_cache_hits_ += 1;
				} else {
					prefix_cache_misses_ += 1;
				}
				if (auto found = slots_.find(admitted->request.bits); found != slots_.end()) {
					auto& slot = found->second;
					if (admitted->cached > 0 && admitted->cached <= slot.prompt_tokens.size()) {
						slot.ple_history = ple_history_from_tokens(std::span{slot.prompt_tokens}.first(admitted->cached));
					} else {
						slot.ple_history = ple::PleHistory{};
					}
					if (slot.prompt_sync == PromptSync::Pending) {
						auto const ingested = slot.spec_controller->ingest_prompt(
						    tokenizer_, slot.prompt_tokens, spec::PromptRingState::Synced);
						if (!ingested) {
							return std::unexpected(from_spec_error(ingested.error()));
						}
						slot.prompt_sync = PromptSync::Ingested;
					}
				}
			} else if (auto const finished = core::alternative<sched::Finished>(ev)) {
				emit_finished(*finished, outputs);
			}
		}

		if (!planned.cycle) {
			if (!pre_ops.ops.empty()) {
				if (auto const applied = backend_.apply_kv(*hardware_, pre_ops.ops); !applied) {
					return std::unexpected(applied.error());
				}
			}
			return StepOutcome{.progress = StepProgress::Idle, .outputs = std::move(outputs), .events = std::move(all_events)};
		}

		step_epoch_ += 1;
		auto const deadline = std::chrono::steady_clock::now() + config_.step_deadline;

		auto prefill_in = std::optional<PrefillStepInput>{};
		auto decode_in = std::optional<DecodeStepInput>{};
		auto const build_ok = core::match(
		    *planned.cycle,
		    [&](sched::Chunk const& chunk) -> core::Result<void, EngineError> {
			    auto built = build_prefill_input(chunk, deadline, outputs);
			    if (!built) { return std::unexpected(built.error()); }
			    prefill_in = std::move(*built);
			    return {};
		    },
		    [&](sched::Batch const& batch) -> core::Result<void, EngineError> {
			    auto built = build_decode_input(batch, deadline, outputs);
			    if (!built) { return std::unexpected(built.error()); }
			    decode_in = std::move(*built);
			    return {};
		    },
		    [&](sched::Both const& both) -> core::Result<void, EngineError> {
			    auto built_dec = build_decode_input(both.batch, deadline, outputs);
			    if (!built_dec) { return std::unexpected(built_dec.error()); }
			    auto built_pre = build_prefill_input(both.chunk, deadline, outputs);
			    if (!built_pre) {
				    cancel_in_flight_specs(*built_dec);
				    return std::unexpected(built_pre.error());
			    }
			    decode_in = std::move(*built_dec);
			    prefill_in = std::move(*built_pre);
			    return {};
		    });
		if (!build_ok) {
			return std::unexpected(build_ok.error());
		}

		auto prefill_ple_guard = PleLeaseGuard{*ple_ring_};
		auto decode_ple_guard = PleLeaseGuard{*ple_ring_};
		auto prefill_next_ple = std::optional<ple::PleHistory>{};

		auto const stage_ple = [&](std::span<ple::RowIds const> rows, PleLeaseGuard& guard)
		    -> core::Result<std::size_t, EngineError> {
			auto lease = ple_ring_->acquire_write();
			core::invariant(lease.has_value());
			guard.hold(std::move(lease.value()));
			auto const dst = guard.write_view(hardware_->ple_staging_slab.host());
			auto const table = bundle_.ple_bytes();
			auto const need_bytes = rows.size() * ple::token_bytes(ple_prefetcher_.format());
			if (table.size() >= ple::table_bytes(ple_prefetcher_.format()) && !rows.empty()) {
				auto const gathered = ple_prefetcher_.gather_rows(table, rows, dst);
				if (!gathered) {
					return std::unexpected(from_ple_error(gathered.error()));
				}
			}
			return guard.commit(need_bytes);
		};

		auto const card0 = CardScheduler{model::Card::Zero};
		auto const card1 = CardScheduler{model::Card::One};

		auto kv_sender = exec::starts_on(card0, exec::from_result<std::size_t, EngineError>([this, ops = std::move(pre_ops.ops)] {
			                                 return backend_.apply_kv(*hardware_, ops).transform([&] { return ops.size(); });
		                                 }));

		auto ple_sender = exec::from_result<int, EngineError>([&] -> core::Result<int, EngineError> {
			if (prefill_in) {
				auto const found = slots_.find(prefill_in->chunk.request.bits);
				core::invariant(found != slots_.end());
				auto hist = found->second.ple_history;
				auto const hashed = ple::hash_batch(hist, prefill_in->chunk.tokens);
				if (!hashed) {
					return std::unexpected(from_ple_error(hashed.error()));
				}
				auto const off = stage_ple(*hashed, prefill_ple_guard);
				if (!off) {
					return std::unexpected(off.error());
				}
				prefill_in->ple_staging_offset = *off;
				prefill_next_ple = hist;
			}
			if (decode_in) {
				auto rows = std::vector<ple::RowIds>{};
				rows.reserve(model::max_verify_rows);
				for (auto const& r : decode_in->rows) {
					auto const found = slots_.find(r.row.request.bits);
					core::invariant(found != slots_.end());
					auto hist = found->second.ple_history;
					auto const drafted = spec::draft_count(r.planned_spec.plan);
					auto const slot_rows = std::min<std::size_t>(1 + drafted, model::max_verify_rows - rows.size());
					if (slot_rows == 0) {
						break;
					}
					rows.push_back(ple::hash_token(hist, r.row.token));
					if (auto const jump = core::alternative<spec::JumpForwardPlan>(r.planned_spec.plan)) {
						for (auto i = std::size_t{0}; i + 1 < slot_rows && i < jump->tokens.size(); ++i) {
							rows.push_back(ple::hash_token(hist, jump->tokens[i]));
						}
					} else if (auto const wide = core::alternative<spec::SuffixWidePlan>(r.planned_spec.plan)) {
						for (auto i = std::size_t{0}; i + 1 < slot_rows && i < wide->tokens.size(); ++i) {
							rows.push_back(ple::hash_token(hist, wide->tokens[i]));
						}
					} else {
						for (auto i = std::size_t{1}; i < slot_rows; ++i) {
							rows.push_back(ple::hash_token(hist, ple::eos_id));
						}
					}
				}
				auto const off = stage_ple(rows, decode_ple_guard);
				if (!off) {
					return std::unexpected(off.error());
				}
				decode_in->ple_staging_offset = *off;
				// Publish ready epoch to host-mapped flag BEFORE enqueuing GPU compute streams.
				hardware_->ple_ready_flag.host()[0] = step_epoch_;
			}
			return 0;
		});

		struct CycleWorkOutcome {
			sched::Done done;
			std::optional<DecodeStepOutput> decode_out;
		};

		auto pipeline =
		    exec::when_all(std::move(kv_sender), std::move(ple_sender)) |
		    exec::let_value([this, card0, card1, &prefill_in, &decode_in](std::size_t, int) {
			    auto const launch_card = [this, &prefill_in, &decode_in](model::Card card) -> core::Result<int, EngineError> {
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
			    auto c0_sndr = exec::starts_on(card0, exec::from_result<int, EngineError>([launch_card] {
				                                   return launch_card(model::Card::Zero);
			                                   }));
			    auto c1_sndr = exec::starts_on(card1, exec::from_result<int, EngineError>([launch_card] {
				                                   return launch_card(model::Card::One);
			                                   }));
			    return exec::when_all(std::move(c0_sndr), std::move(c1_sndr)) |
			           exec::let_value([this, &prefill_in, &decode_in](int, int) {
				           return exec::from_result<CycleWorkOutcome, EngineError>([this, &prefill_in, &decode_in]
				                                                                   -> core::Result<CycleWorkOutcome, EngineError> {
					           if (decode_in && prefill_in) {
						           auto dec = backend_.complete_decode(*hardware_, *decode_in);
						           if (!dec) { return std::unexpected(dec.error()); }
						           auto pre = backend_.complete_prefill(*hardware_, *prefill_in);
						           if (!pre) { return std::unexpected(pre.error()); }
						           auto batch_done = sched::BatchDone{.rows = {}, .took = dec->took};
						           batch_done.rows.reserve(dec->rows.size());
						           for (auto const& r : dec->rows) { batch_done.rows.push_back(r.accepted); }
						           return CycleWorkOutcome{
						               .done = sched::Done{sched::BothDone{.batch = std::move(batch_done), .chunk = *pre}},
						               .decode_out = std::move(*dec),
						           };
					           }
					           if (decode_in) {
						           auto dec = backend_.complete_decode(*hardware_, *decode_in);
						           if (!dec) { return std::unexpected(dec.error()); }
						           auto batch_done = sched::BatchDone{.rows = {}, .took = dec->took};
						           batch_done.rows.reserve(dec->rows.size());
						           for (auto const& r : dec->rows) { batch_done.rows.push_back(r.accepted); }
						           return CycleWorkOutcome{
						               .done = sched::Done{std::move(batch_done)},
						               .decode_out = std::move(*dec),
						           };
					           }
					           core::invariant(prefill_in.has_value());
					           auto pre = backend_.complete_prefill(*hardware_, prefill_in.value());
					           if (!pre) { return std::unexpected(pre.error()); }
					           return CycleWorkOutcome{.done = sched::Done{*pre}, .decode_out = std::nullopt};
				           });
			           });
		    });

		auto waited = exec::wait<EngineError>(std::move(pipeline));
		// GPU work has completed (or failed); immediately release linear PLE staging ring leases.
		decode_ple_guard.release();
		prefill_ple_guard.release();

		if (!waited) {
			if (decode_in) { cancel_in_flight_specs(*decode_in); }
			return refuse(EngineFault::RuntimeFailed, "cycle execution sender stopped unexpectedly");
		}
		if (!*waited) {
			if (decode_in) { cancel_in_flight_specs(*decode_in); }
			return std::unexpected(waited->error());
		}

		auto outcome = std::get<0>(std::move(**waited));

		// Update per-slot SpecControllers, per-slot PLE histories (strictly accepted tokens only!), and draft depths.
		if (decode_in && outcome.decode_out) {
			core::invariant(decode_in->rows.size() == outcome.decode_out->rows.size());
			for (auto const [row_in, row_res] : std::views::zip(decode_in->rows, outcome.decode_out->rows)) {
				if (auto found = slots_.find(row_in.row.request.bits); found != slots_.end()) {
					auto& slot = found->second;
					auto const settled = slot.spec_controller->on_verified(tokenizer_, row_res.spec_outcome);
					if (!settled) {
						return std::unexpected(from_spec_error(settled.error()));
					}
					// Advance PLE history strictly by anchor + accepted drafts; bonus token enters on the next cycle.
					slot.ple_history.advance(row_in.row.token);
					for (auto i = std::size_t{0}; i < row_res.spec_outcome.accepted_drafts && i < row_res.spec_outcome.committed_tokens.size(); ++i) {
						slot.ple_history.advance(row_res.spec_outcome.committed_tokens[i]);
					}
					auto const next_depth = recommended_next_depth(slot, decode_in->rows.size());
					scheduler_->set_draft_depth(row_in.row.request, next_depth);
				}
			}
		}
		if (prefill_in && prefill_next_ple) {
			if (auto found = slots_.find(prefill_in->chunk.request.bits); found != slots_.end()) {
				found->second.ple_history = *prefill_next_ple;
			}
		}

		auto post_ops = KvCollector{};
		auto settled_events = scheduler_->settle(post_ops, outcome.done);
		record_kv_op_telemetry(post_ops.ops);
		if (!post_ops.ops.empty()) {
			if (auto const applied = backend_.apply_kv(*hardware_, post_ops.ops); !applied) {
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
		auto const active = core::narrow<std::size_t>(std::ranges::count_if(facts.slots, [](auto const& slot) {
			return !std::holds_alternative<sched::Vacant>(slot);
		}));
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
		auto snap = openai::Snapshot{.slots = {}, .queued = facts.queued, .pool = facts.pool, .counters = facts.counters};
		auto const tag_of = [this](sched::RequestHandle handle) -> std::string {
			auto const found = slots_.find(handle.bits);
			return found != slots_.end() ? found->second.tag : std::string{"unknown"};
		};
		for (auto idx = std::size_t{0}; idx < model::slots; ++idx) {
			snap.slots[idx] = core::match(
			    facts.slots[idx],
			    [&](sched::Prefilling const& p) -> openai::SlotView<std::string> {
				    return openai::Prefilling<std::string>{
				        .tag = tag_of(p.request),
				        .prompt_tokens = p.prompt_tokens,
				        .cached_tokens = p.cached_tokens,
				        .prefilled_tokens = p.prefilled_tokens,
				    };
			    },
			    [&](sched::Decoding const& d) -> openai::SlotView<std::string> {
				    return openai::Decoding<std::string>{
				        .tag = tag_of(d.request),
				        .prompt_tokens = d.prompt_tokens,
				        .cached_tokens = d.cached_tokens,
				        .generated_tokens = d.generated_tokens,
				    };
			    },
			    [](sched::Vacant const&) -> openai::SlotView<std::string> { return openai::Vacant{}; },
			    [](sched::Finishing const&) -> openai::SlotView<std::string> { return openai::Vacant{}; });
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

	/** Reads the current Layer-2 PLE n-gram history of a live request (for testing per-slot PLE isolation & rollback). */
	[[nodiscard]] auto ple_history_of(sched::RequestHandle handle) const -> std::optional<ple::PleHistory> {
		auto const found = slots_.find(handle.bits);
		return found == slots_.end() ? std::nullopt : std::optional{found->second.ple_history};
	}

private:
	BasicRuntime(Backend backend, BakedBundle bundle, RuntimeConfig config, spec::ControllerConfig spec_cfg,
	             DeviceHardware hardware, tokenizer::Tokenizer tokenizer, grammar::Vocabulary vocab, ple::Prefetcher prefetcher)
	    : backend_{std::move(backend)},
	      bundle_{std::move(bundle)},
	      config_{config},
	      spec_config_{spec_cfg},
	      hardware_{std::make_unique<DeviceHardware>(std::move(hardware))},
	      tokenizer_{std::move(tokenizer)},
	      grammar_vocab_{std::move(vocab)},
	      ple_prefetcher_{prefetcher},
	      ple_ring_{std::make_unique<ple::StagingRing<ple_ring_slots>>(qwen4_prefill::default_max_chunk_tokens *
	                                                                   ple::token_bytes(prefetcher.format()))},
	      scheduler_{std::make_unique<SchedulerType>(config.profile.kv_format)} {}

	auto record_kv_op_telemetry(std::span<kv::Command const> ops) -> void {
		for (auto const& op : ops) {
			if (std::holds_alternative<kv::ParkSnapshot>(op)) {
				host_slab_parks_total_ += 1;
			} else if (std::holds_alternative<kv::RestoreSnapshot>(op)) {
				host_slab_restores_total_ += 1;
				prefix_cache_host_hits_ += 1;
			}
		}
	}

	auto record_spec_source(spec::DraftSource source) -> void {
		switch (source) {
		case spec::DraftSource::SuffixWide: spec_histogram_.suffix_wide += 1; return;
		case spec::DraftSource::GrammarJumpForward: spec_histogram_.grammar_jump_forward += 1; return;
		case spec::DraftSource::Dflash2: spec_histogram_.dflash2 += 1; return;
		case spec::DraftSource::NativeMtp: spec_histogram_.native_mtp += 1; return;
		case spec::DraftSource::None: spec_histogram_.no_draft += 1; return;
		}
		std::unreachable();
	}

	[[nodiscard]] auto recommended_next_depth(SlotExecution const& slot, std::size_t active_streams) const -> sched::Count {
		auto const fair = sched::max_drafts_per_slot(active_streams, sched::max_verify_rows);
		// Solo streams keep full Wide-64 headroom for SuffixWide / Jump-Forward; SpecController clamps DFlash2/MTP per step.
		if (active_streams <= 1) {
			return fair;
		}
		auto depth = sched::Count{0};
		if (slot.grammar && slot.grammar_state == GrammarState::Healthy) {
			depth = fair;
		}
		if (config_.profile.mtp == model::MtpMode::Included) {
			if (auto const rec = slot.spec_controller->tracker().recommended_mtp_depth(fair)) {
				depth = std::max<sched::Count>(depth, *rec);
			}
		}
		if (slot.spec_controller->tracker().ewma(spec::DraftSource::SuffixWide) >= 1.0) {
			depth = std::max<sched::Count>(depth, fair);
		}
		return std::min(depth, fair);
	}

	auto handle_grammar_fault(sched::RequestHandle request, SlotExecution& slot, grammar::MatchError err,
	                          std::vector<RequestOutput>& outputs) -> void {
		slot.grammar_state = GrammarState::Faulted;
		if (openai::outgrown(err)) {
			outputs.push_back(RequestOutput{.request = request, .output = openai::Overran{.fault = err}});
		}
		scheduler_->cancel(request);
	}

	[[nodiscard]] auto build_prefill_input(sched::Chunk const& chunk, std::chrono::steady_clock::time_point deadline,
	                                       std::vector<RequestOutput>& outputs) -> core::Result<PrefillStepInput, EngineError> {
		auto found = slots_.find(chunk.request.bits);
		core::invariant(found != slots_.end());
		auto& slot = found->second;
		auto constraint = StepConstraint::Unconstrained;
		auto grammar_masks = std::array<std::vector<std::uint32_t>, model::cards>{};
		auto forced_first = std::optional<tokenizer::Id>{};
		if (slot.grammar && slot.grammar_state == GrammarState::Healthy && chunk.read == sched::Read::Last) {
			auto& matcher = slot.grammar.value();
			auto const mask = matcher.mask(grammar_vocab_);
			if (!mask) {
				handle_grammar_fault(chunk.request, slot, mask.error(), outputs);
			} else {
				constraint = StepConstraint::Constrained;
				for (auto c = std::size_t{0}; c < model::cards; ++c) {
					auto const card = c == 0 ? model::Card::Zero : model::Card::One;
					auto const sp = matcher.card_mask_u32(card);
					grammar_masks[c].assign(sp.begin(), sp.end());
				}
				auto const allowed = sample_allowed_tokens(*mask, 1);
				if (!allowed.empty()) {
					forced_first = allowed.front();
				}
			}
		}
		return PrefillStepInput{
		    .profile = config_.profile,
		    .chunk = chunk,
		    .sampling_rule = slot.sampling_rule,
		    .reply_mode = slot.reply_mode,
		    .presence_penalty = slot.presence_penalty,
		    .constraint = constraint,
		    .presence_bitset = slot.presence_penalty > 0.0 ? slot.presence_words : std::vector<std::uint32_t>{},
		    .grammar_masks = std::move(grammar_masks),
		    .ple_staging_offset = 0,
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
			auto grammar_masks = std::array<std::vector<std::uint32_t>, model::cards>{};
			auto allowed_hint = std::vector<tokenizer::Id>{};
			auto grammar_view = std::optional<spec::ActiveGrammarView>{};
			if (slot.grammar && slot.grammar_state == GrammarState::Healthy) {
				auto& matcher = slot.grammar.value();
				auto const mask = matcher.mask(grammar_vocab_);
				if (!mask) {
					handle_grammar_fault(row.request, slot, mask.error(), outputs);
				} else {
					constraint = StepConstraint::Constrained;
					for (auto c = std::size_t{0}; c < model::cards; ++c) {
						auto const card = c == 0 ? model::Card::Zero : model::Card::One;
						auto const sp = matcher.card_mask_u32(card);
						grammar_masks[c].assign(sp.begin(), sp.end());
					}
					allowed_hint = sample_allowed_tokens(*mask, 16);
					grammar_view.emplace(spec::ActiveGrammarView{.matcher = matcher, .vocabulary = grammar_vocab_});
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
			auto pres_cards = std::array<std::vector<std::uint32_t>, model::cards>{};
			if (slot.presence_penalty > 0.0 && slot.presence_words.size() == presence_full_words) {
				auto const sp = std::span<std::uint32_t const>{slot.presence_words};
				pres_cards[0].assign(sp.first(presence_card_words).begin(), sp.first(presence_card_words).end());
				pres_cards[1].assign(sp.subspan(presence_card_words, presence_card_words).begin(),
				                     sp.subspan(presence_card_words, presence_card_words).end());
			}
			rows.push_back(DecodeRowInput{
			    .row = row,
			    .planned_spec = std::move(*planned_spec),
			    .sampling_rule = slot.sampling_rule,
			    .reply_mode = slot.reply_mode,
			    .presence_penalty = slot.presence_penalty,
			    .constraint = constraint,
			    .presence_bitsets = std::move(pres_cards),
			    .grammar_masks = std::move(grammar_masks),
			    .allowed_sample_hint = std::move(allowed_hint),
			});
		}
		return DecodeStepInput{
		    .profile = config_.profile,
		    .batch = batch,
		    .rows = std::move(rows),
		    .ple_staging_offset = 0,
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
			if (slot.presence_penalty > 0.0 && tok < model::vocab) {
				if (slot.presence_words.empty()) {
					slot.presence_words.resize(presence_full_words, 0U);
				}
				slot.presence_words[tok >> 5U] |= (std::uint32_t{1} << (tok & 31U));
			}
			if (slot.grammar && slot.grammar_state == GrammarState::Healthy && !slot.grammar.value().ended()) {
				auto const stepped = slot.grammar.value().advance(grammar_vocab_, tok);
				if (!stepped) {
					handle_grammar_fault(generated.request, slot, stepped.error(), outputs);
					return;
				}
			}
			if (slot.reply) {
				auto produced = slot.reply.value().feed(tokenizer_, tok);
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
			auto const usage = slot.reply ? std::optional{slot.reply->usage_of(finished.usage)} : std::nullopt;
			outputs.push_back(RequestOutput{.request = finished.request, .output = openai::Cancelled{.usage = usage}});
		} else if (slot.reply) {
			auto ending = std::holds_alternative<sched::Stopped>(finished.ending)
			                  ? openai::Ending{std::get<sched::Stopped>(finished.ending)}
			                  : openai::Ending{std::get<sched::Truncated>(finished.ending)};
			auto produced = slot.reply->end(tokenizer_, openai::Finish{.ending = std::move(ending), .usage = finished.usage});
			for (auto& out : produced) {
				outputs.push_back(RequestOutput{.request = finished.request, .output = std::move(out)});
			}
		}
		// Destroying `SlotExecution` destroys its reply-scoped `PresenceSet` and bitset, preventing cross-turn leakage.
		slots_.erase(found);
	}

	Backend backend_;
	BakedBundle bundle_;
	RuntimeConfig config_;
	spec::ControllerConfig spec_config_;
	std::unique_ptr<DeviceHardware> hardware_;
	tokenizer::Tokenizer tokenizer_;
	grammar::Vocabulary grammar_vocab_;
	ple::Prefetcher ple_prefetcher_;
	std::unique_ptr<ple::StagingRing<ple_ring_slots>> ple_ring_;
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
