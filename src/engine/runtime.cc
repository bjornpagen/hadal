// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:runtime;

import std;
import engine.chat;
import engine.core;
import engine.driver;
import engine.grammar;
import engine.hugepage;
import engine.json;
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
import :timing;

namespace engine::engine {

/** Explicit runtime configuration supplied by the caller; carries zero hidden library defaults. */
export struct RuntimeConfig {
	spec::SamConfig sam_config;
	std::chrono::milliseconds step_deadline;
};

/** Cumulative step counts per speculative tier. */
export struct SpecHistogram {
	std::uint64_t suffix_wide;
	std::uint64_t grammar_jump_forward;
	std::uint64_t dflash2;
	std::uint64_t no_draft;

	[[nodiscard]] constexpr auto operator==(SpecHistogram const&) const -> bool = default;
};

using openai::PhaseTimes;

/** Synchronous request diagnostics. */
export struct RuntimeStatus {
	model::WeightTier weight_tier;
	model::DenseFormat dense_format;
	model::KvFormat kv_format;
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
	PhaseTimes decode_wall, prefill_wall;

	[[nodiscard]] constexpr auto operator==(RuntimeStatus const&) const -> bool = default;
};

/** One request submitted to `BasicRuntime`. */
export struct RuntimeRequest {
	std::string tag;
	sched::Submission submission;
	std::optional<grammar::Matcher> grammar;
	std::optional<openai::Reply> reply;
	json::Logprobs logprobs = json::Logprobs::Off;
	std::uint8_t top_logprobs = 0;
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

using Constraint = std::variant<std::monostate, grammar::Matcher, openai::Overran>;

/** The scheduler owns the token context. The suffix drafter exists only once decoding starts. */
struct SlotExecution {
	std::unique_ptr<ReplyPresence> presence;
	std::optional<spec::SpecController> spec_controller;
	std::chrono::steady_clock::time_point queued = profile_stamp();
	std::string tag;
	std::optional<openai::Reply> reply;
	Constraint grammar;
	json::Logprobs logprobs;
	std::uint8_t top_logprobs;
};

export [[nodiscard]] auto build_token_logprob(tokenizer::Tokenizer const& tokenizer, RowScores const& scored, std::uint8_t top_k)
    -> json::TokenLogprob {
	static_assert(model::sampled_vocabulary == tokenizer::vocabulary);
	auto const piece = [&tokenizer](TokenScore score) -> json::TopLogprob {
		auto const raw = tokenizer.token(score.id).value();
		auto bytes = raw | std::views::transform([](char c) { return std::bit_cast<std::uint8_t>(c); });
		return {.token = core::utf8::valid(raw) ? std::string{raw} : tokenizer.decode(std::array{score.id}).value(),
		        .logprob = score.logprob, .bytes = std::ranges::to<std::vector>(bytes), .token_id = score.id};
	};
	auto emitted = piece(scored.emitted);
	auto const top = std::span{scored.top}.first(std::min<std::size_t>(top_k, scored.count));
	auto tops = top | std::views::transform([&](TokenScore c) { return c.id == scored.emitted.id ? emitted : piece(c); }) |
	            std::ranges::to<std::vector>();
	return {.token = std::move(emitted.token), .logprob = emitted.logprob, .bytes = std::move(emitted.bytes), .top_logprobs = std::move(tops)};
}

/** Minimal `kv::Device` collector capturing geometry-independent `kv::Command` ops directly. */
struct KvCollector {
	std::vector<kv::Command> ops;
	auto apply(kv::Command command) -> void { ops.push_back(std::move(command)); }
};

static_assert(kv::Device<KvCollector>);

[[nodiscard]] auto verify_machine(driver::Driver const& drv, model::VramBudget const& budget)
    -> core::Result<std::pair<driver::ManagementSession, std::array<driver::CardFacts, model::cards>>, EngineError> {
	auto const probed = driver::census(drv.cuda);
	if (!probed) {
		return std::unexpected(from_device_error(probed.error()));
	}
	if (probed->driver_version < driver::required_cuda_driver_version) {
		return refuse(EngineFault::WrongMachine,
		              std::format("CUDA driver {} is older than required {}", probed->driver_version, driver::required_cuda_driver_version));
	}
	if (probed->cards.size() != model::cards) {
		return refuse(EngineFault::WrongMachine,
		              std::format("expected {} sm_86 RTX 3090 GPUs, found {}", model::cards, probed->cards.size()));
	}

	constexpr auto expected_sm = ptx::abi.header.sm;
	constexpr auto expected_sms = core::narrow<int>(model::sm86_sms);
	auto const required_vram = vmm_slab_bytes(budget);
	for (auto const& card : probed->cards) {
		// A remote root would route the full snapshot over the socket interconnect. Unknown locality is also refused.
		if (card.host_numa != 0) {
			return refuse(EngineFault::WrongMachine, std::format("GPU {} reports host NUMA node {}, expected 0", card.ordinal, card.host_numa));
		}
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
		for (auto link = std::uint32_t{0}; link < driver::nvlink_links_per_card; ++link) {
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

[[nodiscard]] auto bring_up_hardware(driver::Driver const& drv, RuntimeConfig const& config, model::VramBudget const& budget,
                                     auto& bundle) -> core::Result<DeviceHardware, EngineError> {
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

	// Keep both ranks' resources together. On failure, release the first before either context goes away.
	auto const acquire = [](auto get) -> core::Result<std::array<typename decltype(get(0UZ))::value_type, model::cards>, EngineError> {
		static_assert(model::cards == 2);
		auto first = get(0UZ);
		if (!first) { return std::unexpected(from_device_error(first.error())); }
		auto second = get(1UZ);
		if (!second) { return std::unexpected(from_device_error(second.error())); }
		return std::array{std::move(*first), std::move(*second)};
	};
	auto const stream = [&](std::size_t c) { return contexts[c].create_stream(); };
	auto compute_streams = acquire(stream);
	if (!compute_streams) { return std::unexpected(compute_streams.error()); }
	auto transfer_streams = acquire(stream);
	if (!transfer_streams) { return std::unexpected(transfer_streams.error()); }
	auto completions = acquire([&](std::size_t c) { return contexts[c].create_event(); });
	if (!completions) { return std::unexpected(completions.error()); }
	auto const markers = [&]<driver::Timing Mode> {
		if constexpr (Mode == driver::Timing::On) { return acquire([&](auto i) { return contexts[i].create_timed_event(); }); }
		else { return core::Result<std::array<driver::TimedEvent, 0>, EngineError>{std::in_place}; }
	};
	auto phase_begin = markers.template operator()<phase_timing>();
	if (!phase_begin) { return std::unexpected(phase_begin.error()); }
	auto phase_end = markers.template operator()<phase_timing>();
	if (!phase_end) { return std::unexpected(phase_end.error()); }
	auto mega = acquire([&](std::size_t c) { return contexts[c].load<qwen4_mega::MegaProgram>(); });
	if (!mega) { return std::unexpected(mega.error()); }
	auto prefill = acquire([&](std::size_t c) { return contexts[c].load<qwen4_prefill::PrefillProgram>(); });
	if (!prefill) { return std::unexpected(prefill.error()); }
	auto draft = acquire([&](std::size_t c) { return contexts[c].load<qwen4_draft::DraftProgram>(); });
	if (!draft) { return std::unexpected(draft.error()); }

	auto const w_bytes = weights_vmm_bytes(budget);
	auto const kv_bytes = model::allocated(budget.pool_blocks * budget.kv_block_bytes);
	auto weights_slabs = acquire([&](std::size_t c) { return contexts[c].allocate_vmm(w_bytes); });
	if (!weights_slabs) { return std::unexpected(weights_slabs.error()); }
	auto state_slabs = acquire([&](std::size_t c) { return contexts[c].allocate_vmm(budget.slot_state, contexts[1 - c]); });
	if (!state_slabs) { return std::unexpected(state_slabs.error()); }
	auto kv_slabs = acquire([&](std::size_t c) { return contexts[c].allocate_vmm(kv_bytes); });
	if (!kv_slabs) { return std::unexpected(kv_slabs.error()); }
	auto workspace_slabs = acquire([&](std::size_t c) { return contexts[c].allocate_vmm(model::workspace_bytes, contexts[1 - c]); });
	if (!workspace_slabs) { return std::unexpected(workspace_slabs.error()); }

	constexpr auto pinned = [](hugepage::PageSize size) {
		return hugepage::AllocationPolicy{.page_size = size, .numa = hugepage::NumaPolicy::Node0, .lock = hugepage::MemoryLock::LockAll};
	};
	constexpr auto aux = pinned(hugepage::PageSize::Size2MiB);
	static_assert(kv::host_ple_bytes == model::prefill_max_chunk_tokens * ple::token_bytes(ple::PleFormat::Fp8E4m3));
	static_assert(model::divide_up(sizeof(HostControls), hugepage::page_bytes) == kv::host_control_pages);
	static_assert(model::divide_up(sizeof(qwen4_mega::StepResults), hugepage::page_bytes) == kv::host_result_pages);
	auto host_dma = contexts[0].allocate_mapped_slab(kv::host_dma_bytes, pinned(hugepage::PageSize::Size1GiB));
	if (!host_dma) { return std::unexpected(from_device_error(host_dma.error())); }
	auto host_embed = contexts[0].allocate_mapped_slab(model::embed_host_bytes, aux);
	if (!host_embed) { return std::unexpected(from_device_error(host_embed.error())); }
	auto host_df2_pred = contexts[0].allocate_mapped_slab(kv::host_pred_bytes, aux);
	if (!host_df2_pred) { return std::unexpected(from_device_error(host_df2_pred.error())); }
	auto ple_slab = contexts[0].allocate_mapped_slab(kv::host_ple_bytes, aux);
	if (!ple_slab) { return std::unexpected(from_device_error(ple_slab.error())); }
	auto host_ctrl = contexts[0].allocate_mapped<HostControls, 1>(aux);
	if (!host_ctrl) { return std::unexpected(from_device_error(host_ctrl.error())); }
	auto results = contexts[0].allocate_mapped<qwen4_mega::StepResults, 1>(aux);
	if (!results) { return std::unexpected(from_device_error(results.error())); }

	// Startup owns the first window of the empty KV spill slab until both transfers complete.
	static_assert(kv::host_dma_bytes >= weight_upload_chunk_bytes);
	auto weight_tables = upload_bundle_weights(bundle, contexts, *transfer_streams, *completions, *weights_slabs, *state_slabs,
	                                           *workspace_slabs, *host_embed, *host_df2_pred, *host_dma,
	                                           std::max(config.step_deadline, std::chrono::milliseconds{30000}));
	if (!weight_tables) {
		return std::unexpected(weight_tables.error());
	}

	return DeviceHardware{
	    .management = std::move(mgmt),
	    .contexts = std::move(contexts),
	    .compute_streams = std::move(*compute_streams),
	    .transfer_streams = std::move(*transfer_streams),
	    .completions = std::move(*completions),
	    .phase_begin = *std::move(phase_begin),
	    .phase_end = *std::move(phase_end),
	    .mega_programs = std::move(*mega),
	    .prefill_programs = std::move(*prefill),
	    .draft_programs = std::move(*draft),
	    .weights_slabs = std::move(*weights_slabs),
	    .state_slabs = std::move(*state_slabs),
	    .kv_pool_slabs = std::move(*kv_slabs),
	    .workspace_slabs = std::move(*workspace_slabs),
	    .host_embed_slab = std::move(*host_embed),
	    .host_df2_pred_slab = std::move(*host_df2_pred),
	    .ple_staging_slab = std::move(*ple_slab),
	    .host_dma_slab = std::move(*host_dma),
	    .host_control_slab = std::move(*host_ctrl),
	    .step_results = std::move(*results),
	    .weight_tables = std::move(*weight_tables),
	    .ple_weight_scale = bundle.ple_weight_scale(),
	};
}

/**
 * Dual-RTX-3090 Qwen4-35B-A3B runtime coordinator parameterized over `DeviceBackend` and KV pool geometry `G`.
 * Owns verified hardware handles, the mapped `<stem>.host.qw4i` bundle, scheduler, KV pool, two-tier prefix cache,
 * per-request `SpecController`, per-reply `PresenceSet`, and token-ID reply parsers.
 */
export template<DeviceBackend Backend, kv::Geometry G>
class BasicRuntime {
public:
	using SchedulerType = sched::BasicScheduler<G, sched::max_verify_rows, sched::tuning>;

	[[nodiscard]] static auto open(Backend backend, Backend::Bundle bundle, RuntimeConfig config)
	    -> core::Result<BasicRuntime, EngineError> {
		// A physical backend must use exactly the pool and snapshot geometry of its weight and KV precision.
		if constexpr (requires { backend.accepts_geometry(G, model::tier_a_budget); }) {
			if (!backend.accepts_geometry(G, model::tier_a_budget)) {
				return refuse(EngineFault::TierMismatch, "KV geometry disagrees with the compiled precision profile");
			}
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
		auto hw = bring_up_hardware(*drv, config, model::tier_a_budget, bundle);
		if (!hw) {
			return std::unexpected(hw.error());
		}
		auto tok = tokenizer::load();
		if (!tok) {
			return refuse(EngineFault::RuntimeFailed,
			              std::format("embedded tokenizer failed to load (defect {})", std::to_underlying(tok.error().defect)));
		}
		auto vocab = grammar::engine_vocabulary(*tok);
		return BasicRuntime{std::move(backend), std::move(bundle), config, *spec_cfg,
		                    std::move(*hw),     std::move(*tok),   std::move(vocab)};
	}

	BasicRuntime(BasicRuntime const&) = delete;
	auto operator=(BasicRuntime const&) -> BasicRuntime& = delete;
	BasicRuntime(BasicRuntime&&) noexcept = default;
	auto operator=(BasicRuntime&&) noexcept -> BasicRuntime& = default;
	~BasicRuntime() = default;

	[[nodiscard]] auto tokenizer() const -> tokenizer::Tokenizer const& { return tokenizer_; }
	[[nodiscard]] auto grammar_vocabulary() const -> grammar::Vocabulary const& { return grammar_vocab_; }
	[[nodiscard]] auto bundle() const -> Backend::Bundle const& { return bundle_; }
	[[nodiscard]] auto config() const -> RuntimeConfig const& { return config_; }
	[[nodiscard]] auto scheduler() const -> SchedulerType const& { return *scheduler_; }
	[[nodiscard]] auto backend() -> Backend& { return backend_; }
	[[nodiscard]] auto backend() const -> Backend const& { return backend_; }
	[[nodiscard]] auto hardware() -> DeviceHardware& { return *hardware_; }
	[[nodiscard]] auto hardware() const -> DeviceHardware const& { return *hardware_; }
	[[nodiscard]] auto has_work() const -> bool { return !slots_.empty(); }

	/** Submits a prepared request, allocating its fresh per-reply `PresenceSet`. */
	[[nodiscard]] auto submit_request(RuntimeRequest request) -> core::Result<sched::Submitted, sched::SubmitError> {
		auto const penalty = static_cast<float>(sampling::presence_penalty_of(request.submission.sampling));
		auto submitted = scheduler_->submit(std::move(request.submission));
		if (!submitted) {
			return std::unexpected(submitted.error());
		}
		auto constraint = Constraint{};
		if (request.grammar) {
			constraint = *std::move(request.grammar);
			refresh_mask(submitted->request, constraint);
		}
		slots_.emplace(submitted->request.bits,
		               SlotExecution{
		                   .presence = std::make_unique<ReplyPresence>(penalty),
		                   .spec_controller = std::nullopt,
		                   .tag = std::move(request.tag),
		                   .reply = std::move(request.reply),
		                   .grammar = std::move(constraint),
		                   .logprobs = request.logprobs,
		                   .top_logprobs = request.top_logprobs,
		               });
		return *submitted;
	}

	/** Cancels a live or queued request at the next cycle boundary. */
	auto cancel_request(sched::RequestHandle handle) -> void {
		scheduler_->cancel(handle);
	}

	/** Executes one scheduled cycle: KV DMA + linear PLE staging -> concurrent dual-card launch -> settle. */
	[[nodiscard]] auto step() -> core::Result<StepOutcome, EngineError> {
		auto pre_ops = KvCollector{};
		auto planned = scheduler_->plan(pre_ops);
		auto outputs = std::vector<RequestOutput>{};
		auto all_events = std::move(planned.events);

		for (auto const& ev : all_events) {
			if (auto const admitted = core::alternative<sched::Admitted>(ev)) {
				(admitted->cached > 0 ? prefix_cache_hits_ : prefix_cache_misses_) += 1;
				if constexpr (phase_timing == driver::Timing::On) {
					++hardware_->profile.admissions;
					hardware_->profile.queue += profile_stamp() - slots_.at(admitted->request.bits).queued;
				}
			} else if (auto const finished = core::alternative<sched::Finished>(ev)) {
				emit_finished(*finished, outputs);
			} else if constexpr (phase_timing == driver::Timing::On) {
				if (auto const paused = core::alternative<sched::Paused>(ev)) { slots_.at(paused->request.bits).queued = profile_stamp(); }
			}
		}

		// A restored slot's draft ring must be in place before selecting proposals.
		if (auto applied = apply_kv(pre_ops.ops); !applied) { return std::unexpected(std::move(applied.error())); }
		if (!planned.cycle) {
			return StepOutcome{.progress = StepProgress::Idle, .outputs = std::move(outputs), .events = std::move(all_events)};
		}

		using Clock = std::chrono::steady_clock;
		auto const deadline = Clock::now() + config_.step_deadline;
		// These spans run on the GPUs. They overlap host submission, so never add them to scheduler time.
		auto const launch = [&](auto submit) -> core::Result<void, EngineError> {
			if constexpr (phase_timing == driver::Timing::On) {
				auto const mark = [&](PhaseEvents const& events) {
					return both_cards([&](auto c) { return events[c].record(hardware_->compute_streams[c]).transform_error(from_device_error); });
				};
				if (auto r = mark(hardware_->phase_begin); !r) { return r; }
				if (auto r = submit(); !r) { return r; }
				auto result = mark(hardware_->phase_end);
				// Timing failures can occur after both kernels have acquired the launch buffers.
				if (!result) {
					if (auto r = wait_streams(*hardware_, hardware_->compute_streams, deadline, "profile"); !r) { return r; }
				}
				return result;
			} else { return submit(); }
		};
		auto const sample = [&](auto& stream_times) {
			return both_cards([&](auto c) -> core::Result<void, EngineError> {
				auto const& start = hardware_->phase_begin[c];
				auto const& end = hardware_->phase_end[c];
				for (auto const& events : {std::cref(hardware_->phase_begin), std::cref(hardware_->phase_end)}) {
					auto done = events.get()[c].wait_until(deadline);
					if (!done) { return std::unexpected(from_device_error(done.error())); }
					if (*done != driver::EventState::Complete) { return refuse(EngineFault::RuntimeFailed, "profile event timed out"); }
				}
				auto const duration = end.since(start);
				if (!duration) { return std::unexpected(from_device_error(duration.error())); }
				if (!*duration) { return refuse(EngineFault::RuntimeFailed, "profile interval unavailable"); }
				stream_times[c] += std::chrono::duration_cast<std::chrono::nanoseconds>(**duration);
				return {};
			});
		};
		// Waiting after the last launch alone misses speculative work and device progress during enqueue.
		auto const charge = [](PhaseTimes& times, Clock::time_point start, Clock::time_point submitting,
		                       Clock::time_point queued, std::chrono::nanoseconds replay) {
			auto const end = Clock::now();
			times.prepare += submitting - start;
			times.submit += queued - submitting;
			times.finish += end - queued - replay;
			times.replay += replay;
			return std::max(std::chrono::nanoseconds{1}, end - start);
		};

		auto const both = core::alternative<sched::Both>(*planned.cycle);
		auto const decoding = both ? std::optional<sched::Batch&>{both->batch} : core::alternative<sched::Batch>(*planned.cycle);
		auto const prefill = both ? std::optional<sched::Chunk&>{both->chunk} : core::alternative<sched::Chunk>(*planned.cycle);

		auto const table = bundle_.ple_bytes();
		auto const fetch = ple::Prefetcher{bundle_.ple_format()};
		auto const stage = [&](std::span<std::byte>& dst, ple::PleHistory& history, std::span<tokenizer::Id const> tokens)
		    -> core::Result<void, EngineError> {
			auto const gathered = backend_.gather_ple(fetch, table, tokens, history, dst);
			if (!gathered) { return std::unexpected(from_ple_error(gathered.error())); }
			dst = dst.subspan(*gathered);
			return {};
		};

		auto const presence = [&](sched::RequestHandle request) -> ReplyPresence const& { return *slots_.at(request.bits).presence; };
		// Prefill reuses the control DMA source and the GDN replay arena. Both ranks must have committed first.
		auto decode_rows = std::vector<DecodeRowInput>{};
		auto decode_out = std::optional<DecodeStepOutput>{};
		auto batch_done = std::optional<sched::BatchDone>{};
		if (decoding) {
			auto const start = Clock::now();
			auto decode_in = build_decode_input(*decoding, deadline);
			if (!decode_in) { return std::unexpected(decode_in.error()); }
			auto dst = hardware_->ple_staging_slab.host();
			for (auto const& r : decode_in->rows) {
				// The slot's anchor advances the history for its proposals only. Rows share staging in launch order.
				auto const context = scheduler_->context(r.row.request);
				auto history = ple::history_after({}, context.first(r.row.position));
				for (auto const tokens : {context.last(1), std::span{r.proposals}}) {
					if (auto ok = stage(dst, history, tokens); !ok) { return std::unexpected(ok.error()); }
				}
			}
			auto const submitting = Clock::now();
			if (auto r = launch([&] { return backend_.launch_decode(*hardware_, *decode_in, presence); }); !r) { return std::unexpected(r.error()); }
			auto const queued = Clock::now();
			auto dec = backend_.complete_decode(*hardware_, *decode_in);
			if (!dec) { return std::unexpected(dec.error()); }
			batch_done.emplace(sched::BatchDone{.rows = {}, .took = charge(decode_wall_, start, submitting, queued, dec->replay)});
			if constexpr (phase_timing == driver::Timing::On) {
				if (auto r = sample(hardware_->profile.decode_stream); !r) { return std::unexpected(r.error()); }
			}
			decode_rows = std::move(decode_in->rows);
			decode_out = std::move(*dec);
		}

		auto prefill_request = std::optional<sched::RequestHandle>{};
		auto pre_out = std::optional<PrefillStepOutput>{};
		auto chunk_done = std::optional<sched::ChunkDone>{};
		if (prefill) {
			auto const start = Clock::now();
			auto const& slot = slots_.at(prefill->request.bits);
			auto input = PrefillStepInput{.chunk = std::move(*prefill), .grammar_masks = {}, .deadline = deadline, .logprobs = slot.logprobs};
			auto const& chunk = input.chunk;
			if (auto const matcher = core::alternative<grammar::Matcher>(slot.grammar); matcher && chunk.read == sched::Read::Last) {
				input.grammar_masks.emplace(hardware_->host_control_slab.host().front(), *matcher, 0UZ);
			}
			auto dst = hardware_->ple_staging_slab.host();
			auto history = ple::history_after({}, scheduler_->context(chunk.request).first(chunk.from));
			if (auto ok = stage(dst, history, chunk.tokens); !ok) { return std::unexpected(ok.error()); }
			auto const submitting = Clock::now();
			if (auto r = launch([&] { return backend_.launch_prefill(*hardware_, input, presence); }); !r) { return std::unexpected(r.error()); }
			auto const queued = Clock::now();
			auto pre = backend_.complete_prefill(*hardware_, input);
			if (!pre) { return std::unexpected(pre.error()); }
			chunk_done.emplace(sched::ChunkDone{.sampled = pre->sampled, .took = charge(prefill_wall_, start, submitting, queued, {})});
			if constexpr (phase_timing == driver::Timing::On) {
				if (auto r = sample(hardware_->profile.prefill_stream); !r) { return std::unexpected(r.error()); }
			}
			prefill_request = chunk.request;
			pre_out = std::move(*pre);
		}

		if (decode_out) {
			core::invariant(decode_rows.size() == decode_out->rows.size());
			auto& batch = batch_done.value();
			batch.rows.reserve(decode_out->rows.size());
			for (auto [row_in, row_res] : std::views::zip(decode_rows, decode_out->rows)) {
				auto& slot = slots_.at(row_in.row.request.bits);
				auto& outcome = row_res.spec_outcome;
				auto const settled = slot.spec_controller.value().on_verified(tokenizer_, row_in.source, row_in.proposals.size(), outcome);
				if (!settled) { return std::unexpected(from_spec_error(settled.error())); }
				scheduler_->set_draft_depth(row_in.row.request, recommended_next_depth(slot, decode_rows.size()));
				batch.rows.push_back({.tokens = std::move(outcome.committed_tokens),
				                      .drafted_count = row_in.proposals.size(), .accepted_drafts = outcome.accepted_drafts});
			}
		}
		auto const done = batch_done && chunk_done ? sched::Done{sched::BothDone{.batch = *std::move(batch_done), .chunk = *chunk_done}}
		                 : batch_done              ? sched::Done{*std::move(batch_done)}
		                                           : sched::Done{chunk_done.value()};
		auto post_ops = KvCollector{};
		auto settled_events = scheduler_->settle(post_ops, done);
		if (auto applied = apply_kv(post_ops.ops); !applied) { return std::unexpected(std::move(applied.error())); }

		auto const scores_for = [&](sched::RequestHandle request) -> std::span<RowScores const> {
			if (prefill_request == request && pre_out && pre_out->scores) { return {&pre_out->scores.value(), 1}; }
			if (decode_out) {
				for (auto i = std::size_t{0}; i < decode_rows.size(); ++i) {
					if (decode_rows[i].row.request == request) { return decode_out->rows[i].scores; }
				}
			}
			return {};
		};
		for (auto& ev : settled_events) {
			if (auto const generated = core::alternative<sched::Generated>(ev)) {
				// A retired row settles its reserved anchor without producing a token for either output stream.
				if (std::holds_alternative<openai::Overran>(slots_.at(generated->request.bits).grammar)) { continue; }
				// A resumed prefill emits an anchor outside speculative verification.
				if (prefill_request == generated->request) {
					auto& controller = slots_.at(generated->request.bits).spec_controller;
					if (controller) {
						auto const ingested = controller->ingest_prompt(tokenizer_, generated->tokens);
						if (!ingested) { return std::unexpected(from_spec_error(ingested.error())); }
					}
				}
				auto const handled = handle_generated(*generated, scores_for(generated->request), outputs);
				if (!handled) { return std::unexpected(handled.error()); }
			} else if (auto const finished = core::alternative<sched::Finished>(ev)) { emit_finished(*finished, outputs); }
			all_events.push_back(std::move(ev));
		}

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
		auto const& host_slab = scheduler_->cache().host_slab();
		return RuntimeStatus{
		    .weight_tier = bundle_.weight_tier(),
		    .dense_format = bundle_.dense_format(),
		    .kv_format = bundle_.kv_format(),
		    .dflash2_mode = bundle_.dflash2_mode(),
		    .loaded_kernels_per_card = verified_kernels_per_card,
		    .active_streams = slots_.size() - facts.queued,
		    .queued_requests = facts.queued,
		    .vram_blocks_total = facts.pool.blocks,
		    .vram_blocks_used = facts.pool.used_blocks,
		    .vram_blocks_cached = facts.pool.cached_blocks,
		    .vram_blocks_free = scheduler_->pool().free_blocks(),
		    .host_slab_parked = host_slab.live_count(),
		    .host_slab_capacity = host_slab.capacity(),
		    .host_slab_parks_total = parked_.count,
		    .host_slab_restores_total = restored_.count,
		    .cumulative_cycles = facts.counters.cycles,
		    .cumulative_drafted_tokens = facts.counters.drafted_tokens,
		    .cumulative_accepted_tokens = facts.counters.accepted_tokens,
		    .prefix_cache_hits = prefix_cache_hits_,
		    .prefix_cache_misses = prefix_cache_misses_,
		    .prefix_cache_host_hits = restored_.count,
		    .spec_histogram = spec_histogram_,
		    .decode_wall = decode_wall_, .prefill_wall = prefill_wall_,
		};
	}

	/** Projects scheduler state into an `openai::Snapshot` for `GET /status`. */
	[[nodiscard]] auto openai_snapshot() const -> openai::Snapshot {
		auto const facts = scheduler_->facts();
		auto const& cache = scheduler_->cache();
		auto const& slab = cache.host_slab();
		auto snap = openai::Snapshot{.slots = {}, .queued = facts.queued, .pool = facts.pool, .counters = facts.counters,
		    .host = {.blocks = kv::host_dma_blocks, .used_blocks = slab.used_blocks(), .snapshots = slab.live_count(),
		             .capacity = slab.capacity(), .evictions = cache.host_evictions(), .parked = parked_, .restored = restored_},
		    .sources = bundle_.summary().sources, .decode_wall = decode_wall_, .prefill_wall = prefill_wall_};
		if constexpr (phase_timing == driver::Timing::On) { snap.profile = hardware_->profile; }
		for (auto [out, slot] : std::views::zip(snap.slots, facts.slots)) {
			if (auto const p = core::alternative<sched::Prefilling>(slot)) {
				out = openai::Prefilling<std::string>{.tag = slots_.at(p->request.bits).tag, .prompt_tokens = p->prompt_tokens,
				                                       .cached_tokens = p->cached_tokens, .prefilled_tokens = p->prefilled_tokens};
			} else if (auto const d = core::alternative<sched::Decoding>(slot)) {
				out = openai::Decoding<std::string>{.tag = slots_.at(d->request.bits).tag, .prompt_tokens = d->prompt_tokens,
				                                     .cached_tokens = d->cached_tokens, .generated_tokens = d->generated_tokens};
			}
		}
		return snap;
	}

	/** Borrows the per-reply `PresenceSet` of a live request (for testing reply-scoped presence isolation). */
	[[nodiscard]] auto presence_of(sched::RequestHandle handle) const -> std::optional<sampling::PresenceSet const&> {
		auto const found = slots_.find(handle.bits);
		if (found == slots_.end()) { return std::nullopt; }
		return found->second.presence->tokens;
	}

private:
	BasicRuntime(Backend backend, Backend::Bundle bundle, RuntimeConfig config, spec::ControllerConfig spec_cfg,
	             DeviceHardware hardware, tokenizer::Tokenizer tokenizer, grammar::Vocabulary vocab)
	    : backend_{std::move(backend)},
	      bundle_{std::move(bundle)},
	      config_{config},
	      spec_config_{spec_cfg},
	      hardware_{std::make_unique<DeviceHardware>(std::move(hardware))},
	      tokenizer_{std::move(tokenizer)},
	      grammar_vocab_{std::move(vocab)},
	      scheduler_{std::make_unique<SchedulerType>(bundle_.kv_format())} {}

	[[nodiscard]] auto apply_kv(std::span<kv::Command const> ops) -> core::Result<void, EngineError> {
		auto applied = backend_.apply_kv(*hardware_, ops);
		if (!applied) { return applied; }
		// Account completed payload across both ranks, excluding padding and incomplete index groups.
		auto const record = [](openai::HostTransfer& total, kv::SnapshotState state) {
			total.count += 1;
			total.bytes += model::cards * state.total_bytes_per_card();
		};
		for (auto const& op : ops) {
			if (auto const parked = core::alternative<kv::ParkSnapshot>(op)) { record(parked_, parked->state); }
			else if (auto const restored = core::alternative<kv::RestoreSnapshot>(op)) { record(restored_, restored->state); }
		}
		return applied;
	}

	auto record_spec_source(spec::DraftSource source) -> void {
		switch (source) {
		case spec::DraftSource::SuffixWide: spec_histogram_.suffix_wide += 1; return;
		case spec::DraftSource::GrammarJumpForward: spec_histogram_.grammar_jump_forward += 1; return;
		case spec::DraftSource::Dflash2: spec_histogram_.dflash2 += 1; return;
		case spec::DraftSource::None: spec_histogram_.no_draft += 1; return;
		}
		std::unreachable();
	}

	[[nodiscard]] auto recommended_next_depth(SlotExecution const& slot, std::size_t active_streams) const -> sched::Count {
		auto const fair = sched::max_drafts_per_slot(active_streams, sched::max_verify_rows);
		return active_streams <= 1 || std::holds_alternative<grammar::Matcher>(slot.grammar) ? fair : 0;
	}

	// An exhausted matcher cannot enter a cycle without a mask. The scheduler finish owns its sole terminal output.
	auto overrun(sched::RequestHandle request, Constraint& constraint, grammar::MatchError fault) -> void {
		core::invariant(openai::outgrown(fault) || fault.fault == grammar::MatchFault::NoContinuation);
		constraint = openai::Overran{.fault = fault};
		scheduler_->cancel(request);
	}

	auto refresh_mask(sched::RequestHandle request, Constraint& constraint) -> void {
		auto const mask = std::get<grammar::Matcher>(constraint).mask(grammar_vocab_);
		if (!mask) { overrun(request, constraint, mask.error()); }
		else if (mask->empty()) { overrun(request, constraint, {.fault = grammar::MatchFault::NoContinuation}); }
	}

	[[nodiscard]] auto build_decode_input(sched::Batch const& batch, std::chrono::steady_clock::time_point deadline)
	    -> core::Result<DecodeStepInput, EngineError> {
		auto rows = std::vector<DecodeRowInput>{};
		rows.reserve(batch.rows.size());
		auto& host = hardware_->host_control_slab.host().front();
		auto grammar_masks = std::optional<GrammarRows>{};
		auto packed = 0UZ;
		for (auto const& row : batch.rows) {
			auto& slot = slots_.at(row.request.bits);
			auto grammar_view = std::optional<spec::ActiveGrammarView>{};
			if (auto const matcher = core::alternative<grammar::Matcher>(slot.grammar)) {
				if (grammar_masks) { grammar_masks->append(host, *matcher); }
				else { grammar_masks.emplace(host, *matcher, packed); }
				grammar_view.emplace(spec::ActiveGrammarView{.matcher = *matcher, .vocabulary = grammar_vocab_});
			}
			auto const step_ctx = spec::StepContext{
			    .active_streams = batch.rows.size(),
			    .verify_row_budget = row.verify_rows(),
			    .dflash2 = spec::Dflash2Availability::Available,
			};
			// The first decode context includes the token sampled by prefill. Queued requests need no drafter.
			if (!slot.spec_controller) {
				auto controller = spec::SpecController::make(spec_config_);
				core::invariant(controller.has_value());
				auto const ingested = controller->ingest_prompt(tokenizer_, scheduler_->context(row.request));
				if (!ingested) { return std::unexpected(from_spec_error(ingested.error())); }
				slot.spec_controller.emplace(*std::move(controller));
			}
			auto planned_spec = slot.spec_controller.value().plan_step(tokenizer_, step_ctx, grammar_view);
			// The batch is already in flight. An exhausted row still owes its original constrained anchor.
			if (!planned_spec) {
				auto const fault = core::alternative<grammar::MatchFault>(planned_spec.error().cause);
				if (!grammar_view || !fault || !openai::outgrown({.fault = *fault})) { return std::unexpected(from_spec_error(planned_spec.error())); }
				grammar_view.reset();
				overrun(row.request, slot.grammar, {.fault = *fault});
				planned_spec = spec::NoDraftPlan{};
			}
			auto const count = spec::draft_count(*planned_spec);
			auto proposals = core::match(*planned_spec,
			    [&](spec::Dflash2Plan plan) { return backend_.draft_tokens(*hardware_, row, plan, grammar_masks, deadline); },
			    [](spec::NoDraftPlan) -> core::Result<std::vector<tokenizer::Id>, EngineError> { return std::vector<tokenizer::Id>{}; },
			    [](auto& plan) -> core::Result<std::vector<tokenizer::Id>, EngineError> { return std::move(plan.tokens); });
			if (!proposals) { return std::unexpected(proposals.error()); }
			core::invariant(proposals->size() == count && count < step_ctx.verify_row_budget);
			if (grammar_view && count > 0) {
				auto const expanded = grammar_masks.value().expand(host, *grammar_view, *proposals);
				if (!expanded) {
					if (!openai::outgrown(expanded.error())) { return refuse(EngineFault::RuntimeFailed, "proposal violates the active grammar"); }
					grammar_view.reset();
					overrun(row.request, slot.grammar, expanded.error());
				}
				proposals->resize(expanded.value_or(0UZ));
			} else if (auto const visible = sched::before_stop(*proposals); visible < proposals->size()) {
				// The verifier must score the stop itself. Acceptance and rejection both end this step.
				proposals->resize(visible + 1);
			}
			auto const width = proposals->size() + 1;
			if (grammar_masks && std::holds_alternative<std::monostate>(slot.grammar)) { grammar_masks->append_open(width); }
			packed += width;
			core::invariant(packed <= batch.verify_rows && (!grammar_masks || grammar_masks->size() == packed));
			auto const source = proposals->empty() ? spec::DraftSource::None : spec::draft_source(*planned_spec);
			record_spec_source(source);
			rows.push_back(DecodeRowInput{
			    .row = row,
			    .source = source,
			    .proposals = *std::move(proposals),
			    .logprobs = slot.logprobs,
			});
		}
		return DecodeStepInput{
		    .rows = std::move(rows),
		    .grammar_masks = std::move(grammar_masks),
		    .deadline = deadline,
		};
	}

	[[nodiscard]] auto handle_generated(sched::Generated const& generated, std::span<RowScores const> scores,
	                                    std::vector<RequestOutput>& outputs) -> core::Result<void, EngineError> {
		auto& slot = slots_.at(generated.request.bits);
		auto const matcher = core::alternative<grammar::Matcher>(slot.grammar);
		for (auto const [tok_idx, tok] : std::views::enumerate(generated.tokens)) {
			slot.presence->tokens.record(tok);
			if (matcher) {
				auto const stepped = matcher->advance(grammar_vocab_, tok);
				if (!stepped) {
					// Only grammar resource exhaustion is request-local. Illegal output contradicts the backend mask.
					if (!openai::outgrown(stepped.error())) {
						return refuse(EngineFault::RuntimeFailed, "generated token violates the active grammar");
					}
					overrun(generated.request, slot.grammar, stepped.error());
					return {};
				}
			}
			if (slot.reply) {
				auto const start = profile_stamp();
				auto lp = std::optional<json::TokenLogprob>{};
				if (slot.logprobs == json::Logprobs::On) {
					auto const& row = scores[core::narrow<std::size_t>(tok_idx)];
					core::invariant(row.emitted.id == tok);
					lp = build_token_logprob(tokenizer_, row, slot.top_logprobs);
				}
				auto produced = slot.reply.value().feed(tokenizer_, tok, std::move(lp));
				for (auto& out : produced) {
					outputs.push_back(RequestOutput{.request = generated.request, .output = std::move(out)});
				}
				profile_interval(hardware_->profile.assembly, start, profile_stamp());
			}
		}
		if (matcher) {
			matcher->discard_tentative();
			if (scheduler_->contains(generated.request)) { refresh_mask(generated.request, slot.grammar); }
		}
		return {};
	}

	auto emit_finished(sched::Finished const& finished, std::vector<RequestOutput>& outputs) -> void {
		auto const start = profile_stamp();
		auto found = slots_.find(finished.request.bits);
		core::invariant(found != slots_.end());
		auto& slot = found->second;
		if (auto const fault = core::alternative<openai::Overran>(slot.grammar)) {
			outputs.push_back(RequestOutput{.request = finished.request, .output = *fault});
		} else if (std::holds_alternative<sched::Cancelled>(finished.ending)) {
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
		profile_interval(hardware_->profile.assembly, start, profile_stamp());
		// Destroying `SlotExecution` destroys its reply-scoped `PresenceSet` and bitset, preventing cross-turn leakage.
		slots_.erase(found);
	}

	Backend backend_;
	Backend::Bundle bundle_;
	RuntimeConfig config_;
	spec::ControllerConfig spec_config_;
	std::unique_ptr<DeviceHardware> hardware_;
	tokenizer::Tokenizer tokenizer_;
	grammar::Vocabulary grammar_vocab_;
	std::unique_ptr<SchedulerType> scheduler_;
	std::unordered_map<std::uint64_t, SlotExecution> slots_;
	openai::HostTransfer parked_{}, restored_{};
	std::uint64_t prefix_cache_hits_ = 0;
	std::uint64_t prefix_cache_misses_ = 0;
	SpecHistogram spec_histogram_{.suffix_wide = 0, .grammar_jump_forward = 0, .dflash2 = 0, .no_draft = 0};
	PhaseTimes decode_wall_{}, prefill_wall_{};
};

/** Production runtime bound to `CudaBackend` (`libcuda.so.1`) and Qwen4's full model KV geometry. */
export using Runtime = BasicRuntime<CudaBackend, kv::model_geometry>;

}
