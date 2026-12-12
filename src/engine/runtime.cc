// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:runtime;

import std;
import engine.chat;
import engine.core;
import engine.driver;
import engine.exec;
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

namespace engine::engine {

/** Explicit runtime configuration supplied by the caller; carries zero hidden library defaults. */
export struct RuntimeConfig {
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
	double presence_penalty;
	std::unique_ptr<sampling::PresenceSet> presence;
	std::optional<spec::SpecController> spec_controller;
	std::string tag;
	std::optional<openai::Reply> reply;
	Constraint grammar;
	json::Logprobs logprobs;
	std::uint8_t top_logprobs;

	[[nodiscard]] auto presence_mask() const -> std::span<std::uint32_t const> {
		static_assert(decltype(presence->words())::extent == presence_full_words);
		if (presence_penalty > 0.0 && !presence->empty()) { return presence->words(); }
		return {};
	}
};

export [[nodiscard]] auto build_token_logprob(tokenizer::Tokenizer const& tokenizer, RowScores const& scored, std::uint8_t top_k)
    -> json::TokenLogprob {
	auto const piece_of = [&tokenizer](tokenizer::Id id) -> std::pair<std::string, std::vector<std::uint8_t>> {
		auto const raw = tokenizer.token(id).value_or(std::string_view{});
		auto bytes = std::vector<std::uint8_t>(raw.size());
		std::ranges::transform(raw, bytes.begin(), [](char ch) { return std::bit_cast<std::uint8_t>(ch); });
		return {core::utf8::valid(raw) ? std::string{raw} : tokenizer.decode(std::array{id}).value_or(std::string{core::utf8::replacement}), std::move(bytes)};
	};
	auto [tok_str, tok_bytes] = piece_of(scored.emitted.id);
	auto tops = std::vector<json::TopLogprob>{};
	auto const count = std::min<std::size_t>(top_k, scored.count);
	tops.reserve(count);
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto [c_str, c_bytes] = piece_of(scored.top[i].id);
		tops.push_back({.token = std::move(c_str), .logprob = scored.top[i].logprob, .bytes = std::move(c_bytes), .token_id = scored.top[i].id});
	}
	return {.token = std::move(tok_str), .logprob = scored.emitted.logprob, .bytes = std::move(tok_bytes), .top_logprobs = std::move(tops)};
}

/** Minimal `kv::Device` collector capturing geometry-independent `kv::Command` ops directly. */
struct KvCollector {
	std::vector<kv::Command> ops;
	auto apply(kv::Command const& command) -> void { ops.push_back(command); }
};

static_assert(kv::Device<KvCollector>);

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
	auto mega = acquire([&](std::size_t c) { return qwen4_mega::load(contexts[c]); });
	if (!mega) { return std::unexpected(mega.error()); }
	auto prefill = acquire([&](std::size_t c) { return qwen4_prefill::load(contexts[c]); });
	if (!prefill) { return std::unexpected(prefill.error()); }
	auto draft = acquire([&](std::size_t c) { return qwen4_draft::load(contexts[c]); });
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

	auto host_embed = contexts[0].allocate_mapped_slab(bundle.embed_bytes().size(), config.host_slab_policy);
	if (!host_embed) { return std::unexpected(from_device_error(host_embed.error())); }
	auto host_df2_pred = std::optional<driver::MappedSlab>{};
	if (bundle.dflash2_mode() == Dflash2Mode::Included) {
		auto pred = contexts[0].allocate_mapped_slab(bundle.df2_pred_codebook_bytes().size(), config.host_slab_policy);
		if (!pred) { return std::unexpected(from_device_error(pred.error())); }
		host_df2_pred.emplace(std::move(*pred));
	}

	auto const ple_fmt = bundle.ple_format();
	auto const ple_stage_bytes = qwen4_prefill::default_max_chunk_tokens * ple::token_bytes(ple_fmt);
	auto ple_slab = contexts[0].allocate_mapped_slab(ple_stage_bytes, config.ple_policy);
	if (!ple_slab) { return std::unexpected(from_device_error(ple_slab.error())); }

	auto const kv_layout = make_kv_pool_layout<G>(bundle.kv_format(), budget.pool_blocks);
	auto host_dma = contexts[0].allocate_mapped_slab(kv_layout.host_dma_total_bytes, config.host_slab_policy);
	if (!host_dma) { return std::unexpected(from_device_error(host_dma.error())); }
	auto host_ctrl = contexts[0].allocate_mapped_slab(model::cards * control_staging_layout.bytes_per_card, config.host_slab_policy);
	if (!host_ctrl) { return std::unexpected(from_device_error(host_ctrl.error())); }

	auto settled = contexts[0].allocate_mapped<SettledSlot, model::slots>(config.host_slab_policy);
	if (!settled) { return std::unexpected(from_device_error(settled.error())); }
	auto pref_settled = contexts[0].allocate_mapped<int, model::slots>(config.host_slab_policy);
	if (!pref_settled) { return std::unexpected(from_device_error(pref_settled.error())); }
	auto draft_rb = contexts[0].allocate_mapped<int, model::max_verify_rows>(config.host_slab_policy);
	if (!draft_rb) { return std::unexpected(from_device_error(draft_rb.error())); }
	auto mega_top64 = contexts[0].allocate_mapped<sampling::Candidate, model::max_verify_rows * qwen4_mega::lm_head_top_k>(config.host_slab_policy);
	if (!mega_top64) { return std::unexpected(from_device_error(mega_top64.error())); }
	auto pref_top64 = contexts[0].allocate_mapped<sampling::Candidate, model::slots * qwen4_prefill::lm_head_top_k>(config.host_slab_policy);
	if (!pref_top64) { return std::unexpected(from_device_error(pref_top64.error())); }

	// The weight upload fences both transfer streams before either card can poll an epoch.
	constexpr auto flags = model::prefill_workspace.reduction_flags.offset;
	for (auto c = std::size_t{0}; c < model::cards; ++c) {
		if (auto const ok = contexts[c].memset_vmm((*transfer_streams)[c], (*workspace_slabs)[c], flags, 0, model::decode_flags.end - flags); !ok) {
			return std::unexpected(from_device_error(ok.error()));
		}
	}
	auto weight_tables = upload_bundle_weights(bundle, contexts, *transfer_streams, *weights_slabs, *state_slabs, *host_embed,
	                                           host_df2_pred, config.host_slab_policy, std::max(config.step_deadline, std::chrono::milliseconds{30000}));
	if (!weight_tables) {
		return std::unexpected(weight_tables.error());
	}

	return DeviceHardware{
	    .management = std::move(mgmt),
	    .contexts = std::move(contexts),
	    .compute_streams = std::move(*compute_streams),
	    .transfer_streams = std::move(*transfer_streams),
	    .mega_programs = std::move(*mega),
	    .prefill_programs = std::move(*prefill),
	    .draft_programs = std::move(*draft),
	    .weights_slabs = std::move(*weights_slabs),
	    .state_slabs = std::move(*state_slabs),
	    .kv_pool_slabs = std::move(*kv_slabs),
	    .workspace_slabs = std::move(*workspace_slabs),
	    .host_embed_slab = std::move(*host_embed),
	    .host_df2_pred_slab = std::move(host_df2_pred),
	    .ple_staging_slab = std::move(*ple_slab),
	    .host_dma_slab = std::move(*host_dma),
	    .host_control_slab = std::move(*host_ctrl),
	    .settled_out = std::move(*settled),
	    .prefill_settled_out = std::move(*pref_settled),
	    .draft_tokens_readback = std::move(*draft_rb),
	    .mega_top64_out = std::move(*mega_top64),
	    .prefill_top64_out = std::move(*pref_top64),
	    .weight_tables = std::move(*weight_tables),
	    .kv_layout = kv_layout,
	    .ple_format = ple_fmt == ple::PleFormat::Fp8E4m3 ? qwen4_mega::PleStorageFormat::Fp8E4m3
	                                                     : qwen4_mega::PleStorageFormat::Bf16,
	    .ple_weight_scale = bundle.ple_weight_scale(),
	};
}

[[nodiscard]] auto card_masks(grammar::Matcher const& matcher) {
	auto masks = std::array<std::vector<std::uint32_t>, model::cards>{};
	for (auto const card : {model::Card::Zero, model::Card::One}) {
		masks[std::to_underlying(card)].assign_range(matcher.card_mask_u32(card));
	}
	return masks;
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

	[[nodiscard]] static auto open(Backend backend, BakedBundle bundle, RuntimeConfig config)
	    -> core::Result<BasicRuntime, EngineError> {
		auto const budget = budget_for(bundle.profile());
		if (!budget) {
			return refuse(EngineFault::TierMismatch, "requested precision tier and KV format have no compiled kernel");
		}
		// A physical backend must use exactly the pool and snapshot geometry of its weight and KV precision.
		if constexpr (requires { backend.accepts_geometry(G, *budget); }) {
			if (!backend.accepts_geometry(G, *budget)) {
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
	[[nodiscard]] auto bundle() const -> BakedBundle const& { return bundle_; }
	[[nodiscard]] auto config() const -> RuntimeConfig const& { return config_; }
	[[nodiscard]] auto scheduler() const -> SchedulerType const& { return *scheduler_; }
	[[nodiscard]] auto backend() -> Backend& { return backend_; }
	[[nodiscard]] auto backend() const -> Backend const& { return backend_; }
	[[nodiscard]] auto hardware() -> DeviceHardware& { return *hardware_; }
	[[nodiscard]] auto hardware() const -> DeviceHardware const& { return *hardware_; }
	[[nodiscard]] auto has_work() const -> bool { return !slots_.empty(); }

	/** Submits a prepared request, allocating its fresh per-reply `PresenceSet`. */
	[[nodiscard]] auto submit_request(RuntimeRequest request) -> core::Result<sched::Submitted, sched::SubmitError> {
		auto const penalty = sampling::presence_penalty_of(request.submission.sampling);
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
		                   .presence_penalty = penalty,
		                   .presence = std::make_unique<sampling::PresenceSet>(),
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
			} else if (auto const finished = core::alternative<sched::Finished>(ev)) {
				emit_finished(*finished, outputs);
			}
		}

		// A restored slot's draft ring must be in place before selecting proposals.
		if (!pre_ops.ops.empty()) {
			if (auto const applied = backend_.apply_kv(*hardware_, pre_ops.ops); !applied) { return std::unexpected(applied.error()); }
		}
		if (!planned.cycle) {
			return StepOutcome{.progress = StepProgress::Idle, .outputs = std::move(outputs), .events = std::move(all_events)};
		}

		auto const deadline = std::chrono::steady_clock::now() + config_.step_deadline;

		auto prefill_in = std::optional<PrefillStepInput>{};
		auto decode_in = std::optional<DecodeStepInput>{};
		auto const decode = [&](sched::Batch const& batch) {
			return build_decode_input(batch, deadline).transform([&](DecodeStepInput input) { decode_in = std::move(input); });
		};
		auto const build_ok = core::match(
		    *planned.cycle,
		    [&](sched::Chunk const& chunk) -> core::Result<void, EngineError> {
			    prefill_in = build_prefill_input(chunk, deadline);
			    return {};
		    },
		    decode,
		    [&](sched::Both const& both) {
			    prefill_in = build_prefill_input(both.chunk, deadline);
			    return decode(both.batch);
		    });
		if (!build_ok) { return std::unexpected(build_ok.error()); }

		auto const table = bundle_.ple_bytes();
		auto const fetch = ple::Prefetcher{bundle_.ple_format()};
		auto const stage = [&](std::span<std::byte>& dst, ple::PleHistory& history, std::span<tokenizer::Id const> tokens)
		    -> core::Result<void, EngineError> {
			auto const gathered = fetch.gather(table, tokens, history, dst);
			if (!gathered) { return std::unexpected(from_ple_error(gathered.error())); }
			dst = dst.subspan(*gathered);
			return {};
		};
		auto const launch = [](auto submit) -> core::Result<void, EngineError> {
			auto result = exec::wait<EngineError>(exec::when_all(
			    exec::from_result<void, EngineError>([submit] { return submit(model::Card::Zero); }),
			    exec::from_result<void, EngineError>([submit] { return submit(model::Card::One); })));
			if (!result) { return refuse(EngineFault::RuntimeFailed, "dual-card submit stopped"); }
			if (!*result) { return std::unexpected(result->error()); }
			return {};
		};

		// Prefill reuses the control DMA source and the GDN replay arena. Both ranks must have committed first.
		auto decode_out = std::optional<DecodeStepOutput>{};
		if (decode_in) {
			auto dst = hardware_->ple_staging_slab.host();
			for (auto const& r : decode_in->rows) {
				// The slot's anchor advances the history for its proposals only. Rows share staging in launch order.
				auto const context = scheduler_->context(r.row.request);
				auto history = ple::history_after({}, context.first(r.row.position));
				for (auto const tokens : {context.last(1), std::span{r.proposals}}) {
					if (auto ok = stage(dst, history, tokens); !ok) { return std::unexpected(ok.error()); }
				}
			}
			if (auto ok = launch([&](model::Card c) { return backend_.launch_decode(*hardware_, c, *decode_in); }); !ok) {
				return std::unexpected(ok.error());
			}
			auto dec = backend_.complete_decode(*hardware_, *decode_in);
			if (!dec) { return std::unexpected(dec.error()); }
			decode_out = std::move(*dec);
		}

		auto pre_out = std::optional<PrefillStepOutput>{};
		if (prefill_in) {
			auto const& chunk = prefill_in->chunk;
			auto dst = hardware_->ple_staging_slab.host();
			auto history = ple::history_after({}, scheduler_->context(chunk.request).first(chunk.from));
			if (auto ok = stage(dst, history, chunk.tokens); !ok) { return std::unexpected(ok.error()); }
			if (auto ok = backend_.launch_prefill(*hardware_, *prefill_in); !ok) {
				return std::unexpected(ok.error());
			}
			auto pre = backend_.complete_prefill(*hardware_, *prefill_in);
			if (!pre) { return std::unexpected(pre.error()); }
			pre_out = std::move(*pre);
		}

		auto batch_done = std::optional<sched::BatchDone>{};
		if (decode_in && decode_out) {
			core::invariant(decode_in->rows.size() == decode_out->rows.size());
			auto& batch = batch_done.emplace(sched::BatchDone{.rows = {}, .took = decode_out->took});
			batch.rows.reserve(decode_out->rows.size());
			for (auto [row_in, row_res] : std::views::zip(decode_in->rows, decode_out->rows)) {
				auto& slot = slots_.at(row_in.row.request.bits);
				auto& outcome = row_res.spec_outcome;
				auto const settled = slot.spec_controller.value().on_verified(tokenizer_, row_in.source, row_in.proposals.size(), outcome);
				if (!settled) { return std::unexpected(from_spec_error(settled.error())); }
				scheduler_->set_draft_depth(row_in.row.request, recommended_next_depth(slot, decode_in->rows.size()));
				batch.rows.push_back({.tokens = std::move(outcome.committed_tokens),
				                      .drafted_count = row_in.proposals.size(), .accepted_drafts = outcome.accepted_drafts});
			}
		}
		auto const done = batch_done && pre_out ? sched::Done{sched::BothDone{.batch = *std::move(batch_done), .chunk = pre_out->done}}
		                 : batch_done            ? sched::Done{*std::move(batch_done)}
		                                         : sched::Done{pre_out.value().done};
		auto post_ops = KvCollector{};
		auto settled_events = scheduler_->settle(post_ops, done);
		record_kv_op_telemetry(post_ops.ops);
		if (!post_ops.ops.empty()) {
			if (auto const applied = backend_.apply_kv(*hardware_, post_ops.ops); !applied) {
				return std::unexpected(applied.error());
			}
		}

		auto const scores_for = [&](sched::RequestHandle request) -> std::span<RowScores const> {
			if (prefill_in && prefill_in->chunk.request == request && pre_out && pre_out->scores) { return {&pre_out->scores.value(), 1}; }
			if (decode_in && decode_out) {
				for (auto i = std::size_t{0}; i < decode_in->rows.size(); ++i) {
					if (decode_in->rows[i].row.request == request) { return decode_out->rows[i].scores; }
				}
			}
			return {};
		};
		for (auto& ev : settled_events) {
			if (auto const generated = core::alternative<sched::Generated>(ev)) {
				// A retired row settles its reserved anchor without producing a token for either output stream.
				if (std::holds_alternative<openai::Overran>(slots_.at(generated->request.bits).grammar)) { continue; }
				// A resumed prefill emits an anchor outside speculative verification.
				if (prefill_in && generated->request == prefill_in->chunk.request) {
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
		auto const active = core::narrow<std::size_t>(std::ranges::count_if(facts.slots, [](auto const& slot) {
			return !std::holds_alternative<sched::Vacant>(slot);
		}));
		auto const& host_slab = scheduler_->cache().host_slab();
		return RuntimeStatus{
		    .weight_tier = bundle_.weight_tier(),
		    .dense_format = bundle_.dense_format(),
		    .kv_format = bundle_.kv_format(),
		    .mtp_mode = bundle_.mtp_mode(),
		    .dflash2_mode = bundle_.dflash2_mode(),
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

private:
	BasicRuntime(Backend backend, BakedBundle bundle, RuntimeConfig config, spec::ControllerConfig spec_cfg,
	             DeviceHardware hardware, tokenizer::Tokenizer tokenizer, grammar::Vocabulary vocab)
	    : backend_{std::move(backend)},
	      bundle_{std::move(bundle)},
	      config_{config},
	      spec_config_{spec_cfg},
	      hardware_{std::make_unique<DeviceHardware>(std::move(hardware))},
	      tokenizer_{std::move(tokenizer)},
	      grammar_vocab_{std::move(vocab)},
	      scheduler_{std::make_unique<SchedulerType>(bundle_.kv_format())} {}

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
		core::invariant(openai::outgrown(fault));
		constraint = openai::Overran{.fault = fault};
		scheduler_->cancel(request);
	}

	auto refresh_mask(sched::RequestHandle request, Constraint& constraint) -> void {
		auto const mask = std::get<grammar::Matcher>(constraint).mask(grammar_vocab_);
		if (!mask) { overrun(request, constraint, mask.error()); }
	}

	[[nodiscard]] auto build_prefill_input(sched::Chunk const& chunk, std::chrono::steady_clock::time_point deadline) -> PrefillStepInput {
		auto const& slot = slots_.at(chunk.request.bits);
		auto constraint = StepConstraint::Unconstrained;
		auto grammar_masks = std::array<std::vector<std::uint32_t>, model::cards>{};
		if (auto const matcher = core::alternative<grammar::Matcher>(slot.grammar); matcher && chunk.read == sched::Read::Last) {
			constraint = StepConstraint::Constrained;
			grammar_masks = card_masks(*matcher);
		}
		return PrefillStepInput{
		    .profile = bundle_.profile(),
		    .chunk = chunk,
		    .presence_penalty = slot.presence_penalty,
		    .constraint = constraint,
		    .presence_bitset = {std::from_range, slot.presence_mask()},
		    .grammar_masks = std::move(grammar_masks),
		    .deadline = deadline,
		    .logprobs = slot.logprobs,
		};
	}

	[[nodiscard]] auto build_decode_input(sched::Batch const& batch, std::chrono::steady_clock::time_point deadline)
	    -> core::Result<DecodeStepInput, EngineError> {
		auto rows = std::vector<DecodeRowInput>{};
		rows.reserve(batch.rows.size());
		auto const active_streams = batch.rows.size();
		for (auto const& row : batch.rows) {
			auto& slot = slots_.at(row.request.bits);
			auto grammar_masks = std::array<std::vector<std::uint32_t>, model::cards>{};
			auto grammar_view = std::optional<spec::ActiveGrammarView>{};
			if (auto const matcher = core::alternative<grammar::Matcher>(slot.grammar)) {
				grammar_masks = card_masks(*matcher);
				grammar_view.emplace(spec::ActiveGrammarView{.matcher = *matcher, .vocabulary = grammar_vocab_});
			}
			auto const constraint = grammar_view ? StepConstraint::Constrained : StepConstraint::Unconstrained;
			auto const budget_rows = std::min<std::size_t>(1 + row.draft_depth, row.most);
			auto const step_ctx = spec::StepContext{
			    .active_streams = active_streams,
			    .verify_row_budget = std::clamp<std::size_t>(budget_rows, 1, model::max_verify_rows),
			    .dflash2 = bundle_.dflash2_mode() == Dflash2Mode::Included ? spec::Dflash2Availability::Available
			                                                                : spec::Dflash2Availability::Unavailable,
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
			auto source = spec::draft_source(*planned_spec);
			auto proposals = core::match(
			    *planned_spec,
			    [&](spec::Dflash2Plan plan) { return draft_tokens(*hardware_, row, plan, grammar_masks, deadline); },
			    [](spec::NoDraftPlan) -> core::Result<std::vector<tokenizer::Id>, EngineError> { return std::vector<tokenizer::Id>{}; },
			    [](auto& plan) -> core::Result<std::vector<tokenizer::Id>, EngineError>
			        requires requires { plan.tokens; }
			    { return std::move(plan.tokens); });
			if (!proposals) { return std::unexpected(proposals.error()); }
			core::invariant(proposals->size() == count && count < step_ctx.verify_row_budget);
			if (grammar_view && count > 0) {
				auto const expanded = grammar_view->probe([&](grammar::Matcher& matcher) -> core::Result<void, grammar::MatchError> {
					for (auto const [i, token] : std::views::enumerate(*proposals)) {
						if (!matcher.allows(token)) { return std::unexpected(grammar::MatchError{.fault = grammar::MatchFault::Refused}); }
						// Both terminators end verification. Their unused bonus row retains the last legal mask.
						if (sched::ends_turn(token)) {
							if (std::cmp_not_equal(i + 1, count)) { return std::unexpected(grammar::MatchError{.fault = grammar::MatchFault::Ended}); }
						} else {
							if (auto stepped = matcher.advance(grammar_vocab_, token); !stepped) { return stepped; }
							if (auto mask = matcher.mask(grammar_vocab_); !mask) { return std::unexpected(mask.error()); }
						}
						grammar_masks[0].append_range(matcher.card_mask_u32(model::Card::Zero));
						grammar_masks[1].append_range(matcher.card_mask_u32(model::Card::One));
					}
					return {};
				});
				if (!expanded) {
					if (!openai::outgrown(expanded.error())) { return refuse(EngineFault::RuntimeFailed, "proposal violates the active grammar"); }
					grammar_view.reset();
					overrun(row.request, slot.grammar, expanded.error());
					for (auto& mask : grammar_masks) { mask.resize(grammar::card_mask_words_u32); }
					proposals->clear();
					source = spec::DraftSource::None;
				}
			}
			record_spec_source(source);
			auto pres_cards = std::array<std::vector<std::uint32_t>, model::cards>{};
			if (auto const mask = slot.presence_mask(); !mask.empty()) {
				pres_cards[0].assign_range(mask.first<presence_card_words>());
				pres_cards[1].assign_range(mask.last<presence_card_words>());
			}
			rows.push_back(DecodeRowInput{
			    .row = row,
			    .source = source,
			    .presence_penalty = slot.presence_penalty,
			    .constraint = constraint,
			    .presence_bitsets = std::move(pres_cards),
			    .grammar_masks = std::move(grammar_masks),
			    .proposals = *std::move(proposals),
			    .logprobs = slot.logprobs,
			});
		}
		return DecodeStepInput{
		    .profile = bundle_.profile(),
		    .rows = std::move(rows),
		    .deadline = deadline,
		};
	}

	[[nodiscard]] auto handle_generated(sched::Generated const& generated, std::span<RowScores const> scores,
	                                    std::vector<RequestOutput>& outputs) -> core::Result<void, EngineError> {
		auto& slot = slots_.at(generated.request.bits);
		auto const matcher = core::alternative<grammar::Matcher>(slot.grammar);
		for (auto const [tok_idx, tok] : std::views::enumerate(generated.tokens)) {
			slot.presence->record(tok);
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
			}
		}
		if (matcher && scheduler_->contains(generated.request)) { refresh_mask(generated.request, slot.grammar); }
		return {};
	}

	auto emit_finished(sched::Finished const& finished, std::vector<RequestOutput>& outputs) -> void {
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
	std::unique_ptr<SchedulerType> scheduler_;
	std::unordered_map<std::uint64_t, SlotExecution> slots_;
	std::uint64_t host_slab_parks_total_ = 0;
	std::uint64_t host_slab_restores_total_ = 0;
	std::uint64_t prefix_cache_hits_ = 0;
	std::uint64_t prefix_cache_misses_ = 0;
	std::uint64_t prefix_cache_host_hits_ = 0;
	SpecHistogram spec_histogram_{.suffix_wide = 0, .grammar_jump_forward = 0, .dflash2 = 0, .no_draft = 0};
};

/** Production runtime bound to `CudaBackend` (`libcuda.so.1`) and Qwen4's full model KV geometry. */
export using Runtime = BasicRuntime<CudaBackend, kv::model_geometry>;

}
