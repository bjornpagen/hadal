// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:backend;

import std;
import engine.core;
import engine.driver;
import engine.grammar;
import engine.json;
import engine.kv;
import engine.model;
import engine.openai;
import engine.qwen4_draft;
import engine.qwen4_mega;
import engine.qwen4_prefill;
import engine.sampling;
import engine.sched;
import engine.spec;
import engine.tokenizer;
import :error;
import :image;
import :timing;
import :weights;

namespace engine::engine {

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

[[nodiscard]] constexpr auto has_padding_id(sampling::Candidate c) -> bool { return c.id == qwen4_mega::padding.id; }

/** Scores are conditional on the merged row, before sampling filters. Only a suffix may be padding. */
export [[nodiscard]] auto score_row(std::span<sampling::Candidate const, sampling::top_k_bound> row, tokenizer::Id emitted)
    -> core::Result<RowScores, EngineError> {
	auto count = std::size_t{0};
	auto mass = 0.0;
	auto const gap = [peak = static_cast<double>(row.front().logit)](sampling::Candidate c) { return static_cast<double>(c.logit) - peak; };
	for (auto const [index, c] : std::views::enumerate(row)) {
		// Both kernels pad sparse grammar rows to a fixed transfer width.
		if (has_padding_id(c) && c.logit == qwen4_mega::padding.logit) { continue; }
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

// The variable inputs mirror their device offsets. Both ranks read the same table entries and decode packet.
export struct HostControls {
	static constexpr auto bytes_per_card = device_state_layout.mega_weights - device_state_layout.token_ids;
	static constexpr auto decode_offset = model::cards * bytes_per_card;
	static constexpr auto input_bytes = device_state_layout.grammar_mask - device_state_layout.token_ids;
	using Mask = std::array<std::uint32_t, presence_card_words>;
	struct Card {
		std::array<std::byte, input_bytes> inputs;
		std::array<Mask, model::max_verify_rows> masks;
	};
	static_assert(sizeof(Mask) == presence_card_words * sizeof(std::uint32_t));
	static_assert(sizeof(Card) == bytes_per_card && sizeof(Card) == input_bytes + model::max_verify_rows * sizeof(Mask));
	std::array<Card, model::cards> staging;
	DecodeControl decode;
};
static_assert(sizeof(HostControls) == HostControls::decode_offset + sizeof(DecodeControl));

// Mirroring the two device pools lets a contiguous prefix cross PCIe in two copies per rank.
export struct KvPoolLayout {
	static constexpr auto kv_block_kv_bytes = model::kv_block_tokens * model::kv_bytes_per_token_per_card(model::KvFormat::Bf16);
	static constexpr auto kv_block_idx_bytes = model::kv_block_tokens * model::indexer_k_bytes_per_token_per_card();
	static constexpr auto idx_pool_offset = model::pool_blocks * kv_block_kv_bytes;
	static_assert(kv_block_kv_bytes + kv_block_idx_bytes == model::kv_block_bytes);

	struct Page {
		std::size_t kv, index;
		[[nodiscard]] constexpr auto slices(std::size_t count) const {
			return std::array{std::pair{kv, count * kv_block_kv_bytes}, std::pair{index, count * kv_block_idx_bytes}};
		}
	};
	[[nodiscard]] static constexpr auto page(kv::BlockIndex block) -> Page {
		return {.kv = block * kv_block_kv_bytes, .index = idx_pool_offset + block * kv_block_idx_bytes};
	}
	[[nodiscard]] static constexpr auto slices(kv::BlockIndex block) {
		return page(block).slices(1);
	}
	[[nodiscard]] static constexpr auto host(std::size_t card, kv::HostBlockIndex block) -> Page {
		core::invariant(card < model::cards && block < kv::host_dma_blocks);
		auto const base = card * kv::host_dma_blocks * model::kv_block_bytes;
		return {.kv = base + block * kv_block_kv_bytes,
		        .index = base + kv::host_dma_blocks * kv_block_kv_bytes + block * kv_block_idx_bytes};
	}
};
static_assert(KvPoolLayout::host(model::cards - 1, core::narrow<kv::HostBlockIndex>(kv::host_dma_blocks - 1)).index +
              KvPoolLayout::kv_block_idx_bytes == kv::host_dma_bytes);

// The ordinary builds allocate no timing events. The two streams always finish before the next sample.
using PhaseEvents = std::array<driver::TimedEvent, phase_timing == driver::Timing::On ? model::cards : 0>;
[[nodiscard]] auto profile_stamp() -> std::chrono::steady_clock::time_point {
	if constexpr (phase_timing == driver::Timing::On) { return std::chrono::steady_clock::now(); }
	else { return std::chrono::steady_clock::time_point{}; }
}

auto profile_interval(std::chrono::nanoseconds& elapsed, std::chrono::steady_clock::time_point first,
                      std::chrono::steady_clock::time_point last) -> void {
	if constexpr (phase_timing == driver::Timing::On) { elapsed += last - first; }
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
	// The owner completes each pair before recording the next phase, including KV before compute.
	std::array<driver::Event, model::cards> completions;
	PhaseEvents phase_begin, phase_end;
	std::array<qwen4_mega::MegaProgram, model::cards> mega_programs;
	std::array<qwen4_prefill::PrefillProgram, model::cards> prefill_programs;
	std::array<qwen4_draft::DraftProgram, model::cards> draft_programs;
	std::array<driver::VmmBuffer, model::cards> weights_slabs;
	std::array<driver::VmmBuffer, model::cards> state_slabs;
	std::array<driver::VmmBuffer, model::cards> kv_pool_slabs;
	std::array<driver::VmmBuffer, model::cards> workspace_slabs;
	driver::MappedSlab host_embed_slab;
	driver::MappedSlab host_df2_pred_slab;
	driver::MappedSlab ple_staging_slab;
	driver::MappedSlab host_dma_slab;
	driver::MappedArray<HostControls, 1> host_control_slab;
	driver::MappedArray<qwen4_mega::StepResults, 1> step_results;
	std::array<CardWeightTables, model::cards> weight_tables;

	float ple_weight_scale;
	// Both ranks receive one generation per exchange. The three inboxes advance at different rates.
	std::uint32_t reduction = 0, merge = 0, draft = 0;
	openai::CycleProfile profile{};
};

// One phase owns the mapped controls through readback. A failed probe discards only its tentative rows.
export class GrammarRows {
public:
	GrammarRows(HostControls& host, grammar::Matcher const& anchor, std::size_t leading) : size_{leading} {
		core::invariant(leading < model::max_verify_rows);
		append(host, anchor);
	}
	auto append(HostControls& host, grammar::Matcher const& matcher) -> void {
		static_assert(grammar::card_mask_words_u32 == presence_card_words);
		core::invariant(size_ < model::max_verify_rows);
		auto const packed = mask_count();
		auto legal = 0U;
		for (auto const card : {model::Card::Zero, model::Card::One}) {
			auto& dst = host.staging[std::to_underlying(card)].masks[packed];
			auto const src = matcher.card_mask_u32(card);
			for (auto i = 0UZ; i < dst.size(); ++i) {
				dst[i] = src[i];
				legal += core::narrow<unsigned>(std::popcount(src[i]));
			}
		}
		core::invariant(legal > 0 && legal <= model::sampled_vocabulary);
		cardinality_[size_] = legal;
		auto const bit = 1ULL << size_;
		plan_.constrained |= bit;
		// @limitKind provisional
		// @guards The first pass streams four high bits per weight. Below that bandwidth floor score legal rows directly.
		// @measure Sweep legal density with single and mixed tiles on both cards.
		if (legal <= model::sampled_vocabulary / 4) { plan_.sparse |= bit; }
		++size_;
	}
	auto append_open(std::size_t count) -> void {
		core::invariant(count <= model::max_verify_rows - size_);
		size_ += count;
	}
	[[nodiscard]] auto expand(HostControls& host, spec::ActiveGrammarView view, std::span<tokenizer::Id const> proposals)
	    -> core::Result<std::size_t, grammar::MatchError> {
		auto const keep = size_;
		auto const original = plan_;
		auto const expanded = view.probe([&](grammar::Matcher& matcher) -> core::Result<std::size_t, grammar::MatchError> {
			for (auto const [i, token] : std::views::enumerate(proposals)) {
				if (!matcher.allows(token)) { return std::unexpected(grammar::MatchError{.fault = grammar::MatchFault::Refused}); }
				// Both terminators end verification. Their unused bonus row retains the last legal mask.
				if (sched::ends_turn(token)) {
					if (std::cmp_not_equal(i + 1, proposals.size())) { return std::unexpected(grammar::MatchError{.fault = grammar::MatchFault::Ended}); }
				} else {
					if (auto stepped = matcher.advance(view.vocabulary, token); !stepped) { return std::unexpected(stepped.error()); }
					auto const mask = matcher.mask(view.vocabulary);
					if (!mask) { return std::unexpected(mask.error()); }
					// A speculative dead end is not committed. Keep the earlier choices and their last live bonus row.
					if (mask->empty()) { return core::narrow<std::size_t>(i); }
				}
				append(host, matcher);
			}
			return proposals.size();
		});
		if (!expanded) { size_ = keep; plan_ = original; }
		return expanded;
	}
	[[nodiscard]] auto size() const -> std::size_t { return size_; }
	[[nodiscard]] auto mask_count() const -> std::size_t { return core::narrow<std::size_t>(std::popcount(plan_.constrained)); }
	[[nodiscard]] auto plan() const -> qwen4_mega::MaskPlan { return plan_; }
	[[nodiscard]] auto open(std::size_t index) const -> bool {
		core::invariant(index < size_);
		return plan_.work(core::narrow<unsigned>(index)) == qwen4_mega::LogitWork::Open;
	}
	[[nodiscard]] auto count(std::size_t row) const -> std::size_t {
		return open(row) ? model::sampled_vocabulary : cardinality_[row];
	}
	[[nodiscard]] auto allows(HostControls const& host, std::size_t row, tokenizer::Id id) const -> bool {
		if (id >= model::sampled_vocabulary) { return false; }
		if (open(row)) { return true; }
		auto const packed = plan_.index(core::narrow<unsigned>(row));
		auto const word = host.staging[id / model::vocab_per_card].masks[packed][id % model::vocab_per_card / 32];
		return ((word >> (id % 32)) & 1U) != 0U;
	}

private:
	std::size_t size_;
	qwen4_mega::MaskPlan plan_{};
	std::array<unsigned, model::max_verify_rows> cardinality_{};
};

export [[nodiscard]] auto read_row(HostControls const& host, std::optional<GrammarRows> const& masks, json::Logprobs logprobs,
                                   std::span<sampling::Candidate const> table, std::size_t index, tokenizer::Id emitted)
    -> core::Result<std::optional<RowScores>, EngineError> {
	static_assert(model::vocab_per_card == 32 * presence_card_words);
	if (masks && index >= masks->size()) { return refuse(EngineFault::RuntimeFailed, "missing grammar mask for sampled row"); }
	auto const open = !masks || masks->open(index);
	auto const allows = [&](tokenizer::Id id) { return masks ? masks->allows(host, index, id) : id < model::sampled_vocabulary; };
	if (!allows(emitted)) { return refuse(EngineFault::RuntimeFailed, "settled token outside the active vocabulary"); }
	if (logprobs == json::Logprobs::Off) { return std::nullopt; }

	if (index >= table.size() / sampling::top_k_bound) { return refuse(EngineFault::RuntimeFailed, "missing score row"); }
	auto const row = table.subspan(index * sampling::top_k_bound).first<sampling::top_k_bound>();
	if (!open && std::ranges::any_of(row, [&](auto c) {
		    return !has_padding_id(c) && (c.id < 0 || !allows(core::narrow<tokenizer::Id>(c.id)));
	    })) {
		return refuse(EngineFault::RuntimeFailed, "merged candidate outside the grammar mask");
	}
	if (has_padding_id(row.back()) &&
	    (!masks || std::cmp_not_equal(std::ranges::find_if(row, has_padding_id) - row.begin(), masks->count(index)))) {
		return refuse(EngineFault::RuntimeFailed, "incomplete token scores");
	}
	return score_row(row, emitted);
}

/** Owning descriptor of one prefill chunk handed to a `DeviceBackend`. */
export struct PrefillStepInput {
	sched::Chunk chunk;
	std::optional<GrammarRows> grammar_masks;
	std::chrono::steady_clock::time_point deadline;
	json::Logprobs logprobs = json::Logprobs::Off;
};

/** Outcome of one prefill chunk returned by a `DeviceBackend`. */
export struct PrefillStepOutput { std::optional<tokenizer::Id> sampled; std::optional<RowScores> scores; };

// The request owns its mask until retirement. Launch only copies its two contiguous card slices.
export struct ReplyPresence {
	float penalty;
	sampling::PresenceSet tokens;

	[[nodiscard]] auto card(std::size_t idx) const {
		static_assert(decltype(tokens.words())::extent == model::cards * presence_card_words);
		return tokens.words().subspan(idx * presence_card_words).first<presence_card_words>();
	}
};

template<class F>
concept ReplyLookup = std::same_as<std::invoke_result_t<F&, sched::RequestHandle>, ReplyPresence const&>;

/** Owning per-row descriptor inside one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeRowInput {
	sched::Row row;
	spec::DraftSource source;
	std::vector<tokenizer::Id> proposals;
	json::Logprobs logprobs = json::Logprobs::Off;
};

/** Owning descriptor of one decode/verify batch handed to a `DeviceBackend`. */
export struct DecodeStepInput {
	std::vector<DecodeRowInput> rows;
	std::optional<GrammarRows> grammar_masks;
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
	std::chrono::nanoseconds replay{};
};

/**
 * Structural concept satisfied by both production `CudaBackend` (over `libcuda.so.1` / `driver::Driver`) and test
 * adapters over `foreign/driver_double/`. Zero virtual methods or inheritance.
 */
export template<class B>
concept DeviceBackend = requires(B& backend, DeviceHardware& hw, std::span<kv::Command const> ops,
                                 PrefillStepInput const& prefill_in, DecodeStepInput const& decode_in,
                                 ReplyPresence const& (&presence)(sched::RequestHandle)) {
	{ backend.open_driver() } -> std::same_as<core::Result<driver::Driver, driver::DeviceError>>;
	{ backend.apply_kv(hw, ops) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.launch_prefill(hw, prefill_in, presence) } -> std::same_as<core::Result<void, EngineError>>;
	{ backend.complete_prefill(hw, prefill_in) } -> std::same_as<core::Result<PrefillStepOutput, EngineError>>;
	{ backend.draft_tokens(hw, decode_in.rows.front().row, spec::Dflash2Plan{.draft_depth = 1}, decode_in.grammar_masks, decode_in.deadline) }
	    -> std::same_as<core::Result<std::vector<tokenizer::Id>, EngineError>>;
	{ backend.launch_decode(hw, decode_in, presence) } -> std::same_as<core::Result<void, EngineError>>;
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
	auto const& events = hw.completions;
	auto const records = std::array{events[0].record(streams[0]), events[1].record(streams[1])};
	// A submission or query can fail on just one card. Still drain the other to the same deadline.
	auto const finish = [&](std::size_t card) -> core::Result<void, EngineError> {
		if (!records[card]) { return std::unexpected(from_device_error(records[card].error())); }
		auto const state = events[card].wait_until(deadline);
		if (!state) { return std::unexpected(from_device_error(state.error())); }
		if (*state != driver::EventState::Complete) {
			return refuse(EngineFault::RuntimeFailed, std::format("{} timed out on card {}", phase, card));
		}
		return {};
	};
	auto first = finish(0);
	auto second = finish(1);
	if (!first) { return first; }
	return second;
}

[[nodiscard]] auto wait_logits(DeviceHardware const& hw, std::chrono::steady_clock::time_point deadline, std::string_view phase)
    -> core::Result<void, EngineError> {
	auto const ready = wait_streams(hw, hw.compute_streams, deadline, phase);
	// The mapping starts finite. A fault ends the worker, so the host never has to clear a live device result.
	if (!ready) { return ready; }
	auto const& [_, _, routes, _, score_status] = hw.step_results.host().front();
	if (std::ranges::contains(routes | std::views::join, qwen4_mega::LogitStatus::Nonfinite)) {
		return refuse(EngineFault::RuntimeFailed, "nonfinite MoE router logit");
	}
	if (score_status == qwen4_mega::LogitStatus::Nonfinite) {
		return refuse(EngineFault::RuntimeFailed, std::format("nonfinite {} score", phase));
	}
	return ready;
}

[[nodiscard]] auto upload_control(DeviceHardware& hw, std::size_t card, std::size_t state_offset, std::size_t bytes) -> core::Result<void, EngineError> {
	auto const offset = card * HostControls::bytes_per_card + (state_offset - device_state_layout.token_ids);
	return hw.contexts[card].copy_htod_vmm(hw.compute_streams[card], hw.state_slabs[card], state_offset, hw.host_control_slab,
	                                      offset, bytes).transform_error(from_device_error);
}

[[nodiscard]] auto stage_and_upload(DeviceHardware& hw, std::size_t card, std::size_t state_offset,
                                    std::span<std::uint32_t const> words) -> core::Result<void, EngineError> {
	auto const host = hw.host_control_slab.host();
	auto& inputs = host.front().staging[card].inputs;
	auto const data = std::as_bytes(words);
	std::ranges::copy(data, std::span{inputs}.subspan(state_offset - device_state_layout.token_ids, data.size()).begin());
	return upload_control(hw, card, state_offset, data.size());
}

[[nodiscard]] auto mask_plan(std::optional<GrammarRows> const& masks) -> qwen4_mega::MaskPlan {
	// With no constrained rows the plan is empty and every position scores the full vocabulary.
	return masks ? masks->plan() : qwen4_mega::MaskPlan{};
}

[[nodiscard]] auto mask_address(std::optional<GrammarRows> const& masks, driver::CUdeviceptr state) -> driver::CUdeviceptr {
	return masks ? state + device_state_layout.grammar_mask : driver::CUdeviceptr{0};
}

[[nodiscard]] auto stage_masks(DeviceHardware& hw, std::size_t idx, std::optional<GrammarRows> const& masks, std::size_t rows)
    -> core::Result<void, EngineError> {
	if (!masks) { return {}; }
	core::invariant(masks->size() == rows);
	return upload_control(hw, idx, device_state_layout.grammar_mask, masks->mask_count() * sizeof(HostControls::Mask));
}

[[nodiscard]] constexpr auto slot_history(std::size_t slot) {
	auto const part = [slot](std::size_t base, std::size_t size) { return std::pair{base + slot * size, size}; };
	return std::array{part(device_state_layout.gdn_states, model::gdn_slot_bytes),
	                  part(device_state_layout.gdn_conv_states, model::gdn_conv_bytes_per_slot()),
	                  part(device_state_layout.ple_conv_states, model::ple_conv_bytes_per_slot()),
	                  part(device_state_layout.idx_k_tail, model::idx_k_tail_bytes_per_slot())};
}

struct TapRows { std::size_t first, count, position; };

template<std::size_t Base, std::size_t Rows>
struct TapPlanes {
	static_assert(Rows <= model::df2_window && Base + model::df2_layers * Rows * model::hidden * 2 <= qwen4_draft::Dflash2WorkspaceLayout::scratch.offset);
	[[nodiscard]] static constexpr auto offset(std::size_t plane, std::size_t first, std::size_t count) -> std::size_t {
		core::invariant(plane < model::df2_layers && first < Rows && count > 0 && count <= Rows - first);
		return Base + (plane * Rows + first) * model::hidden * 2;
	}
	[[nodiscard]] static auto inject(DeviceHardware const& hw, std::size_t c, kv::Slot slot, TapRows taps) -> core::Result<void, EngineError> {
		auto const st = hw.state_slabs[c].address();
		auto df2 = qwen4_draft::Dflash2InjectParams{};
		bind_device(df2.weights, st + device_state_layout.dflash2_weights);
		bind_device(df2.workspace, hw.workspace_slabs[c].address() + qwen4_draft::Dflash2WorkspaceLayout::scratch.offset);
		bind_device(df2.ring, st + device_state_layout.dflash2_rings + slot.index() * model::df2_ring_bytes_per_slot());
		bind_device(df2.target_taps.mix_hidden, hw.workspace_slabs[c].address() + offset(0, taps.first, taps.count));
		df2.target_taps.tap_stride_rows = core::narrow<unsigned>(Rows);
		df2.inject_start_pos = core::narrow<unsigned>(taps.position);
		df2.inject_count = core::narrow<unsigned>(taps.count);
		return hw.contexts[c].launch<qwen4_draft::Dflash2InjectKernel>(hw.draft_programs[c], hw.compute_streams[c], df2).transform_error(from_device_error);
	}
};
using PromptTaps = TapPlanes<qwen4_prefill::prefill_workspace.df2_prompt_taps.offset, model::df2_window>;
using VerifyTaps = TapPlanes<qwen4_mega::mega_workspace.df2_mix_taps, model::max_verify_rows>;

enum class HcProjection : std::uint8_t { Sublayer, Last, Sequence };

struct PrefillCardView {
	DeviceHardware& hw;
	PrefillStepInput const& input;
	ReplyPresence const& reply;
	model::Card card;
	float penalty = reply.tokens.empty() ? 0.0F : reply.penalty;
	std::size_t idx = std::to_underlying(card);
	driver::Context const& ctx = hw.contexts[idx];
	driver::Stream const& stream = hw.compute_streams[idx];
	qwen4_prefill::PrefillProgram const& prog = hw.prefill_programs[idx];
	qwen4_mega::MegaWeights const& mega_w = hw.weight_tables[idx].mega;
	driver::CUdeviceptr ws_base = hw.workspace_slabs[idx].address();
	driver::CUdeviceptr peer_ws = hw.workspace_slabs[1 - idx].address();
	driver::CUdeviceptr st_base = hw.state_slabs[idx].address();
	driver::CUdeviceptr kv_base = hw.kv_pool_slabs[idx].address();
	static constexpr auto& pws = qwen4_prefill::prefill_workspace;
	using Inbox = qwen4_prefill::PrefillHcInjectParams::Inbox;
	static_assert(sched::tuning.chunk_tokens <= model::prefill_max_chunk_tokens && model::prefill_max_chunk_tokens <= model::df2_window);
	std::uint32_t chunk_tokens = core::narrow<std::uint32_t>(input.chunk.tokens.size());
	std::uint32_t pos0 = core::narrow<std::uint32_t>(input.chunk.from);
	std::uint32_t prompt_len = pos0 + chunk_tokens;
	std::uint32_t slot = core::narrow<std::uint32_t>(input.chunk.slot.index());
	TapRows taps{.first = 0, .count = chunk_tokens, .position = pos0};

	template<driver::Kernel K>
	[[nodiscard]] auto launch(K::Params const& params) const -> core::Result<void, EngineError> {
		return ctx.launch<K>(prog, stream, params).transform_error(from_device_error);
	}

	template<Inbox I>
	[[nodiscard]] auto injection() const -> qwen4_prefill::PrefillHcInjectParams {
		auto p = qwen4_prefill::PrefillHcInjectParams{};
		p.chunk_tokens = chunk_tokens;
		p.nvlink_generation = hw.reduction;
		bind_device(p.local_out, ws_base + pws.local_out.offset);
		bind_device(p.peer_out_dst, peer_ws + std::to_underlying(I));
		bind_device(p.local_peer_rx, ws_base + std::to_underlying(I));
		bind_device(p.peer_flags, peer_ws + pws.reduction_flags.offset);
		bind_device(p.local_flags, ws_base + pws.reduction_flags.offset);
		bind_device(p.hc_inj, ws_base + pws.hc_inj.offset);
		bind_device(p.hc_streams, ws_base + pws.hc_streams.offset);
		return p;
	}

	template<qwen4_prefill::GemmOp Op, std::same_as<driver::CUdeviceptr>... Scale>
	    requires (sizeof...(Scale) == (qwen4_prefill::scaled_gemm<Op> ? 1UZ : 0UZ))
	[[nodiscard]] auto launch_gemm(std::uint32_t rows, driver::CUdeviceptr activations, driver::CUdeviceptr output,
	                               driver::CUdeviceptr weights, Scale... scales) const -> core::Result<void, EngineError> {
		auto p = qwen4_prefill::PrefillParams{};
		p.chunk_tokens = rows;
		p.gemm_op = Op;
		bind_device(p.weights, weights);
		bind_device(p.activations, activations);
		bind_device(p.output, output);
		(bind_device(p.epilogue_scales, scales), ...);
		return launch<qwen4_prefill::PrefillGemmKernel<Op>>(p);
	}

	template<HcProjection Projection>
	[[nodiscard]] auto launch_hc_pre(qwen4_mega::HcWeights const& hc, qwen4_prefill::PrefillHcLaneParams acc) const
	    -> core::Result<void, EngineError> {
		// The serving LM head reads the last hidden row. Teacher forcing needs every causal prefix.
		auto const rows = Projection == HcProjection::Last ? 1U : chunk_tokens;
		auto norm = qwen4_prefill::PrefillHcNormParams{};
		norm.chunk_tokens = rows;
		using enum qwen4_prefill::HcInjectMode;
		norm.inject_mode = Projection == HcProjection::Sublayer ? ComputeInject : SkipInject;
		bind_device(norm.hc_streams, ws_base + pws.hc_streams.offset + (chunk_tokens - rows) * model::hc_hidden * 2);
		norm.norm_weights = hc.norm;
		norm.w_inj = hc.w_inj;
		bind_device(norm.hc_norm_out, ws_base + pws.hc_norm_scratch.offset);
		bind_device(norm.hc_inj_out, ws_base + pws.hc_inj.offset);
		if (auto const ok = launch<qwen4_prefill::PrefillHcPreNormKernel>(norm); !ok) { return ok; }
		if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::HcDown>(rows, ws_base + pws.hc_norm_scratch.offset,
		                                ws_base + pws.hc_z_scratch.offset,
		                                device_address_of(hc.w_down), device_address_of(hc.w_down_scales));
		    !ok) {
			return ok;
		}
		auto z = qwen4_prefill::PrefillHcZParams{};
		z.chunk_tokens = rows;
		bind_device(z.hc_z, ws_base + pws.hc_z_scratch.offset);
		if (auto const ok = launch<qwen4_prefill::PrefillHcZSiluKernel>(z); !ok) { return ok; }
		constexpr auto w_lane_bytes = model::hidden * model::hc_lowrank;
		auto const scales = device_address_of(hc.w_up_scales);
		acc.chunk_tokens = rows;
		acc.hc_norm = norm.hc_norm_out;
		bind_device(acc.lane, ws_base + pws.hidden_rows.offset);
		bind_device(acc.sub_in_f32, ws_base + pws.hc_sub_in_f32.offset);
		for (auto lane_c = std::uint32_t{0}; lane_c < model::hc_count; ++lane_c) {
			auto const w_addr = device_address_of(hc.w_up) + (std::uint64_t{lane_c} * w_lane_bytes);
			auto const s_addr = scales + lane_c * model::hidden * sizeof(float);
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::HcUpLane>(rows, ws_base + pws.hc_z_scratch.offset,
			                                ws_base + pws.hidden_rows.offset, w_addr, s_addr);
			    !ok) {
				return ok;
			}
			acc.lane_c = lane_c;
			if (auto const ok = launch<qwen4_prefill::PrefillHcAccumLaneKernel>(acc); !ok) { return ok; }
		}
		return {};
	}

	[[nodiscard]] auto begin() const -> core::Result<void, EngineError> {
		// Each QSA grid and the optional final LM grid own one word until this chunk completes.
		constexpr auto counter_bytes = (model::qsa_layers + 1) * sizeof(std::uint32_t);
		static_assert(pws.phase_sync_counter.offset % alignof(std::uint32_t) == 0 && counter_bytes <= pws.phase_sync_counter.bytes);
		auto const reset = ctx.memset_vmm(stream, hw.workspace_slabs[idx], pws.phase_sync_counter.offset, 0, counter_bytes);
		if (!reset) { return std::unexpected(from_device_error(reset.error())); }
		// Only a new sequence starts at zero. Restored prefixes carry history, and DFlash2 never reads outside its prefix.
		if (pos0 == 0) {
			for (auto const& [offset, bytes] : slot_history(slot)) {
				auto const cleared = ctx.memset_vmm(stream, hw.state_slabs[idx], offset, 0, bytes);
				if (!cleared) { return std::unexpected(from_device_error(cleared.error())); }
			}
		}

		if (auto ok = stage_and_upload(hw, idx, device_state_layout.token_ids, input.chunk.tokens); !ok) { return ok; }
		if (input.chunk.read == sched::Read::Last) {
			if (penalty > 0.0F) {
				if (auto ok = stage_and_upload(hw, idx, device_state_layout.presence(slot), reply.card(idx)); !ok) { return ok; }
			}
			if (auto ok = stage_masks(hw, idx, input.grammar_masks, 1); !ok) { return ok; }
		}

		auto embed = qwen4_prefill::PrefillEmbedParams{};
		embed.chunk_tokens = chunk_tokens;
		bind_device(embed.embed_tokens, hw.host_embed_slab.device_address());
		bind_device(embed.token_ids, st_base + device_state_layout.token_ids);
		bind_device(embed.hc_streams, ws_base + pws.hc_streams.offset);
		return launch<qwen4_prefill::PrefillEmbedHcInitKernel>(embed);
	}

	[[nodiscard]] auto attention(std::uint32_t layer) const -> core::Result<void, EngineError> {
		if (layer == model::ple_layer_idx) {
			auto ple = qwen4_prefill::PrefillPleParams{};
			ple.chunk_tokens = chunk_tokens;
			ple.slot = slot;
			ple.ple_weight_scale = hw.ple_weight_scale;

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
			if (auto const ok = launch<qwen4_prefill::PrefillPleUnpackKernel>(ple); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::PleKey>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.hc_norm_scratch.offset, device_address_of(mega_w.ple.w_key)); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::PleVal>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.ple_v.offset, device_address_of(mega_w.ple.w_val)); !ok) { return ok; }
			if (auto const ok = launch<qwen4_prefill::PrefillPleGateNormKernel>(ple); !ok) { return ok; }
			if (auto const ok = launch<qwen4_prefill::PrefillPleConvKernel>(ple); !ok) { return ok; }
		}

		auto mix = qwen4_prefill::PrefillHcLaneParams{};
		// Only the five attention-mix layers feed DFlash2.
		if (auto const plane = model::df2_tap_slot(layer); plane >= 0) {
			bind_device(mix.df2_tap_out, ws_base + PromptTaps::offset(core::narrow<std::size_t>(plane), taps.first, taps.count));
		}
		if (auto const ok = launch_hc_pre<HcProjection::Sublayer>(mega_w.attn_hc[layer], mix); !ok) {
			return ok;
		}

		if (model::is_gdn_layer(core::narrow<int>(layer))) {
			auto const gdn_idx = model::gdn_layer_index(layer);
			auto const& g = mega_w.gdn[gdn_idx];
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::GdnQkv>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.proj_scratch.offset,
			                                device_address_of(g.qkv_proj), device_address_of(g.qkv_scales)); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::GdnZ>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.gdn_z.offset, device_address_of(g.z_proj), device_address_of(g.z_scales)); !ok) { return ok; }
			auto ab = qwen4_prefill::PrefillGdnAbParams{};
			ab.chunk_tokens = chunk_tokens;
			bind_device(ab.sub_in, ws_base + pws.hidden_rows.offset);
			bind_device(ab.a_proj, device_address_of(g.a_proj));
			bind_device(ab.b_proj, device_address_of(g.b_proj));
			bind_device(ab.a_out, ws_base + pws.gdn_a_buf.offset);
			bind_device(ab.b_out, ws_base + pws.gdn_b_buf.offset);
			if (auto const ok = launch<qwen4_prefill::PrefillGdnAbKernel>(ab); !ok) { return ok; }

			static_assert(model::gdn_slot_bytes % model::gdn_layers == 0 && model::gdn_conv_bytes_per_slot() % model::gdn_layers == 0);
			auto const state_layer = slot * model::gdn_layers + gdn_idx;

			auto wy = qwen4_prefill::GdnWyParams{};
			wy.chunk_tokens = chunk_tokens;
			bind_device(wy.qkv, ws_base + pws.proj_scratch.offset);
			bind_device(wy.z, ws_base + pws.gdn_z.offset);
			bind_device(wy.a, ws_base + pws.gdn_a_buf.offset);
			bind_device(wy.b, ws_base + pws.gdn_b_buf.offset);
			bind_device(wy.conv_weight, device_address_of(g.conv_weight));
			bind_device(wy.conv_state, st_base + device_state_layout.gdn_conv_states + state_layer * (model::gdn_conv_bytes_per_slot() / model::gdn_layers));
			bind_device(wy.a_log, device_address_of(g.a_log));
			bind_device(wy.dt_bias, device_address_of(g.dt_bias));
			bind_device(wy.norm_weight, device_address_of(g.out_norm));
			bind_device(wy.recurrent_state, st_base + device_state_layout.gdn_states + state_layer * (model::gdn_slot_bytes / model::gdn_layers));
			bind_device(wy.out, ws_base + pws.hidden_rows.offset);
			if (auto const ok = launch<qwen4_prefill::PrefillGdnWyKernel>(wy); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::AttnOut>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.local_out.offset,
			                                device_address_of(g.out_proj), device_address_of(g.out_scales)); !ok) { return ok; }
		} else {
			auto const qsa_idx = model::qsa_layer_index(layer);
			auto const& q = mega_w.qsa[qsa_idx];
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::QsaQGate>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.proj_scratch.offset,
			                                device_address_of(q.q_gate_proj), device_address_of(q.q_gate_scales)); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::QsaK>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.qsa_k_buf.offset,
			                                device_address_of(q.k_proj), device_address_of(q.k_scales)); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::QsaV>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.qsa_v_buf.offset,
			                                device_address_of(q.v_proj), device_address_of(q.v_scales)); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::QsaIdxQk>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.qsa_idx_qk_buf.offset, device_address_of(q.idx_qk_proj)); !ok) { return ok; }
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
			bind_device(fa2.idx_k_pool, kv_base + KvPoolLayout::idx_pool_offset);
			bind_device(fa2.idx_k_tail, st_base + device_state_layout.idx_k_tail);
			bind_device(fa2.block_tables, st_base + device_state_layout.block_tables);
			bind_device(fa2.idx_scores_ws, ws_base + pws.qsa_idx_scores_ws.offset);
			bind_device(fa2.phase_sync_counter, ws_base + pws.phase_sync_counter.offset + qsa_idx * sizeof(std::uint32_t));
			bind_device(fa2.out, ws_base + pws.hidden_rows.offset);
			if (auto const ok = launch<qwen4_prefill::PrefillQsaFa2Bf16KvKernel>(fa2); !ok) { return ok; }
			if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::AttnOut>(chunk_tokens, ws_base + pws.hidden_rows.offset,
			                                ws_base + pws.local_out.offset,
			                                device_address_of(q.o_proj), device_address_of(q.o_scales)); !ok) { return ok; }
		}

		return launch<qwen4_prefill::PrefillHcPostInjectKernel>(injection<Inbox::Attention>());
	}

	[[nodiscard]] auto experts(std::uint32_t layer) const -> core::Result<void, EngineError> {
		auto const& m = mega_w.moe[layer];
		auto const sub_in = ws_base + pws.hidden_rows.offset;
		if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::Router>(chunk_tokens, sub_in, ws_base + pws.moe_router_logits.offset,
		                                device_address_of(m.router_weight)); !ok) { return ok; }
		auto route = qwen4_prefill::PrefillMoeRouteParams{};
		route.sub_tokens = chunk_tokens;
		route.card = card;
		bind_device(route.results, hw.step_results.device_address());
		bind_device(route.router_logits, ws_base + pws.moe_router_logits.offset);
		bind_device(route.top8_weights, ws_base + pws.moe_top8_weights.offset);
		bind_device(route.csr_offsets, ws_base + pws.moe_csr_offsets.offset);
		bind_device(route.csr_tile_prefix, ws_base + pws.moe_csr_tile_prefix.offset);
		bind_device(route.csr_rows, ws_base + pws.moe_csr_rows.offset);
		if (auto const ok = launch<qwen4_prefill::PrefillMoeRouteCsrKernel>(route); !ok) { return ok; }

		auto const launch_grouped = [&](qwen4_prefill::MoeProjKind kind, driver::CUdeviceptr w, driver::CUdeviceptr s,
		                                driver::CUdeviceptr s2, driver::CUdeviceptr act, driver::CUdeviceptr out) -> core::Result<void, EngineError> {
			auto gp = qwen4_prefill::PrefillMoeGroupedParams{};
			gp.sub_tokens = chunk_tokens;
			gp.proj = kind;
			bind_device(gp.csr_offsets, ws_base + pws.moe_csr_offsets.offset);
			bind_device(gp.csr_tile_prefix, ws_base + pws.moe_csr_tile_prefix.offset);
			bind_device(gp.csr_rows, ws_base + pws.moe_csr_rows.offset);
			bind_device(gp.all_experts_w, w);
			bind_device(gp.all_experts_scales, s);
			bind_device(gp.all_experts_scale2, s2);
			bind_device(gp.activations, act);
			bind_device(gp.output, out);
			return launch<qwen4_prefill::PrefillMoeGroupedNvFp4Kernel>(gp);
		};
		if (auto const ok = launch_grouped(qwen4_prefill::MoeProjKind::Gate, device_address_of(m.expert_gate_w),
		                                   device_address_of(m.expert_gate_scales), device_address_of(m.expert_gate_scale2),
		                                   sub_in, ws_base + pws.moe_gate_buf.offset); !ok) { return ok; }
		if (auto const ok = launch_grouped(qwen4_prefill::MoeProjKind::Up, device_address_of(m.expert_up_w),
		                                   device_address_of(m.expert_up_scales), device_address_of(m.expert_up_scale2),
		                                   sub_in, ws_base + pws.moe_up_buf.offset); !ok) { return ok; }
		auto sw_routed = qwen4_prefill::PrefillSwigluParams{};
		sw_routed.total_elems = std::uint64_t{chunk_tokens} * model::top_k_experts * model::moe_inter_per_card;
		bind_device(sw_routed.gate_in_out, ws_base + pws.moe_gate_buf.offset);
		bind_device(sw_routed.up_in, ws_base + pws.moe_up_buf.offset);
		if (auto const ok = launch<qwen4_prefill::PrefillSwigluKernel>(sw_routed); !ok) { return ok; }
		if (auto const ok = launch_grouped(qwen4_prefill::MoeProjKind::Down, device_address_of(m.expert_down_w),
		                                   device_address_of(m.expert_down_scales), device_address_of(m.expert_down_scale2),
		                                   ws_base + pws.moe_gate_buf.offset, ws_base + pws.moe_slot_out.offset); !ok) { return ok; }

		if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::SharedGate>(chunk_tokens, sub_in,
		                                ws_base + pws.moe_shared_gate.offset,
		                                device_address_of(m.shared_gate_w), device_address_of(m.shared_gate_scales)); !ok) { return ok; }
		if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::SharedUp>(chunk_tokens, sub_in, ws_base + pws.moe_shared_up.offset,
		                                device_address_of(m.shared_up_w), device_address_of(m.shared_up_scales)); !ok) { return ok; }
		auto sw_shared = qwen4_prefill::PrefillSwigluParams{};
		sw_shared.total_elems = std::uint64_t{chunk_tokens} * model::shared_inter_per_card;
		bind_device(sw_shared.gate_in_out, ws_base + pws.moe_shared_gate.offset);
		bind_device(sw_shared.up_in, ws_base + pws.moe_shared_up.offset);
		if (auto const ok = launch<qwen4_prefill::PrefillSwigluKernel>(sw_shared); !ok) { return ok; }
		if (auto const ok = launch_gemm<qwen4_prefill::GemmOp::SharedDown>(chunk_tokens, ws_base + pws.moe_shared_gate.offset,
		                                ws_base + pws.moe_shared_out.offset,
		                                device_address_of(m.shared_down_w), device_address_of(m.shared_down_scales)); !ok) { return ok; }

		auto comb = qwen4_prefill::PrefillMoeCombineParams{};
		comb.inject = injection<Inbox::Moe>();
		bind_device(comb.sub_in, sub_in);
		bind_device(comb.shared_gate_vec, device_address_of(m.shared_gate_vec));
		bind_device(comb.shared_out, ws_base + pws.moe_shared_out.offset);
		bind_device(comb.slot_out, ws_base + pws.moe_slot_out.offset);
		bind_device(comb.top8_weights, ws_base + pws.moe_top8_weights.offset);
		return launch<qwen4_prefill::PrefillMoeCombineKernel>(comb);
	}

	[[nodiscard]] auto finish() const -> core::Result<void, EngineError> {
		if (auto ok = PromptTaps::inject(hw, idx, input.chunk.slot, taps); !ok) { return ok; }
		if (input.chunk.read == sched::Read::Last) {
			if (auto const ok = launch_hc_pre<HcProjection::Last>(mega_w.final_hc, {}); !ok) { return ok; }
			auto lm = qwen4_prefill::PrefillLmHeadParams{};
			bind_device(lm.h_final, ws_base + pws.hidden_rows.offset);
			bind_device(lm.hi4, device_address_of(mega_w.lm_head.hi4));
			bind_device(lm.mid4, device_address_of(mega_w.lm_head.mid4));
			bind_device(lm.lo8, device_address_of(mega_w.lm_head.lo8));
			bind_device(lm.row_meta, device_address_of(mega_w.lm_head.row_meta));
			bind_device(lm.exceptions, device_address_of(mega_w.lm_head.exceptions));
			bind_device(lm.grammar_mask, mask_address(input.grammar_masks, st_base));
			lm.work = mask_plan(input.grammar_masks).work(0);
			bind_device(lm.presence_bitset, st_base + device_state_layout.presence(slot));
			lm.presence_penalty = penalty;
			lm.card = card;
			lm.slot = slot;
			lm.position = prompt_len - 1U;
			lm.nvlink_generation = hw.merge;
			bind_device(lm.phase_sync_counter, ws_base + pws.phase_sync_counter.offset + model::qsa_layers * sizeof(std::uint32_t));
			bind_device(lm.cta_top64, ws_base + pws.lm_head_cta_top64.offset);
			auto const sampler = card == model::Card::One ? peer_ws : ws_base;
			bind_device(lm.sampler_inbox, sampler + pws.lm_head_peer_top64.offset);
			bind_device(lm.sampler_flag, sampler + pws.lm_head_peer_flag.offset);
			lm.rule = input.chunk.rule;
			bind_device(lm.results, hw.step_results.device_address());
			if (input.logprobs == json::Logprobs::On) { lm.score_output = qwen4_mega::ScoreOutput::Copy; }
			return launch<qwen4_prefill::PrefillLmHeadLastKernel>(lm);
		}
		return {};
	}
};

using DecodeReplies = std::array<std::optional<ReplyPresence const&>, model::slots>;

[[nodiscard]] auto pack_decode(DecodeControl& control, DecodeStepInput const& input, ReplyLookup auto& presence, DecodeReplies& uploads)
    -> qwen4_mega::MegaParams {
	auto mega = qwen4_mega::MegaParams{};
	mega.masks = mask_plan(input.grammar_masks);
	static_assert(model::slots <= std::numeric_limits<decltype(mega.slot_mask)>::digits);
	for (auto const& r : input.rows) {
		auto const slot = core::narrow<unsigned>(r.row.slot.index());
		auto const bit = 1U << slot;
		// Two rows for one physical slot would share a single penalty and history.
		core::invariant((mega.slot_mask & bit) == 0U);
		if (r.logprobs == json::Logprobs::On) { mega.score_slots |= bit; }
		control.sampling_rules[slot] = r.row.rule;
		auto const& reply = presence(r.row.request);
		control.presence_penalties[slot] = reply.penalty;
		// Even an empty positive-penalty reply must overwrite the previous occupant's bits.
		if (reply.penalty > 0.0F) { uploads[slot] = reply; }
		mega.slot_mask |= bit;
		core::invariant(r.proposals.size() < model::max_verify_rows - mega.active_rows);
		auto pos = r.row.position;
		for (auto const token : std::views::concat(std::views::single(r.row.token), r.proposals)) {
			auto const i = mega.active_rows++;
			control.token_ids[i] = token;
			control.row_slots[i] = slot;
			control.row_positions[i] = core::narrow<unsigned>(pos++);
		}
	}
	return mega;
}

[[nodiscard]] auto stage_card_decode(DeviceHardware& hw, model::Card card, DecodeStepInput const& input, DecodeReplies const& uploads,
                                     qwen4_mega::MegaParams mega)
    -> core::Result<qwen4_mega::MegaParams, EngineError> {
	auto const idx = std::size_t{std::to_underlying(card)};
	auto const& ctx = hw.contexts[idx];
	auto const& stream = hw.compute_streams[idx];
	auto const st_base = hw.state_slabs[idx].address();
	auto const ws_base = hw.workspace_slabs[idx].address();
	auto const peer_ws = hw.workspace_slabs[1 - idx].address();

	for (auto slot = 0UZ; slot < uploads.size(); ++slot) {
		if (auto const& reply = uploads[slot]) {
			auto const ok = stage_and_upload(hw, idx, device_state_layout.presence(slot), reply->card(idx));
			if (!ok) { return std::unexpected(ok.error()); }
		}
	}
	if (auto ok = stage_masks(hw, idx, input.grammar_masks, mega.active_rows); !ok) { return std::unexpected(ok.error()); }

	auto const sent = ctx.copy_htod_vmm(stream, hw.state_slabs[idx], device_state_layout.token_ids, hw.host_control_slab,
	                                    HostControls::decode_offset, sizeof(DecodeControl));
	if (!sent) { return std::unexpected(from_device_error(sent.error())); }

	bind_device(mega.weights, st_base + device_state_layout.mega_weights);
	bind_device(mega.workspace, ws_base);
	bind_device(mega.peer_workspace, peer_ws);
	bind_device(mega.embed_tokens, hw.host_embed_slab.device_address());
	bind_device(mega.ple_staging_host, hw.ple_staging_slab.device_address());
	bind_device(mega.gdn_states, st_base + device_state_layout.gdn_states);
	bind_device(mega.gdn_conv_states, st_base + device_state_layout.gdn_conv_states);
	bind_device(mega.ple_conv_states, st_base + device_state_layout.ple_conv_states);
	bind_device(mega.kv_pool, hw.kv_pool_slabs[idx].address());
	bind_device(mega.idx_k_pool, hw.kv_pool_slabs[idx].address() + KvPoolLayout::idx_pool_offset);
	bind_device(mega.idx_k_tail, st_base + device_state_layout.idx_k_tail);
	bind_device(mega.block_tables, st_base + device_state_layout.block_tables);
	bind_device(mega.token_ids, st_base + device_state_layout.token_ids);
	bind_device(mega.row_slots, st_base + device_state_layout.row_slots);
	bind_device(mega.row_positions, st_base + device_state_layout.row_positions);
	bind_device(mega.grammar_mask, mask_address(input.grammar_masks, st_base));
	bind_device(mega.presence_bitsets, st_base + device_state_layout.presence_bitsets);
	bind_device(mega.presence_penalties, st_base + device_state_layout.presence_penalties);
	bind_device(mega.sampling_rules, st_base + device_state_layout.sampling_rules);
	mega.ple_weight_scale = hw.ple_weight_scale;
	bind_device(mega.results, hw.step_results.device_address());
	mega.card = card;
	return mega;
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

		return hw.contexts[idx].launch<qwen4_mega::GdnReplayCommitKernel>(hw.mega_programs[idx], hw.compute_streams[idx], commit)
		    .transform_error(from_device_error);
	});
	return enqueued.and_then([&] { return wait_streams(hw, hw.compute_streams, deadline, "gdn_replay_commit"); });
}

enum class SnapshotTransferDir : std::uint8_t { SaveToBlocks, LoadFromBlocks };

[[nodiscard]] constexpr auto slot_segments(kv::Slot source, kv::SnapshotState state) {
	constexpr auto ring = model::df2_ring_bytes_per_slot(), planes = 2 * model::df2_layers;
	auto const slot = source.index(), live = state.dflash2_bytes_per_card();
	// Before wrap each K/V plane has a live prefix. A full ring moves intact, including its physical rotation.
	auto const runs = live == ring ? 1UZ : planes;
	return std::views::concat(slot_history(slot),
	    std::views::iota(0UZ, runs) | std::views::transform([=](std::size_t i) {
		    return std::pair{device_state_layout.dflash2_rings + slot * ring + i * (ring / planes), live / runs};
	    }));
}

// A state boundary can bisect either a slot segment or a pool page. Only the committed bytes belong to the snapshot.
[[nodiscard]] constexpr auto copy_state(auto&& parts, auto&& storage, std::size_t left, auto copy) -> core::Result<void, EngineError> {
	auto part = parts.begin();
	auto used = 0UZ;
	for (auto [offset, space] : storage) {
		while (space > 0 && left > 0) {
			core::invariant(part != parts.end());
			auto const [base, bytes] = *part;
			auto const n = std::min({space, bytes - used, left});
			if (auto r = copy(base + used, offset, n); !r) { return r; }
			offset += n;
			space -= n;
			left -= n;
			used += n;
			if (used == bytes) { ++part; used = 0; }
		}
		if (left == 0) { break; }
	}
	core::invariant(left == 0);
	return {};
}

static_assert([] consteval {
	for (auto const n : {1UZ, model::df2_window - 1, model::df2_window}) {
		auto const state = kv::SnapshotState{.positions = n, .kv_format = model::KvFormat::Bf16};
		auto const spans = slot_segments(kv::Slot::at(model::slots - 1), state);
		if (std::ranges::fold_left(spans, 0UZ, [](auto sum, auto part) { return sum + part.second; }) != state.state_bytes_per_card()) { return false; }
		// Even a maximally fragmented checkpoint must cover the logical state once and leave the last page's padding untouched.
		auto const pages = std::views::iota(0UZ, model::snapshot_blocks) | std::views::transform([](auto i) {
			return std::pair{2 * i * model::kv_block_bytes, model::kv_block_bytes};
		});
		auto copied = 0UZ;
		auto const walk = copy_state(spans, pages, state.state_bytes_per_card(), [&](auto source, auto target, auto bytes) -> core::Result<void, EngineError> {
			core::invariant(source + bytes <= device_state_layout.total_bytes);
			core::invariant(target == copied + copied / model::kv_block_bytes * model::kv_block_bytes);
			copied += bytes;
			return {};
		});
		if (!walk || copied != state.state_bytes_per_card()) { return false; }
	}
	return true;
}());

[[nodiscard]] auto transfer_slot_snapshot_state(DeviceHardware const& hw, auto const& cmd, SnapshotTransferDir dir) {
	return both_cards([&](std::size_t c) {
		auto const& ctx = hw.contexts[c];
		auto const& stream = hw.transfer_streams[c];
		auto const& pool = hw.kv_pool_slabs[c];
		auto const& state = hw.state_slabs[c];
		auto pages = cmd.state_blocks | std::views::transform(KvPoolLayout::slices) | std::views::join;
		return copy_state(slot_segments(cmd.slot, cmd.state), pages, cmd.state.state_bytes_per_card(), [&](auto from, auto to, auto n) {
			return (dir == SnapshotTransferDir::SaveToBlocks ? ctx.copy_dtod_vmm(stream, pool, to, state, from, n)
			                                                : ctx.copy_dtod_vmm(stream, state, from, pool, to, n)).transform_error(from_device_error);
		});
	});
}

// A page contains one K and one V plane per layer. Only complete four-token groups have index keys.
[[nodiscard]] auto copy_prefix(KvPoolLayout::Page from, KvPoolLayout::Page to, std::size_t positions, auto copy)
    -> core::Result<void, EngineError> {
	constexpr auto vec = model::qsa_head_dim * sizeof(std::uint16_t), key = model::idx_head_dim * sizeof(std::uint16_t);
	constexpr auto kv_pitch = model::kv_block_tokens * vec, idx_pitch = model::kv_block_tokens / model::idx_compress_ratio * key;
	static_assert(2 * model::qsa_layers * vec == model::kv_bytes_per_token_per_card(model::KvFormat::Bf16));
	static_assert(model::kv_block_tokens % model::idx_compress_ratio == 0 &&
	              model::qsa_layers * idx_pitch == model::kv_block_tokens * model::indexer_k_bytes_per_token_per_card());
	core::invariant(positions < model::kv_block_tokens);
	// Copy-on-write can detach a wholly speculative page.
	if (positions == 0) { return {}; }
	for (auto layer = 0UZ; layer < model::qsa_layers; ++layer) {
		for (auto const plane : {2 * layer, 2 * layer + 1}) {
			auto const off = plane * kv_pitch;
			if (auto r = copy(from.kv + off, to.kv + off, positions * vec); !r) { return r; }
		}
		if (auto const groups = positions / model::idx_compress_ratio; groups > 0) {
			auto const off = layer * idx_pitch;
			if (auto r = copy(from.index + off, to.index + off, groups * key); !r) { return r; }
		}
	}
	return {};
}

export [[nodiscard]] auto transfer_prefix(std::size_t card, std::span<kv::BlockIndex const> blocks,
                                         std::span<kv::HostBlockIndex const> pages, std::size_t tokens, auto copy)
    -> core::Result<void, EngineError> {
	core::invariant(blocks.size() == pages.size() && blocks.size() == model::divide_up(tokens, model::kv_block_tokens));
	auto const full = tokens / model::kv_block_tokens;
	// A gap at either end would touch a different checkpoint. The writable tail remains plane-by-plane.
	auto const contiguous = [](auto a, auto b) {
		auto const [device, host] = a;
		auto const [next_device, next_host] = b;
		return device + 1 == next_device && host + 1 == next_host;
	};
	for (auto run : std::views::zip(blocks.first(full), pages.first(full)) | std::views::chunk_by(contiguous)) {
		auto const [device, host] = run.front();
		auto const from = KvPoolLayout::page(device), to = KvPoolLayout::host(card, host);
		if (auto r = copy(from.kv, to.kv, run.size() * KvPoolLayout::kv_block_kv_bytes); !r) { return r; }
		if (auto r = copy(from.index, to.index, run.size() * KvPoolLayout::kv_block_idx_bytes); !r) { return r; }
	}
	if (auto const tail = tokens % model::kv_block_tokens; tail > 0) {
		return copy_prefix(KvPoolLayout::page(blocks.back()), KvPoolLayout::host(card, pages.back()), tail, copy);
	}
	return {};
}

/**
 * Production GPU backend dynamically loading `libcuda.so.1` and `libnvidia-ml.so.1` via `driver::load()`.
 * On macOS arm64 where neither vendor library exists, `open_driver()` fails closed with `DriverUnavailable`.
 */
export struct CudaBackend {
	using Bundle = BakedBundle;

	[[nodiscard]] auto gather_ple(auto const& fetch, std::span<std::byte const> table, std::span<tokenizer::Id const> tokens,
	                              auto& history, std::span<std::byte> dst) const {
		return fetch.gather(table, tokens, history, dst);
	}

	[[nodiscard]] static constexpr auto accepts_geometry(kv::Geometry geometry, model::VramBudget const& budget) -> bool {
		return geometry == kv::geometry_for(budget);
	}

	[[nodiscard]] auto open_driver() const -> core::Result<driver::Driver, driver::DeviceError> {
		return driver::load();
	}

	/** Both ranks need the same proposal IDs before PLE hashing, grammar expansion and verification. */
	[[nodiscard]] auto draft_tokens(DeviceHardware& hw, sched::Row const& row, spec::Dflash2Plan plan,
	                                       std::optional<GrammarRows> const& masks, std::chrono::steady_clock::time_point deadline) const
	    -> core::Result<std::vector<tokenizer::Id>, EngineError> {
		auto const count = std::size_t{plan.draft_depth};
		core::invariant(count > 0 && count < model::df2_block_size && (!masks || count == 1));
		// A rejected copy on rank one must not strand rank zero waiting for its proposals.
		auto const staged = both_cards([&](std::size_t i) { return stage_masks(hw, i, masks, 1); });
		if (!staged) { return std::unexpected(staged.error()); }
		++hw.draft;
		auto const enqueued = both_cards([&](std::size_t idx) -> core::Result<void, EngineError> {
			auto const st = hw.state_slabs[idx].address();
			auto df2 = qwen4_draft::Dflash2DraftParams{};
			bind_device(df2.weights, st + device_state_layout.dflash2_weights);
			bind_device(df2.workspace, hw.workspace_slabs[idx].address() + qwen4_draft::Dflash2WorkspaceLayout::scratch.offset);
			bind_device(df2.peer_workspace, hw.workspace_slabs[1 - idx].address() + qwen4_draft::Dflash2WorkspaceLayout::scratch.offset);
			bind_device(df2.ring, st + device_state_layout.dflash2_rings + row.slot.index() * model::df2_ring_bytes_per_slot());
			bind_device(df2.grammar_mask, mask_address(masks, st));
			df2.work = mask_plan(masks).work(0);
			bind_device(df2.results, hw.step_results.device_address());
			df2.anchor_token = row.token;
			df2.anchor_pos = core::narrow<unsigned>(row.position);
			df2.draft_k = plan.draft_depth;
			df2.nvlink_generation = hw.draft;
			return hw.contexts[idx].launch<qwen4_draft::Dflash2DraftKernel>(hw.draft_programs[idx], hw.compute_streams[idx], df2).transform_error(from_device_error);
		});
		if (!enqueued) { return std::unexpected(enqueued.error()); }
		if (auto const waited = wait_logits(hw, deadline, "DFlash2"); !waited) { return std::unexpected(waited.error()); }
		auto const& [_, _, _, drafts, _] = hw.step_results.host().front();
		auto const tokens = std::span{drafts}.first(count);
		if (std::ranges::max(tokens) >= model::sampled_vocabulary) { return refuse(EngineFault::RuntimeFailed, "invalid DFlash2 proposal"); }
		return std::vector<tokenizer::Id>{tokens.begin(), tokens.end()};
	}

	/** Each card orders every write and reuse on one transfer stream, drained before compute. */
	[[nodiscard]] auto apply_kv(DeviceHardware& hw, std::span<kv::Command const> ops) const -> core::Result<void, EngineError> {
		if (ops.empty()) { return {}; }
		auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
		auto submitting = profile_stamp();
		auto const drain = [&] {
			auto const waiting = profile_stamp();
			auto done = wait_streams(hw, hw.transfer_streams, deadline, "apply_kv");
			if constexpr (phase_timing == driver::Timing::On) { ++hw.profile.kv_drains; }
			profile_interval(hw.profile.kv_submit, submitting, waiting);
			submitting = profile_stamp();
			profile_interval(hw.profile.kv_wait, waiting, submitting);
			return done;
		};
		static_assert(2 * model::slots * model::kv_table_blocks * sizeof(kv::BlockIndex) <= HostControls::bytes_per_card);
		auto table_cursor = std::size_t{0};
		auto const transfer = [&](auto const& cmd, auto const& slabs, auto segments) {
			core::invariant(cmd.host_pages.size() == model::snapshot_blocks + cmd.kv_blocks.size());
			auto const pages = std::span{cmd.host_pages};
			return both_cards([&](std::size_t c) -> core::Result<void, EngineError> {
				auto const& ctx = hw.contexts[c];
				auto const& stream = hw.transfer_streams[c];
				auto const copy = [&](driver::VmmBuffer const& buffer, std::size_t device, std::size_t host, std::size_t bytes) {
					if constexpr (phase_timing == driver::Timing::On) { ++hw.profile.snapshot_copies; }
					// Only parking has a device source. Restore always targets a live slot.
					if constexpr (requires { cmd.source; }) {
						return ctx.copy_dtoh_vmm(stream, hw.host_dma_slab, host, buffer, device, bytes).transform_error(from_device_error);
					} else {
						return ctx.copy_htod_vmm(stream, buffer, device, hw.host_dma_slab, host, bytes).transform_error(from_device_error);
					}
				};
				// Park and restore walk the same immutable page list. A fragmented state needs both slices of each run.
				auto const runs = std::views::chunk_by([](auto a, auto b) { return a + 1 == b; }) |
				    std::views::transform([c](auto run) { return KvPoolLayout::host(c, run.front()).slices(run.size()); }) | std::views::join;
				auto const state = [&](auto from, auto to, auto n) { return copy(slabs[c], from, to, n); };
				if (auto r = copy_state(segments(), pages.first(model::snapshot_blocks) | runs, cmd.state.state_bytes_per_card(), state); !r) { return r; }
				auto const page = [&](auto from, auto to, auto n) { return copy(hw.kv_pool_slabs[c], from, to, n); };
				return transfer_prefix(c, cmd.kv_blocks, pages.subspan(model::snapshot_blocks), cmd.state.positions, page);
			});
		};
		auto const live = [&](auto const& cmd, kv::Slot slot) {
			return transfer(cmd, hw.state_slabs, [&] { return slot_segments(slot, cmd.state); });
		};

		auto applied = core::Result<void, EngineError>{};
		for (auto const& op : ops) {
			applied = core::match(
			    op,
			    [&](kv::CopyPrefix const& cmd) {
				    return both_cards([&](std::size_t c) {
					    auto const& pool = hw.kv_pool_slabs[c];
					    return copy_prefix(KvPoolLayout::page(cmd.source), KvPoolLayout::page(cmd.target), cmd.positions, [&](auto from, auto to, auto bytes) {
						    return hw.contexts[c].copy_dtod_vmm(hw.transfer_streams[c], pool, to, pool, from, bytes).transform_error(from_device_error);
					    });
				    });
			    },
			    [&](kv::SetTableRows const& cmd) -> core::Result<void, EngineError> {
				    auto const data = std::as_bytes(std::span{cmd.blocks});
				    // Permanently retired pages can force another admission pass before a cycle fits.
				    if (table_cursor + data.size() > HostControls::bytes_per_card) {
					    if (auto const waited = drain(); !waited) { return waited; }
					    table_cursor = 0;
				    }
				    auto const stage_off = std::exchange(table_cursor, table_cursor + data.size());
				    auto const table_off = (cmd.slot.index() * model::kv_table_blocks + cmd.first) * sizeof(kv::BlockIndex);
				    auto const host = hw.host_control_slab.host();
				    std::ranges::copy(data, std::as_writable_bytes(std::span{host.front().staging}.first<1>()).subspan(stage_off, data.size()).begin());
				    return both_cards([&](std::size_t c) {
					    return hw.contexts[c].copy_htod_vmm(hw.transfer_streams[c], hw.state_slabs[c], device_state_layout.block_tables + table_off,
					                                        hw.host_control_slab, stage_off, data.size()).transform_error(from_device_error);
				    });
			    },
			    [&](kv::SaveSnapshot const& cmd) { return transfer_slot_snapshot_state(hw, cmd, SnapshotTransferDir::SaveToBlocks); },
			    [&](kv::LoadSnapshot const& cmd) { return transfer_slot_snapshot_state(hw, cmd, SnapshotTransferDir::LoadFromBlocks); },
			    [&](kv::ParkSnapshot const& cmd) {
				    return core::match(cmd.source, [&](kv::Slot slot) { return live(cmd, slot); },
				        [&](std::vector<kv::BlockIndex> const& blocks) {
					        return transfer(cmd, hw.kv_pool_slabs, [&] {
						        return blocks | std::views::transform(KvPoolLayout::slices) | std::views::join;
					        });
				        });
			    },
			    [&](kv::RestoreSnapshot const& cmd) { return live(cmd, cmd.slot); });
			if (!applied) { break; }
		}

		// A final snapshot or partially submitted copy can be the last use of a slab, with no later compute to wait on it.
		if (auto const waited = drain(); !waited) { return waited; }
		return applied;
	}

private:
	[[nodiscard]] static auto prefill_layers(DeviceHardware& hw, PrefillStepInput const& input, ReplyPresence const& reply,
	                                         auto finish)
	    -> core::Result<void, EngineError> {
		core::invariant(!input.chunk.tokens.empty() && input.chunk.tokens.size() <= sched::tuning.chunk_tokens);
		auto const cards = std::array{PrefillCardView{.hw = hw, .input = input, .reply = reply, .card = model::Card::Zero},
		                              PrefillCardView{.hw = hw, .input = input, .reply = reply, .card = model::Card::One}};
		if (auto ok = both_cards([&](std::size_t i) { return cards[i].begin(); }); !ok) { return ok; }
		// A full host launch queue can block behind a kernel waiting for its peer. Enqueue both ends before the next phase.
		for (auto layer = std::uint32_t{0}; layer < model::layers; ++layer) {
			++hw.reduction;
			if (auto ok = both_cards([&](std::size_t i) { return cards[i].attention(layer); }); !ok) { return ok; }
			auto const mixed = both_cards([&](std::size_t i) {
				return cards[i].launch_hc_pre<HcProjection::Sublayer>(cards[i].mega_w.moe_hc[layer], {});
			});
			if (!mixed) { return mixed; }
			++hw.reduction;
			if (auto ok = both_cards([&](std::size_t i) { return cards[i].experts(layer); }); !ok) { return ok; }
		}
		return both_cards([&](std::size_t i) { return finish(cards[i]); });
	}

public:
	[[nodiscard]] auto launch_prefill(DeviceHardware& hw, PrefillStepInput const& input, ReplyLookup auto& presence) const
	    -> core::Result<void, EngineError> {
		if (input.chunk.read == sched::Read::Last) { ++hw.merge; }
		return prefill_layers(hw, input, presence(input.chunk.request), [](PrefillCardView const& card) { return card.finish(); });
	}

	/** The offline scorer consumes all final hidden rows before another operation can reuse the workspace. */
	[[nodiscard]] static auto teacher_prefill(DeviceHardware& hw, PrefillStepInput const& input) -> core::Result<void, EngineError> {
		core::invariant(input.chunk.read == sched::Read::Part && !input.grammar_masks);
		auto const launch = prefill_layers(hw, input, ReplyPresence{}, [](PrefillCardView const& card) {
			return card.launch_hc_pre<HcProjection::Sequence>(card.mega_w.final_hc, {});
		});
		if (!launch) { return launch; }
		return wait_logits(hw, input.deadline, "teacher prefill");
	}

	[[nodiscard]] auto complete_prefill(DeviceHardware& hw, PrefillStepInput const& input) const
	    -> core::Result<PrefillStepOutput, EngineError> {
		if (auto const waited = wait_logits(hw, input.deadline, "prefill"); !waited) { return std::unexpected(waited.error()); }
		auto const check_start = profile_stamp();
		auto const& [candidates, settlements, _, _, _] = hw.step_results.host().front();
		auto output = PrefillStepOutput{};
		if (input.chunk.read == sched::Read::Last) {
			auto const slot = core::narrow<std::size_t>(input.chunk.slot.index());
			auto const& [_, id] = std::span{settlements}[slot];
			auto const token = core::try_narrow<tokenizer::Id>(id);
			if (!token) { return refuse(EngineFault::RuntimeFailed, "invalid prefill token"); }
			auto const table = std::span{candidates}.subspan(slot * sampling::top_k_bound);
			auto const checked = read_row(hw.host_control_slab.host().front(), input.grammar_masks, input.logprobs, table, 0, *token);
			if (!checked) { return std::unexpected(checked.error()); }
			output.sampled = *token;
			output.scores = *checked;
		}
		profile_interval(hw.profile.prefill_check, check_start, profile_stamp());
		return output;
	}

	[[nodiscard]] auto launch_decode(DeviceHardware& hw, DecodeStepInput const& input, ReplyLookup auto& presence) const
	    -> core::Result<void, EngineError> {
		auto uploads = DecodeReplies{};
		auto const mega = pack_decode(hw.host_control_slab.host().front().decode, input, presence, uploads);
		// Failed DMA setup must not leave a running peer kernel polling for its partner.
		auto const zero = stage_card_decode(hw, model::Card::Zero, input, uploads, mega);
		if (!zero) { return std::unexpected(zero.error()); }
		auto const one = stage_card_decode(hw, model::Card::One, input, uploads, mega);
		if (!one) { return std::unexpected(one.error()); }
		return both_cards([&](std::size_t i) {
			return hw.contexts[i].launch<qwen4_mega::MegaStepTierABf16KvKernel>(hw.mega_programs[i], hw.compute_streams[i], i == 0 ? *zero : *one)
			    .transform_error(from_device_error);
		});
	}

	[[nodiscard]] auto complete_decode(DeviceHardware& hw, DecodeStepInput const& input) const
	    -> core::Result<DecodeStepOutput, EngineError> {
		if (auto const waited = wait_logits(hw, input.deadline, "decode"); !waited) { return std::unexpected(waited.error()); }
		auto const check_start = profile_stamp();
		auto const& [candidates, settlements, _, _, _] = hw.step_results.host().front();
		auto results = std::vector<DecodeRowResult>{};
		results.reserve(input.rows.size());
		auto const& host = hw.host_control_slab.host().front();
		auto commit_mask = std::uint64_t{0};
		auto row_cursor = 0UZ;
		for (auto const& row_in : input.rows) {
			auto const slot = core::narrow<std::size_t>(row_in.row.slot.index());
			auto const& [accepted_count, id] = std::span{settlements}[slot];
			auto const accepted = core::try_narrow<std::size_t>(accepted_count);
			auto const token = core::try_narrow<tokenizer::Id>(id);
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
				auto const checked = read_row(host, input.grammar_masks, row_in.logprobs, candidates, row_cursor + i, committed[i]);
				if (!checked) { return std::unexpected(checked.error()); }
				if (*checked) { scores.push_back(**checked); }
				commit_mask |= std::uint64_t{1} << (row_cursor + i);
			}
			row_cursor += 1 + row_in.proposals.size();
			results.push_back({
			    .spec_outcome = {.accepted_drafts = *accepted, .bonus = omit ? spec::BonusToken::OmittedOnStop : spec::BonusToken::Included,
			                     .committed_tokens = std::move(committed)},
			    .scores = std::move(scores),
			});
		}

		// Validate every outcome before committing any slot's tap history. The final token is outside the snapshot.
		auto const replay_start = std::chrono::steady_clock::now();
		profile_interval(hw.profile.decode_check, check_start, replay_start);
		row_cursor = 0;
		for (auto const [in, out] : std::views::zip(input.rows, results)) {
			auto const taps = TapRows{.first = row_cursor, .count = out.spec_outcome.committed_tokens.size(), .position = in.row.position};
			auto const saved = both_cards([&](std::size_t c) { return VerifyTaps::inject(hw, c, in.row.slot, taps); });
			if (!saved) { return std::unexpected(saved.error()); }
			row_cursor += 1 + in.proposals.size();
		}
		// The highest committed bit includes any holes left by shorter acceptances in previous slots.
		core::invariant(commit_mask != 0);
		auto const committed = launch_and_wait_gdn_commit(hw, commit_mask, core::narrow<unsigned>(std::bit_width(commit_mask)), input.deadline);
		if (!committed) { return std::unexpected(committed.error()); }
		return DecodeStepOutput{.rows = std::move(results), .replay = std::chrono::steady_clock::now() - replay_start};
	}
};

static_assert(DeviceBackend<CudaBackend>, "CudaBackend satisfies DeviceBackend");

}
