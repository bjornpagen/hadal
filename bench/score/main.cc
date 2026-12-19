// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.driver;
import engine.engine;
import engine.file;
import engine.kv;
import engine.model;
import engine.ple;
import engine.qwen4_prefill;
import engine.qwen4_score;
import engine.sampling;
import engine.sched;
import engine.score;
import engine.sha256;

namespace {

namespace eng = engine::engine;
namespace core = engine::core;
namespace model = engine::model;
namespace kv = engine::kv;
namespace gpu = engine::qwen4_score;
namespace sched = engine::sched;
namespace scoring = engine::score;
using Programs = std::array<gpu::Program, model::cards>;
using Result = core::Result<void, eng::EngineError>;

// No scheduler requests run in this process. The idle pinned snapshot slab holds both disjoint logit shards.
constexpr auto row_bytes = model::vocab * sizeof(float);
static_assert(row_bytes * model::prefill_max_chunk_tokens <= kv::host_dma_bytes);

[[nodiscard]] auto score_chunk(eng::DeviceHardware& hw, Programs const& programs, eng::PrefillStepInput const& input,
                               scoring::Sequence const& sequence) -> Result {
	auto const count = input.chunk.tokens.size();
	if (auto r = eng::CudaBackend::teacher_prefill(hw, input); !r) { return r; }
	auto submitted = eng::both_cards([&](std::size_t i) {
		// The drafter already borrows the target LM shard, including its rank offset and escape table.
		auto p = gpu::Params{.planes = hw.weight_tables[i].dflash2.screened_head, .hidden = {}, .logits = {},
		                     .tokens = core::narrow<unsigned>(count)};
		eng::bind_device(p.hidden, hw.workspace_slabs[i].address() + engine::qwen4_prefill::prefill_workspace.hidden_rows.offset);
		eng::bind_device(p.logits, hw.host_dma_slab.device_address());
		return hw.contexts[i].launch<gpu::Logits>(programs[i], hw.compute_streams[i], p).transform_error(eng::from_device_error);
	});
	auto ready = eng::wait_streams(hw, hw.compute_streams, input.deadline, "student logits");
	if (!submitted) { return submitted; }
	if (!ready) { return ready; }
	auto const bytes = hw.host_dma_slab.host();
	auto logits = std::vector<float>(model::vocab);
	for (auto i = 0UZ; i < count; ++i) {
		std::ranges::copy(bytes.subspan(i * row_bytes, row_bytes), std::as_writable_bytes(std::span{logits}).begin());
		auto const scores = scoring::logprobs(std::span{logits}.first<model::vocab>(), sequence.support[input.chunk.from + i]);
		if (!scores) { return eng::refuse(eng::EngineFault::RuntimeFailed, std::format("invalid logits at position {}", input.chunk.from + i)); }
		for (auto const [id, value] : std::views::zip(sequence.support[input.chunk.from + i], *scores)) { std::println("{} {:.17g}", id, value); }
	}
	return {};
}

[[nodiscard]] auto score(eng::Runtime& runtime, Programs const& programs, scoring::Sequence const& sequence) -> Result {
	auto& hw = runtime.hardware();
	auto const count = sequence.prefix.size();
	auto const slot = kv::Slot::at(0);
	auto blocks = std::vector<kv::BlockIndex>(model::divide_up(count, model::kv_block_tokens));
	std::ranges::iota(blocks, 0U);
	auto const map = std::array<kv::Command, 1>{kv::SetTableRows{.slot = slot, .first = 0, .blocks = std::move(blocks)}};
	if (auto r = runtime.backend().apply_kv(hw, map); !r) { return r; }
	auto history = engine::ple::PleHistory{};
	auto const fetch = engine::ple::Prefetcher{runtime.bundle().ple_format()};
	// The final row in each chunk predicts the next chunk's first token. Carry the same causal history throughout.
	for (auto from = 0UZ; from < count; from += model::prefill_max_chunk_tokens) {
		auto const tokens = std::span{sequence.prefix}.subspan(from, std::min(count - from, model::prefill_max_chunk_tokens));
		auto const staged = fetch.gather(runtime.bundle().ple_bytes(), tokens, history, hw.ple_staging_slab.host());
		if (!staged) { return std::unexpected(eng::from_ple_error(staged.error())); }
		auto const input = eng::PrefillStepInput{
		    .chunk = {.slot = slot, .request = {}, .from = from, .tokens = {tokens.begin(), tokens.end()}, .read = sched::Read::Part,
		              .rule = engine::sampling::rule(engine::sampling::Params{engine::sampling::Greedy{}}, 0)},
		    .grammar_masks = {},
		    .deadline = std::chrono::steady_clock::now() + runtime.config().step_deadline,
		};
		if (auto r = score_chunk(hw, programs, input, sequence); !r) { return r; }
	}
	return {};
}

[[nodiscard]] auto run(std::string_view image, std::span<std::byte const> input) -> Result {
	auto bundle = eng::BakedBundle::open(image);
	if (!bundle) { return std::unexpected(bundle.error()); }
	auto runtime = eng::Runtime::open(eng::CudaBackend{}, *std::move(bundle),
	    {.sam_config = {.max_tokens = model::prefill_max_chunk_tokens, .retain_tokens = model::prefill_max_chunk_tokens / 2},
	     .step_deadline = std::chrono::minutes{5}});
	if (!runtime) { return std::unexpected(runtime.error()); }
	auto& contexts = runtime->hardware().contexts;
	auto first = contexts[0].load<gpu::Program>();
	if (!first) { return std::unexpected(eng::from_device_error(first.error())); }
	auto second = contexts[1].load<gpu::Program>();
	if (!second) { return std::unexpected(eng::from_device_error(second.error())); }
	auto const programs = Programs{*std::move(first), *std::move(second)};
	std::println("{}", runtime->bundle().summary().sources);
	while (!input.empty()) {
		auto sequence = scoring::read_sequence(input);
		if (!sequence) {
			return eng::refuse(eng::EngineFault::CliInvalid,
			                   sequence.error().fault == scoring::Fault::Tokens ? "invalid corpus tokens" : "invalid teacher support");
		}
		input = input.subspan(sequence->bytes);
		if (auto r = score(*runtime, programs, *sequence); !r) { return r; }
	}
	return {};
}

}

auto main(int argc, char** argv) -> int {
	auto const args = engine::cli::args_from(std::span{argv, core::narrow<std::size_t>(argc)});
	if (args.size() != 2) { std::println("Usage: hadal-score <image-stem> <packed-score-input>"); return 2; }
	auto input = engine::file::Mapping::open(std::filesystem::path{args[1]});
	if (!input) { std::println("{}", engine::file::describe(input.error())); return 2; }
	auto const result = run(args[0], input->bytes());
	if (!result) { std::println("{}", eng::describe(result.error())); return 1; }
	return 0;
}
