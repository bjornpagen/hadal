// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake;
import engine.chat;
import engine.core;
import engine.driver;
import engine.driver_double;
import engine.engine;
import engine.file;
import engine.file_write;
import engine.grammar;
import engine.http;
import engine.http_test_client;
import engine.hugepage;
import engine.json;
import engine.json_model;
import engine.kv;
import engine.model;
import engine.net;
import engine.openai;
import engine.ple;
import engine.qwen4_draft;
import engine.qwen4_mega;
import engine.qwen4_prefill;
import engine.sampling;
import engine.sampling_device;
import engine.sched;
import engine.spec;
import engine.testing;
import engine.tokenizer;

namespace {

namespace bake = engine::bake;
namespace chat = engine::chat;
namespace client = engine::http_test_client;
namespace core = engine::core;
namespace driver = engine::driver;
namespace eng = engine::engine;
namespace fake_driver = engine::driver_double;
namespace grammar = engine::grammar;
namespace hugepage = engine::hugepage;
namespace json = engine::json;
namespace kv = engine::kv;
namespace model = engine::model;
namespace net = engine::net;
namespace openai = engine::openai;
namespace ple = engine::ple;
namespace qmega = engine::qwen4_mega;
namespace sampling = engine::sampling;
namespace sched = engine::sched;
namespace spec = engine::spec;
namespace t = engine::testing;
namespace tok = engine::tokenizer;
using namespace std::chrono_literals;

class TempDir {
public:
	explicit TempDir(std::string_view tag) {
		auto const stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		path_ = std::filesystem::temp_directory_path() / std::format("hadal-engine-test-{}-{}", tag, stamp);
		auto ec = std::error_code{};
		std::ignore = std::filesystem::create_directories(path_, ec);
		core::invariant(!ec);
	}
	TempDir(TempDir const&) = delete;
	auto operator=(TempDir const&) -> TempDir& = delete;
	TempDir(TempDir&&) = delete;
	auto operator=(TempDir&&) -> TempDir& = delete;
	~TempDir() {
		auto ec = std::error_code{};
		std::ignore = std::filesystem::remove_all(path_, ec);
	}
	[[nodiscard]] auto file(std::string_view name) const -> std::filesystem::path { return path_ / name; }

private:
	std::filesystem::path path_;
};

[[nodiscard]] auto write_bytes(std::filesystem::path const& path, std::span<std::byte const> bytes) -> bool {
	auto out = engine::file_write::Output::create(path, bytes.size());
	if (!out) { return false; }
	if (auto const written = out->write(0, bytes); !written) { return false; }
	return std::move(*out).commit().has_value();
}

struct BundleSpec {
	bake::WeightTier tier;
	bake::DenseFormat dense;
	model::KvFormat kv;
	bake::PleFormat ple;
	bake::DraftInclusion drafts;
	float ple_scale;
	std::string omit_card0_tensor;
};

[[nodiscard]] auto synthetic_payload(std::string name, bake::TensorKind kind, std::uint8_t tag) -> bake::NamedPayload {
	auto rows = std::uint32_t{4};
	auto cols = std::uint32_t{4};
	auto bytes = std::size_t{0};
	switch (kind) {
	case bake::TensorKind::Fp32Raw: bytes = std::size_t{rows} * cols * sizeof(float); break;
	case bake::TensorKind::Bf16Raw:
	case bake::TensorKind::Bf16Mma: bytes = std::size_t{rows} * cols * 2; break;
	case bake::TensorKind::Int8PerChan:
	case bake::TensorKind::Fp8E4m3Block128:
	case bake::TensorKind::Fp8Raw:
	case bake::TensorKind::LmHeadPlaneLo8: bytes = std::size_t{rows} * cols; break;
	case bake::TensorKind::NvFp4G16:
	case bake::TensorKind::LmHeadPlaneHi4:
	case bake::TensorKind::LmHeadPlaneMid4: bytes = (std::size_t{rows} * cols) / 2; break;
	case bake::TensorKind::LmHeadMeta:
		rows = 8;
		cols = 2;
		bytes = (std::size_t{rows} * sizeof(qmega::LmHeadRowMeta)) + (std::size_t{cols} * sizeof(qmega::LmHeadException));
		break;
	}
	auto data = std::vector<std::byte>(bytes, static_cast<std::byte>(tag));
	if (data.size() >= 8) {
		core::write_le<std::uint64_t>(data, 0, bake::hash_tensor_name(name) ^ std::uint64_t{tag});
	}
	return bake::NamedPayload{.name = std::move(name), .kind = kind, .rows = rows, .cols = cols, .payload = std::move(data)};
}

[[nodiscard]] auto build_card_payloads(BundleSpec const& spec, bake::Card card) -> std::vector<bake::NamedPayload> {
	auto const inv = bake::expected_inventory(spec.tier, spec.dense, spec.ple, spec.drafts);
	auto const tag = static_cast<std::uint8_t>(card == bake::Card::Zero ? 0xA1U : 0xB2U);
	auto out = std::vector<bake::NamedPayload>{};
	out.reserve(1600);
	auto const push = [&](std::string name, bake::TensorKind kind) {
		if (card == bake::Card::Zero && !spec.omit_card0_tensor.empty() && name == spec.omit_card0_tensor) {
			return;
		}
		out.push_back(synthetic_payload(std::move(name), kind, tag));
	};
	for (auto const& s : inv) {
		if (s.placement == bake::Placement::HostPinned || s.placement == bake::Placement::ValidateMetadata ||
		    s.placement == bake::Placement::Excluded || bake::is_routed_expert_source(s.name)) {
			continue;
		}
		if (s.target_kind == bake::TensorKind::Int8PerChan) {
			push(s.name, bake::TensorKind::Int8PerChan);
			push(std::format("{}.row_scales", s.name), bake::TensorKind::Fp32Raw);
		} else if (s.target_kind == bake::TensorKind::LmHeadPlaneHi4) {
			push(std::format("{}.hi4", s.name), bake::TensorKind::LmHeadPlaneHi4);
			push(std::format("{}.mid4", s.name), bake::TensorKind::LmHeadPlaneMid4);
			push(std::format("{}.lo8", s.name), bake::TensorKind::LmHeadPlaneLo8);
			push(std::format("{}.meta", s.name), bake::TensorKind::LmHeadMeta);
		} else {
			push(s.name, s.target_kind);
		}
	}
	auto const push_experts = [&](std::string_view prefix) {
		for (auto const proj : std::array<std::string_view, 3>{"gate_proj", "up_proj", "down_proj"}) {
			auto const base = std::format("{}mlp.experts.{}", prefix, proj);
			if (spec.tier == bake::WeightTier::TierA_NvFp4) {
				push(std::format("{}.weight", base), bake::TensorKind::NvFp4G16);
				push(std::format("{}.weight_scale", base), bake::TensorKind::NvFp4G16);
				push(std::format("{}.weight_scale_2", base), bake::TensorKind::Fp32Raw);
			} else {
				push(std::format("{}.weight", base), bake::TensorKind::Fp8E4m3Block128);
				push(std::format("{}.weight_scale_inv", base), bake::TensorKind::Fp32Raw);
			}
		}
	};
	for (auto l = std::size_t{0}; l < model::layers; ++l) {
		push_experts(std::format("model.language_model.layers.{}.", l));
	}
	if (spec.drafts != bake::DraftInclusion::CoreOnly) {
		push_experts("mtp.layers.0.");
	}
	return out;
}

[[nodiscard]] auto write_synthetic_bundle(TempDir const& dir, std::string_view stem_name, BundleSpec const& spec)
    -> std::filesystem::path {
	auto const stem = dir.file(stem_name);
	auto const c0_bytes = bake::encode_image(spec.tier, spec.dense, spec.kv, spec.ple, bake::Card::Zero,
	                                         build_card_payloads(spec, bake::Card::Zero));
	auto const c1_bytes = bake::encode_image(spec.tier, spec.dense, spec.kv, spec.ple, bake::Card::One,
	                                         build_card_payloads(spec, bake::Card::One));
	core::invariant(c0_bytes.has_value() && c1_bytes.has_value());

	auto scale_buf = std::vector<std::byte>(sizeof(float), std::byte{0});
	core::write_le<float>(scale_buf, 0, spec.ple_scale);
	auto host_payloads = std::vector<bake::NamedPayload>{
	    {.name = std::string{bake::host_embed_tokens_name}, .kind = bake::TensorKind::Bf16Raw, .rows = 16, .cols = 64,
	     .payload = std::vector<std::byte>(2048, std::byte{0x11})},
	    {.name = std::string{bake::host_ple_table_name},
	     .kind = spec.ple == bake::PleFormat::Fp8E4m3 ? bake::TensorKind::Fp8Raw : bake::TensorKind::Bf16Raw,
	     .rows = ple::num_heads, .cols = ple::head_dim,
	     .payload = std::vector<std::byte>(ple::token_bytes(eng::to_ple_format(spec.ple)), std::byte{0x22})},
	    {.name = std::string{bake::host_ple_scale_name}, .kind = bake::TensorKind::Fp32Raw, .rows = 1, .cols = 1,
	     .payload = std::move(scale_buf)},
	};
	if (spec.drafts == bake::DraftInclusion::WithMtpAndDflash2) {
		host_payloads.push_back({.name = std::string{bake::host_df2_pred_codebook_name}, .kind = bake::TensorKind::Bf16Raw,
		                         .rows = 16, .cols = 16, .payload = std::vector<std::byte>(512, std::byte{0x33})});
	}
	auto const host_bytes = bake::encode_image(spec.tier, spec.dense, spec.kv, spec.ple, bake::Card::Host, host_payloads);
	core::invariant(host_bytes.has_value());

	core::invariant(write_bytes(std::filesystem::path{std::format("{}.card0.qw4i", stem.string())}, *c0_bytes));
	core::invariant(write_bytes(std::filesystem::path{std::format("{}.card1.qw4i", stem.string())}, *c1_bytes));
	core::invariant(write_bytes(std::filesystem::path{std::format("{}.host.qw4i", stem.string())}, *host_bytes));
	return stem;
}

constexpr eng::ExpectedProfile tier_a_full_profile{
    .weight_tier = model::WeightTier::TierA_NvFp4,
    .dense_format = model::DenseFormat::Int8PerChan,
    .kv_format = model::KvFormat::Bf16,
    .mtp = model::MtpMode::Included,
    .dflash2 = eng::Dflash2Mode::Included,
};

constexpr BundleSpec tier_a_bundle_spec{
    .tier = bake::WeightTier::TierA_NvFp4,
    .dense = bake::DenseFormat::Int8PerChan,
    .kv = model::KvFormat::Bf16,
    .ple = bake::PleFormat::Fp8E4m3,
    .drafts = bake::DraftInclusion::WithMtpAndDflash2,
    .ple_scale = 0.015625F,
    .omit_card0_tensor = {},
};

constexpr hugepage::AllocationPolicy test_2m_policy{
    .page_size = hugepage::PageSize::Size2MiB,
    .numa = hugepage::NumaPolicy::Node0,
    .lock = hugepage::MemoryLock::None,
};

constexpr spec::SamConfig test_sam_config{.max_tokens = 4096, .retain_tokens = 1024};

[[nodiscard]] auto make_runtime_config() -> eng::RuntimeConfig {
	return eng::RuntimeConfig{
	    .ple_policy = test_2m_policy,
	    .host_slab_policy = test_2m_policy,
	    .sam_config = test_sam_config,
	    .step_deadline = 5000ms,
	};
}

enum class DriverPresence : std::uint8_t { Available, Missing };

/** Test double satisfying `DeviceBackend`: launches the real PTX kernels and applies real `CudaBackend::apply_kv`. */
struct DoubleBackend {
	DoubleBackend(driver::Driver drv, DriverPresence pres, std::vector<tok::Id> tokens)
	    : fake_driver{drv}, presence{pres}, scripted_tokens{std::move(tokens)} {}

	driver::Driver fake_driver;
	DriverPresence presence;
	std::vector<tok::Id> scripted_tokens;
	std::chrono::milliseconds artificial_decode_delay{0};
	std::size_t kv_op_count = 0;
	std::size_t prefill_calls = 0;
	std::size_t decode_calls = 0;
	std::size_t observed_constrained_masks = 0;
	std::size_t observed_unconstrained_steps = 0;
	std::size_t observed_presence_uploads = 0;
	std::unordered_map<std::uint64_t, std::size_t> cursors;

	std::vector<ple::RowIds> staged_rows;

	[[nodiscard]] auto gather_ple(ple::Prefetcher const& fetch, std::span<std::byte const> table, std::span<ple::RowIds const> rows,
	                              std::span<std::byte> dst) -> core::Result<std::size_t, ple::PleError> {
		staged_rows.append_range(rows);
		// The test image has one representative row per head.
		auto mapped = std::vector<ple::RowIds>(rows.size());
		for (auto& ids : mapped) { std::iota(ids.begin(), ids.end(), 0U); }
		return fetch.gather_rows(table, mapped, dst);
	}

	[[nodiscard]] auto open_driver() const -> core::Result<driver::Driver, driver::DeviceError> {
		if (presence == DriverPresence::Missing) {
			return std::unexpected(driver::DeviceError{
			    .reason = driver::DriverUnavailable{.library = driver::Library::Cuda, .stage = driver::LoadStage::Open, .name = "libcuda.so.1"},
			});
		}
		return fake_driver;
	}

	[[nodiscard]] auto apply_kv(eng::DeviceHardware& hw, std::span<kv::Command const> ops) -> core::Result<void, eng::EngineError> {
		kv_op_count += ops.size();
		return eng::CudaBackend{}.apply_kv(hw, ops);
	}

	[[nodiscard]] auto launch_prefill(eng::DeviceHardware& hw, eng::PrefillStepInput const& input)
	    -> core::Result<void, eng::EngineError> {
		prefill_calls += 1;
		return eng::CudaBackend{}.launch_prefill(hw, input);
	}

	[[nodiscard]] static auto synthetic_top64(tok::Id primary) -> std::array<sampling::Candidate, sampling::top_k_bound> {
		auto out = std::array<sampling::Candidate, sampling::top_k_bound>{};
		out.fill(qmega::padding);
		out[0] = {.logit = 4.0F, .id = core::narrow<int>(primary)};
		out[1] = {.logit = 3.0F, .id = primary == 10U ? 11 : 10};
		out[2] = {.logit = 2.0F, .id = primary == 12U ? 13 : 12};
		return out;
	}

	[[nodiscard]] auto complete_prefill(eng::DeviceHardware& hw, eng::PrefillStepInput const& input) -> core::Result<eng::PrefillStepOutput, eng::EngineError> {
		if (auto const waited = eng::wait_streams(hw, hw.compute_streams, input.deadline, "prefill"); !waited) { return std::unexpected(waited.error()); }
		if (input.constraint == eng::StepConstraint::Constrained) { observed_constrained_masks += input.grammar_masks[0].empty() ? 0 : 1; }
		else { observed_unconstrained_steps += 1; }
		auto sampled = std::optional<tok::Id>{};
		auto scores = std::optional<eng::RowScores>{};
		if (input.chunk.read == sched::Read::Last) {
			sampled = next_token(input.chunk.request.bits, input.grammar_masks, 0);
			if (input.logprobs == json::Logprobs::On) { scores = eng::score_row(synthetic_top64(*sampled), *sampled).value(); }
		}
		return eng::PrefillStepOutput{.done = {.sampled = sampled, .took = std::chrono::microseconds{250}}, .scores = scores};
	}

	[[nodiscard]] auto launch_decode(eng::DeviceHardware& hw, model::Card card, eng::DecodeStepInput const& input)
	    -> core::Result<void, eng::EngineError> {
		decode_calls += 1;
		return eng::launch_card_decode(hw, card, input);
	}

	[[nodiscard]] auto complete_decode(eng::DeviceHardware& hw, eng::DecodeStepInput const& input)
	    -> core::Result<eng::DecodeStepOutput, eng::EngineError> {
		if (artificial_decode_delay > 0ms) {
			auto const until = std::chrono::steady_clock::now() + artificial_decode_delay;
			while (std::chrono::steady_clock::now() < until) {}
		}
		if (auto const waited = eng::wait_streams(hw, hw.compute_streams, input.deadline, "decode"); !waited) {
			return std::unexpected(waited.error());
		}
		auto out_rows = std::vector<eng::DecodeRowResult>{};
		out_rows.reserve(input.rows.size());
		auto commit_mask = std::uint64_t{0};
		auto row_cursor = std::size_t{0};
		for (auto const& r : input.rows) {
			if (r.constraint == eng::StepConstraint::Constrained && !r.grammar_masks[0].empty()) {
				observed_constrained_masks += 1;
			} else if (r.constraint == eng::StepConstraint::Unconstrained) {
				observed_unconstrained_steps += 1;
			}
			if (!r.presence_bitsets[0].empty()) {
				observed_presence_uploads += 1;
			}
			auto const source = r.source;
			auto const drafted = r.proposals.size();
			auto committed = std::vector<tok::Id>{};
			auto accepted_drafts = std::size_t{0};
			auto bonus = spec::BonusToken::Included;

			auto const accept_host_draft = [&](std::span<spec::Token const> toks) {
				auto const accept_n = std::min(toks.size(), r.row.most);
				committed.assign(toks.begin(), toks.begin() + core::narrow<std::ptrdiff_t>(accept_n));
				accepted_drafts = accept_n;
				if (accept_n < r.row.most && (committed.empty() || !sched::ends_turn(committed.back()))) {
					committed.push_back(next_token(r.row.request.bits, r.grammar_masks, accepted_drafts));
				} else {
					bonus = spec::BonusToken::OmittedOnStop;
				}
			};
			if (source == spec::DraftSource::GrammarJumpForward || source == spec::DraftSource::SuffixWide) {
				accept_host_draft(r.proposals);
			} else if (drafted > 0 && r.constraint == eng::StepConstraint::Unconstrained) {
				auto const desired = std::min<std::size_t>({drafted, r.row.most - 1, std::size_t{2}});
				for (auto i = std::size_t{0}; i < desired; ++i) {
					auto const next = next_token(r.row.request.bits, r.grammar_masks, accepted_drafts);
					committed.push_back(next);
					accepted_drafts += 1;
					if (sched::ends_turn(next)) { bonus = spec::BonusToken::OmittedOnStop; break; }
				}
				if (bonus == spec::BonusToken::Included) {
					committed.push_back(next_token(r.row.request.bits, r.grammar_masks, accepted_drafts));
				}
			} else {
				committed.push_back(next_token(r.row.request.bits, r.grammar_masks, accepted_drafts));
			}

			for (auto k = std::size_t{0}; k < committed.size() && row_cursor + k < model::max_verify_rows; ++k) {
				commit_mask |= (std::uint64_t{1} << (row_cursor + k));
			}
			row_cursor += 1 + drafted;

			auto scores = std::vector<eng::RowScores>{};
			if (r.logprobs == json::Logprobs::On) {
				scores.reserve(committed.size());
				for (auto const id : committed) { scores.push_back(eng::score_row(synthetic_top64(id), id).value()); }
			}
			out_rows.push_back(eng::DecodeRowResult{
			    .spec_outcome = {.accepted_drafts = accepted_drafts,
			                     .bonus = bonus, .committed_tokens = std::move(committed)},
			    .scores = std::move(scores),
			});
		}
		if (commit_mask != 0ULL) {
			if (auto const ok = eng::launch_and_wait_gdn_commit(hw, commit_mask, core::narrow<unsigned>(row_cursor), input.deadline); !ok) {
				return std::unexpected(ok.error());
			}
		}
		return eng::DecodeStepOutput{.rows = std::move(out_rows), .took = std::chrono::microseconds{400}};
	}

private:
	[[nodiscard]] auto next_token(std::uint64_t request_bits, std::array<std::vector<std::uint32_t>, model::cards> const& masks,
	                              std::size_t row) -> tok::Id {
		auto const cursor = cursors[request_bits]++;
		auto const scripted = cursor < scripted_tokens.size() ? scripted_tokens[cursor] : tok::id(tok::Added::im_end);
		if (masks[0].empty()) { return scripted; }
		auto const allowed = [&](tok::Id token) {
			auto const local = token % model::vocab_per_card;
			auto const word = masks.at(token / model::vocab_per_card).at(row * eng::presence_card_words + local / 32);
			return ((word >> (local % 32)) & 1U) != 0U;
		};
		if (cursor < scripted_tokens.size() && allowed(scripted)) { return scripted; }
		for (auto id = tok::Id{0}; id < model::sampled_vocabulary; ++id) {
			if (!sched::ends_turn(id) && allowed(id)) { return id; }
		}
		for (auto const id : {tok::id(tok::Added::endoftext), tok::id(tok::Added::im_end)}) {
			if (allowed(id)) { return id; }
		}
		core::invariant(false);
		std::unreachable();
	}
};

static_assert(eng::DeviceBackend<DoubleBackend>, "DoubleBackend satisfies DeviceBackend");

[[nodiscard]] auto encode_utf8(tok::Tokenizer const& tokenizer, std::string_view text) -> std::vector<tok::Id> {
	auto const piece = std::array<tok::Piece, 1>{tok::Text{.utf8 = text, .spelling = tok::Spelling::Characters}};
	auto encoded = tokenizer.encode(piece);
	core::invariant(encoded.has_value());
	return std::move(*encoded);
}

auto baked_bundle_open_inspect_and_refusals(t::Context& ctx) -> void {
	auto const dir = TempDir{"bundle"};
	auto const stem = write_synthetic_bundle(dir, "qwen4_a", tier_a_bundle_spec);

	// All 5 path spellings resolve to the same 3-file bundle.
	for (auto const suffix : std::array<std::string_view, 5>{"", ".qw4i", ".card0.qw4i", ".card1.qw4i", ".host.qw4i"}) {
		auto const path = std::format("{}{}", stem.string(), suffix);
		auto opened = eng::BakedBundle::open(path, tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		if (!ctx.expect(opened.has_value(), std::format("bundle opens via '{}'", suffix))) { return; }
		ctx.expect_eq(opened->ple_format(), ple::PleFormat::Fp8E4m3);
		ctx.expect_eq(opened->ple_weight_scale(), 0.015625F);
		ctx.expect_eq(opened->mtp_mode(), model::MtpMode::Included);
		ctx.expect_eq(opened->dflash2_mode(), eng::Dflash2Mode::Included);
		ctx.expect(!opened->card_mappings_released(), "card mappings initially live");
		ctx.expect(!opened->card_payload_bytes(model::Card::Zero).empty(), "card0 payload mapped");
		ctx.expect(!opened->card_payload_bytes(model::Card::One).empty(), "card1 payload mapped");
		ctx.expect_eq(opened->embed_bytes().size(), std::size_t{2048});
		ctx.expect_eq(opened->ple_bytes().size(), std::size_t{2048});
		ctx.expect_eq(opened->df2_pred_codebook_bytes().size(), std::size_t{512});

		opened->release_card_mappings();
		ctx.expect(opened->card_mappings_released(), "card mappings released immediately after DMA");
		ctx.expect(opened->card_payload_bytes(model::Card::Zero).empty(), "card0 bytes empty after release");
		ctx.expect_eq(opened->ple_bytes().size(), std::size_t{2048});
	}

	auto tiny = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
	if (ctx.expect(tiny.has_value(), "synthetic bundle opens")) {
		auto const runtime = eng::Runtime::open(eng::CudaBackend{}, *std::move(tiny), make_runtime_config());
		ctx.expect(!runtime && runtime.error().fault == eng::EngineFault::ImageInvalid, "undersized PLE refused before driver startup");
	}
	auto const inspected = eng::BakedBundle::inspect(stem.string());
	if (ctx.expect(inspected.has_value(), "BakedBundle::inspect succeeds")) {
		ctx.expect_eq(inspected->weight_tier, model::WeightTier::TierA_NvFp4);
		ctx.expect_eq(inspected->ple_format, ple::PleFormat::Fp8E4m3);
		ctx.expect_eq(inspected->ple_weight_scale, 0.015625F);
		ctx.expect_gt(inspected->cards[0].tensor_count, std::size_t{1000});
		ctx.expect_eq(inspected->cards[0].tensor_count, inspected->cards[1].tensor_count);
	}
	auto const single = eng::BakedBundle::inspect_file(std::format("{}.host.qw4i", stem.string()));
	ctx.expect(single.has_value() && single->header.card == bake::Card::Host, "inspect_file validates single host file");

	// Tier B + BF16 PLE round-trip.
	auto spec_b = tier_a_bundle_spec;
	spec_b.tier = bake::WeightTier::TierB_OfficialFp8;
	spec_b.kv = model::KvFormat::Fp8E4m3;
	spec_b.ple = bake::PleFormat::Bf16;
	spec_b.ple_scale = 1.0F;
	spec_b.drafts = bake::DraftInclusion::CoreOnly;
	auto const stem_b = write_synthetic_bundle(dir, "qwen4_b", spec_b);
	auto const ins_b = eng::BakedBundle::inspect(stem_b.string());
	if (ctx.expect(ins_b.has_value(), "Tier B BF16-PLE CoreOnly bundle inspects")) {
		ctx.expect_eq(ins_b->ple_format, ple::PleFormat::Bf16);
		ctx.expect_eq(ins_b->mtp, model::MtpMode::Omitted);
		ctx.expect_eq(ins_b->dflash2, eng::Dflash2Mode::Omitted);
	}

	// Refusals: TierMismatch, Tier A + FP8 KV, missing MTP/DFlash2, missing sibling, tampered SHA-256, non-positive PLE scale.
	auto bad_kv = tier_a_full_profile;
	bad_kv.kv_format = model::KvFormat::Fp8E4m3;
	auto const r_kv = eng::BakedBundle::open(stem.string(), bad_kv.weight_tier, bad_kv.kv_format);
	ctx.expect(!r_kv && r_kv.error().fault == eng::EngineFault::TierMismatch, "Tier A + FP8 KV refused");

	auto const r_tier = eng::BakedBundle::open(stem_b.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
	ctx.expect(!r_tier && r_tier.error().fault == eng::EngineFault::TierMismatch, "Tier B opened as Tier A refused");

	auto missing_dir_path = dir.file("nonexistent");
	auto const r_miss = eng::BakedBundle::open(missing_dir_path.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
	ctx.expect(!r_miss && r_miss.error().fault == eng::EngineFault::ImageInvalid, "missing bundle refused");

	auto bad_scale_spec = tier_a_bundle_spec;
	bad_scale_spec.ple_scale = 0.0F;
	auto const bad_scale_stem = write_synthetic_bundle(dir, "bad_scale", bad_scale_spec);
	auto const r_scale = eng::BakedBundle::open(bad_scale_stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
	ctx.expect(!r_scale && r_scale.error().fault == eng::EngineFault::ImageInvalid, "zero ple_weight_scale refused");

	// Tamper one byte in card1.qw4i -> SHA-256 mismatch -> ImageInvalid.
	auto const c1_path = std::filesystem::path{std::format("{}.card1.qw4i", stem.string())};
	auto const c1_file = engine::file::Mapping::open(c1_path);
	if (ctx.expect(c1_file.has_value(), "read card1 for tamper test")) {
		auto tampered = std::vector<std::byte>(c1_file->bytes().begin(), c1_file->bytes().end());
		tampered.back() ^= std::byte{0xFF};
		ctx.expect(write_bytes(c1_path, tampered), "overwrite tampered card1");
		auto const r_tamper = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		ctx.expect(!r_tamper && r_tamper.error().fault == eng::EngineFault::ImageInvalid, "tampered card1 SHA-256 refused");
	}
}

auto weight_streaming_kernels_and_machine_gates(t::Context& ctx) -> void {
	auto const dir = TempDir{"weights"};
	auto const stem = write_synthetic_bundle(dir, "full", tier_a_bundle_spec);

	// 1. Real DMA weight streaming + device MegaWeights/Dflash2Weights verification + card unmapping!
	{
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		{
			auto bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
			if (!ctx.expect(bundle.has_value(), "open full bundle")) { return; }
			auto const lm_hi4_entry = bundle->find_card_tensor(model::Card::Zero, "lm_head.weight.hi4");
			auto const lm_meta_entry = bundle->find_card_tensor(model::Card::One, "lm_head.weight.meta");
			auto const c0_payload_copy = std::vector<std::byte>(bundle->card_payload_bytes(model::Card::Zero).begin(),
			                                                    bundle->card_payload_bytes(model::Card::Zero).end());
			auto const c1_payload_copy = std::vector<std::byte>(bundle->card_payload_bytes(model::Card::One).begin(),
			                                                    bundle->card_payload_bytes(model::Card::One).end());
			if (!ctx.expect(lm_hi4_entry.has_value() && lm_meta_entry.has_value(), "lm_head entries found")) { return; }

			auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
			    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*bundle),
			    make_runtime_config());
			if (!ctx.expect(rt.has_value(), "runtime brings up and uploads full bundle")) { return; }

			ctx.expect_eq(rt->status().loaded_kernels_per_card, eng::verified_kernels_per_card);
			ctx.expect(rt->bundle().card_mappings_released(), "card0/card1 unmapped immediately after VRAM DMA");

			// Byte-for-byte check of streamed weights in BOTH cards' VMM slabs via `fake.read_vmm`!
			auto const& hw = rt->hardware();
			auto const vmm0 = fake.read_vmm(hw.weights_slabs[0].address(), c0_payload_copy.size());
			auto const vmm1 = fake.read_vmm(hw.weights_slabs[1].address(), c1_payload_copy.size());
			ctx.expect(vmm0.has_value() && *vmm0 == c0_payload_copy, "Card 0 VMM weights match card0.qw4i payload byte-for-byte");
			ctx.expect(vmm1.has_value() && *vmm1 == c1_payload_copy, "Card 1 VMM weights match card1.qw4i payload byte-for-byte");

			// Verify `lm_head.weight.meta` row_meta + exceptions ABI offset (`rows * 24 B`) on BOTH cards & in device VMM!
			auto const& lm1 = hw.weight_tables[1].mega.lm_head;
			auto const meta_addr = eng::device_address_of(lm1.row_meta);
			auto const exc_addr = eng::device_address_of(lm1.exceptions);
			ctx.expect_eq(exc_addr - meta_addr, std::uint64_t{lm_meta_entry.value().rows} * sizeof(qmega::LmHeadRowMeta));
			ctx.expect(hw.weight_tables[0].dflash2.has_value(), "DFlash2 tables resolved");

			auto const dev_mega = fake.read_vmm(hw.state_slabs[0].address() + eng::device_state_layout.mega_weights,
			                                    sizeof(qmega::MegaWeights));
			auto const host_mega = std::as_bytes(std::span<qmega::MegaWeights const, 1>{&hw.weight_tables[0].mega, 1});
			ctx.expect(dev_mega.has_value() && std::ranges::equal(*dev_mega, host_mega), "MegaWeights uploaded verbatim into state_slabs[0]");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "zero driver leaks/violations after teardown");
	}

	// 2. Missing tensor in card0 -> fail-closed ImageInvalid before DMA!
	{
		auto omit_spec = tier_a_bundle_spec;
		omit_spec.omit_card0_tensor = "model.language_model.layers.39.mlp.experts.down_proj.weight";
		auto const omit_stem = write_synthetic_bundle(dir, "missing_tensor", omit_spec);
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		auto bundle = eng::BakedBundle::open(omit_stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		if (ctx.expect(bundle.has_value(), "bundle opens structurally before weight resolution")) {
			auto const rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
			    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*bundle),
			    make_runtime_config());
			ctx.expect(!rt && rt.error().fault == eng::EngineFault::ImageInvalid, "missing expert tensor refused fail-closed");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after missing-tensor refusal");
	}

	// 2b. Tier B + BF16 dense + FP8 KV end-to-end kernel dispatch (verifying all Tier B / BF16-dense / FP8-KV kernels).
	{
		auto const spec_b = BundleSpec{
		    .tier = bake::WeightTier::TierB_OfficialFp8, .dense = bake::DenseFormat::Bf16, .kv = model::KvFormat::Fp8E4m3,
		    .ple = bake::PleFormat::Bf16, .drafts = bake::DraftInclusion::WithMtp, .ple_scale = 1.0F, .omit_card0_tensor = {},
		};
		auto const prof_b = eng::ExpectedProfile{
		    .weight_tier = model::WeightTier::TierB_OfficialFp8, .dense_format = model::DenseFormat::Bf16,
		    .kv_format = model::KvFormat::Fp8E4m3, .mtp = model::MtpMode::Included, .dflash2 = eng::Dflash2Mode::Omitted,
		};
		auto const stem_b = write_synthetic_bundle(dir, "tier_b_bf16_fp8", spec_b);
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		{
			auto bundle = eng::BakedBundle::open(stem_b.string(), prof_b.weight_tier, prof_b.kv_format);
			auto tok_loaded = tok::load();
			if (!ctx.expect(bundle.has_value() && tok_loaded.has_value(), "open Tier B BF16-dense FP8-KV bundle")) { return; }
			auto script = encode_utf8(*tok_loaded, "ok");
			script.push_back(tok::id(tok::Added::im_end));
			auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
			    DoubleBackend{fake.driver(), DriverPresence::Available, script}, std::move(*bundle),
			    make_runtime_config());
			if (!ctx.expect(rt.has_value(), "Tier B runtime opened")) { return; }
			auto const res = rt->run_request(eng::RuntimeRequest{
			    .tag = "tier-b",
			    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Hi"), .marks = {},
			                   .sampling = sampling::Params{sampling::Greedy{}}, .limit = sched::AtMost{.tokens = 8}},
			    .grammar = std::nullopt, .reply = std::nullopt,
			});
			ctx.expect(res.has_value(), "Tier B request completed");
			auto saw = std::unordered_set<std::string_view>{};
			for (auto const& l : fake.launches()) { saw.insert(l.entry); }
			for (auto const k : std::array<std::string_view, 4>{
			         "hadal_prefill_gemm_bf16", "hadal_prefill_qsa_fa2_fp8kv", "hadal_prefill_moe_grouped_fp8",
			         "hadal_mega_step_tier_b_bf16dense_fp8kv"}) {
				ctx.expect(saw.contains(k), std::format("Tier B kernel '{}' launched", k));
			}
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after Tier B test");
	}

	// 3. Machine gate refusals (DriverUnavailable, old driver, 1 card, wrong SM, missing NVLink4, OOM).
	auto const check_machine_refusal = [&](std::string_view label, fake_driver::Machine machine, DriverPresence pres,
	                                 eng::EngineFault expected_fault) {
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		if (!ctx.expect(bundle.has_value(), label)) { return; }
		auto const rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), pres, {}}, std::move(*bundle),
		    make_runtime_config());
		ctx.expect(!rt && rt.error().fault == expected_fault, label);
		ctx.expect(fake.nothing_live() && fake.violations().empty(), std::format("{} left zero leaks", label));
	};
	check_machine_refusal("DriverUnavailable", fake_driver::Machine{}, DriverPresence::Missing, eng::EngineFault::DriverUnavailable);
	{ auto m = fake_driver::Machine{}; m.driver_version = 12080; check_machine_refusal("old driver", std::move(m), DriverPresence::Available, eng::EngineFault::WrongMachine); }
	{ auto m = fake_driver::Machine{}; m.cards.pop_back(); check_machine_refusal("1 GPU", std::move(m), DriverPresence::Available, eng::EngineFault::WrongMachine); }
	{ auto m = fake_driver::Machine{}; m.cards[1].compute_minor = 0; check_machine_refusal("wrong SM", std::move(m), DriverPresence::Available, eng::EngineFault::WrongMachine); }
	{ auto m = fake_driver::Machine{}; m.cards[0].links[3] = fake_driver::LinkModel::Down; check_machine_refusal("3 NVLinks", std::move(m), DriverPresence::Available, eng::EngineFault::PeerAccessFailed); }
	{ auto m = fake_driver::Machine{}; m.cards[0].memory_bytes = 8ULL << 30U; check_machine_refusal("insufficient VRAM", std::move(m), DriverPresence::Available, eng::EngineFault::WrongMachine); }
}

template<class Params>
[[nodiscard]] auto read_launch_params(fake_driver::Launch const& launch) -> std::optional<Params> {
	if (launch.parameters.size() != sizeof(Params)) { return std::nullopt; }
	auto buf = std::array<std::byte, sizeof(Params)>{};
	std::ranges::copy(launch.parameters, buf.begin());
	return std::bit_cast<Params>(buf);
}

auto dual_gpu_non_deadlocking_enqueue_and_settled_slot_abi(t::Context& ctx) -> void {
	auto const dir = TempDir{"nodeadlock"};
	auto const stem = write_synthetic_bundle(dir, "nd", tier_a_bundle_spec);

	// Verify zero events are created/waited inside launch_card_* so Card 0 and Card 1 enqueue concurrently.
	{
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		{
			auto bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
			if (!ctx.expect(bundle.has_value(), "open bundle")) { return; }
			auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
			    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*bundle),
			    make_runtime_config());
			if (!ctx.expect(rt.has_value(), "runtime opened")) { return; }

			auto& hw = rt->hardware();
			auto const deadline = std::chrono::steady_clock::now() + 5000ms;
			auto const slot5 = kv::Slot::at(5);
			auto const greedy_rule = sampling::rule(sampling::Params{sampling::Greedy{}}, 0);
			auto const sched_row = sched::Row{
			    .slot = slot5, .request = {1}, .position = 10, .token = 42, .rule = greedy_rule, .draft_depth = 3, .most = 8,
			};
			auto decode_in = eng::DecodeStepInput{
			    .profile = tier_a_full_profile,
			    .rows = {{
			        .row = sched_row,
			        .source = spec::DraftSource::Dflash2,
			        .presence_penalty = 0.0,
			        .constraint = eng::StepConstraint::Unconstrained,
			        .presence_bitsets = {},
			        .grammar_masks = {},
			        .proposals = {101, 202, 303},
			    }},
			    .deadline = deadline,
			};

			auto const launches_before = fake.launches().size();
			auto const c0_ok = eng::launch_card_decode(hw, model::Card::Zero, decode_in);
			auto const c1_ok = eng::launch_card_decode(hw, model::Card::One, decode_in);
			ctx.expect(c0_ok.has_value() && c1_ok.has_value(), "both cards enqueue decode concurrently without blocking");
			ctx.expect_eq(fake.live(fake_driver::Kind::Event), std::size_t{0});

			// Verify neither card launched `hadal_gdn_replay_commit` prematurely before `settled_out` is read!
			auto saw_c0_mega = false;
			auto saw_c1_mega = false;
			auto saw_premature_commit = false;
			for (auto i = launches_before; i < fake.launches().size(); ++i) {
				auto const& l = fake.launches()[i];
				if (l.entry == "hadal_mega_step_tier_a_bf16kv") {
					auto const p = read_launch_params<qmega::MegaParams>(l);
					ctx.expect(p && eng::device_address_of(p->top64_out) == driver::CUdeviceptr{0}, "Logprobs::Off mega top64_out is null");
					if (l.ordinal == 0) { saw_c0_mega = true; } else if (l.ordinal == 1) { saw_c1_mega = true; }
				}
				if (l.entry == "hadal_gdn_replay_commit") { saw_premature_commit = true; }
			}
			ctx.expect(saw_c0_mega && saw_c1_mega, "both cards queued megakernel before any event wait");
			ctx.expect(!saw_premature_commit, "GDN replay commit not launched prematurely before settled_out readback");

			// Proposal IDs travel in the same slot order as the verifier rows.
			auto const settle = [&] {
				hw.settled_out.host()[0] = eng::SettledSlot{.accepted = 0, .token = 999};
				hw.settled_out.host()[5] = eng::SettledSlot{.accepted = 2, .token = 777};
			};
			settle();
			auto const launches_pre_complete = fake.launches().size();
			auto const done = eng::CudaBackend{}.complete_decode(hw, decode_in);
			if (ctx.expect(done.has_value(), "CudaBackend::complete_decode succeeded")) {
				ctx.expect_eq(done->rows.size(), std::size_t{1});
				// Must read `settled_out[5]`, take the staged draft tokens `[101, 202]`, and append bonus `777` ONCE!
				auto const& committed = done->rows[0].spec_outcome.committed_tokens;
				ctx.expect_eq(committed, (std::vector<tok::Id>{101, 202, 777}));
				ctx.expect_eq(done->rows[0].spec_outcome.accepted_drafts, std::size_t{2});
			}
			// Verify `hadal_gdn_replay_commit` launched on BOTH cards AFTER `settled_out` readback!
			auto commit_c0 = false;
			auto commit_c1 = false;
			for (auto i = launches_pre_complete; i < fake.launches().size(); ++i) {
				auto const& l = fake.launches()[i];
				if (l.entry == "hadal_gdn_replay_commit" && l.ordinal == 0) { commit_c0 = true; }
				if (l.entry == "hadal_gdn_replay_commit" && l.ordinal == 1) { commit_c1 = true; }
			}
			ctx.expect(commit_c0 && commit_c1, "GDN replay commit ran on BOTH cards after reading settled_out");

			// Verify `CudaBackend::complete_prefill` reads `prefill_settled_out[slot=5]` + `top64_out` Off/On ABI!
			hw.prefill_settled_out.host()[0] = 111;
			hw.prefill_settled_out.host()[5] = 888;
			auto pre_in = eng::PrefillStepInput{
			    .profile = tier_a_full_profile,
			    .chunk = {.slot = slot5, .request = {1}, .from = 0, .tokens = {10, 20}, .read = sched::Read::Last, .rule = greedy_rule},
			    .presence_penalty = 0.0,
			    .constraint = eng::StepConstraint::Unconstrained, .presence_bitset = {}, .grammar_masks = {},
			    .deadline = deadline,
			};
			auto const pre_off_mark = fake.launches().size();
			ctx.expect(eng::CudaBackend{}.launch_prefill(hw, pre_in).has_value(), "prefill Off launched");
			auto const pre_done = eng::CudaBackend{}.complete_prefill(hw, pre_in);
			ctx.expect(pre_done && pre_done->done.sampled == std::optional{tok::Id{888}} && !pre_done->scores.has_value() && done && done->rows[0].scores.empty(), "Logprobs::Off skips top64 readback");
			pre_in.logprobs = decode_in.rows[0].logprobs = json::Logprobs::On;
			auto const lp_on_mark = fake.launches().size();
			ctx.expect(eng::CudaBackend{}.launch_prefill(hw, pre_in).has_value() &&
			           eng::launch_card_decode(hw, model::Card::Zero, decode_in).has_value() && eng::launch_card_decode(hw, model::Card::One, decode_in).has_value(), "Logprobs::On launched");
			auto const check_top64 = [&](std::size_t from, std::size_t to, json::Logprobs mode) {
				for (auto i = from; i < to; ++i) {
					auto const& l = fake.launches()[i];
					if (l.entry == "hadal_prefill_lm_head_last") {
						auto const p = read_launch_params<engine::qwen4_prefill::PrefillLmHeadParams>(l);
						ctx.expect(p && eng::device_address_of(p->top64_out) == (mode == json::Logprobs::On && l.ordinal == 0 ? hw.prefill_top64_out.device_address() : driver::CUdeviceptr{0}), "prefill top64_out");
					} else if (l.entry == "hadal_mega_step_tier_a_bf16kv") {
						auto const p = read_launch_params<qmega::MegaParams>(l);
						ctx.expect(p && eng::device_address_of(p->top64_out) == (mode == json::Logprobs::On && l.ordinal == 0 ? hw.mega_top64_out.device_address() : driver::CUdeviceptr{0}), "mega top64_out");
					}
				}
			};
			check_top64(pre_off_mark, lp_on_mark, json::Logprobs::Off);
			check_top64(lp_on_mark, fake.launches().size(), json::Logprobs::On);
			settle();
			auto const stale = DoubleBackend::synthetic_top64(777);
			std::ranges::copy(stale, hw.prefill_top64_out.host().subspan(5 * stale.size()).begin());
			ctx.expect(!eng::CudaBackend{}.complete_prefill(hw, pre_in), "reject a score row from a different slot");
			std::ranges::copy(stale, hw.mega_top64_out.host().begin());
			ctx.expect(!eng::CudaBackend{}.complete_decode(hw, decode_in), "reject scores missing an accepted draft");
			std::ranges::copy(DoubleBackend::synthetic_top64(888), hw.prefill_top64_out.host().subspan(5 * stale.size()).begin());
			for (auto const [k, id] : std::array<std::pair<std::size_t, tok::Id>, 3>{{{0, 101}, {1, 202}, {2, 777}}}) {
				std::ranges::copy(DoubleBackend::synthetic_top64(id), hw.mega_top64_out.host().subspan(k * stale.size()).begin());
			}
			auto const pre_lp = eng::CudaBackend{}.complete_prefill(hw, pre_in);
			auto const dec_lp = eng::CudaBackend{}.complete_decode(hw, decode_in);
			ctx.expect(pre_lp && pre_lp->scores && pre_lp->scores->emitted.id == 888U && dec_lp && dec_lp->rows[0].scores.size() == 3 &&
			           dec_lp->rows[0].scores[0].emitted.id == 101U && dec_lp->rows[0].scores[2].emitted.id == 777U, "Logprobs::On reads back prefill + verify top64");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after deadlock/ABI test");
	}
}

constexpr kv::Geometry tight_host_slab_geometry{
    .block_tokens = 4,
    .pool_blocks = 32,
    .table_blocks = 16,
    .snapshot_blocks = 2,
    .snapshot_capacity = 2,
    .host_slab_capacity = 4,
};

auto cuda_backend_apply_kv_all_seven_commands(t::Context& ctx) -> void {
	auto const dir = TempDir{"applykv"};
	auto const stem = write_synthetic_bundle(dir, "kv", tier_a_bundle_spec);
	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		if (!ctx.expect(bundle.has_value(), "open bundle")) { return; }
		auto rt = eng::BasicRuntime<DoubleBackend, tight_host_slab_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*bundle),
		    make_runtime_config());
		if (!ctx.expect(rt.has_value(), "open tight runtime")) { return; }
		auto& hw = rt->hardware();
		auto const& lay = hw.kv_layout;
		auto const cuda = eng::CudaBackend{};

		// 1. Seed block 3 on both cards with 0x5A, then `ZeroBlock(3)` -> all 0x00!
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
			                                     3 * lay.kv_block_kv_bytes, 0x5AU, lay.kv_block_kv_bytes).has_value(), "fill KV block 3");
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
			                                     lay.idx_pool_offset + (3 * lay.kv_block_idx_bytes), 0x5AU, lay.kv_block_idx_bytes).has_value(), "fill IdxK block 3");
		}
		auto const zero_cmd = std::array<kv::Command, 1>{kv::ZeroBlock{.block = 3}};
		ctx.expect(cuda.apply_kv(hw, zero_cmd).has_value(), "ZeroBlock applied");
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const b = fake.read_vmm(hw.kv_pool_slabs[c].address() + (3 * lay.kv_block_kv_bytes), 64);
			auto const ib = fake.read_vmm(hw.kv_pool_slabs[c].address() + lay.idx_pool_offset + (3 * lay.kv_block_idx_bytes), 64);
			ctx.expect(b && std::ranges::all_of(*b, [](std::byte v) { return v == std::byte{0}; }), "ZeroBlock cleared KV");
			ctx.expect(ib && std::ranges::all_of(*ib, [](std::byte v) { return v == std::byte{0}; }), "ZeroBlock cleared IdxK");
		}

		// 2. `CopyPrefix(source=1, target=2, positions=12)` copies [0..12) and zeroes [12..64) in KV + [0..3) / [3..16) in IdxK!
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const val = static_cast<std::uint8_t>(0x31U + c);
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
			                                     1 * lay.kv_block_kv_bytes, val, lay.kv_block_kv_bytes).has_value(), "fill src KV");
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
			                                     2 * lay.kv_block_kv_bytes, 0xEEU, lay.kv_block_kv_bytes).has_value(), "poison dst KV");
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
			                                     lay.idx_pool_offset + (1 * lay.kv_block_idx_bytes), val, lay.kv_block_idx_bytes).has_value(), "fill src IdxK");
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.kv_pool_slabs[c],
			                                     lay.idx_pool_offset + (2 * lay.kv_block_idx_bytes), 0xEEU, lay.kv_block_idx_bytes).has_value(), "poison dst IdxK");
		}
		auto const copy_cmd = std::array<kv::Command, 1>{kv::CopyPrefix{.source = 1, .target = 2, .positions = 12}};
		ctx.expect(cuda.apply_kv(hw, copy_cmd).has_value(), "CopyPrefix applied");
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const want = static_cast<std::byte>(0x31U + c);
			auto const base = hw.kv_pool_slabs[c].address() + (2 * lay.kv_block_kv_bytes);
			auto const head = fake.read_vmm(base, 512);
			auto const tail = fake.read_vmm(base + (12ULL * 512ULL), 512);
			ctx.expect(head && (*head)[0] == want && (*head)[511] == want, "CopyPrefix copied K prefix");
			ctx.expect(tail && (*tail)[0] == std::byte{0} && (*tail)[511] == std::byte{0}, "CopyPrefix zeroed K suffix");
			auto const ibase = hw.kv_pool_slabs[c].address() + lay.idx_pool_offset + (2 * lay.kv_block_idx_bytes);
			auto const ihead = fake.read_vmm(ibase, 256);
			auto const itail = fake.read_vmm(ibase + (3ULL * 256ULL), 256);
			ctx.expect(ihead && (*ihead)[0] == want, "CopyPrefix copied IdxK prefix");
			ctx.expect(itail && (*itail)[0] == std::byte{0}, "CopyPrefix zeroed IdxK suffix");
		}

		// 3. `SetTableEntry(slot=2, entry=7, block=515)` writes 515 to `block_tables` on BOTH cards!
		auto const tbl_cmd = std::array<kv::Command, 1>{kv::SetTableEntry{.slot = kv::Slot::at(2), .entry = 7, .block = 515}};
		ctx.expect(cuda.apply_kv(hw, tbl_cmd).has_value(), "SetTableEntry applied");
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const off = ((2 * model::kv_table_blocks) + 7) * sizeof(std::uint32_t);
			auto const raw = fake.read_vmm(hw.state_slabs[c].address() + eng::device_state_layout.block_tables + off, 4);
			ctx.expect(raw && core::read_le<std::uint32_t>(*raw, 0) == 515U, "block_tables updated");
		}

		// 4 & 5. `SaveSnapshot` -> `LoadSnapshot` round-trips GDN state bytes via `state_blocks`!
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const pat = static_cast<std::uint8_t>(0x77U + c);
			ctx.expect(hw.contexts[c].memset_vmm(hw.transfer_streams[c], hw.state_slabs[c],
			                                     eng::device_state_layout.gdn_states, pat, 4096).has_value(), "seed slot 0 GDN state");
		}
		auto const snap_state = kv::SnapshotState{.positions = 8, .ple_history = {}, .kv_format = model::KvFormat::Bf16,
		                                          .gdn_format = model::GdnStateFormat::Fp32};
		auto const save_load = std::array<kv::Command, 2>{
		    kv::SaveSnapshot{.slot = kv::Slot::at(0), .state_blocks = {4, 5}, .state = snap_state},
		    kv::LoadSnapshot{.slot = kv::Slot::at(1), .state_blocks = {4, 5}, .state = snap_state},
		};
		ctx.expect(cuda.apply_kv(hw, save_load).has_value(), "SaveSnapshot + LoadSnapshot applied");
		auto const gdn_slot_b = model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32);
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const want = static_cast<std::byte>(0x77U + c);
			auto const restored = fake.read_vmm(hw.state_slabs[c].address() + eng::device_state_layout.gdn_states + gdn_slot_b, 4096);
			ctx.expect(restored && std::ranges::all_of(*restored, [&](std::byte v) { return v == want; }), "LoadSnapshot restored slot 1 state");
		}

		// 6 & 7. `ParkSnapshot` -> zero VRAM -> `RestoreSnapshot` preserves KV + State blocks byte-for-byte via `host_dma_slab`!
		auto const park_restore = std::array<kv::Command, 4>{
		    kv::ParkSnapshot{.kv_blocks = {1}, .state_blocks = {4, 5}, .host_slot = 0, .state = snap_state},
		    kv::ZeroBlock{.block = 6},
		    kv::ZeroBlock{.block = 7},
		    kv::RestoreSnapshot{.host_slot = 0, .kv_blocks = {6}, .state_blocks = {7, 8}, .state = snap_state},
		};
		ctx.expect(cuda.apply_kv(hw, park_restore).has_value(), "ParkSnapshot + RestoreSnapshot applied");
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			auto const want_kv = static_cast<std::byte>(0x31U + c);
			auto const want_st = static_cast<std::byte>(0x77U + c);
			auto const r_kv = fake.read_vmm(hw.kv_pool_slabs[c].address() + (6 * lay.kv_block_kv_bytes), 512);
			auto const r_st = fake.read_vmm(hw.kv_pool_slabs[c].address() + (7 * lay.kv_block_kv_bytes), 4096);
			ctx.expect(r_kv && std::ranges::all_of(*r_kv, [&](std::byte v) { return v == want_kv; }), "RestoreSnapshot restored KV block");
			ctx.expect(r_st && std::ranges::all_of(*r_st, [&](std::byte v) { return v == want_st; }), "RestoreSnapshot restored state block");
		}
		ctx.expect_gt(fake.transfers().size(), std::size_t{10});
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after apply_kv test");
}

auto runtime_speculation_ple_grammar_presence_and_cancel(t::Context& ctx) -> void {
	auto const dir = TempDir{"spec"};
	auto const stem = write_synthetic_bundle(dir, "spec", tier_a_bundle_spec);
	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		auto tok_loaded = tok::load();
		if (!ctx.expect(bundle.has_value() && tok_loaded.has_value(), "bundle & tokenizer loaded")) { return; }

		auto think_script = encode_utf8(*tok_loaded, "Step 1: verify.");
		think_script.push_back(tok::id(tok::Added::think_end));
		auto const ans = encode_utf8(*tok_loaded, "Done.");
		think_script.insert(think_script.end(), ans.begin(), ans.end());
		think_script.push_back(tok::id(tok::Added::im_end));

		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, think_script}, std::move(*bundle),
		    make_runtime_config());
		if (!ctx.expect(rt.has_value(), "runtime opened")) { return; }

		// 1. Thinking + DFlash2 + full 40-layer prefill + unconstrained 0-cost fast path.
		auto parser_think = chat::Parser::make({}, chat::Thinking::Enabled);
		if (!ctx.expect(parser_think.has_value(), "chat parser created")) { return; }
		auto const think_res = rt->run_request(eng::RuntimeRequest{
		    .tag = "thinking-dflash2",
		    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Explain NVLink4 tiles."), .marks = {},
		                   .sampling = sampling::params_for(sampling::ReplyMode::Thinking, 42), .limit = sched::AtMost{.tokens = 32}},
		    .grammar = std::nullopt,
		    .reply = openai::Reply{std::move(*parser_think), {}, chat::Thinking::Enabled},
		});
		if (!ctx.expect(think_res.has_value(), "Thinking turn completed")) { return; }
		ctx.expect_gt(think_res->status.spec_histogram.dflash2, std::uint64_t{0});
		ctx.expect_gt(rt->backend().observed_unconstrained_steps, std::size_t{0});
		ctx.expect_eq(rt->backend().observed_constrained_masks, std::size_t{0});

		// Verify real 40-layer prefill organs + megakernel + DFlash2 + GDN commit launched on BOTH cards!
		auto saw = std::unordered_set<std::string_view>{};
		for (auto const& l : fake.launches()) { saw.insert(l.entry); }
		for (auto const needed : std::array<std::string_view, 12>{
		         "hadal_prefill_embed_hc_init", "hadal_prefill_ple_conv", "hadal_prefill_gdn_wy",
		         "hadal_prefill_qsa_fa2_bf16kv", "hadal_prefill_moe_grouped_nvfp4", "hadal_prefill_moe_combine",
		         "hadal_prefill_lm_head_last", "hadal_dflash2_inject_taps", "hadal_dflash2_draft_block8",
		         "hadal_mega_step_tier_a_bf16kv", "hadal_gdn_replay_commit", "hadal_prefill_gemm_int8"}) {
			ctx.expect(saw.contains(needed), std::format("kernel '{}' launched", needed));
		}

		// 2. NonThinking + DFlash2 + reply-scoped PresenceSet bitset upload.
		auto nt_script = encode_utf8(rt->tokenizer(), "alpha beta gamma delta");
		nt_script.push_back(tok::id(tok::Added::im_end));
		rt->backend().scripted_tokens = nt_script;
		auto const submitted_nt = rt->submit_request(eng::RuntimeRequest{
		    .tag = "non-thinking",
		    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Write prose."), .marks = {},
		                   .sampling = sampling::params_for(sampling::ReplyMode::NonThinking, 99), .limit = sched::AtMost{.tokens = 32}},
		    .grammar = std::nullopt,
		    .reply = std::nullopt,
		});
		if (!ctx.expect(submitted_nt.has_value(), "NonThinking submitted")) { return; }
		auto saw_presence_live = false;
		while (rt->has_work()) {
			auto const stepped = rt->step();
			if (!ctx.expect(stepped.has_value(), "step succeeded")) { return; }
			if (auto const pres = rt->presence_of(submitted_nt->request); pres && pres->count() > 0) { saw_presence_live = true; }
		}
		ctx.expect(saw_presence_live, "presence tracked for live reply");
		ctx.expect(!rt->presence_of(submitted_nt->request).has_value(), "PresenceSet destroyed on finish");
		ctx.expect_gt(rt->backend().observed_presence_uploads, std::size_t{0});
		ctx.expect_gt(rt->status().spec_histogram.dflash2, think_res->status.spec_histogram.dflash2);

		// 2b. Solo Wide-64 (`SuffixWide`) via repetitive prompt matching trailing suffix.
		auto const repeated_unit = encode_utf8(rt->tokenizer(), "constexpr int value = 128;\n");
		auto wide_prompt = std::vector<tok::Id>{};
		for (auto rep = 0; rep < 6; ++rep) {
			wide_prompt.insert(wide_prompt.end(), repeated_unit.begin(), repeated_unit.end());
		}
		auto const wide_before = rt->status().spec_histogram.suffix_wide;
		rt->backend().scripted_tokens = {repeated_unit.front()};
		auto const wide_res = rt->run_request(eng::RuntimeRequest{
		    .tag = "wide64-suffix",
		    .submission = {.prompt = wide_prompt, .marks = {}, .sampling = sampling::Params{sampling::Greedy{}},
		                   .limit = sched::AtMost{.tokens = 12}},
		    .grammar = std::nullopt, .reply = std::nullopt,
		});
		if (ctx.expect(wide_res.has_value(), "Solo Wide-64 suffix request succeeded")) {
			ctx.expect_gt(wide_res->status.spec_histogram.suffix_wide, wide_before);
		}

		// 3. Constrained JSON Schema (`GrammarJumpForward`) + `card_mask_u32` upload.
		auto compiled = grammar::compile(grammar::OutputRequest{
		    .reasoning = grammar::Reasoning::Direct,
		    .tools = {},
		    .tool_choice = grammar::Calls::None,
		    .parallel = grammar::Parallel::Many,
		    .format = grammar::JsonSchema{.schema = R"({"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false})"},
		});
		if (!ctx.expect(compiled.has_value() && compiled->has_value(), "JSON schema compiled")) { return; }
		auto const jump_before = rt->status().spec_histogram.grammar_jump_forward;
		auto const gram_res = rt->run_request(eng::RuntimeRequest{
		    .tag = "grammar-jump",
		    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Return JSON ok=true."), .marks = {},
		                   .sampling = sampling::Params{sampling::Greedy{}}, .limit = sched::AtMost{.tokens = 16}},
		    .grammar = grammar::Matcher::make(std::move(compiled->value()), grammar::engine_layout),
		    .reply = std::nullopt,
		});
		if (ctx.expect(gram_res.has_value(), "constrained JSON schema completed")) {
			ctx.expect_gt(gram_res->status.spec_histogram.grammar_jump_forward, jump_before);
			ctx.expect_gt(rt->backend().observed_constrained_masks, std::size_t{0});
		}

		// 4. Mid-generation cancel emits `openai::Cancelled{.usage = exact usage}`!
		auto parser_cancel = chat::Parser::make({}, chat::Thinking::Disabled);
		if (!ctx.expect(parser_cancel.has_value(), "cancel parser created")) { return; }
		rt->backend().scripted_tokens = encode_utf8(rt->tokenizer(), "one two three four five six seven eight nine ten");
		auto const sub_c = rt->submit_request(eng::RuntimeRequest{
		    .tag = "cancel-usage",
		    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Count up."), .marks = {},
		                   .sampling = sampling::Params{sampling::Greedy{}}, .limit = sched::AtMost{.tokens = 32}},
		    .grammar = std::nullopt,
		    .reply = openai::Reply{std::move(*parser_cancel), {}, chat::Thinking::Disabled},
		});
		if (!ctx.expect(sub_c.has_value(), "cancel request submitted")) { return; }
		auto const s1 = rt->step();
		ctx.expect(s1.has_value(), "prefill step completed before cancel");
		rt->cancel_request(sub_c->request);
		auto saw_cancel_usage = false;
		while (rt->has_work()) {
			auto const st = rt->step();
			if (!ctx.expect(st.has_value(), "drain step succeeded")) { return; }
			for (auto const& out : st->outputs) {
				if (auto const c = core::alternative<openai::Cancelled>(out.output); c && c->usage.has_value()) {
					saw_cancel_usage = c->usage->input_tokens > 0;
				}
			}
		}
		ctx.expect(saw_cancel_usage, "mid-generation cancel emitted openai::Cancelled with exact token usage");

		// 5. Concurrent multi-stream Both cycle (one slot decoding while a second prefills -> 2 concurrent PLE ring slots).
		rt->backend().scripted_tokens = encode_utf8(rt->tokenizer(), "a b c d e f g h");
		auto const m1 = rt->submit_request(eng::RuntimeRequest{
		    .tag = "multi-1",
		    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Stream one prompt."), .marks = {},
		                   .sampling = sampling::Params{sampling::Greedy{}}, .limit = sched::AtMost{.tokens = 6}},
		    .grammar = std::nullopt, .reply = std::nullopt,
		});
		ctx.expect(m1.has_value() && rt->step().has_value(), "first stream prefilled");
		auto const m2 = rt->submit_request(eng::RuntimeRequest{
		    .tag = "multi-2",
		    .submission = {.prompt = encode_utf8(rt->tokenizer(), "Stream two prompt."), .marks = {},
		                   .sampling = sampling::Params{sampling::Greedy{}}, .limit = sched::AtMost{.tokens = 4}},
		    .grammar = std::nullopt, .reply = std::nullopt,
		});
		ctx.expect(m2.has_value(), "second stream submitted while first decodes");
		while (rt->has_work()) {
			if (!ctx.expect(rt->step().has_value(), "multi-stream Both/decode cycle succeeded")) { return; }
		}
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after speculation/PLE/grammar suite");
}

auto host_slab_park_restore_and_divergence(t::Context& ctx) -> void {
	auto const dir = TempDir{"hostslab"};
	auto const stem = write_synthetic_bundle(dir, "hs", tier_a_bundle_spec);
	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format);
		auto tok_loaded = tok::load();
		if (!ctx.expect(bundle.has_value() && tok_loaded.has_value(), "bundle & tokenizer loaded")) { return; }
		auto const short_reply = std::vector<tok::Id>{encode_utf8(*tok_loaded, "ok").front(), tok::id(tok::Added::im_end)};
		auto rt = eng::BasicRuntime<DoubleBackend, tight_host_slab_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, short_reply}, std::move(*bundle),
		    make_runtime_config());
		if (!ctx.expect(rt.has_value(), "tight runtime opened")) { return; }

		auto const run_prompt = [&](std::string_view tag, std::vector<tok::Id> prompt, sched::Marks marks) {
			return rt->run_request(eng::RuntimeRequest{
			    .tag = std::string{tag},
			    .submission = {.prompt = std::move(prompt), .marks = marks, .sampling = sampling::Params{sampling::Greedy{}},
			                   .limit = sched::AtMost{.tokens = 4}},
			    .grammar = std::nullopt, .reply = std::nullopt,
			});
		};
		auto const seq_a = encode_utf8(rt->tokenizer(), "alpha one two three four five six seven");
		auto const seq_b = encode_utf8(rt->tokenizer(), "bravo one two three four five six seven");
		auto const seq_c = encode_utf8(rt->tokenizer(), "charlie one two three four five six seven");
		if (!ctx.expect(run_prompt("a", seq_a, {}).has_value() && run_prompt("b", seq_b, {}).has_value() &&
		                run_prompt("c", seq_c, {}).has_value(), "3 sequences overflow VRAM snapshots into HostSlab")) { return; }
		ctx.expect_ge(rt->status().host_slab_parks_total, std::uint64_t{1});

		auto seq_a2 = seq_a;
		seq_a2.push_back(encode_utf8(rt->tokenizer(), "more").front());
		auto const restored = run_prompt("a2", seq_a2, {});
		if (ctx.expect(restored.has_value(), "seq_a restored from HostSlab")) {
			ctx.expect_gt(restored->usage.cached_tokens, std::uint64_t{0});
			ctx.expect_ge(restored->status.host_slab_restores_total, std::uint64_t{1});
		}

		auto const im_start = tok::id(tok::Added::im_start);
		auto const im_end = tok::id(tok::Added::im_end);
		auto sys_block = std::vector<tok::Id>{im_start};
		auto const sys_txt = encode_utf8(rt->tokenizer(), "system\nbe helpful");
		sys_block.insert(sys_block.end(), sys_txt.begin(), sys_txt.end());
		sys_block.push_back(im_end);
		auto const sys_end = sys_block.size();

		auto turn1 = sys_block;
		turn1.push_back(im_start);
		auto const u1 = encode_utf8(rt->tokenizer(), "user\nhi");
		turn1.insert(turn1.end(), u1.begin(), u1.end());
		turn1.push_back(im_end);
		turn1.push_back(im_start);
		auto const asst = encode_utf8(rt->tokenizer(), "assistant\n");
		turn1.insert(turn1.end(), asst.begin(), asst.end());

		auto const marks = sched::Marks{.system_end = sys_end, .last_user_start = std::nullopt, .generation_start = std::nullopt};
		auto original = encode_utf8(rt->tokenizer(), "a b");
		original.push_back(im_end);
		auto marked = std::vector<tok::Id>{tok::id(tok::Added::think)};
		marked.append_range(encode_utf8(rt->tokenizer(), "a b"));
		marked.push_back(tok::id(tok::Added::think_end));
		for (auto const& edit : {encode_utf8(rt->tokenizer(), "ab"), marked, encode_utf8(rt->tokenizer(), "different")}) {
			rt->backend().scripted_tokens = original;
			auto const first = run_prompt("turn1", turn1, marks);
			if (!ctx.expect(first && std::holds_alternative<sched::Stopped>(first->ending), "first turn stopped")) { return; }
			auto next = turn1;
			next.append_range(edit);
			next.push_back(im_end);
			next.push_back(im_start);
			next.append_range(encode_utf8(rt->tokenizer(), "user\nnext"));
			next.push_back(im_end);
			rt->backend().scripted_tokens = short_reply;
			rt->backend().staged_rows.clear();
			auto const second = run_prompt("turn2", next, marks);
			if (!ctx.expect(second.has_value(), "edited follow-up finished")) { return; }
			auto const stopped = core::alternative<sched::Stopped>(second->ending);
			ctx.expect(stopped && std::ranges::starts_with(stopped->sequence, next), "cache preserves submitted whitespace and control tokens");
			ctx.expect_eq(second->usage.prompt_tokens, next.size());
			ctx.expect_ge(second->usage.cached_tokens, sys_end);
			ctx.expect_le(second->usage.cached_tokens, turn1.size());
			// The cached prefix, separate PromptEnd chunk and decode anchor must hash like one uninterrupted pass.
			auto history = ple::PleHistory{};
			auto expected = std::vector<ple::RowIds>{};
			next.push_back(short_reply.front());
			for (auto id : next) { expected.push_back(ple::hash_token(history, id)); }
			auto const uncached = std::span{expected}.subspan(second->usage.cached_tokens);
			ctx.expect(std::ranges::starts_with(rt->backend().staged_rows, uncached), "PLE history spans cached prefix, chunks and decode");
		}
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after HostSlab test");
}

[[nodiscard]] auto drive_request(eng::BasicEngineServer<DoubleBackend, kv::model_geometry>& server, client::Client& peer,
                                 std::string_view raw_http) -> std::optional<client::Parsed> {
	auto const before = client::parse_responses(peer.received).complete.size();
	auto sent = std::size_t{0};
	auto const deadline = net::Clock::now() + 10s;
	while (sent < raw_http.size() && net::Clock::now() < deadline) {
		sent += peer.push(raw_http.substr(sent));
		if (!server.turn(net::Clock::now() + 2ms)) { return std::nullopt; }
	}
	while (net::Clock::now() < deadline) {
		peer.pull();
		auto parsed = client::parse_responses(peer.received);
		if (parsed.complete.size() > before) { return std::move(parsed.complete[before]); }
		if (!server.turn(net::Clock::now() + 2ms)) { return std::nullopt; }
	}
	return std::nullopt;
}

auto live_http_worker(t::Context& ctx) -> void {
	auto const dir = TempDir{"http"};
	auto const stem = write_synthetic_bundle(dir, "srv", tier_a_bundle_spec);
	auto tok_loaded = tok::load();
	if (!ctx.expect(tok_loaded.has_value(), "tokenizer loaded")) { return; }

	auto scripted = encode_utf8(*tok_loaded, "thought");
	scripted.push_back(tok::id(tok::Added::think_end));
	auto const ans = encode_utf8(*tok_loaded, "hello from hadal");
	scripted.insert(scripted.end(), ans.begin(), ans.end());
	scripted.push_back(tok::id(tok::Added::im_end));

	auto const config = [&] {
		return eng::ServerConfig{
		    .endpoint = {.address = net::loopback, .port = 0},
		    .bundle = eng::BakedBundle::open(stem.string(), tier_a_full_profile.weight_tier, tier_a_full_profile.kv_format).value(),
		    .runtime = make_runtime_config(), .read_timeout = 5000ms, .write_timeout = 5000ms,
		};
	};

	{
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		{
			auto server = eng::BasicEngineServer<DoubleBackend, kv::model_geometry>::open(
			    DoubleBackend{fake.driver(), DriverPresence::Available, scripted}, config(),
			    eng::SystemSources::seeded(1337));
			if (!ctx.expect(server.has_value(), "server opened")) { return; }
			auto peer_opt = client::connect(server->port());
			if (!ctx.expect(peer_opt.has_value(), "connected to server")) { return; }
			auto& peer = peer_opt.value();
			auto const h = drive_request(*server, peer, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
			ctx.expect(h && h->status == 200, "GET /health 200");

			auto const body = std::string{R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hi"}],"stream":true,"stream_options":{"include_usage":true},"max_completion_tokens":32,"temperature":0.0})"};
			auto const req = std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.size(), body);
			auto const resp = drive_request(*server, peer, req);
			if (ctx.expect(resp && resp->status == 200, "SSE chat 200")) {
				auto const evs = client::decode_events(resp.value().body);
				ctx.expect(!evs.empty() && evs.back() == json::chat_stream_done, "SSE ended with [DONE]");
			}
			auto const st = drive_request(*server, peer, "GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			ctx.expect(st && st->status == 200 && st->body.find("\"kv_pool\"") != std::string::npos, "GET /status 200");
			auto const mods = drive_request(*server, peer, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
			ctx.expect(mods && mods->status == 200 && mods->body.find("Qwen4-35B-A3B") != std::string::npos, "GET /v1/models 200");
			auto const resp_body = std::string{R"({"model":"Qwen4-35B-A3B","input":"Ping","max_output_tokens":16,"temperature":0.0})"};
			auto const resp_req = std::format("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", resp_body.size(), resp_body);
			auto const resp_out = drive_request(*server, peer, resp_req);
			ctx.expect(resp_out && resp_out->status == 200, "POST /v1/responses 200");

			// End-to-end loopback `/v1/chat/completions` logprobs (whole, streaming & `logprobs: false`).
			auto reader = json::Reader<json::request_bounds>::make();
			auto const post_chat = [&](std::string_view b) {
				return drive_request(*server, peer, std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", b.size(), b));
			};
			auto const parse_chat = [&](std::string_view b) {
				auto const res = post_chat(b);
				return reader && res && res->status == 200 ? engine::json_model::read_model(*reader, res->body) : std::unexpected(json::ReadError{});
			};
			auto const log_z = 4.0 + std::log(1.0 + std::exp(-1.0) + std::exp(-2.0));
			auto const lp_doc = parse_chat(R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hi"}],"max_completion_tokens":32,"temperature":0.0,"logprobs":true,"top_logprobs":2})");
			auto const lp_arr = lp_doc ? lp_doc->array_at({"choices", 0UZ, "logprobs", "content"}) : std::nullopt;
			if (ctx.expect(lp_arr && lp_arr->size() == ans.size(), "whole chat logprobs excludes reasoning")) {
				ctx.expect_near(lp_doc->real_at({"choices", 0UZ, "logprobs", "content", 0UZ, "logprob"}).value_or(0.0), 4.0 - log_z, 1e-12);
				ctx.expect_eq(lp_doc->int_at({"choices", 0UZ, "logprobs", "content", 0UZ, "top_logprobs", 0UZ, "token_id"}), std::optional{std::int64_t{ans[0]}});
			}
			auto const lp_st = post_chat(R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hi"}],"stream":true,"max_completion_tokens":32,"temperature":0.0,"logprobs":true,"top_logprobs":2})");
			auto const saw_stream_lp = reader && lp_st && lp_st->status == 200 && std::ranges::any_of(client::decode_events(lp_st->body), [&](std::string_view ev) {
				if (ev == json::chat_stream_done) { return false; }
				auto const d = engine::json_model::read_model(*reader, ev);
				return d && d->int_at({"choices", 0UZ, "logprobs", "content", 0UZ, "top_logprobs", 0UZ, "token_id"}) == std::int64_t{ans[0]};
			});
			ctx.expect(saw_stream_lp, "stream loopback emitted token_id");
			auto const off_doc = parse_chat(R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hi"}],"max_completion_tokens":32,"temperature":0.0,"logprobs":false})");
			ctx.expect(off_doc && off_doc->is_null_at({"choices", 0UZ, "logprobs"}), "logprobs=false emits null");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after HTTP test");
	}

	{
		auto const fake = fake_driver::Fake{fake_driver::Machine{}};
		{
			auto backend = DoubleBackend{fake.driver(), DriverPresence::Available, scripted};
			backend.artificial_decode_delay = 35ms;
			auto server = eng::BasicEngineServer<DoubleBackend, kv::model_geometry>::open(
			    std::move(backend), config(), eng::SystemSources::seeded(4242));
			if (!ctx.expect(server.has_value(), "DedicatedWorker server opened")) { return; }

			auto slow_peer_opt = client::connect(server->port());
			auto fast_peer_opt = client::connect(server->port());
			if (!ctx.expect(slow_peer_opt.has_value() && fast_peer_opt.has_value(), "two loopback clients connected")) { return; }
			auto& slow_peer = slow_peer_opt.value();
			auto& fast_peer = fast_peer_opt.value();

			auto const chat_body = std::string{R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Slow generation."}],"stream":true,"max_completion_tokens":24,"temperature":0.0})"};
			auto const chat_req = std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", chat_body.size(), chat_body);
			ctx.expect_eq(slow_peer.push(chat_req), chat_req.size());
			// Pump reactor once so request is accepted and dispatched to the dedicated worker thread.
			ctx.expect(server->turn(net::Clock::now() + 5ms).has_value(), "reactor accepted chat request");

			// Immediately send /health on second connection while worker is mid-step -> MUST respond without blocking!
			auto const probe_start = std::chrono::steady_clock::now();
			auto const health_resp = drive_request(*server, fast_peer, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
			auto const probe_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - probe_start);
			ctx.expect(health_resp && health_resp->status == 200, "/health succeeded while worker ran slow GPU step");
			ctx.expect_lt(probe_ms.count(), std::int64_t{200});

			// Now drain the streaming SSE response to completion from the worker thread!
			auto const deadline = net::Clock::now() + 10s;
			auto done = false;
			while (net::Clock::now() < deadline && !done) {
				slow_peer.pull();
				auto const parsed = client::parse_responses(slow_peer.received);
				if (!parsed.complete.empty()) {
					auto const evs = client::decode_events(parsed.complete.front().body);
					ctx.expect(parsed.complete.front().status == 200 && !evs.empty() && evs.back() == json::chat_stream_done,
					           "DedicatedWorker streaming SSE completed with [DONE]");
					done = true;
					break;
				}
				if (!ctx.expect(server->turn(net::Clock::now() + 5ms).has_value(), "reactor turn ok")) { return; }
			}
			ctx.expect(done, "DedicatedWorker request finished within deadline");
			server->stop();
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after DedicatedWorker HTTP test");
	}
}

auto logprobs_fp64_softmax_oracle(t::Context& ctx) -> void {
	auto tok_loaded = tok::load();
	if (!ctx.expect(tok_loaded.has_value(), "tokenizer loaded")) { return; }
	auto const log_z = 4.0 + std::log(1.0 + std::exp(-1.0) + std::exp(-2.0));
	auto const hi_tok = encode_utf8(*tok_loaded, "Hi").front();
	auto cands = DoubleBackend::synthetic_top64(hi_tok);
	auto const scored = eng::score_row(cands, hi_tok);
	if (!ctx.expect(scored.has_value(), "valid short row")) { return; }
	auto const lp2 = eng::build_token_logprob(*tok_loaded, *scored, 2);
	ctx.expect(lp2.token == "Hi" && lp2.bytes == (std::vector<std::uint8_t>{'H', 'i'}) && lp2.top_logprobs.size() == 2 &&
	           lp2.top_logprobs[0].token_id == std::optional{hi_tok} && lp2.top_logprobs[1].token_id == std::optional{std::uint32_t{hi_tok == 10U ? 11U : 10U}}, "lp2 metadata");
	ctx.expect_near(lp2.logprob, 4.0 - log_z, 1e-12);
	ctx.expect_near(lp2.top_logprobs[1].logprob, 3.0 - log_z, 1e-12);
	ctx.expect(eng::build_token_logprob(*tok_loaded, *scored, 0).top_logprobs.empty(), "top_k=0");
	ctx.expect(!eng::score_row(cands, tok::Id{99}), "absent token has no score");
	cands[3] = {.logit = 1.0F, .id = cands.front().id};
	ctx.expect(!eng::score_row(cands, hi_tok), "duplicate ID at a different rank");
	cands[2] = qmega::padding;
	cands[3].id = 99;
	ctx.expect(!eng::score_row(cands, hi_tok), "padding inside the row");
	for (auto n = 1UZ; n <= cands.size(); ++n) {
		cands.fill(qmega::padding);
		for (auto i = 0UZ; i < n; ++i) { cands[i] = {.logit = 1.0e30F, .id = core::narrow<int>(i)}; }
		auto const tied = eng::score_row(cands, core::narrow<tok::Id>(n - 1));
		if (ctx.expect(tied && tied->count == std::min<std::size_t>(n, json::max_top_logprobs), "valid support size")) {
			ctx.expect_near(tied->emitted.logprob, -std::log(static_cast<double>(n)), 1e-12);
		}
	}
	std::ranges::swap(cands[0], cands[1]);
	ctx.expect(!eng::score_row(cands, 0), "ties require ascending IDs");
	auto raw_tok = tok::Id{0};
	for (auto id = tok::Id{0}; id < tok::bpe_vocabulary; ++id) { if (tok_loaded->token(id) == std::string_view{"\xe6", 1}) { raw_tok = id; break; } }
	auto const bad_lp = eng::build_token_logprob(*tok_loaded, eng::score_row(DoubleBackend::synthetic_top64(raw_tok), raw_tok).value(), 1);
	ctx.expect(bad_lp.token == core::utf8::replacement && bad_lp.bytes == (std::vector<std::uint8_t>{0xe6U}), "invalid UTF-8 replaced");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "engine",
	              {
	                  t::test("baked_bundle_open_inspect_and_refusals", baked_bundle_open_inspect_and_refusals),
	                  t::test("weight_streaming_kernels_and_machine_gates", weight_streaming_kernels_and_machine_gates),
	                  t::test("dual_gpu_non_deadlocking_enqueue_and_settled_slot_abi", dual_gpu_non_deadlocking_enqueue_and_settled_slot_abi),
	                  t::test("cuda_backend_apply_kv_all_seven_commands", cuda_backend_apply_kv_all_seven_commands),
	                  t::test("runtime_speculation_ple_grammar_presence_and_cancel", runtime_speculation_ple_grammar_presence_and_cancel),
	                  t::test("host_slab_park_restore_and_divergence", host_slab_park_restore_and_divergence),
	                  t::test("live_http_worker", live_http_worker),
	                  t::test("logprobs_fp64_softmax_oracle", logprobs_fp64_softmax_oracle),
	              });
}
