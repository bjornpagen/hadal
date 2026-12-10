// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake;
import engine.chat;
import engine.core;
import engine.driver;
import engine.driver_double;
import engine.engine;
import engine.file_write;
import engine.grammar;
import engine.http;
import engine.http_test_client;
import engine.hugepage;
import engine.json;
import engine.kv;
import engine.model;
import engine.net;
import engine.openai;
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
namespace sampling = engine::sampling;
namespace sched = engine::sched;
namespace spec = engine::spec;
namespace t = engine::testing;
namespace tok = engine::tokenizer;
using namespace std::chrono_literals;

/** RAII temporary directory cleaned up when the test scope leaves. */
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

	[[nodiscard]] auto file(std::string_view name) const -> std::filesystem::path {
		return path_ / name;
	}

private:
	std::filesystem::path path_;
};

[[nodiscard]] auto write_bytes(std::filesystem::path const& path, std::span<std::byte const> bytes) -> bool {
	auto out = engine::file_write::Output::create(path, bytes.size());
	if (!out) {
		return false;
	}
	if (auto const written = out->write(0, bytes); !written) {
		return false;
	}
	auto const committed = std::move(*out).commit();
	return committed.has_value();
}

enum class DraftPayloadSet : std::uint8_t {
	None,
	MtpOnly,
	MtpAndDflash2,
};

[[nodiscard]] auto make_synthetic_qw4i(bake::WeightTier tier, bake::DenseFormat dense, DraftPayloadSet drafts)
    -> std::vector<std::byte> {
	auto payloads = std::vector<bake::NamedPayload>{
	    bake::NamedPayload{
	        .name = "model.embed_tokens.weight",
	        .kind = bake::TensorKind::Bf16Raw,
	        .rows = 16,
	        .cols = 64,
	        .payload = std::vector<std::byte>(256, std::byte{0x11}),
	    },
	    bake::NamedPayload{
	        .name = "model.layers.1.ple.embed.weight",
	        .kind = bake::TensorKind::Bf16Raw,
	        .rows = 16,
	        .cols = 128,
	        .payload = std::vector<std::byte>(512, std::byte{0x22}),
	    },
	    bake::NamedPayload{
	        .name = "model.layers.0.mlp.experts.0.gate_proj.weight",
	        .kind = tier == bake::WeightTier::TierA_NvFp4 ? bake::TensorKind::NvFp4G16 : bake::TensorKind::Fp8E4m3Block128,
	        .rows = 64,
	        .cols = 64,
	        .payload = std::vector<std::byte>(1024, std::byte{0x33}),
	    },
	    bake::NamedPayload{
	        .name = "lm_head.weight",
	        .kind = bake::TensorKind::LmHeadPlaneHi4,
	        .rows = 64,
	        .cols = 64,
	        .payload = std::vector<std::byte>(512, std::byte{0x44}),
	    },
	};
	if (drafts == DraftPayloadSet::MtpOnly || drafts == DraftPayloadSet::MtpAndDflash2) {
		payloads.push_back(bake::NamedPayload{
		    .name = "mtp.fc.weight",
		    .kind = bake::TensorKind::Int8PerChan,
		    .rows = 16,
		    .cols = 32,
		    .payload = std::vector<std::byte>(256, std::byte{0x55}),
		});
	}
	if (drafts == DraftPayloadSet::MtpAndDflash2) {
		payloads.push_back(bake::NamedPayload{
		    .name = "dflash.fc.weight",
		    .kind = bake::TensorKind::Bf16Mma,
		    .rows = 16,
		    .cols = 32,
		    .payload = std::vector<std::byte>(256, std::byte{0x66}),
		});
	}
	auto encoded = bake::encode_image(tier, dense, bake::Card::Zero, payloads);
	core::invariant(encoded.has_value());
	return std::move(*encoded);
}

constexpr eng::ExpectedProfile tier_a_full_profile{
    .weight_tier = model::WeightTier::TierA_NvFp4,
    .dense_format = model::DenseFormat::Int8PerChan,
    .kv_format = model::KvFormat::Bf16,
    .mtp = model::MtpMode::Included,
    .dflash2 = eng::Dflash2Mode::Included,
};

constexpr hugepage::AllocationPolicy test_2m_policy{
    .page_size = hugepage::PageSize::Size2MiB,
    .numa = hugepage::NumaPolicy::Node0,
    .lock = hugepage::MemoryLock::None,
};

constexpr spec::SamConfig test_sam_config{
    .max_tokens = 4096,
    .retain_tokens = 1024,
};

[[nodiscard]] auto make_runtime_config(eng::ExpectedProfile profile, sampling::ReplyMode mode) -> eng::RuntimeConfig {
	return eng::RuntimeConfig{
	    .profile = profile,
	    .default_reply_mode = mode,
	    .ple_policy = test_2m_policy,
	    .host_slab_policy = test_2m_policy,
	    .sam_config = test_sam_config,
	    .step_deadline = 5000ms,
	};
}

enum class DriverPresence : std::uint8_t {
	Available,
	Missing,
};

/**
 * Deterministic test double satisfying `eng::DeviceBackend` over `driver_double::Fake`:
 * - Launches the real embedded PTX 9.3 kernels (`qwen4_mega`, `qwen4_prefill`, `qwen4_draft`) onto both fake cards.
 * - Produces scripted token sequences (respecting grammar masks and speculative drafts) so tests verify the entire
 *   runtime coordinator, `stdexec` sender pipeline, `PresenceSet`, `SpecController`, `HostSlab`, and HTTP SSE loopback.
 */
struct DoubleBackend {
	DoubleBackend(driver::Driver drv, DriverPresence pres, std::vector<tok::Id> tokens)
	    : fake_driver{drv}, presence{pres}, scripted_tokens{std::move(tokens)} {}

	driver::Driver fake_driver;
	DriverPresence presence;
	std::vector<tok::Id> scripted_tokens;
	std::size_t kv_op_count = 0;
	std::size_t prefill_calls = 0;
	std::size_t decode_calls = 0;
	std::unordered_map<std::uint64_t, std::size_t> cursors;
	std::vector<std::pair<sampling::ReplyMode, double>> observed_sampling;

	[[nodiscard]] auto open_driver() const -> core::Result<driver::Driver, driver::DeviceError> {
		if (presence == DriverPresence::Missing) {
			return std::unexpected(driver::DeviceError{
			    .reason = driver::DriverUnavailable{.library = driver::Library::Cuda, .stage = driver::LoadStage::Open, .name = "libcuda.so.1"},
			});
		}
		return fake_driver;
	}

	[[nodiscard]] auto apply_kv(eng::DeviceHardware& /*hw*/, std::span<eng::KvTransferOp const> ops) -> core::Result<void, eng::EngineError> {
		kv_op_count += ops.size();
		return {};
	}

	[[nodiscard]] auto launch_prefill(eng::DeviceHardware& hw, model::Card card, eng::PrefillStepInput const& input)
	    -> core::Result<void, eng::EngineError> {
		prefill_calls += 1;
		return eng::launch_card_prefill(hw, card, input);
	}

	[[nodiscard]] auto complete_prefill(eng::DeviceHardware& /*hw*/, eng::PrefillStepInput const& input)
	    -> core::Result<sched::ChunkDone, eng::EngineError> {
		observed_sampling.emplace_back(input.reply_mode, input.presence_penalty);
		auto sampled = std::optional<tok::Id>{};
		if (input.chunk.read == sched::Read::Last) {
			if (input.forced_first_token) {
				sampled = *input.forced_first_token;
			} else {
				sampled = next_token(input.chunk.request.bits, {});
			}
		}
		return sched::ChunkDone{.sampled = sampled, .took = std::chrono::microseconds{250}};
	}

	[[nodiscard]] auto launch_decode(eng::DeviceHardware& hw, model::Card card, eng::DecodeStepInput const& input)
	    -> core::Result<void, eng::EngineError> {
		decode_calls += 1;
		return eng::launch_card_decode(hw, card, input);
	}

	[[nodiscard]] auto complete_decode(eng::DeviceHardware& /*hw*/, eng::DecodeStepInput const& input)
	    -> core::Result<eng::DecodeStepOutput, eng::EngineError> {
		auto out_rows = std::vector<eng::DecodeRowResult>{};
		out_rows.reserve(input.rows.size());
		for (auto const& r : input.rows) {
			observed_sampling.emplace_back(r.reply_mode, r.presence_penalty);
			auto const source = spec::draft_source(r.planned_spec.plan);
			auto const drafted = spec::draft_count(r.planned_spec.plan);
			auto committed = std::vector<tok::Id>{};
			auto accepted_drafts = std::size_t{0};
			auto bonus = spec::BonusToken::Included;

			if (auto const jump = core::alternative<spec::JumpForwardPlan>(r.planned_spec.plan)) {
				auto const accept_n = std::min(jump->tokens.size(), r.row.most);
				for (auto i = std::size_t{0}; i < accept_n; ++i) {
					committed.push_back(jump->tokens[i]);
				}
				accepted_drafts = accept_n;
				if (accept_n < r.row.most && (committed.empty() || !sched::ends_turn(committed.back()))) {
					committed.push_back(next_token(r.row.request.bits, r.allowed_sample_hint));
					bonus = spec::BonusToken::Included;
				} else {
					bonus = spec::BonusToken::OmittedOnStop;
				}
			} else if (auto const wide = core::alternative<spec::SuffixWidePlan>(r.planned_spec.plan)) {
				auto const accept_n = std::min(wide->tokens.size(), r.row.most);
				for (auto i = std::size_t{0}; i < accept_n; ++i) {
					committed.push_back(wide->tokens[i]);
				}
				accepted_drafts = accept_n;
				if (accept_n < r.row.most && (committed.empty() || !sched::ends_turn(committed.back()))) {
					committed.push_back(next_token(r.row.request.bits, r.allowed_sample_hint));
					bonus = spec::BonusToken::Included;
				} else {
					bonus = spec::BonusToken::OmittedOnStop;
				}
			} else if (drafted > 0) {
				auto const max_accept = std::min(drafted, r.row.most - 1);
				auto const desired = std::min<std::size_t>(max_accept, 2);
				for (auto i = std::size_t{0}; i < desired; ++i) {
					auto const next = next_token(r.row.request.bits, r.allowed_sample_hint);
					committed.push_back(next);
					accepted_drafts += 1;
					if (sched::ends_turn(next)) {
						bonus = spec::BonusToken::OmittedOnStop;
						break;
					}
				}
				if (bonus == spec::BonusToken::Included) {
					committed.push_back(next_token(r.row.request.bits, r.allowed_sample_hint));
				}
			} else {
				committed.push_back(next_token(r.row.request.bits, r.allowed_sample_hint));
				accepted_drafts = 0;
				bonus = spec::BonusToken::Included;
			}

			auto acc = sched::Accepted{.tokens = {}, .count = committed.size()};
			std::ranges::copy(committed, acc.tokens.begin());
			out_rows.push_back(eng::DecodeRowResult{
			    .accepted = acc,
			    .spec_outcome =
			        spec::VerifiedOutcome{
			            .source = source,
			            .drafted_count = drafted,
			            .accepted_drafts = accepted_drafts,
			            .bonus = bonus,
			            .committed_tokens = std::move(committed),
			        },
			});
		}
		return eng::DecodeStepOutput{.rows = std::move(out_rows), .took = std::chrono::microseconds{400}};
	}

private:
	[[nodiscard]] auto next_token(std::uint64_t request_bits, std::span<tok::Id const> allowed_hint) -> tok::Id {
		auto& cursor = cursors[request_bits];
		if (!allowed_hint.empty()) {
			if (cursor < scripted_tokens.size() && std::ranges::contains(allowed_hint, scripted_tokens[cursor])) {
				return scripted_tokens[cursor++];
			}
			// Prefer a non-stop token while budget remains, then take stop when allowed.
			for (auto const tok_id : allowed_hint) {
				if (!sched::ends_turn(tok_id)) {
					cursor += 1;
					return tok_id;
				}
			}
			cursor += 1;
			return allowed_hint.front();
		}
		if (cursor < scripted_tokens.size()) {
			return scripted_tokens[cursor++];
		}
		return tok::id(tok::Added::im_end);
	}
};

static_assert(eng::DeviceBackend<DoubleBackend>, "DoubleBackend satisfies DeviceBackend");

[[nodiscard]] auto encode_utf8(tok::Tokenizer const& tokenizer, std::string_view text) -> std::vector<tok::Id> {
	auto const piece = std::array<tok::Piece, 1>{tok::Text{.utf8 = text, .spelling = tok::Spelling::Characters}};
	auto encoded = tokenizer.encode(piece);
	core::invariant(encoded.has_value());
	return std::move(*encoded);
}

// ============================================================================
// 1. QW4I BakedImage validation & EngineFault retryability
// ============================================================================

auto baked_image_open_inspect_and_refusals(t::Context& ctx) -> void {
	auto const dir = TempDir{"image"};
	auto const tier_a_bytes = make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2);
	auto const tier_a_path = dir.file("tier_a.qw4i");
	if (!ctx.expect(write_bytes(tier_a_path, tier_a_bytes), "write synthetic Tier A QW4I")) {
		return;
	}

	auto opened = eng::BakedImage::open(tier_a_path.string(), tier_a_full_profile);
	if (!ctx.expect(opened.has_value(), "valid Tier A QW4I opens")) {
		return;
	}
	ctx.expect_eq(opened->weight_tier(), model::WeightTier::TierA_NvFp4);
	ctx.expect_eq(opened->dense_format(), model::DenseFormat::Int8PerChan);
	ctx.expect_eq(opened->kv_format(), model::KvFormat::Bf16);
	ctx.expect_eq(opened->mtp_mode(), model::MtpMode::Included);
	ctx.expect_eq(opened->dflash2_mode(), eng::Dflash2Mode::Included);
	ctx.expect_eq(opened->entries().size(), std::size_t{6});
	ctx.expect(opened->ple_range().has_value(), "PLE host table range detected");
	ctx.expect_eq(opened->ple_bytes().size(), std::size_t{512});
	ctx.expect(!opened->card_shard(model::Card::Zero).empty(), "Card 0 shard range populated");

	auto const inspected = eng::BakedImage::inspect(tier_a_path.string());
	if (ctx.expect(inspected.has_value(), "BakedImage::inspect succeeds")) {
		ctx.expect_eq(inspected->tensor_count, std::size_t{6});
		ctx.expect_eq(inspected->weight_tier, model::WeightTier::TierA_NvFp4);
		ctx.expect_eq(inspected->mtp, model::MtpMode::Included);
		ctx.expect_eq(inspected->dflash2, eng::Dflash2Mode::Included);
		ctx.expect_eq(inspected->content_digest, opened->header().content_digest);
	}

	// Corrupt magic -> ImageInvalid (Permanent)
	auto bad_magic = tier_a_bytes;
	bad_magic.at(0) = std::byte{'B'};
	auto const bad_magic_path = dir.file("bad_magic.qw4i");
	ctx.expect(write_bytes(bad_magic_path, bad_magic), "write bad magic file");
	auto const r_magic = eng::BakedImage::open(bad_magic_path.string(), tier_a_full_profile);
	if (ctx.expect(!r_magic.has_value(), "corrupt magic refused")) {
		ctx.expect_eq(r_magic.error().fault, eng::EngineFault::ImageInvalid);
		ctx.expect_eq(r_magic.error().retry(), core::Retry::Permanent);
	}

	// Tampered payload byte -> SHA-256 mismatch -> ImageInvalid (Permanent)
	auto tampered = tier_a_bytes;
	tampered.back() ^= std::byte{0x80};
	auto const tampered_path = dir.file("tampered.qw4i");
	ctx.expect(write_bytes(tampered_path, tampered), "write tampered file");
	auto const r_tampered = eng::BakedImage::open(tampered_path.string(), tier_a_full_profile);
	if (ctx.expect(!r_tampered.has_value(), "tampered payload refused")) {
		ctx.expect_eq(r_tampered.error().fault, eng::EngineFault::ImageInvalid);
		ctx.expect_eq(r_tampered.error().retry(), core::Retry::Permanent);
	}

	// Truncated file -> ImageInvalid (Permanent)
	auto const truncated_path = dir.file("truncated.qw4i");
	ctx.expect(write_bytes(truncated_path, std::span{tier_a_bytes}.first(tier_a_bytes.size() / 2)), "write truncated file");
	auto const r_trunc = eng::BakedImage::open(truncated_path.string(), tier_a_full_profile);
	if (ctx.expect(!r_trunc.has_value(), "truncated file refused")) {
		ctx.expect_eq(r_trunc.error().fault, eng::EngineFault::ImageInvalid);
		ctx.expect_eq(r_trunc.error().retry(), core::Retry::Permanent);
	}

	// Missing file -> ImageInvalid (Permanent)
	auto const r_missing = eng::BakedImage::open(dir.file("does_not_exist.qw4i").string(), tier_a_full_profile);
	if (ctx.expect(!r_missing.has_value(), "missing file refused")) {
		ctx.expect_eq(r_missing.error().fault, eng::EngineFault::ImageInvalid);
		ctx.expect_eq(r_missing.error().retry(), core::Retry::Permanent);
	}

	// Tier mismatch: Tier A image opened with Tier B profile -> TierMismatch (Permanent)
	auto const tier_b_profile = eng::ExpectedProfile{
	    .weight_tier = model::WeightTier::TierB_OfficialFp8,
	    .dense_format = model::DenseFormat::Int8PerChan,
	    .kv_format = model::KvFormat::Fp8E4m3,
	    .mtp = model::MtpMode::Included,
	    .dflash2 = eng::Dflash2Mode::Included,
	};
	auto const r_tier = eng::BakedImage::open(tier_a_path.string(), tier_b_profile);
	if (ctx.expect(!r_tier.has_value(), "tier mismatch refused")) {
		ctx.expect_eq(r_tier.error().fault, eng::EngineFault::TierMismatch);
		ctx.expect_eq(r_tier.error().retry(), core::Retry::Permanent);
	}

	// Invalid profile combination: Tier A with FP8 KV -> TierMismatch (Permanent)
	auto const bad_kv_profile = eng::ExpectedProfile{
	    .weight_tier = model::WeightTier::TierA_NvFp4,
	    .dense_format = model::DenseFormat::Int8PerChan,
	    .kv_format = model::KvFormat::Fp8E4m3,
	    .mtp = model::MtpMode::Included,
	    .dflash2 = eng::Dflash2Mode::Included,
	};
	auto const r_kv = eng::BakedImage::open(tier_a_path.string(), bad_kv_profile);
	if (ctx.expect(!r_kv.has_value(), "Tier A + FP8 KV refused")) {
		ctx.expect_eq(r_kv.error().fault, eng::EngineFault::TierMismatch);
		ctx.expect_eq(r_kv.error().retry(), core::Retry::Permanent);
	}

	// Missing DFlash2 tensor when required by profile -> TierMismatch (Permanent)
	auto const no_df2_path = dir.file("mtp_only.qw4i");
	ctx.expect(write_bytes(no_df2_path, make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpOnly)),
	           "write MTP-only image");
	auto const r_nodf2 = eng::BakedImage::open(no_df2_path.string(), tier_a_full_profile);
	if (ctx.expect(!r_nodf2.has_value(), "missing DFlash2 weights refused")) {
		ctx.expect_eq(r_nodf2.error().fault, eng::EngineFault::TierMismatch);
		ctx.expect_eq(r_nodf2.error().retry(), core::Retry::Permanent);
	}

	// Pin exhaustive EngineFault retry classification.
	auto constexpr all_faults = std::array{
	    eng::EngineFault::ImageInvalid,      eng::EngineFault::TierMismatch,    eng::EngineFault::DriverUnavailable,
	    eng::EngineFault::WrongMachine,      eng::EngineFault::PeerAccessFailed, eng::EngineFault::KernelLoadFailed,
	    eng::EngineFault::AllocationFailed,  eng::EngineFault::RuntimeFailed,   eng::EngineFault::BindFailed,
	    eng::EngineFault::CliInvalid,
	};
	for (auto const fault : all_faults) {
		auto const expected_retry = (fault == eng::EngineFault::AllocationFailed || fault == eng::EngineFault::BindFailed)
		                                ? core::Retry::Transient
		                                : core::Retry::Permanent;
		ctx.expect_eq(eng::make_error(fault, "").retry(), expected_retry);
	}
}

// ============================================================================
// 2. Dual-GPU bring-up, 17 PTX kernels, VMM slabs, and fail-closed refusals
// ============================================================================

auto runtime_bringup_loads_17_kernels_and_vmm_slabs(t::Context& ctx) -> void {
	auto const dir = TempDir{"bringup"};
	auto const img_path = dir.file("model.qw4i");
	if (!ctx.expect(write_bytes(img_path, make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2)),
	                "write image")) {
		return;
	}

	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto image = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		if (!ctx.expect(image.has_value(), "image opened")) {
			return;
		}
		auto backend = DoubleBackend{fake.driver(), DriverPresence::Available, {}};
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    std::move(backend), std::move(*image), make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (!ctx.expect(rt.has_value(), "dual-GPU runtime bring-up succeeds")) {
			return;
		}

		// Verify machine invariants on both cards.
		ctx.expect_eq(fake.live(fake_driver::Kind::Context), std::size_t{2});
		ctx.expect(fake.peer_access(0, 1) && fake.peer_access(1, 0), "bidirectional NVLink4 P2P enabled");
		ctx.expect_eq(fake.limit(0, driver::Limit::StackSize), std::optional<std::size_t>{0});
		ctx.expect_eq(fake.limit(1, driver::Limit::StackSize), std::optional<std::size_t>{0});

		// Verify all 3 embedded PTX 9.3 images (4 + 8 + 5 = 17 kernels/card) loaded on BOTH cards.
		ctx.expect_eq(fake.live(fake_driver::Kind::Module), std::size_t{6});
		auto const st = rt->status();
		ctx.expect_eq(st.loaded_kernels_per_card, std::size_t{17});
		ctx.expect_eq(st.weight_tier, model::WeightTier::TierA_NvFp4);
		ctx.expect_eq(st.kv_format, model::KvFormat::Bf16);
		ctx.expect_eq(st.vram_blocks_total, model::pool_blocks);
		ctx.expect_eq(st.vram_blocks_free, model::pool_blocks);

		// Verify 2 MiB-aligned VMM slabs (`weights`, `kv_pool`, peer-accessible `workspace`) on both cards.
		ctx.expect_eq(fake.live(fake_driver::Kind::VmmAllocation), std::size_t{6});
		auto const& hw = rt->hardware();
		for (auto c = std::size_t{0}; c < model::cards; ++c) {
			ctx.expect_eq(hw.weights_slabs[c].bytes() % model::allocation_granularity, std::size_t{0});
			ctx.expect_eq(hw.kv_pool_slabs[c].bytes() % model::allocation_granularity, std::size_t{0});
			ctx.expect_eq(hw.workspace_slabs[c].bytes(), model::workspace_bytes);
			ctx.expect_eq(fake.vmm_access(hw.workspace_slabs[c].address(), 0), std::optional{driver::MemAccessFlags::ReadWrite});
			ctx.expect_eq(fake.vmm_access(hw.workspace_slabs[c].address(), 1), std::optional{driver::MemAccessFlags::ReadWrite});
		}
		ctx.expect(hw.ple_staging_slab.policy() == test_2m_policy, "explicit PLE hugepage policy preserved");
	}
	ctx.expect(fake.nothing_live(), "runtime destruction frees every CUDA/NVML resource");
	ctx.expect(fake.violations().empty(), "zero CUDA driver violations across bring-up and teardown");
}

auto runtime_bringup_fails_closed_on_wrong_machine_or_missing_driver(t::Context& ctx) -> void {
	auto const dir = TempDir{"refusals"};
	auto const img_path = dir.file("model.qw4i");
	if (!ctx.expect(write_bytes(img_path, make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2)),
	                "write image")) {
		return;
	}

	// 1. Single GPU -> WrongMachine
	{
		auto machine = fake_driver::Machine{};
		machine.cards.resize(1);
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*img),
		    make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (ctx.expect(!rt.has_value(), "single GPU refused")) {
			ctx.expect_eq(rt.error().fault, eng::EngineFault::WrongMachine);
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after single-GPU refusal");
	}

	// 2. Wrong compute capability (sm_80 instead of sm_86) -> WrongMachine
	{
		auto machine = fake_driver::Machine{};
		machine.cards[1].compute_minor = 0;
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*img),
		    make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (ctx.expect(!rt.has_value(), "wrong compute capability refused")) {
			ctx.expect_eq(rt.error().fault, eng::EngineFault::WrongMachine);
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after wrong-arch refusal");
	}

	// 3. Broken NVLink4 link -> PeerAccessFailed
	{
		auto machine = fake_driver::Machine{};
		machine.cards[0].links[2] = fake_driver::LinkModel::Down;
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*img),
		    make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (ctx.expect(!rt.has_value(), "down NVLink refused")) {
			ctx.expect_eq(rt.error().fault, eng::EngineFault::PeerAccessFailed);
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after NVLink refusal");
	}

	// 4. PTX JIT rejection -> KernelLoadFailed
	{
		auto machine = fake_driver::Machine{};
		machine.jit = fake_driver::JitRejects{.status = driver::Status::InvalidPtx, .log = "simulated ptx rejection"};
		auto const fake = fake_driver::Fake{std::move(machine)};
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, {}}, std::move(*img),
		    make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (ctx.expect(!rt.has_value(), "JIT rejection refused")) {
			ctx.expect_eq(rt.error().fault, eng::EngineFault::KernelLoadFailed);
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after JIT refusal");
	}

	// 5. Real production CudaBackend on macOS arm64 (no libcuda.so.1) -> DriverUnavailable
	{
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto rt = eng::Runtime::open(eng::CudaBackend{}, std::move(*img),
		                             make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (ctx.expect(!rt.has_value(), "production CudaBackend fails closed without libcuda.so.1")) {
			ctx.expect_eq(rt.error().fault, eng::EngineFault::DriverUnavailable);
			ctx.expect_eq(rt.error().retry(), core::Retry::Permanent);
		}
	}
}

// ============================================================================
// 3. stdexec Prefill -> Decode -> Speculative Settle, ReplyMode/PresenceSet,
//    HostSlab Park/Restore, and lookup_before Divergence Fallback
// ============================================================================

auto stdexec_prefill_decode_speculative_and_reply_modes(t::Context& ctx) -> void {
	auto const dir = TempDir{"spec"};
	auto const img_path = dir.file("model.qw4i");
	if (!ctx.expect(write_bytes(img_path, make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2)),
	                "write image")) {
		return;
	}

	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto tok_loaded = tok::load();
		if (!ctx.expect(img.has_value() && tok_loaded.has_value(), "image and tokenizer loaded")) {
			return;
		}
		auto reply_tokens = encode_utf8(*tok_loaded, "plan step");
		reply_tokens.push_back(tok::id(tok::Added::think_end));
		auto const ans_tokens = encode_utf8(*tok_loaded, "final answer");
		reply_tokens.insert(reply_tokens.end(), ans_tokens.begin(), ans_tokens.end());
		reply_tokens.push_back(tok::id(tok::Added::im_end));

		auto backend = DoubleBackend{fake.driver(), DriverPresence::Available, reply_tokens};
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    std::move(backend), std::move(*img), make_runtime_config(tier_a_full_profile, sampling::ReplyMode::Thinking));
		if (!ctx.expect(rt.has_value(), "runtime opened")) {
			return;
		}

		// 3a. Thinking turn (DFlash2 solo adaptive + token-ID `<think>`/`</think>` parsing + presence_penalty == 0.0)
		auto parser_think = chat::Parser::make({}, chat::Thinking::Enabled);
		if (!ctx.expect(parser_think.has_value(), "chat parser created")) {
			return;
		}
		auto const think_prompt = encode_utf8(rt->tokenizer(), "Explain NVLink4 tiles.");
		auto think_res = rt->run_request(eng::RuntimeRequest{
		    .tag = "thinking-dflash2",
		    .submission =
		        sched::Submission{
		            .prompt = think_prompt,
		            .marks = {},
		            .sampling = sampling::params_for(sampling::ReplyMode::Thinking, 42),
		            .limit = sched::AtMost{.tokens = 32},
		        },
		    .grammar = std::nullopt,
		    .reply = openai::Reply{std::move(*parser_think), {}, chat::Thinking::Enabled},
		    .reply_mode = sampling::ReplyMode::Thinking,
		    .regime = spec::RegimeHint::CodeMathAgent,
		});
		if (!ctx.expect(think_res.has_value(), "Thinking turn completed")) {
			return;
		}
		auto saw_reasoning = false;
		auto saw_content = false;
		for (auto const& out : think_res->outputs) {
			if (std::holds_alternative<openai::Reasoning>(out)) {
				saw_reasoning = true;
			} else if (std::holds_alternative<openai::Content>(out)) {
				saw_content = true;
			}
		}
		ctx.expect(saw_reasoning && saw_content, "token-ID chat::Parser split reasoning and answer content");
		ctx.expect_gt(think_res->status.spec_histogram.dflash2, std::uint64_t{0});
		ctx.expect_gt(think_res->status.cumulative_accepted_tokens, std::uint64_t{0});

		// Verify real PTX kernels launched on BOTH cards (prefill + persistent mega + DFlash2 + ReplaySSM commit).
		auto saw_prefill_c0 = false;
		auto saw_prefill_c1 = false;
		auto saw_mega_c0 = false;
		auto saw_mega_c1 = false;
		auto saw_df2 = false;
		auto saw_gdn_commit = false;
		for (auto const& l : fake.launches()) {
			if (l.entry == "hadal_prefill_gemm_nvfp4" && l.ordinal == 0) {
				saw_prefill_c0 = true;
			}
			if (l.entry == "hadal_prefill_gemm_nvfp4" && l.ordinal == 1) {
				saw_prefill_c1 = true;
			}
			if (l.entry == "hadal_mega_step_tier_a_bf16kv" && l.ordinal == 0) {
				saw_mega_c0 = true;
			}
			if (l.entry == "hadal_mega_step_tier_a_bf16kv" && l.ordinal == 1) {
				saw_mega_c1 = true;
			}
			if (l.entry == "hadal_dflash2_draft_block8") {
				saw_df2 = true;
			}
			if (l.entry == "hadal_gdn_replay_commit") {
				saw_gdn_commit = true;
			}
		}
		ctx.expect(saw_prefill_c0 && saw_prefill_c1, "prefill kernels launched on both cards");
		ctx.expect(saw_mega_c0 && saw_mega_c1, "persistent megakernel launched on both cards");
		ctx.expect(saw_df2, "DFlash2 draft kernel launched");
		ctx.expect(saw_gdn_commit, "GDN ReplaySSM commit kernel launched");

		// 3b. Prose turn -> Native MTP (`hadal_mtp_draft_step_tier_a`) + NonThinking `PresenceSet` (penalty 1.5, reply-scoped!)
		auto const nt_tokens = encode_utf8(rt->tokenizer(), "alpha beta gamma");
		auto nt_script = nt_tokens;
		nt_script.push_back(tok::id(tok::Added::im_end));
		rt->backend().scripted_tokens = nt_script;
		auto const submitted_nt = rt->submit_request(eng::RuntimeRequest{
		    .tag = "non-thinking-mtp",
		    .submission =
		        sched::Submission{
		            .prompt = encode_utf8(rt->tokenizer(), "Write prose."),
		            .marks = {},
		            .sampling = sampling::params_for(sampling::ReplyMode::NonThinking, 99),
		            .limit = sched::AtMost{.tokens = 32},
		        },
		    .grammar = std::nullopt,
		    .reply = std::nullopt,
		    .reply_mode = sampling::ReplyMode::NonThinking,
		    .regime = spec::RegimeHint::Prose,
		});
		if (!ctx.expect(submitted_nt.has_value(), "NonThinking MTP turn submitted")) {
			return;
		}
		auto saw_nonzero_presence = false;
		while (rt->has_work()) {
			auto const stepped = rt->step();
			if (!ctx.expect(stepped.has_value(), "step succeeded")) {
				return;
			}
			if (auto const pres = rt->presence_of(submitted_nt->request); pres && pres->count() > 0) {
				saw_nonzero_presence = true;
			}
		}
		ctx.expect(saw_nonzero_presence, "PresenceSet tracked emitted tokens during NonThinking reply");
		ctx.expect(!rt->presence_of(submitted_nt->request).has_value(), "PresenceSet destroyed when reply finished");
		auto const saw_mtp_launch = std::ranges::any_of(fake.launches(), [](fake_driver::Launch const& l) {
			return l.entry == "hadal_mtp_draft_step_tier_a";
		});
		ctx.expect(saw_mtp_launch, "Native MTP kernel launched on Prose turn");
		ctx.expect_gt(rt->status().spec_histogram.native_mtp, std::uint64_t{0});
		auto const saw_nt_penalty = std::ranges::any_of(rt->backend().observed_sampling, [](auto const& pair) {
			return pair.first == sampling::ReplyMode::NonThinking && pair.second == 1.5;
		});
		auto const saw_th_penalty = std::ranges::any_of(rt->backend().observed_sampling, [](auto const& pair) {
			return pair.first == sampling::ReplyMode::Thinking && pair.second == 0.0;
		});
		ctx.expect(saw_th_penalty && saw_nt_penalty, "Thinking (0.0) and NonThinking (1.5) presence penalties preserved");

		// 3c. Solo Wide-64 (`SuffixWide`) via repetitive prompt matching trailing suffix!
		auto repeated_unit = encode_utf8(rt->tokenizer(), "constexpr int value = 128;\n");
		auto wide_prompt = std::vector<tok::Id>{};
		for (auto rep = 0; rep < 6; ++rep) {
			wide_prompt.insert(wide_prompt.end(), repeated_unit.begin(), repeated_unit.end());
		}
		auto const wide_before = rt->status().spec_histogram.suffix_wide;
		auto wide_res = rt->run_request(eng::RuntimeRequest{
		    .tag = "wide64-suffix",
		    .submission =
		        sched::Submission{
		            .prompt = wide_prompt,
		            .marks = {},
		            .sampling = sampling::Params{sampling::Greedy{}},
		            .limit = sched::AtMost{.tokens = 12},
		        },
		    .grammar = std::nullopt,
		    .reply = std::nullopt,
		    .reply_mode = sampling::ReplyMode::NonThinking,
		    .regime = spec::RegimeHint::Adaptive,
		});
		if (ctx.expect(wide_res.has_value(), "Solo Wide-64 suffix request succeeded")) {
			ctx.expect_gt(wide_res->status.spec_histogram.suffix_wide, wide_before);
		}

		// 3d. Constrained decoding + Grammar Jump-Forward via strict JSON schema (`{"ok":true}`)
		auto compiled = grammar::compile(grammar::OutputRequest{
		    .reasoning = grammar::Reasoning::Direct,
		    .tools = {},
		    .tool_choice = grammar::Calls::None,
		    .parallel = grammar::Parallel::Many,
		    .format = grammar::JsonSchema{.schema = R"({"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false})"},
		});
		if (!ctx.expect(compiled.has_value() && compiled->has_value(), "strict JSON schema compiled")) {
			return;
		}
		auto const jump_before = rt->status().spec_histogram.grammar_jump_forward;
		auto grammar_res = rt->run_request(eng::RuntimeRequest{
		    .tag = "grammar-jump",
		    .submission =
		        sched::Submission{
		            .prompt = encode_utf8(rt->tokenizer(), "Return JSON ok=true."),
		            .marks = {},
		            .sampling = sampling::Params{sampling::Greedy{}},
		            .limit = sched::AtMost{.tokens = 16},
		        },
		    .grammar = grammar::Matcher::make(std::move(**compiled), grammar::engine_layout),
		    .reply = std::nullopt,
		    .reply_mode = sampling::ReplyMode::NonThinking,
		    .regime = spec::RegimeHint::Adaptive,
		});
		if (ctx.expect(grammar_res.has_value(), "constrained JSON schema request completed")) {
			ctx.expect_gt(grammar_res->status.spec_histogram.grammar_jump_forward, jump_before);
		}
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after full speculation suite");
}

/**
 * Tight KV geometry so VRAM snapshot capacity (2) overflows immediately, exercising real 4-state `HostSlab` park and
 * restore plus exact `sched::Replay` -> `prefix::BasicCache::lookup_before` divergence fallback.
 */
constexpr kv::Geometry tight_host_slab_geometry{
    .block_tokens = 4,
    .pool_blocks = 32,
    .table_blocks = 16,
    .snapshot_blocks = 2,
    .snapshot_capacity = 2,
    .host_slab_capacity = 4,
};

auto host_slab_park_restore_and_lookup_before_divergence(t::Context& ctx) -> void {
	auto const dir = TempDir{"hostslab"};
	auto const img_path = dir.file("model.qw4i");
	if (!ctx.expect(write_bytes(img_path, make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2)),
	                "write image")) {
		return;
	}

	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto img = eng::BakedImage::open(img_path.string(), tier_a_full_profile);
		auto tok_loaded = tok::load();
		if (!ctx.expect(img.has_value() && tok_loaded.has_value(), "image and tokenizer loaded")) {
			return;
		}
		auto const short_reply = std::vector<tok::Id>{
		    encode_utf8(*tok_loaded, "ok").front(),
		    tok::id(tok::Added::im_end),
		};
		auto backend = DoubleBackend{fake.driver(), DriverPresence::Available, short_reply};
		auto rt = eng::BasicRuntime<DoubleBackend, tight_host_slab_geometry>::open(
		    std::move(backend), std::move(*img), make_runtime_config(tier_a_full_profile, sampling::ReplyMode::NonThinking));
		if (!ctx.expect(rt.has_value(), "tight-geometry runtime opened")) {
			return;
		}

		auto const run_prompt = [&](std::string_view tag, std::vector<tok::Id> prompt, sched::Marks marks)
		    -> core::Result<eng::RequestResult, eng::EngineError> {
			return rt->run_request(eng::RuntimeRequest{
			    .tag = std::string{tag},
			    .submission =
			        sched::Submission{
			            .prompt = std::move(prompt),
			            .marks = marks,
			            .sampling = sampling::Params{sampling::Greedy{}},
			            .limit = sched::AtMost{.tokens = 4},
			        },
			    .grammar = std::nullopt,
			    .reply = std::nullopt,
			    .reply_mode = sampling::ReplyMode::NonThinking,
			    .regime = spec::RegimeHint::Prose,
			});
		};

		// 3 distinct sequences exceed VRAM snapshot_capacity (2) -> oldest resting VRAM 4-state snapshot demotes to HostSlab!
		auto const seq_a = encode_utf8(rt->tokenizer(), "alpha one two three four five six seven");
		auto const seq_b = encode_utf8(rt->tokenizer(), "bravo one two three four five six seven");
		auto const seq_c = encode_utf8(rt->tokenizer(), "charlie one two three four five six seven");
		if (!ctx.expect(run_prompt("a", seq_a, {}).has_value(), "req A finished") ||
		    !ctx.expect(run_prompt("b", seq_b, {}).has_value(), "req B finished") ||
		    !ctx.expect(run_prompt("c", seq_c, {}).has_value(), "req C finished")) {
			return;
		}
		auto const after_park = rt->status();
		ctx.expect_ge(after_park.host_slab_parked, std::uint64_t{1});
		ctx.expect_ge(after_park.host_slab_parks_total, std::uint64_t{1});

		// Re-sending seq_a (extended by 1 token) hits HostSlab and restores its 4-state snapshot back into VRAM!
		auto seq_a_follow = seq_a;
		seq_a_follow.push_back(encode_utf8(rt->tokenizer(), "more").front());
		auto const restored = run_prompt("a2", seq_a_follow, {});
		if (!ctx.expect(restored.has_value(), "req A2 restored from HostSlab")) {
			return;
		}
		ctx.expect_gt(restored->usage.cached_tokens, std::uint64_t{0});
		ctx.expect_ge(restored->status.host_slab_restores_total, std::uint64_t{1});
		ctx.expect_ge(restored->status.prefix_cache_host_hits, std::uint64_t{1});

		// Multi-turn edit/BPE divergence -> `sched::Replay` computes exact `divergence_ceiling = X`,
		// and `prefix::BasicCache::lookup_before(context, X)` recovers the deepest valid 4-state snapshot strictly < X!
		auto const im_start = tok::id(tok::Added::im_start);
		auto const im_end = tok::id(tok::Added::im_end);
		auto sys_block = std::vector<tok::Id>{im_start};
		auto const sys_txt = encode_utf8(rt->tokenizer(), "system\nbe helpful");
		sys_block.insert(sys_block.end(), sys_txt.begin(), sys_txt.end());
		sys_block.push_back(im_end);
		auto const sys_end = sys_block.size();

		auto turn1_prompt = sys_block;
		turn1_prompt.push_back(im_start);
		auto const u1 = encode_utf8(rt->tokenizer(), "user\nhi");
		turn1_prompt.insert(turn1_prompt.end(), u1.begin(), u1.end());
		turn1_prompt.push_back(im_end);
		turn1_prompt.push_back(im_start);
		auto const asst = encode_utf8(rt->tokenizer(), "assistant\n");
		turn1_prompt.insert(turn1_prompt.end(), asst.begin(), asst.end());

		auto const turn1_reply = encode_utf8(rt->tokenizer(), "original answer");
		auto turn1_script = turn1_reply;
		turn1_script.push_back(im_end);
		rt->backend().scripted_tokens = std::move(turn1_script);
		auto const r1 = run_prompt("turn1", turn1_prompt,
		                           sched::Marks{.system_end = sys_end, .last_user_start = std::nullopt, .generation_start = std::nullopt});
		if (!ctx.expect(r1.has_value(), "turn 1 finished cleanly")) {
			return;
		}

		// Turn 2 alters the assistant reply so BPE/text diverges after `turn1_prompt.size()`:
		// `lookup_before` must still hit the `SystemEnd` snapshot (< divergence index X) instead of cold prefill (0)!
		auto turn2_prompt = turn1_prompt;
		auto const edited = encode_utf8(rt->tokenizer(), "EDITED DIFFERENT TEXT");
		turn2_prompt.insert(turn2_prompt.end(), edited.begin(), edited.end());
		turn2_prompt.push_back(im_end);
		turn2_prompt.push_back(im_start);
		auto const u2 = encode_utf8(rt->tokenizer(), "user\nnext");
		turn2_prompt.insert(turn2_prompt.end(), u2.begin(), u2.end());
		turn2_prompt.push_back(im_end);

		rt->backend().scripted_tokens = short_reply;
		auto const r2 = run_prompt("turn2-diverged", turn2_prompt,
		                           sched::Marks{.system_end = sys_end, .last_user_start = std::nullopt, .generation_start = std::nullopt});
		if (ctx.expect(r2.has_value(), "diverged turn 2 finished")) {
			ctx.expect_ge(r2->usage.cached_tokens, sys_end);
			ctx.expect_lt(r2->usage.cached_tokens, turn1_prompt.size());
		}
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after HostSlab/divergence test");
}

// ============================================================================
// 4. Live HTTP loopback test driving BasicEngineServer (Chat SSE, Responses, /status)
// ============================================================================

[[nodiscard]] auto drive_request(eng::BasicEngineServer<DoubleBackend, kv::model_geometry>& server, client::Client& peer,
                                 std::string_view raw_http) -> std::optional<client::Parsed> {
	auto const before = client::parse_responses(peer.received).complete.size();
	auto sent = std::size_t{0};
	auto const deadline = net::Clock::now() + 10s;
	while (sent < raw_http.size() && net::Clock::now() < deadline) {
		sent += peer.push(raw_http.substr(sent));
		if (!server.turn(net::Clock::now() + 2ms)) {
			return std::nullopt;
		}
	}
	while (net::Clock::now() < deadline) {
		peer.pull();
		auto parsed = client::parse_responses(peer.received);
		if (parsed.complete.size() > before) {
			return std::move(parsed.complete[before]);
		}
		if (!server.turn(net::Clock::now() + 2ms)) {
			return std::nullopt;
		}
	}
	return std::nullopt;
}

auto live_http_loopback_chat_responses_and_status(t::Context& ctx) -> void {
	auto const dir = TempDir{"http"};
	auto const img_path = dir.file("server.qw4i");
	if (!ctx.expect(write_bytes(img_path, make_synthetic_qw4i(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2)),
	                "write image")) {
		return;
	}

	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto tok_loaded = tok::load();
		if (!ctx.expect(tok_loaded.has_value(), "tokenizer loaded")) {
			return;
		}
		auto scripted = encode_utf8(*tok_loaded, "thought");
		scripted.push_back(tok::id(tok::Added::think_end));
		auto const ans = encode_utf8(*tok_loaded, "hello from hadal");
		scripted.insert(scripted.end(), ans.begin(), ans.end());
		scripted.push_back(tok::id(tok::Added::im_end));

		auto const cfg = eng::ServerConfig{
		    .bind_address = net::loopback,
		    .port = 0,
		    .image_path = img_path.string(),
		    .profile = tier_a_full_profile,
		    .default_reply_mode = sampling::ReplyMode::Thinking,
		    .ple_policy = test_2m_policy,
		    .host_slab_policy = test_2m_policy,
		    .sam_config = test_sam_config,
		    .step_deadline = 5000ms,
		    .read_timeout = 5000ms,
		    .write_timeout = 5000ms,
		};
		auto server = eng::BasicEngineServer<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, scripted}, cfg,
		    eng::SystemSources::seeded(1337));
		if (!ctx.expect(server.has_value(), "BasicEngineServer opened on 127.0.0.1:0")) {
			return;
		}
		ctx.expect_ne(server->port(), std::uint16_t{0});

		auto peer_opt = client::connect(server->port());
		auto reader = json::Reader<json::request_bounds>::make();
		if (!ctx.expect(peer_opt.has_value() && reader.has_value(), "loopback TCP client connected")) {
			return;
		}
		auto& peer = peer_opt.value();

		// 4a. GET /health -> 200 ok
		auto const health = drive_request(*server, peer, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
		if (!ctx.expect(health.has_value() && health.value().status == 200, "GET /health returns 200")) {
			return;
		}

		// 4b. POST /v1/chat/completions streaming SSE (`[DONE]`, reasoning_content, content, usage)
		auto const chat_body = std::string{
		    R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Say hello."}],"stream":true,"stream_options":{"include_usage":true},"max_completion_tokens":32,"temperature":0.0})"};
		auto const chat_req = std::format(
		    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
		    chat_body.size(), chat_body);
		auto const chat_resp = drive_request(*server, peer, chat_req);
		if (!ctx.expect(chat_resp.has_value() && chat_resp.value().status == 200, "streaming chat completion returns 200")) {
			return;
		}
		auto const sse_events = client::decode_events(chat_resp.value().body);
		if (!ctx.expect(!sse_events.empty(), "SSE events emitted")) {
			return;
		}
		ctx.expect_eq(sse_events.back(), std::string{json::chat_stream_done});
		auto saw_chat_reasoning = false;
		auto saw_chat_content = false;
		auto saw_chat_usage = false;
		for (auto const& ev : sse_events) {
			if (ev == json::chat_stream_done) {
				continue;
			}
			if (ev.contains("reasoning_content")) {
				saw_chat_reasoning = true;
			}
			if (ev.contains("hello from hadal") || ev.contains("hello")) {
				saw_chat_content = true;
			}
			if (ev.contains("completion_tokens")) {
				saw_chat_usage = true;
			}
		}
		ctx.expect(saw_chat_reasoning && saw_chat_content && saw_chat_usage, "SSE stream carried reasoning, content, and usage");

		// 4c. POST /v1/responses whole JSON
		auto const resp_body = std::string{R"({"model":"Qwen4-35B-A3B","input":"Ping.","max_output_tokens":32,"temperature":0.0})"};
		auto const resp_req = std::format(
		    "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
		    resp_body.size(), resp_body);
		auto const resp_ans = drive_request(*server, peer, resp_req);
		if (!ctx.expect(resp_ans.has_value() && resp_ans.value().status == 200, "POST /v1/responses returns 200")) {
			return;
		}
		ctx.expect(resp_ans.value().body.contains(R"("status":"completed")"), "/v1/responses returned completed response");

		// 4d. GET /status JSON counters
		auto const status_resp = drive_request(*server, peer, "GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		if (!ctx.expect(status_resp.has_value() && status_resp.value().status == 200, "GET /status returns 200")) {
			return;
		}
		auto root = reader->read_copy(status_resp.value().body);
		if (!ctx.expect(root.has_value(), "/status is valid JSON")) {
			return;
		}
		auto root_obj = root->as_object();
		if (!ctx.expect(root_obj.has_value(), "/status root is JSON object")) {
			return;
		}
		auto eng_field = root_obj->find("engine");
		if (!ctx.expect(eng_field.has_value() && eng_field->has_value(), "/status contains 'engine'")) {
			return;
		}
		auto eng_val = std::move(eng_field->value());
		auto eng_obj = eng_val.as_object();
		if (!ctx.expect(eng_obj.has_value(), "engine field is an object")) {
			return;
		}
		auto cnt_field = eng_obj->find("counters");
		if (!ctx.expect(cnt_field.has_value() && cnt_field->has_value(), "engine contains 'counters'")) {
			return;
		}
		auto cnt_val = std::move(cnt_field->value());
		auto cnt_obj = cnt_val.as_object();
		if (!ctx.expect(cnt_obj.has_value(), "counters is an object")) {
			return;
		}
		auto cycles_field = cnt_obj->find("cycles");
		if (ctx.expect(cycles_field.has_value() && cycles_field->has_value(), "counters.cycles present")) {
			auto cycles_val = std::move(cycles_field->value());
			auto const cycles_num = cycles_val.as_integer();
			ctx.expect(cycles_num.has_value() && *cycles_num > 0, "counters.cycles > 0 after serving requests");
		}

		// 4e. POST /v1/responses streaming SSE (`response.created` -> deltas -> `response.completed`)
		auto const resp_stream_body = std::string{R"({"model":"Qwen4-35B-A3B","input":"Stream ping.","stream":true,"max_output_tokens":32,"temperature":0.0})"};
		auto const resp_stream_req = std::format(
		    "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
		    resp_stream_body.size(), resp_stream_body);
		auto const resp_stream_ans = drive_request(*server, peer, resp_stream_req);
		if (!ctx.expect(resp_stream_ans.has_value() && resp_stream_ans.value().status == 200, "streaming POST /v1/responses returns 200")) {
			return;
		}
		auto const resp_events = client::decode_events(resp_stream_ans.value().body);
		ctx.expect(!resp_events.empty() && resp_events.front().contains("response.created") && resp_events.back().contains("response.completed"),
		           "Responses SSE stream opens with response.created and closes with response.completed");

		// 4f. POST /v1/chat/completions whole JSON with strict JSON schema constraint
		auto const chat_whole_body = std::string{
		    R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Return ok=true."}],"reasoning_effort":"none","response_format":{"type":"json_schema","json_schema":{"name":"ack","strict":true,"schema":{"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false}}},"max_completion_tokens":16,"temperature":0.0})"};
		auto const chat_whole_req = std::format(
		    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
		    chat_whole_body.size(), chat_whole_body);
		auto const chat_whole_ans = drive_request(*server, peer, chat_whole_req);
		if (!ctx.expect(chat_whole_ans.has_value() && chat_whole_ans.value().status == 200, "constrained whole chat completion returns 200")) {
			return;
		}
		ctx.expect(chat_whole_ans.value().body.contains("chat.completion"), "whole chat completion object returned");

		// Close client and verify clean graceful stop + drain.
		peer_opt.reset();
		server->stop();
		auto const stopped = server->run();
		ctx.expect(stopped.has_value(), "server stops and drains cleanly");
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "zero leaked resources after HTTP loopback server shutdown");
}

auto tier_b_fp8_kv_bringup_and_kernel_dispatch(t::Context& ctx) -> void {
	auto const dir = TempDir{"tierb"};
	auto const img_path = dir.file("tier_b.qw4i");
	auto const tier_b_profile = eng::ExpectedProfile{
	    .weight_tier = model::WeightTier::TierB_OfficialFp8,
	    .dense_format = model::DenseFormat::Int8PerChan,
	    .kv_format = model::KvFormat::Fp8E4m3,
	    .mtp = model::MtpMode::Included,
	    .dflash2 = eng::Dflash2Mode::Included,
	};
	if (!ctx.expect(write_bytes(img_path, make_synthetic_qw4i(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Int8PerChan, DraftPayloadSet::MtpAndDflash2)),
	                "write Tier B QW4I")) {
		return;
	}

	auto const fake = fake_driver::Fake{fake_driver::Machine{}};
	{
		auto img = eng::BakedImage::open(img_path.string(), tier_b_profile);
		if (!ctx.expect(img.has_value(), "Tier B image opened")) {
			return;
		}
		auto rt = eng::BasicRuntime<DoubleBackend, kv::model_geometry>::open(
		    DoubleBackend{fake.driver(), DriverPresence::Available, {tok::id(tok::Added::im_end)}},
		    std::move(*img), make_runtime_config(tier_b_profile, sampling::ReplyMode::NonThinking));
		if (!ctx.expect(rt.has_value(), "Tier B runtime opened")) {
			return;
		}
		auto const reply = std::vector<tok::Id>{
		    encode_utf8(rt->tokenizer(), "fp8").front(),
		    tok::id(tok::Added::im_end),
		};
		rt->backend().scripted_tokens = reply;
		auto const res = rt->run_request(eng::RuntimeRequest{
		    .tag = "tier-b-fp8kv",
		    .submission =
		        sched::Submission{
		            .prompt = encode_utf8(rt->tokenizer(), "Tier B FP8 KV test."),
		            .marks = {},
		            .sampling = sampling::Params{sampling::Greedy{}},
		            .limit = sched::AtMost{.tokens = 8},
		        },
		    .grammar = std::nullopt,
		    .reply = std::nullopt,
		    .reply_mode = sampling::ReplyMode::NonThinking,
		    .regime = spec::RegimeHint::Prose,
		});
		if (!ctx.expect(res.has_value(), "Tier B FP8 KV request completed")) {
			return;
		}
		auto saw_fp8_gemm = false;
		auto saw_fp8_fa2 = false;
		auto saw_fp8_mega = false;
		auto saw_mtp_b = false;
		for (auto const& l : fake.launches()) {
			if (l.entry == "hadal_prefill_gemm_fp8") {
				saw_fp8_gemm = true;
			}
			if (l.entry == "hadal_prefill_qsa_fa2_fp8kv") {
				saw_fp8_fa2 = true;
			}
			if (l.entry == "hadal_mega_step_tier_b_fp8kv") {
				saw_fp8_mega = true;
			}
			if (l.entry == "hadal_mtp_draft_step_tier_b") {
				saw_mtp_b = true;
			}
		}
		ctx.expect(saw_fp8_gemm && saw_fp8_fa2 && saw_fp8_mega && saw_mtp_b,
		           "Tier B FP8 KV launched FP8 prefill GEMM, FP8 FA2, Tier B FP8 megakernel, and Tier B MTP");
	}
	ctx.expect(fake.nothing_live() && fake.violations().empty(), "clean teardown after Tier B FP8 KV test");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "engine",
	              {
	                  t::test("baked_image_open_inspect_and_refusals", baked_image_open_inspect_and_refusals),
	                  t::test("runtime_bringup_loads_17_kernels_and_vmm_slabs", runtime_bringup_loads_17_kernels_and_vmm_slabs),
	                  t::test("runtime_bringup_fails_closed_on_wrong_machine_or_missing_driver",
	                          runtime_bringup_fails_closed_on_wrong_machine_or_missing_driver),
	                  t::test("stdexec_prefill_decode_speculative_and_reply_modes", stdexec_prefill_decode_speculative_and_reply_modes),
	                  t::test("host_slab_park_restore_and_lookup_before_divergence", host_slab_park_restore_and_lookup_before_divergence),
	                  t::test("live_http_loopback_chat_responses_and_status", live_http_loopback_chat_responses_and_status),
	                  t::test("tier_b_fp8_kv_bringup_and_kernel_dispatch", tier_b_fp8_kv_bringup_and_kernel_dispatch),
	              });
}
