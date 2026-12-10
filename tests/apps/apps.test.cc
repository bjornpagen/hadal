// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake;
import engine.bake_app;
import engine.core;
import engine.driver;
import engine.driver_double;
import engine.file;
import engine.file_write;
import engine.hugepage;
import engine.json;
import engine.model;
import engine.sha256;
import engine.testing;
import engine.tune_app;

namespace {

namespace bake = engine::bake;
namespace bake_app = engine::bake_app;
namespace core = engine::core;
namespace dd = engine::driver_double;
namespace driver = engine::driver;
namespace file = engine::file;
namespace file_write = engine::file_write;
namespace json = engine::json;
namespace model = engine::model;
namespace t = engine::testing;
namespace tune_app = engine::tune_app;

inline constexpr json::Bounds report_json_bounds{
    .document_bytes = 65'536,
    .depth = 8,
    .string_bytes = 4096,
    .members = 128,
    .number_chars = 32,
};

static_assert(json::Enforceable<report_json_bounds>);

[[nodiscard]] auto scratch_dir(std::string_view name) -> std::filesystem::path {
	auto const dir = std::filesystem::current_path() / "apps.scratch" / name;
	auto ec = std::error_code{};
	std::ignore = std::filesystem::remove_all(dir, ec);
	std::ignore = std::filesystem::create_directories(dir, ec);
	return dir;
}

[[nodiscard]] auto write_text_file(std::filesystem::path const& path, std::string_view content) -> bool {
	auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(parent, ec);
	if (ec) {
		return false;
	}
	auto out = file_write::Output::create(path, content.size());
	if (!out) {
		return false;
	}
	auto bytes = std::vector<std::byte>{};
	bytes.reserve(content.size());
	for (auto const ch : content) {
		bytes.push_back(std::bit_cast<std::byte>(ch));
	}
	if (!out->write(0, bytes)) {
		return false;
	}
	return std::move(*out).commit().has_value();
}

[[nodiscard]] auto write_raw_file(std::filesystem::path const& path, std::span<std::byte const> bytes) -> bool {
	auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(parent, ec);
	if (ec) {
		return false;
	}
	auto out = file_write::Output::create(path, bytes.size());
	if (!out) {
		return false;
	}
	if (!out->write(0, bytes)) {
		return false;
	}
	return std::move(*out).commit().has_value();
}

auto hadal_bake_cli_valid_and_fail_closed(t::Context& ctx) -> void {
	{
		auto const args = std::array<std::string_view, 1>{"--help"};
		auto const res = bake_app::parse_cli(args);
		ctx.expect(res.has_value() && std::holds_alternative<bake_app::HelpRequested>(*res), "--help parses");
		ctx.expect(bake_app::format_help().find("hadal-bake") != std::string::npos, "help names hadal-bake");
	}
	{
		auto const args = std::array<std::string_view, 1>{"--version"};
		auto const res = bake_app::parse_cli(args);
		ctx.expect(res.has_value() && std::holds_alternative<bake_app::VersionRequested>(*res), "--version parses");
		ctx.expect(bake_app::format_version().find("hadal-bake") != std::string::npos, "version names hadal-bake");
	}
	{
		auto const args =
		    std::array<std::string_view, 11>{"plan", "--tier", "b", "--dense", "bf16", "--kv", "fp8", "--mtp", "included", "--dflash2",
		                                     "omitted"};
		auto const res = bake_app::parse_cli(args);
		if (ctx.expect(res.has_value(), "plan with explicit options parses")) {
			if (auto const opts = core::alternative<bake_app::PlanOptions>(*res)) {
				ctx.expect_eq(opts->tier, bake::WeightTier::TierB_OfficialFp8);
				ctx.expect_eq(opts->dense, bake::DenseFormat::Bf16);
				ctx.expect_eq(opts->kv, model::KvFormat::Fp8E4m3);
				ctx.expect_eq(opts->mtp, model::MtpMode::Included);
				ctx.expect_eq(opts->dflash2, bake_app::Dflash2Mode::Omitted);
			} else {
				ctx.fail("returns PlanOptions");
			}
		}
	}
	{
		auto const args = std::array<std::string_view, 3>{"plan", "--mtp", "omitted"};
		auto const res = bake_app::parse_cli(args);
		if (ctx.expect(res.has_value(), "plan with --mtp omitted defaults dflash2 to omitted")) {
			if (auto const opts = core::alternative<bake_app::PlanOptions>(*res)) {
				ctx.expect_eq(opts->mtp, model::MtpMode::Omitted);
				ctx.expect_eq(opts->dflash2, bake_app::Dflash2Mode::Omitted);
			} else {
				ctx.fail("returns PlanOptions");
			}
		}
	}
	{
		auto const args = std::array<std::string_view, 13>{"bake",          "--input", "/hf/qwen4", "--dflash2-dir", "/hf/df2",
		                                                   "--output",      "/out/model.qw4i", "--tier", "a", "--card", "0",
		                                                   "--threads",     "4"};
		auto const res = bake_app::parse_cli(args);
		if (ctx.expect(res.has_value(), "valid bake options parse")) {
			if (auto const opts = core::alternative<bake_app::BakeOptions>(*res)) {
				ctx.expect_eq(opts->input_dir.string(), "/hf/qwen4");
				if (opts->dflash2_dir) {
					ctx.expect_eq(opts->dflash2_dir->string(), "/hf/df2");
				} else {
					ctx.fail("dflash2_dir captured");
				}
				ctx.expect_eq(opts->output_path.string(), "/out/model.qw4i");
				ctx.expect_eq(opts->cards, bake_app::CardSelection::Zero);
				if (opts->threads) {
					ctx.expect_eq(*opts->threads, std::size_t{4});
				} else {
					ctx.fail("threads captured");
				}
			} else {
				ctx.fail("returns BakeOptions");
			}
		}
	}
	{
		auto const args = std::array<std::string_view, 5>{"verify", "--image", "/out/model.qw4i", "--inventory", "manifest-only"};
		auto const res = bake_app::parse_cli(args);
		if (ctx.expect(res.has_value(), "valid verify options parse")) {
			if (auto const opts = core::alternative<bake_app::VerifyOptions>(*res)) {
				ctx.expect_eq(opts->image_path.string(), "/out/model.qw4i");
				ctx.expect_eq(opts->inventory, bake_app::InventoryCheck::ManifestOnly);
			} else {
				ctx.fail("returns VerifyOptions");
			}
		}
	}

	auto const bad_cases = std::array<std::vector<std::string_view>, 15>{{
	    {},
	    {"unknown-cmd"},
	    {"plan", "--bogus"},
	    {"plan", "--tier", "c"},
	    {"plan", "--kv", "int4"},
	    {"plan", "--tier", "a", "--tier", "b"},
	    {"plan", "--mtp", "omitted", "--dflash2", "included"},
	    {"plan", "--tier"},
	    {"bake", "--input", "/hf"},
	    {"bake", "--output", "/out.qw4i"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--dflash2-dir", "/df2", "--dflash2", "omitted"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--threads", "0"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--threads", "9999"},
	    {"verify"},
	    {"verify", "--image", "/out.qw4i", "--inventory", "bogus"},
	}};
	for (auto const& bad : bad_cases) {
		auto const res = bake_app::parse_cli(bad);
		if (ctx.expect(!res.has_value(), "invalid hadal-bake CLI rejected")) {
			ctx.expect_eq(res.error().failure, bake_app::Failure::InvalidArguments);
		}
	}
}

auto hadal_bake_plan_all_tier_kv_draft_combinations(t::Context& ctx) -> void {
	struct DraftCombo {
		model::MtpMode mtp;
		bake_app::Dflash2Mode dflash2;
		bake::DraftInclusion expected;
	};
	auto constexpr combos = std::array<DraftCombo, 3>{{
	    {.mtp = model::MtpMode::Omitted, .dflash2 = bake_app::Dflash2Mode::Omitted, .expected = bake::DraftInclusion::CoreOnly},
	    {.mtp = model::MtpMode::Included, .dflash2 = bake_app::Dflash2Mode::Omitted, .expected = bake::DraftInclusion::WithMtp},
	    {.mtp = model::MtpMode::Included, .dflash2 = bake_app::Dflash2Mode::Included, .expected = bake::DraftInclusion::WithMtpAndDflash2},
	}};

	auto count = std::size_t{0};
	for (auto const tier : {bake::WeightTier::TierA_NvFp4, bake::WeightTier::TierB_OfficialFp8}) {
		for (auto const kv : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
			for (auto const& draft : combos) {
				auto const opts = bake_app::PlanOptions{
				    .tier = tier,
				    .dense = bake::DenseFormat::Int8PerChan,
				    .kv = kv,
				    .mtp = draft.mtp,
				    .dflash2 = draft.dflash2,
				};
				auto const report = bake_app::build_plan(opts);
				if (!ctx.expect(report.has_value(), "build_plan succeeds for valid combination")) {
					return;
				}
				ctx.expect_eq(report->drafts, draft.expected);
				ctx.expect_eq(report->checkpoint_tensors, bake::expected_tensor_count(tier, draft.expected));
				ctx.expect_eq(report->host_pinned_tensors, std::size_t{2});
				ctx.expect_eq(report->card_source_tensors, report->checkpoint_tensors - report->host_pinned_tensors);
				ctx.expect_eq(report->replicated_tensors + report->split_rows_tensors + report->split_cols_tensors +
				                  report->split_gdn_qkv_tensors,
				              report->card_source_tensors);
				ctx.expect_eq(report->vram.workspace, model::workspace_bytes);
				ctx.expect_eq(report->embed_host_bytes, model::embed_host_bytes);

				if (tier == bake::WeightTier::TierA_NvFp4) {
					ctx.expect_eq(report->ple_format, bake_app::PleFormat::Bf16);
					ctx.expect_eq(report->ple_host_bytes, model::ple_host_bytes_bf16);
					ctx.expect_eq(report->min_1gib_hugepages, std::size_t{43});
					ctx.expect_eq(report->context_fit, bake_app::ContextFit::Fits1M);
					ctx.expect_ge(report->vram.max_kv_tokens, model::max_positions);
					ctx.expect_ge(report->vram.headroom_at_1m, std::size_t{1} << 30U);
				} else {
					ctx.expect_eq(report->ple_format, bake_app::PleFormat::Fp8E4m3);
					ctx.expect_eq(report->ple_host_bytes, model::ple_host_bytes_fp8);
					ctx.expect_eq(report->min_1gib_hugepages, std::size_t{23});
					if (kv == model::KvFormat::Fp8E4m3 && draft.mtp == model::MtpMode::Omitted) {
						ctx.expect_eq(report->context_fit, bake_app::ContextFit::Fits1M);
						ctx.expect_ge(report->vram.max_kv_tokens, model::max_positions);
					} else if (kv == model::KvFormat::Bf16) {
						ctx.expect_eq(report->context_fit, bake_app::ContextFit::Below1M);
						ctx.expect_ge(report->vram.max_kv_tokens, std::size_t{480'000});
					}
				}

				auto const formatted = bake_app::format_plan_report(*report);
				ctx.expect(formatted.find("hadal-bake TP2 Shard & Memory Plan") != std::string::npos, "plan output header");
				ctx.expect(formatted.find("442.00 MiB") != std::string::npos, "plan prints 442 MiB workspace");
				++count;
			}
		}
	}
	ctx.expect_eq(count, std::size_t{12});
}

auto hadal_bake_verify_synthetic_qw4i_and_refusals(t::Context& ctx) -> void {
	auto const dir = scratch_dir("qw4i_verify");
	auto rng = t::generator(0x5157'3449);
	auto payloads = std::vector<bake::NamedPayload>{};
	for (auto idx = std::size_t{0}; idx < 4; ++idx) {
		auto bytes = std::vector<std::byte>(32 + (idx * 65));
		for (auto& byte : bytes) {
			byte = static_cast<std::byte>(rng() & 0xffU);
		}
		payloads.push_back(bake::NamedPayload{
		    .name = std::format("model.layers.{}.attn_hc.norm.weight", idx),
		    .kind = bake::TensorKind::Bf16Raw,
		    .rows = 4,
		    .cols = 2048,
		    .payload = std::move(bytes),
		});
	}

	auto const expected_bytes =
	    bake::encode_image(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::Card::Zero, payloads);
	if (!ctx.expect(expected_bytes.has_value(), "encode_image oracle succeeds")) {
		return;
	}

	auto const valid_path = dir / "valid.card0.qw4i";
	auto const written =
	    bake_app::write_qw4i_file(valid_path, bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::Card::Zero, payloads);
	if (!ctx.expect(written.has_value(), "write_qw4i_file succeeds")) {
		return;
	}

	auto const mapped = file::Mapping::open(valid_path);
	if (!ctx.expect(mapped.has_value(), "written QW4I maps back")) {
		return;
	}
	ctx.expect(std::ranges::equal(mapped->bytes(), *expected_bytes),
	           "streaming write_qw4i_file is byte-for-byte identical to bake::encode_image");

	auto const ok = bake_app::verify_image(bake_app::VerifyOptions{
	    .image_path = valid_path,
	    .inventory = bake_app::InventoryCheck::ManifestOnly,
	});
	if (ctx.expect(ok.has_value(), "verify passes on valid synthetic QW4I")) {
		ctx.expect_eq(ok->header.card, bake::Card::Zero);
		ctx.expect_eq(ok->header.tier, bake::WeightTier::TierA_NvFp4);
		ctx.expect_eq(ok->verified_entries, payloads.size());
		ctx.expect_eq(ok->header.content_digest, written->content_digest);
		ctx.expect(bake_app::format_verify_report(*ok).find("VERIFIED QW4I:") != std::string::npos, "verify report renders");
	}

	// Corrupted payload byte must fail closed on SHA-256 mismatch.
	auto tampered = *expected_bytes;
	tampered.back() ^= std::byte{0x80};
	auto const tampered_path = dir / "tampered.qw4i";
	ctx.expect(write_raw_file(tampered_path, tampered), "write tampered image");
	auto const tampered_res = bake_app::verify_image(bake_app::VerifyOptions{
	    .image_path = tampered_path,
	    .inventory = bake_app::InventoryCheck::ManifestOnly,
	});
	if (ctx.expect(!tampered_res.has_value(), "tampered byte fails closed")) {
		ctx.expect_eq(tampered_res.error().failure, bake_app::Failure::BakeFailed);
		ctx.expect(tampered_res.error().detail.find("SHA-256") != std::string::npos, "diagnostic names SHA-256 mismatch");
	}

	// Bad magic must fail closed.
	auto bad_magic = *expected_bytes;
	bad_magic.at(0) = std::byte{'Z'};
	auto const bad_magic_path = dir / "bad_magic.qw4i";
	ctx.expect(write_raw_file(bad_magic_path, bad_magic), "write bad-magic image");
	auto const bad_magic_res = bake_app::verify_image(bake_app::VerifyOptions{
	    .image_path = bad_magic_path,
	    .inventory = bake_app::InventoryCheck::ManifestOnly,
	});
	if (ctx.expect(!bad_magic_res.has_value(), "bad magic fails closed")) {
		ctx.expect_eq(bad_magic_res.error().failure, bake_app::Failure::BakeFailed);
		ctx.expect(bad_magic_res.error().detail.find("magic") != std::string::npos, "diagnostic names bad magic");
	}

	// Truncated file must fail closed.
	auto const trunc_path = dir / "truncated.qw4i";
	ctx.expect(write_raw_file(trunc_path, std::span{*expected_bytes}.first(24)), "write truncated image");
	auto const trunc_res = bake_app::verify_image(bake_app::VerifyOptions{
	    .image_path = trunc_path,
	    .inventory = bake_app::InventoryCheck::ManifestOnly,
	});
	if (ctx.expect(!trunc_res.has_value(), "truncated file fails closed")) {
		ctx.expect_eq(trunc_res.error().failure, bake_app::Failure::BakeFailed);
		ctx.expect(trunc_res.error().detail.find("truncated") != std::string::npos, "diagnostic names truncated image");
	}

	// Missing file fails closed as FileReadFailed.
	auto const missing_res = bake_app::verify_image(bake_app::VerifyOptions{
	    .image_path = dir / "absent.qw4i",
	    .inventory = bake_app::InventoryCheck::ManifestOnly,
	});
	if (ctx.expect(!missing_res.has_value(), "missing file fails closed")) {
		ctx.expect_eq(missing_res.error().failure, bake_app::Failure::FileReadFailed);
	}
}

auto hadal_bake_verify_full_qwen4_inventory_gate(t::Context& ctx) -> void {
	auto const dir = scratch_dir("qw4i_inventory");
	auto const inventory = bake::expected_inventory(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16,
	                                                bake::DraftInclusion::CoreOnly);
	auto payloads = std::vector<bake::NamedPayload>{};
	payloads.reserve(inventory.size() + 8);
	for (auto const& spec : inventory) {
		if (spec.placement == bake::Placement::HostPinned || spec.placement == bake::Placement::Excluded) {
			continue;
		}
		if (spec.target_kind == bake::TensorKind::LmHeadPlaneHi4) {
			payloads.push_back(bake::NamedPayload{
			    .name = std::format("{}.hi4", spec.name), .kind = bake::TensorKind::LmHeadPlaneHi4, .rows = 16, .cols = 16, .payload = {}});
			payloads.push_back(bake::NamedPayload{.name = std::format("{}.mid4", spec.name),
			                                      .kind = bake::TensorKind::LmHeadPlaneMid4,
			                                      .rows = 16,
			                                      .cols = 16,
			                                      .payload = {}});
			payloads.push_back(bake::NamedPayload{
			    .name = std::format("{}.lo8", spec.name), .kind = bake::TensorKind::LmHeadPlaneLo8, .rows = 16, .cols = 16, .payload = {}});
			payloads.push_back(bake::NamedPayload{
			    .name = std::format("{}.meta", spec.name), .kind = bake::TensorKind::LmHeadMeta, .rows = 16, .cols = 0, .payload = {}});
		} else {
			payloads.push_back(bake::NamedPayload{.name = spec.name, .kind = spec.target_kind, .rows = 16, .cols = 16, .payload = {}});
		}
	}

	auto const full_path = dir / "core_complete.card0.qw4i";
	auto const written =
	    bake_app::write_qw4i_file(full_path, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::Card::Zero, payloads);
	if (!ctx.expect(written.has_value(), "write full synthetic CoreOnly QW4I succeeds")) {
		return;
	}

	auto const auto_res =
	    bake_app::verify_image(bake_app::VerifyOptions{.image_path = full_path, .inventory = bake_app::InventoryCheck::Auto});
	if (ctx.expect(auto_res.has_value(), "auto inventory check matches complete CoreOnly directory")) {
		ctx.expect(auto_res->matched_inventory.has_value() && *auto_res->matched_inventory == bake::DraftInclusion::CoreOnly,
		           "matched CoreOnly inventory");
	}

	auto const mtp_res =
	    bake_app::verify_image(bake_app::VerifyOptions{.image_path = full_path, .inventory = bake_app::InventoryCheck::WithMtp});
	if (ctx.expect(!mtp_res.has_value(), "CoreOnly image rejected when WithMtp inventory required")) {
		ctx.expect_eq(mtp_res.error().failure, bake_app::Failure::InventoryMismatch);
	}

	// Dropping one tensor must fail closed under InventoryCheck::Auto.
	payloads.pop_back();
	auto const incomplete_path = dir / "core_incomplete.card0.qw4i";
	if (!ctx.expect(bake_app::write_qw4i_file(incomplete_path, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16,
	                                          bake::Card::Zero, payloads)
	                    .has_value(),
	                "write incomplete QW4I")) {
		return;
	}
	auto const incomplete_res =
	    bake_app::verify_image(bake_app::VerifyOptions{.image_path = incomplete_path, .inventory = bake_app::InventoryCheck::Auto});
	if (ctx.expect(!incomplete_res.has_value(), "incomplete Qwen4 directory fails closed")) {
		ctx.expect_eq(incomplete_res.error().failure, bake_app::Failure::InventoryMismatch);
	}
}

auto hadal_bake_error_retry_classification(t::Context& ctx) -> void {
	for (auto const f : {
	         bake_app::Failure::InvalidArguments,
	         bake_app::Failure::InputDirectoryMissing,
	         bake_app::Failure::NoSafetensorsFound,
	         bake_app::Failure::FileReadFailed,
	         bake_app::Failure::SafetensorsInvalid,
	         bake_app::Failure::BakeFailed,
	         bake_app::Failure::OutputDirectoryFailed,
	         bake_app::Failure::FileWriteFailed,
	         bake_app::Failure::InventoryMismatch,
	     }) {
		ctx.expect_eq(bake_app::Error{.failure = f, .detail = {}}.retry(), core::Retry::Permanent);
	}
	for (auto const f : {bake_app::Failure::FileReadTransient, bake_app::Failure::FileWriteTransient}) {
		ctx.expect_eq(bake_app::Error{.failure = f, .detail = {}}.retry(), core::Retry::Transient);
	}
}

auto hadal_tune_cli_valid_and_fail_closed(t::Context& ctx) -> void {
	{
		auto const args = std::array<std::string_view, 1>{"--help"};
		auto const res = tune_app::parse_cli(args);
		ctx.expect(res.has_value() && std::holds_alternative<tune_app::HelpRequested>(*res), "--help parses");
		ctx.expect(tune_app::format_help().find("hadal-tune") != std::string::npos, "help names hadal-tune");
	}
	{
		auto const args = std::array<std::string_view, 1>{"--version"};
		auto const res = tune_app::parse_cli(args);
		ctx.expect(res.has_value() && std::holds_alternative<tune_app::VersionRequested>(*res), "--version parses");
		ctx.expect(tune_app::format_version().find("hadal-tune") != std::string::npos, "version names hadal-tune");
	}
	{
		auto const args = std::array<std::string_view, 5>{"check", "--format", "json", "--bar0-root", "/tmp/bar0"};
		auto const res = tune_app::parse_cli(args);
		if (ctx.expect(res.has_value(), "check --format json --bar0-root parses")) {
			if (auto const opts = core::alternative<tune_app::CheckOptions>(*res)) {
				ctx.expect_eq(opts->format, tune_app::OutputFormat::Json);
				ctx.expect_eq(opts->bar0_root.string(), "/tmp/bar0");
			} else {
				ctx.fail("returns CheckOptions");
			}
		}
	}
	{
		auto const args = std::array<std::string_view, 1>{"budget"};
		auto const res = tune_app::parse_cli(args);
		if (ctx.expect(res.has_value(), "budget default parses")) {
			if (auto const opts = core::alternative<tune_app::BudgetOptions>(*res)) {
				ctx.expect_eq(opts->format, tune_app::OutputFormat::Text);
			} else {
				ctx.fail("returns BudgetOptions");
			}
		}
	}

	auto const bad_cases = std::array<std::vector<std::string_view>, 10>{{
	    {},
	    {"unknown"},
	    {"check", "--format"},
	    {"check", "--format", "yaml"},
	    {"check", "--format", "json", "--format", "text"},
	    {"check", "--bar0-root", ""},
	    {"check", "--unknown"},
	    {"budget", "--format", "xml"},
	    {"budget", "--bar0-root", "/tmp"},
	    {"budget", "--format"},
	}};
	for (auto const& bad : bad_cases) {
		auto const res = tune_app::parse_cli(bad);
		if (ctx.expect(!res.has_value(), "invalid hadal-tune CLI rejected")) {
			ctx.expect_eq(res.error().failure, tune_app::Failure::InvalidArguments);
		}
	}
}

auto hadal_tune_bar0_parser_and_sysfs_probe(t::Context& ctx) -> void {
	// Exhaustive verification over the full GA102 UQ7.5 [0, 127] C sensor range.
	for (auto celsius = tune_app::gddr6x_sensor_min_c; celsius <= tune_app::gddr6x_sensor_max_c; ++celsius) {
		auto const parsed = tune_app::parse_bar0_temp_c(std::format("  {}\n", celsius));
		if (!ctx.expect(parsed.has_value(), "valid sensor temperature parses")) {
			return;
		}
		ctx.expect_eq(parsed->celsius, celsius);
		auto const expected_state = celsius >= 110 ? tune_app::ThermalState::Critical
		                                           : (celsius >= 95 ? tune_app::ThermalState::Warning : tune_app::ThermalState::Normal);
		ctx.expect_eq(parsed->state, expected_state);
	}

	// Out-of-range and malformed payloads fail closed.
	for (auto const* text : {"-1", "128", "250"}) {
		auto const res = tune_app::parse_bar0_temp_c(text);
		if (ctx.expect(!res.has_value(), "out-of-range temperature refused")) {
			ctx.expect_eq(res.error().failure, tune_app::Failure::Bar0OutOfRange);
		}
	}
	for (auto const* text : {"", "   \n", "abc", "72C", "72 73", "72.5", "+72"}) {
		auto const res = tune_app::parse_bar0_temp_c(text);
		if (ctx.expect(!res.has_value(), "malformed temperature refused")) {
			ctx.expect_eq(res.error().failure, tune_app::Failure::Bar0Malformed);
		}
	}

	// Filesystem sysfs probes: normal, 95 C warning, 110 C fail-closed ceiling, missing, malformed.
	auto const base = scratch_dir("bar0_probe");
	{
		auto const root = base / "normal";
		ctx.expect(write_text_file(root / "gpu0" / "gddr6x_temp_c", "74\n"), "write gpu0 normal");
		ctx.expect(write_text_file(root / "gpu1" / "gddr6x_temp_c", "78\n"), "write gpu1 normal");
		auto const report = tune_app::probe_bar0(root);
		ctx.expect_eq(report.status, tune_app::CheckStatus::Pass);
		ctx.expect(report.gpus[0].outcome.has_value() && report.gpus[0].outcome->celsius == 74, "gpu0 = 74 C");
		ctx.expect(report.gpus[1].outcome.has_value() && report.gpus[1].outcome->celsius == 78, "gpu1 = 78 C");
	}
	{
		auto const root = base / "warning95";
		ctx.expect(write_text_file(root / "gpu0" / "gddr6x_temp_c", "80\n"), "write gpu0 80 C");
		ctx.expect(write_text_file(root / "gpu1" / "gddr6x_temp_c", "95\n"), "write gpu1 95 C warning");
		auto const report = tune_app::probe_bar0(root);
		ctx.expect_eq(report.status, tune_app::CheckStatus::Warn);
		ctx.expect(report.gpus[1].outcome.has_value() && report.gpus[1].outcome->state == tune_app::ThermalState::Warning,
		           "95 C triggers warning");
	}
	{
		auto const root = base / "critical110";
		ctx.expect(write_text_file(root / "gpu0" / "gddr6x_temp_c", "82\n"), "write gpu0 82 C");
		ctx.expect(write_text_file(root / "gpu1" / "gddr6x_temp_c", "110\n"), "write gpu1 110 C critical");
		auto const report = tune_app::probe_bar0(root);
		ctx.expect_eq(report.status, tune_app::CheckStatus::Fail);
		ctx.expect(report.gpus[1].outcome.has_value() && report.gpus[1].outcome->state == tune_app::ThermalState::Critical,
		           "110 C triggers fail-closed critical");
	}
	{
		auto const root = base / "missing_gpu1";
		ctx.expect(write_text_file(root / "gpu0" / "gddr6x_temp_c", "70\n"), "write gpu0 only");
		auto const report = tune_app::probe_bar0(root);
		ctx.expect_eq(report.status, tune_app::CheckStatus::Fail);
		ctx.expect(!report.gpus[1].outcome.has_value() && report.gpus[1].outcome.error().failure == tune_app::Failure::Bar0NotFound,
		           "missing gpu1 fails closed with Bar0NotFound");
	}
	{
		auto const root = base / "malformed";
		ctx.expect(write_text_file(root / "gpu0" / "gddr6x_temp_c", "not-a-temp\n"), "write malformed gpu0");
		ctx.expect(write_text_file(root / "gpu1" / "gddr6x_temp_c", "70\n"), "write valid gpu1");
		auto const report = tune_app::probe_bar0(root);
		ctx.expect_eq(report.status, tune_app::CheckStatus::Fail);
		ctx.expect(!report.gpus[0].outcome.has_value() && report.gpus[0].outcome.error().failure == tune_app::Failure::Bar0Malformed,
		           "malformed gpu0 fails closed with Bar0Malformed");
	}
}

auto hadal_tune_budget_matches_engine_model_and_json_parses(t::Context& ctx) -> void {
	auto const& b = tune_app::compiled_budget;
	ctx.expect_eq(b.cards, model::cards);
	ctx.expect_eq(b.sms_per_card, model::sm86_sms);
	ctx.expect_eq(b.card_memory_bytes, model::card_memory_bytes);
	ctx.expect_eq(b.vmm_granularity_bytes, model::allocation_granularity);
	ctx.expect_eq(b.slots, model::slots);
	ctx.expect_eq(b.max_positions, model::max_positions);
	ctx.expect_eq(b.workspace_bytes, model::workspace_bytes);
	ctx.expect_eq(b.workspace_bytes, model::allocated(model::Count{442} * 1024 * 1024));
	ctx.expect_eq(b.driver_reserve_bytes, model::driver_reserve_bytes);
	ctx.expect_eq(b.ple_host_bytes_bf16, model::ple_host_bytes_bf16);
	ctx.expect_eq(b.ple_host_bytes_fp8, model::ple_host_bytes_fp8);
	ctx.expect_eq(b.embed_host_bytes, model::embed_host_bytes);
	ctx.expect_eq(b.min_1gib_hugepages_bf16, std::size_t{43});
	ctx.expect_eq(b.min_1gib_hugepages_fp8, std::size_t{23});

	ctx.expect_eq(b.profiles[0].vram.fixed_total, model::tier_a_budget.fixed_total);
	ctx.expect_eq(b.profiles[0].vram.max_kv_tokens, model::tier_a_budget.max_kv_tokens);
	ctx.expect_eq(b.profiles[0].context_1m, tune_app::ContextVerdict::Fits1M);
	ctx.expect_eq(b.profiles[1].vram.fixed_total, model::tier_a_bf16_dense_budget.fixed_total);
	ctx.expect_eq(b.profiles[2].vram.fixed_total, model::tier_b_fp8_kv_budget.fixed_total);
	ctx.expect_eq(b.profiles[3].vram.fixed_total, model::tier_b_no_mtp_budget.fixed_total);
	ctx.expect_eq(b.profiles[3].context_1m, tune_app::ContextVerdict::Fits1M);
	ctx.expect_eq(b.profiles[4].vram.fixed_total, model::tier_b_bf16_kv_budget.fixed_total);
	ctx.expect_eq(b.profiles[4].context_1m, tune_app::ContextVerdict::Below1M);

	auto const text = tune_app::format_budget_text(b);
	ctx.expect(text.find("442.00 MiB") != std::string::npos, "budget text reports 442 MiB workspace");
	ctx.expect(text.find("floor=43 x 1 GiB") != std::string::npos, "budget text reports 43 BF16 hugepages");
	ctx.expect(text.find("floor=23 x 1 GiB") != std::string::npos, "budget text reports 23 FP8 hugepages");

	auto const json_text = tune_app::format_budget_json(b);
	auto reader = json::Reader<report_json_bounds>::make();
	if (ctx.expect(reader.has_value(), "json::Reader constructed")) {
		ctx.expect(json::check_text(*reader, json_text).has_value(), "budget JSON passes strict RFC 8259 check");
	}
}

auto hadal_tune_check_topology_hugepages_bar0_and_json_report(t::Context& ctx) -> void {
	auto const base = scratch_dir("tune_check");
	auto const bar0_ok = base / "bar0_ok";
	ctx.expect(write_text_file(bar0_ok / "gpu0" / "gddr6x_temp_c", "68\n"), "write gpu0 temp");
	ctx.expect(write_text_file(bar0_ok / "gpu1" / "gddr6x_temp_c", "71\n"), "write gpu1 temp");

	auto const hp_bf16 = base / "hp_48";
	ctx.expect(write_text_file(hp_bf16 / "nr_hugepages", "48\n"), "write 48 nr_hugepages");
	ctx.expect(write_text_file(hp_bf16 / "free_hugepages", "48\n"), "write 48 free_hugepages");

	auto reader = json::Reader<report_json_bounds>::make();
	if (!ctx.expect(reader.has_value(), "json::Reader constructed")) {
		return;
	}

	// 1. Healthy 2x RTX 3090 NVLink4 + 48 x 1 GiB hugepages + clean BAR0 temps -> overall PASS.
	{
		auto const fake = dd::Fake{dd::Machine{}};
		auto const report = tune_app::run_check_with(fake.driver(), bar0_ok, hp_bf16);
		ctx.expect_eq(report.overall, tune_app::CheckStatus::Pass);
		ctx.expect_eq(report.driver_check.status, tune_app::CheckStatus::Pass);
		ctx.expect_eq(report.driver_check.peer_topology, tune_app::PeerTopology::Nvlink4Ready);
		ctx.expect_eq(report.driver_check.cards.size(), std::size_t{2});
		ctx.expect_eq(report.hugepage_check.status, tune_app::CheckStatus::Pass);
		ctx.expect_eq(report.bar0_check.status, tune_app::CheckStatus::Pass);
		ctx.expect(fake.nothing_live(), "no leaked driver/NVML handles");

		auto const json_text = tune_app::format_check_json(report);
		ctx.expect(json::check_text(*reader, json_text).has_value(), "healthy check JSON passes strict check");
		ctx.expect(json_text.find(R"("overall":"pass")") != std::string::npos, "JSON records overall pass");
		ctx.expect(tune_app::format_check_text(report).find("Overall Status: pass") != std::string::npos, "text renders pass");
	}

	// 2. Broken NVLink link -> peer_topology degraded, driver check fails.
	{
		auto machine = dd::Machine{};
		machine.cards[0].links[0] = dd::LinkModel::Down;
		auto const fake = dd::Fake{std::move(machine)};
		auto const report = tune_app::run_check_with(fake.driver(), bar0_ok, hp_bf16);
		ctx.expect_eq(report.overall, tune_app::CheckStatus::Fail);
		ctx.expect_eq(report.driver_check.status, tune_app::CheckStatus::Fail);
		ctx.expect_eq(report.driver_check.peer_topology, tune_app::PeerTopology::Degraded);
		ctx.expect(fake.nothing_live(), "no leaked handles on degraded NVLink");
	}

	// 3. Single GPU machine -> card count mismatch fails closed.
	{
		auto machine = dd::Machine{};
		machine.cards.pop_back();
		auto const fake = dd::Fake{std::move(machine)};
		auto const report = tune_app::run_check_with(fake.driver(), bar0_ok, hp_bf16);
		ctx.expect_eq(report.driver_check.status, tune_app::CheckStatus::Fail);
		ctx.expect(report.driver_check.summary.find("expected 2 GPUs") != std::string::npos, "reports card count mismatch");
	}

	// 3b. Under-sized VRAM card (16 GiB) -> fails closed against 24 GiB usable VRAM floor.
	{
		auto machine = dd::Machine{};
		machine.cards[1].memory_bytes = std::uint64_t{16} * 1024 * 1024 * 1024;
		auto const fake = dd::Fake{std::move(machine)};
		auto const report = tune_app::run_check_with(fake.driver(), bar0_ok, hp_bf16);
		ctx.expect_eq(report.driver_check.status, tune_app::CheckStatus::Fail);
		ctx.expect(report.driver_check.summary.find("usable VRAM") != std::string::npos, "reports insufficient VRAM");
	}

	// 4. macOS / DriverUnavailable graceful structured failure + FP8-only hugepage warning (24 pages).
	{
		auto const hp_24 = base / "hp_24";
		ctx.expect(write_text_file(hp_24 / "nr_hugepages", "24\n"), "write 24 nr_hugepages");
		ctx.expect(write_text_file(hp_24 / "free_hugepages", "24\n"), "write 24 free_hugepages");

		auto const unavailable = core::Result<driver::Driver, driver::DeviceError>{std::unexpected(driver::DeviceError{
		    .reason =
		        driver::DriverUnavailable{
		            .library = driver::Library::Cuda,
		            .stage = driver::LoadStage::Open,
		            .name = "libcuda.so.1",
		        },
		})};
		auto const report = tune_app::run_check_with(unavailable, base / "missing_bar0", hp_24);
		ctx.expect_eq(report.overall, tune_app::CheckStatus::Fail);
		ctx.expect_eq(report.driver_check.presence, tune_app::DriverPresence::Unavailable);
		ctx.expect_eq(report.hugepage_check.status, tune_app::CheckStatus::Warn);
		ctx.expect_eq(report.bar0_check.status, tune_app::CheckStatus::Fail);

		auto const json_text = tune_app::format_check_json(report);
		ctx.expect(json::check_text(*reader, json_text).has_value(), "failure check JSON passes strict check");
		ctx.expect(json_text.find(R"("presence":"driver_unavailable")") != std::string::npos, "JSON reports driver_unavailable");
	}
}

auto hadal_tune_error_retry_classification(t::Context& ctx) -> void {
	for (auto const f : {
	         tune_app::Failure::InvalidArguments,
	         tune_app::Failure::Bar0NotFound,
	         tune_app::Failure::Bar0ReadFailed,
	         tune_app::Failure::Bar0Malformed,
	         tune_app::Failure::Bar0OutOfRange,
	     }) {
		ctx.expect_eq(tune_app::Error{.failure = f, .detail = {}}.retry(), core::Retry::Permanent);
	}
	ctx.expect_eq(tune_app::Error{.failure = tune_app::Failure::Bar0ReadTransient, .detail = {}}.retry(), core::Retry::Transient);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "apps",
	              {
	                  t::test("hadal_bake_cli_valid_and_fail_closed", hadal_bake_cli_valid_and_fail_closed),
	                  t::test("hadal_bake_plan_all_tier_kv_draft_combinations", hadal_bake_plan_all_tier_kv_draft_combinations),
	                  t::test("hadal_bake_verify_synthetic_qw4i_and_refusals", hadal_bake_verify_synthetic_qw4i_and_refusals),
	                  t::test("hadal_bake_verify_full_qwen4_inventory_gate", hadal_bake_verify_full_qwen4_inventory_gate),
	                  t::test("hadal_bake_error_retry_classification", hadal_bake_error_retry_classification),
	                  t::test("hadal_tune_cli_valid_and_fail_closed", hadal_tune_cli_valid_and_fail_closed),
	                  t::test("hadal_tune_bar0_parser_and_sysfs_probe", hadal_tune_bar0_parser_and_sysfs_probe),
	                  t::test("hadal_tune_budget_matches_engine_model_and_json_parses",
	                          hadal_tune_budget_matches_engine_model_and_json_parses),
	                  t::test("hadal_tune_check_topology_hugepages_bar0_and_json_report",
	                          hadal_tune_check_topology_hugepages_bar0_and_json_report),
	                  t::test("hadal_tune_error_retry_classification", hadal_tune_error_retry_classification),
	              });
}
