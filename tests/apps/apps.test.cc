// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake;
import engine.bake_app;
import engine.cli;
import engine.core;
import engine.driver;
import engine.driver_double;
import engine.hugepage;
import engine.json;
import engine.model;
import engine.kv;
import engine.sha256;
import engine.testing;
import engine.tune_app;

namespace {

namespace bake = engine::bake;
namespace bake_app = engine::bake_app;
namespace cli = engine::cli;
namespace core = engine::core;
namespace dd = engine::driver_double;
namespace driver = engine::driver;
namespace json = engine::json;
namespace model = engine::model;
namespace t = engine::testing;
namespace tune_app = engine::tune_app;

inline constexpr json::Bounds report_json_bounds{.document_bytes = 65'536, .depth = 8, .string_bytes = 4096, .members = 128, .number_chars = 32};
static_assert(json::Enforceable<report_json_bounds>);

[[nodiscard]] auto scratch_dir(std::string_view name) -> std::filesystem::path {
	auto const dir = std::filesystem::current_path() / "apps.scratch" / name;
	auto ec = std::error_code{};
	std::ignore = std::filesystem::remove_all(dir, ec);
	std::ignore = std::filesystem::create_directories(dir, ec);
	return dir;
}

[[nodiscard]] auto write_raw(std::filesystem::path const& path, std::span<std::byte const> bytes) -> bool {
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."}, ec);
	return !ec && cli::write_all_bytes(path, bytes).has_value();
}

[[nodiscard]] auto write_text(std::filesystem::path const& path, std::string_view text) -> bool {
	return write_raw(path, std::as_bytes(std::span{text}));
}

[[nodiscard]] auto make_mini_safetensors(std::string_view header_json, std::size_t payload_bytes) -> std::vector<std::byte> {
	auto bytes = std::vector<std::byte>{};
	bytes.reserve(8 + header_json.size() + payload_bytes);
	core::append_le<std::uint64_t>(bytes, core::narrow<std::uint64_t>(header_json.size()));
	for (auto const ch : header_json) { bytes.push_back(std::bit_cast<std::byte>(ch)); }
	bytes.resize(bytes.size() + payload_bytes, std::byte{0});
	return bytes;
}

auto hadal_bake_cli_valid_and_fail_closed(t::Context& ctx) -> void {
	auto const h = bake_app::parse_cli(std::array<std::string_view, 1>{"--help"});
	ctx.expect(h.has_value() && std::holds_alternative<bake_app::HelpRequested>(*h) && bake_app::format_help().contains("hadal-bake"), "help");
	auto const v = bake_app::parse_cli(std::array<std::string_view, 1>{"--version"});
	ctx.expect(v.has_value() && std::holds_alternative<bake_app::VersionRequested>(*v) && bake_app::format_version().contains("hadal-bake"), "version");

	auto const plan_explicit = bake_app::parse_cli(std::array<std::string_view, 13>{
	    "plan", "--tier", "b", "--dense", "bf16", "--kv", "fp8", "--ple", "bf16", "--mtp", "included", "--dflash2", "omitted"});
	if (ctx.expect(plan_explicit.has_value(), "plan explicit parses")) {
		if (auto const o = core::alternative<bake_app::PlanOptions>(*plan_explicit)) {
			ctx.expect_eq(o->tier, model::WeightTier::TierB_OfficialFp8);
			ctx.expect_eq(o->dense, model::DenseFormat::Bf16);
			ctx.expect_eq(o->kv, model::KvFormat::Fp8E4m3);
			ctx.expect_eq(o->ple, bake::PleFormat::Bf16);
			ctx.expect_eq(o->drafts, bake::DraftInclusion::WithMtp);
		} else { ctx.fail("PlanOptions"); }
	}
	if (auto const p = bake_app::parse_cli(std::array<std::string_view, 3>{"plan", "--mtp", "omitted"}); ctx.expect(p.has_value(), "plan --mtp omitted")) {
		if (auto const o = core::alternative<bake_app::PlanOptions>(*p)) {
			ctx.expect(o->drafts == bake::DraftInclusion::CoreOnly, "dflash2 defaults omitted");
		}
	}

	// Verify `--ple` wiring on `bake`: default FP8, explicit `--ple bf16` without `--ple-from`, `--ple-from` default BF16, and explicit override.
	struct BakePleCase { std::vector<std::string_view> args; bake::PleFormat ple; std::optional<std::string_view> ple_from; };
	auto const ple_cases = std::array<BakePleCase, 4>{{
	    {.args = {"bake", "--input", "/hf/qwen4", "--output", "/out/m.qw4i"}, .ple = bake::PleFormat::Fp8E4m3, .ple_from = std::nullopt},
	    {.args = {"bake", "--input", "/hf/qwen4", "--output", "/out/m.qw4i", "--ple", "bf16"}, .ple = bake::PleFormat::Bf16, .ple_from = std::nullopt},
	    {.args = {"bake", "--input", "/hf/qwen4", "--dflash2-dir", "/hf/df2", "--ple-from", "/hf/bf16", "--output", "/out/model.qw4i", "--tier", "a", "--card", "0", "--threads", "4"},
	     .ple = bake::PleFormat::Bf16, .ple_from = "/hf/bf16"},
	    {.args = {"bake", "--input", "/hf/qwen4", "--ple-from", "/hf/fp8", "--ple", "fp8", "--output", "/out/m.qw4i"}, .ple = bake::PleFormat::Fp8E4m3, .ple_from = "/hf/fp8"},
	}};
	for (auto const& c : ple_cases) {
		auto const res = bake_app::parse_cli(c.args);
		if (ctx.expect(res.has_value(), "valid bake CLI parses")) {
			if (auto const o = core::alternative<bake_app::BakeOptions>(*res)) {
				ctx.expect_eq(o->profile.ple, c.ple);
				ctx.expect_eq(o->ple_from_dir.has_value(), c.ple_from.has_value());
				if (o->ple_from_dir && c.ple_from) { ctx.expect_eq(o->ple_from_dir->string(), *c.ple_from); }
			} else { ctx.fail("BakeOptions"); }
		}
	}
	if (auto const full = bake_app::parse_cli(ple_cases[2].args); full) {
		if (auto const o = core::alternative<bake_app::BakeOptions>(*full)) {
			ctx.expect(o->input_dir == "/hf/qwen4" && o->dflash2_dir == "/hf/df2" && o->output_path == "/out/model.qw4i" &&
			               o->cards == bake_app::CardSelection::Zero && o->threads == std::size_t{4},
			           "full bake options captured");
		}
	}
	if (auto const ver = bake_app::parse_cli(std::array<std::string_view, 5>{"verify", "--image", "/out/model.qw4i", "--inventory", "manifest-only"});
	    ctx.expect(ver.has_value(), "verify parses")) {
		if (auto const o = core::alternative<bake_app::VerifyOptions>(*ver)) {
			ctx.expect(o->image_path == "/out/model.qw4i" && o->inventory == bake_app::InventoryCheck::ManifestOnly, "verify options");
		}
	}

	auto const bad_cases = std::array<std::vector<std::string_view>, 18>{{
	    {}, {"unknown-cmd"}, {"plan", "--bogus"}, {"plan", "--tier", "c"}, {"plan", "--kv", "int4"}, {"plan", "--ple", "int8"},
	    {"plan", "--tier", "a", "--tier", "b"}, {"plan", "--mtp", "omitted", "--dflash2", "included"}, {"plan", "--tier"},
	    {"bake", "--input", "/hf"}, {"bake", "--output", "/out.qw4i"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--ple", "int8"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--ple", "bf16", "--ple", "fp8"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--dflash2-dir", "/df2", "--dflash2", "omitted"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--threads", "0"},
	    {"bake", "--input", "/hf", "--output", "/out.qw4i", "--threads", "9999"},
	    {"verify"}, {"verify", "--image", "/out.qw4i", "--inventory", "bogus"},
	}};
	for (auto const& bad : bad_cases) {
		auto const res = bake_app::parse_cli(bad);
		ctx.expect(!res.has_value() && res.error().failure == bake_app::Failure::InvalidArguments, "invalid hadal-bake CLI rejected");
	}
}

auto hadal_bake_plan_all_tier_kv_draft_combinations(t::Context& ctx) -> void {
	auto count = std::size_t{0};
	for (auto const tier : {model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8}) {
		for (auto const kv : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
			if (tier == model::WeightTier::TierA_NvFp4 && kv == model::KvFormat::Fp8E4m3) { continue; }
			for (auto const drafts : {bake::DraftInclusion::CoreOnly, bake::DraftInclusion::WithMtp, bake::DraftInclusion::WithMtpAndDflash2}) {
				auto const ple = tier == model::WeightTier::TierA_NvFp4 ? bake::PleFormat::Bf16 : bake::PleFormat::Fp8E4m3;
				auto const r = bake_app::build_plan({.tier = tier, .dense = model::DenseFormat::Int8PerChan, .kv = kv, .ple = ple, .drafts = drafts});
				if (!ctx.expect(r.has_value(), "build_plan succeeds")) { return; }
				ctx.expect_eq(r->options.drafts, drafts);
				ctx.expect_eq(r->checkpoint_tensors, bake::expected_tensor_count(tier, ple, drafts));
				auto const want_host = std::size_t{1} + model::ple_shard_count + (ple == bake::PleFormat::Fp8E4m3 ? 1U : 0U) +
				                       (drafts == bake::DraftInclusion::WithMtpAndDflash2 ? 1U : 0U);
				ctx.expect(r->host_pinned_tensors == want_host && r->metadata_tensors == 3 &&
				               r->card_source_tensors == r->checkpoint_tensors - r->host_pinned_tensors - 3 &&
				               r->replicated_tensors + r->split_rows_tensors + r->split_cols_tensors + r->split_gdn_qkv_tensors == r->card_source_tensors &&
				               r->vram.workspace == model::workspace_bytes && r->embed_host_bytes == model::embed_host_bytes,
				           "inventory and static budgets match");
				if (tier == model::WeightTier::TierA_NvFp4) {
					ctx.expect(r->options.ple == bake::PleFormat::Bf16 && r->ple_host_bytes == model::ple_host_bytes_bf16 &&
					               r->context_fit == bake_app::ContextFit::Fits1M &&
					               r->vram.max_kv_tokens >= model::max_positions && r->vram.headroom_at_1m >= (std::size_t{1} << 30U),
					           "tier A fits 1M with BF16 PLE");
				} else {
					ctx.expect(r->options.ple == bake::PleFormat::Fp8E4m3 && r->ple_host_bytes == model::ple_host_bytes_fp8,
					           "tier B FP8 PLE sizing");
					if (kv == model::KvFormat::Fp8E4m3 && drafts == bake::DraftInclusion::CoreOnly) {
						ctx.expect(r->context_fit == bake_app::ContextFit::Fits1M && r->vram.max_kv_tokens >= model::max_positions, "tier B no-MTP fits 1M");
					} else if (kv == model::KvFormat::Bf16) {
						ctx.expect(r->context_fit == bake_app::ContextFit::Below1M && r->vram.max_kv_tokens >= 480'000, "tier B BF16 KV below 1M");
					}
				}
				auto const txt = bake_app::format_plan_report(*r);
				ctx.expect(txt.contains("hadal-bake TP2 Shard & Memory Plan") && txt.contains(cli::format_mib(r->vram.workspace)), "plan renders");
				++count;
			}
		}
	}
	ctx.expect_eq(count, std::size_t{9});
}

auto hadal_bake_verify_synthetic_qw4i_and_refusals(t::Context& ctx) -> void {
	auto const dir = scratch_dir("qw4i_verify");
	auto rng = t::generator(0x5157'3449);
	auto payloads = std::vector<bake::NamedPayload>{};
	for (auto i = std::size_t{0}; i < 4; ++i) {
		auto bytes = std::vector<std::byte>(32 + (i * 65));
		for (auto& b : bytes) { b = static_cast<std::byte>(rng() & 0xffU); }
		payloads.push_back({.name = std::format("model.layers.{}.attn_hc.norm.weight", i), .kind = bake::TensorKind::Bf16Raw,
		                    .rows = 4, .cols = 2048, .payload = std::move(bytes)});
	}
	auto const oracle = bake::encode_image(model::WeightTier::TierA_NvFp4, model::DenseFormat::Int8PerChan, model::KvFormat::Bf16,
	                                       bake::PleFormat::Bf16, bake::Card::Zero, payloads);
	auto const valid_path = dir / "valid.card0.qw4i";
	auto const written = bake_app::write_qw4i_file(valid_path, {.tier = model::WeightTier::TierA_NvFp4, .dense = model::DenseFormat::Int8PerChan,
	                                     .kv = model::KvFormat::Bf16, .ple = bake::PleFormat::Bf16, .drafts = bake::DraftInclusion::CoreOnly}, bake::Card::Zero, payloads);
	ctx.expect(!written && written.error().failure == bake_app::Failure::InventoryMismatch, "baker refuses synthetic card");
	if (!ctx.expect(oracle && write_raw(valid_path, *oracle), "write a standalone manifest fixture")) { return; }

	auto const ok = bake_app::verify_image({.image_path = valid_path, .inventory = bake_app::InventoryCheck::ManifestOnly});
	if (ctx.expect(ok.has_value(), "verify passes on valid synthetic QW4I")) {
		ctx.expect(ok->header.card == bake::Card::Zero && ok->header.tier == model::WeightTier::TierA_NvFp4 &&
		               ok->header.ple_format == bake::PleFormat::Bf16 && ok->verified_entries == payloads.size() &&
		               ok->header.content_digest == bake::decode_image_manifest(*oracle)->header.content_digest,
		           "verified header matches");
		auto const rep = bake_app::format_verify_report(*ok);
		ctx.expect(rep.contains("VERIFIED QW4I:") && rep.contains("bf16 / bf16"), "verify report renders");
	}

	auto tampered = *oracle;
	tampered.back() ^= std::byte{0x80};
	auto bad_magic = *oracle;
	bad_magic.at(0) = std::byte{'Z'};
	auto const truncated = std::vector<std::byte>(oracle->begin(), oracle->begin() + 24);
	struct Corrupt { std::string_view name; std::span<std::byte const> data; std::string_view needle; };
	for (auto const& c : std::array<Corrupt, 3>{{{.name = "tampered.qw4i", .data = tampered, .needle = "SHA-256"},
	                                             {.name = "bad_magic.qw4i", .data = bad_magic, .needle = "magic"},
	                                             {.name = "truncated.qw4i", .data = truncated, .needle = "truncated"}}}) {
		auto const p = dir / c.name;
		ctx.expect(write_raw(p, c.data), "write corrupt");
		auto const res = bake_app::verify_image({.image_path = p, .inventory = bake_app::InventoryCheck::ManifestOnly});
		ctx.expect(!res.has_value() && res.error().failure == bake_app::Failure::BakeFailed && res.error().detail.contains(c.needle),
		           "corrupt QW4I refused");
	}
	auto const missing = bake_app::verify_image({.image_path = dir / "absent.qw4i", .inventory = bake_app::InventoryCheck::ManifestOnly});
	ctx.expect(!missing.has_value() && missing.error().failure == bake_app::Failure::FileReadFailed, "missing QW4I refused");
}

auto hadal_bake_verify_full_qwen4_inventory_gate(t::Context& ctx) -> void {
	auto const dir = scratch_dir("qw4i_inventory");
	// A complete logical directory exercises all production dimensions without allocating checkpoint payloads.
	for (auto const card : {bake::Card::Zero, bake::Card::Host}) {
		for (auto const ple : {bake::PleFormat::Fp8E4m3, bake::PleFormat::Bf16}) {
			auto constexpr tier = model::WeightTier::TierB_OfficialFp8;
			auto constexpr dense = model::DenseFormat::Bf16;
			auto constexpr drafts = bake::DraftInclusion::CoreOnly;
			auto const host = card == bake::Card::Host;
			auto const inventory = host ? bake::expected_baked_host_entries(ple, drafts)
			                            : bake::expected_baked_card_entries(tier, dense, drafts);
			auto manifest = bake::ImageManifest{};
			auto& h = manifest.header;
			h.tier = tier;
			h.dense_format = dense;
			h.card = card;
			h.kv_format = model::KvFormat::Fp8E4m3;
			h.ple_format = ple;
			auto cursor = std::uint64_t{0};
			for (auto const& e : inventory) {
				auto const cols = e.kind == bake::TensorKind::LmHeadMeta ? 0U : core::narrow<std::uint32_t>(e.cols);
				manifest.entries.push_back({.name_hash = e.name_hash, .offset = cursor, .bytes = e.bytes, .kind = e.kind,
				                            .rows = core::narrow<std::uint32_t>(e.rows), .cols = cols});
				cursor += (e.bytes + bake::tensor_alignment - 1) / bake::tensor_alignment * bake::tensor_alignment;
			}
			auto const path = dir / "full.qw4i";
			ctx.expect(bake_app::check_inventory(path, manifest, drafts).has_value(), "complete production inventory fits");
			if (host) {
				h.ple_format = ple == bake::PleFormat::Bf16 ? bake::PleFormat::Fp8E4m3 : bake::PleFormat::Bf16;
				ctx.expect(!bake_app::check_inventory(path, manifest, drafts), "wrong PLE precision rejected");
				h.ple_format = ple;
			} else {
				ctx.expect(!bake_app::check_inventory(path, manifest, bake::DraftInclusion::WithMtp), "absent MTP refused");
			}
			manifest.entries.back().bytes += 1;
			ctx.expect(!bake_app::check_inventory(path, manifest, drafts), "wrong payload size refused");
			manifest.entries.pop_back();
			ctx.expect(!bake_app::check_inventory(path, manifest, drafts), "incomplete directory refused");
		}
	}
}

auto hadal_bake_run_fail_closed_cases(t::Context& ctx) -> void {
	auto const base = scratch_dir("bake_run_fail_closed");
	auto const opts = [&](std::filesystem::path in, bake::PleFormat ple) -> bake_app::BakeOptions {
		return {.input_dir = std::move(in), .dflash2_dir = std::nullopt, .ple_from_dir = std::nullopt, .output_path = base / "out.qw4i",
		        .profile = {.tier = model::WeightTier::TierA_NvFp4, .dense = model::DenseFormat::Int8PerChan,
		                    .kv = model::KvFormat::Bf16, .ple = ple, .drafts = bake::DraftInclusion::WithMtp},
		        .cards = bake_app::CardSelection::Both, .threads = std::size_t{2}};
	};
	auto const empty_dir = base / "empty";
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(empty_dir, ec);
	auto const corrupt_dir = base / "corrupt";
	ctx.expect(write_text(corrupt_dir / "model-00001-of-00001.safetensors", "not-a-safetensors-header"), "write corrupt");
	auto const inc_dir = base / "incomplete";
	constexpr auto embed_hdr = std::string_view{R"({"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})"};
	ctx.expect(write_raw(inc_dir / "model-00001-of-00001.safetensors", make_mini_safetensors(embed_hdr, 8)), "write mini shard");

	for (auto const& [dir, want] : std::array<std::pair<std::filesystem::path, bake_app::Failure>, 4>{{
	         {base / "absent", bake_app::Failure::InputDirectoryMissing},
	         {empty_dir, bake_app::Failure::NoSafetensorsFound},
	         {corrupt_dir, bake_app::Failure::SafetensorsInvalid},
	         {inc_dir, bake_app::Failure::BakeFailed},
	     }}) {
		auto const r = bake_app::run_bake(opts(dir, bake::PleFormat::Fp8E4m3));
		ctx.expect(!r.has_value() && r.error().failure == want, "fail-closed bake refusal");
	}
	auto df2_o = opts(inc_dir, bake::PleFormat::Fp8E4m3);
	df2_o.profile.drafts = bake::DraftInclusion::WithMtpAndDflash2;
	df2_o.dflash2_dir = base / "missing_df2";
	auto const df2 = bake_app::run_bake(df2_o);
	ctx.expect(!df2.has_value() && df2.error().failure == bake_app::Failure::InputDirectoryMissing, "missing dflash2 dir");

	auto ple_o = opts(inc_dir, bake::PleFormat::Bf16);
	ple_o.ple_from_dir = base / "missing_ple";
	auto const ple = bake_app::run_bake(ple_o);
	ctx.expect(!ple.has_value() && ple.error().failure == bake_app::Failure::InputDirectoryMissing, "missing ple-from dir");

	// Confirm `run_bake` threads `options.ple` into `plan_shards`: `weight_scale` is only valid in the FP8 PLE inventory, not BF16.
	auto const ple_dir = base / "ple_probe";
	constexpr auto scale_hdr = std::string_view{
	    R"({"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})"};
	ctx.expect(write_raw(ple_dir / "model-00001-of-00001.safetensors", make_mini_safetensors(scale_hdr, 4)), "write ple scale shard");
	auto const fp8_r = bake_app::run_bake(opts(ple_dir, bake::PleFormat::Fp8E4m3));
	auto const bf16_r = bake_app::run_bake(opts(ple_dir, bake::PleFormat::Bf16));
	ctx.expect(!fp8_r.has_value() && fp8_r.error().detail.contains("missing required"), "FP8 PLE accepts weight_scale");
	ctx.expect(!bf16_r.has_value() && bf16_r.error().detail.contains("unknown non-visual tensor"), "BF16 PLE rejects FP8 weight_scale");
}

auto hadal_bake_error_retry_classification(t::Context& ctx) -> void {
	for (auto const f : {bake_app::Failure::InvalidArguments, bake_app::Failure::InputDirectoryMissing, bake_app::Failure::NoSafetensorsFound,
	                     bake_app::Failure::FileReadFailed, bake_app::Failure::SafetensorsInvalid, bake_app::Failure::BakeFailed,
	                     bake_app::Failure::OutputDirectoryFailed, bake_app::Failure::FileWriteFailed, bake_app::Failure::InventoryMismatch}) {
		ctx.expect_eq(bake_app::Error{.failure = f, .detail = {}}.retry(), core::Retry::Permanent);
	}
	for (auto const f : {bake_app::Failure::FileReadTransient, bake_app::Failure::FileWriteTransient}) {
		ctx.expect_eq(bake_app::Error{.failure = f, .detail = {}}.retry(), core::Retry::Transient);
	}
}

auto hadal_tune_cli_valid_and_fail_closed(t::Context& ctx) -> void {
	auto const h = tune_app::parse_cli(std::array<std::string_view, 1>{"--help"});
	ctx.expect(h.has_value() && std::holds_alternative<tune_app::HelpRequested>(*h) && tune_app::format_help().contains("hadal-tune"), "help");
	auto const v = tune_app::parse_cli(std::array<std::string_view, 1>{"--version"});
	ctx.expect(v.has_value() && std::holds_alternative<tune_app::VersionRequested>(*v) && tune_app::format_version().contains("hadal-tune"), "version");
	if (auto const chk = tune_app::parse_cli(std::array<std::string_view, 5>{"check", "--format", "json", "--bar0-root", "/tmp/bar0"});
	    ctx.expect(chk.has_value(), "check parses")) {
		if (auto const o = core::alternative<tune_app::CheckOptions>(*chk)) {
			ctx.expect(o->format == tune_app::OutputFormat::Json && o->bar0_root == "/tmp/bar0", "check options");
		}
	}
	if (auto const bdg = tune_app::parse_cli(std::array<std::string_view, 1>{"budget"}); ctx.expect(bdg.has_value(), "budget parses")) {
		if (auto const o = core::alternative<tune_app::BudgetOptions>(*bdg)) { ctx.expect_eq(o->format, tune_app::OutputFormat::Text); }
	}
	for (auto const& bad : std::array<std::vector<std::string_view>, 10>{{
	         {}, {"unknown"}, {"check", "--format"}, {"check", "--format", "yaml"}, {"check", "--format", "json", "--format", "text"},
	         {"check", "--bar0-root", ""}, {"check", "--unknown"}, {"budget", "--format", "xml"}, {"budget", "--bar0-root", "/tmp"}, {"budget", "--format"}}}) {
		auto const r = tune_app::parse_cli(bad);
		ctx.expect(!r.has_value() && r.error().failure == tune_app::Failure::InvalidArguments, "invalid hadal-tune CLI rejected");
	}
}

auto hadal_tune_bar0_parser_and_sysfs_probe(t::Context& ctx) -> void {
	for (auto c = tune_app::gddr6x_sensor_min_c; c <= tune_app::gddr6x_sensor_max_c; ++c) {
		auto const p = tune_app::parse_bar0_temp_c(std::format("  {}\n", c));
		if (!ctx.expect(p.has_value(), "valid temp parses")) { return; }
		ctx.expect(p->celsius == c &&
		               p->state == (c >= 110 ? tune_app::ThermalState::Critical : (c >= 95 ? tune_app::ThermalState::Warning : tune_app::ThermalState::Normal)),
		           "sensor temp classified");
	}
	for (auto const s : std::array<std::string_view, 3>{"-1", "128", "250"}) {
		auto const r = tune_app::parse_bar0_temp_c(s);
		ctx.expect(!r.has_value() && r.error().failure == tune_app::Failure::Bar0OutOfRange, "out-of-range refused");
	}
	for (auto const s : std::array<std::string_view, 7>{"", "   \n", "abc", "72C", "72 73", "72.5", "+72"}) {
		auto const r = tune_app::parse_bar0_temp_c(s);
		ctx.expect(!r.has_value() && r.error().failure == tune_app::Failure::Bar0Malformed, "malformed refused");
	}

	auto const base = scratch_dir("bar0_probe");
	struct Bar0Case { std::string_view name; std::optional<std::string_view> g0; std::optional<std::string_view> g1; tune_app::CheckStatus want; };
	for (auto const& c : std::array<Bar0Case, 6>{{
	         {.name = "normal", .g0 = "74\n", .g1 = "78\n", .want = tune_app::CheckStatus::Pass},
	         {.name = "whitespace", .g0 = "  81 \r\n", .g1 = "\t79\n", .want = tune_app::CheckStatus::Pass},
	         {.name = "warning95", .g0 = "80\n", .g1 = "95\n", .want = tune_app::CheckStatus::Warn},
	         {.name = "critical110", .g0 = "82\n", .g1 = "110\n", .want = tune_app::CheckStatus::Fail},
	         {.name = "missing_gpu1", .g0 = "70\n", .g1 = std::nullopt, .want = tune_app::CheckStatus::Fail},
	         {.name = "malformed", .g0 = "not-a-temp\n", .g1 = "70\n", .want = tune_app::CheckStatus::Fail}}}) {
		auto const root = base / c.name;
		if (c.g0) { ctx.expect(write_text(root / "gpu0" / "gddr6x_temp_c", *c.g0), "write gpu0"); }
		if (c.g1) { ctx.expect(write_text(root / "gpu1" / "gddr6x_temp_c", *c.g1), "write gpu1"); }
		auto const rep = tune_app::probe_bar0(root);
		ctx.expect_eq(rep.status, c.want);
		if (c.name == "missing_gpu1") { ctx.expect(!rep.gpus[1].outcome && rep.gpus[1].outcome.error().failure == tune_app::Failure::Bar0NotFound, "Bar0NotFound"); }
		if (c.name == "malformed") { ctx.expect(!rep.gpus[0].outcome && rep.gpus[0].outcome.error().failure == tune_app::Failure::Bar0Malformed, "Bar0Malformed"); }
	}
	for (auto const& [name, content] : std::array<std::pair<std::string_view, std::string>, 2>{{
	         {"oversized", std::string(tune_app::max_sysfs_attribute_bytes + 16, '7')}, {"empty", ""}}}) {
		auto const p = base / name / "gddr6x_temp_c";
		ctx.expect(write_text(p, content), "write boundary sysfs");
		auto const r = tune_app::read_bar0_temp_file(p);
		ctx.expect(!r.has_value() && r.error().failure == tune_app::Failure::Bar0ReadFailed, "boundary sysfs refused");
	}
}

auto hadal_tune_budget_matches_engine_model_and_json_parses(t::Context& ctx) -> void {
	auto const txt = tune_app::format_budget_text();
	auto const body = tune_app::format_budget_json();
	ctx.expect(txt.contains(std::format("{} x 1 GiB pages", engine::kv::host_snapshot_pages_1g)) &&
	           txt.contains(std::format("{} x 2 MiB pages", engine::kv::host_aux_pages_2m)), "serving reservations");
	for (auto const& budget : {model::tier_a_budget, model::tier_a_bf16_dense_budget, model::tier_b_fp8_kv_budget, model::tier_b_bf16_kv_budget}) {
		ctx.expect(body.contains(std::format(R"("fixed_total_bytes":{})", budget.fixed_total)), "budget matches model");
	}
	auto reader = json::Reader<report_json_bounds>::make();
	ctx.expect(reader.has_value() && json::check_text(*reader, body).has_value(), "budget JSON valid");
}

auto hadal_tune_check_topology_hugepages_bar0_and_json_report(t::Context& ctx) -> void {
	auto const base = scratch_dir("tune_check");
	auto const bar0_ok = base / "bar0_ok";
	ctx.expect(write_text(bar0_ok / "gpu0" / "gddr6x_temp_c", "68\n") && write_text(bar0_ok / "gpu1" / "gddr6x_temp_c", "71\n"), "bar0");

	auto const large = std::format("{}\n", engine::kv::host_snapshot_pages_1g);
	auto const small = std::format(" {} \n", engine::kv::host_aux_pages_2m);
	auto const put = [&](std::filesystem::path const& root, std::string_view big, std::string_view aux) {
		ctx.expect(write_text(root / "hugepages-1048576kB" / "free_hugepages", big) &&
		           write_text(root / "hugepages-2048kB" / "free_hugepages", aux), "hugepage fixtures");
		return tune_app::probe_hugepages(root);
	};
	auto const ready = put(base / "full", large, small);
	ctx.expect(ready.status == tune_app::CheckStatus::Pass && ready.node0_1gib_free == engine::kv::host_snapshot_pages_1g &&
	           ready.node0_2mib_free == engine::kv::host_aux_pages_2m, "exact free page counts");
	for (auto const& bad : {std::string{"0"}, std::string{"abc"}, std::string(tune_app::max_sysfs_attribute_bytes + 1, '9')}) {
		ctx.expect(put(base / "bad_large", bad, small).status == tune_app::CheckStatus::Fail &&
		           put(base / "bad_small", large, bad).status == tune_app::CheckStatus::Fail, "both page sizes are mandatory");
	}
	auto reader = json::Reader<report_json_bounds>::make();
	if (!ctx.expect(reader.has_value(), "json::Reader")) { return; }

	auto const check_machine = [&](auto mutate, auto verify) {
		auto m = dd::Machine{};
		mutate(m);
		auto const fake = dd::Fake{std::move(m)};
		auto const rep = tune_app::check_report(tune_app::inspect_driver(fake.driver()), ready, tune_app::probe_bar0(bar0_ok));
		ctx.expect(fake.nothing_live(), "no leaked handles");
		verify(rep);
	};
	check_machine([](dd::Machine&) {}, [&](tune_app::CheckReport const& rep) {
		ctx.expect(rep.overall == tune_app::CheckStatus::Pass && rep.driver_check.peer_topology == tune_app::PeerTopology::Nvlink4Ready &&
		               rep.driver_check.cards.size() == 2,
		           "healthy topology passes");
		auto const j = tune_app::format_check_json(rep);
		ctx.expect(json::check_text(*reader, j).has_value() && j.contains(R"("overall":"pass")") &&
		               tune_app::format_check_text(rep).contains("Overall Status: pass"),
		           "healthy report formats");
	});
	check_machine([](dd::Machine& m) { m.cards[0].links[0] = dd::LinkModel::Down; }, [&](tune_app::CheckReport const& rep) {
		ctx.expect(rep.overall == tune_app::CheckStatus::Fail && rep.driver_check.peer_topology == tune_app::PeerTopology::Degraded, "degraded NVLink");
	});
	check_machine([](dd::Machine& m) { m.cards.pop_back(); }, [&](tune_app::CheckReport const& rep) {
		ctx.expect(rep.driver_check.status == tune_app::CheckStatus::Fail && rep.driver_check.summary.contains("expected 2 GPUs"), "card count");
	});
	check_machine([](dd::Machine& m) { m.cards[1].memory_bytes = std::uint64_t{16} << 30U; }, [&](tune_app::CheckReport const& rep) {
		ctx.expect(rep.driver_check.status == tune_app::CheckStatus::Fail && rep.driver_check.summary.contains("usable VRAM"), "vram floor");
	});

	auto const unavail = core::Result<driver::Driver, driver::DeviceError>{std::unexpected(driver::DeviceError{
	    .reason = driver::DriverUnavailable{.library = driver::Library::Cuda, .stage = driver::LoadStage::Open, .name = "libcuda.so.1"}})};
	auto const rep = tune_app::check_report(tune_app::inspect_driver(unavail), tune_app::probe_hugepages(base / "missing"), tune_app::probe_bar0(base / "missing_bar0"));
	ctx.expect(rep.overall == tune_app::CheckStatus::Fail && rep.driver_check.presence == tune_app::DriverPresence::Unavailable &&
	               rep.hugepage_check.status == tune_app::CheckStatus::Fail && rep.bar0_check.status == tune_app::CheckStatus::Fail,
	           "DriverUnavailable structured failure");
	auto const fail_json = tune_app::format_check_json(rep);
	ctx.expect(json::check_text(*reader, fail_json).has_value() && fail_json.contains(R"("presence":"driver_unavailable")"), "failure JSON valid");
}

auto hadal_tune_peer_copies_both_directions(t::Context& ctx) -> void {
	namespace hp = engine::hugepage;
	constexpr auto policy = hp::AllocationPolicy{.page_size = hp::PageSize::Size2MiB, .numa = hp::NumaPolicy::Any, .lock = hp::MemoryLock::None};
	auto const command = tune_app::parse_cli(std::array<std::string_view, 1>{"peer"});
	ctx.expect(command && core::alternative<tune_app::SetupCommand>(*command) == tune_app::SetupCommand::Peer, "peer command");
	ctx.expect(!tune_app::parse_cli(std::array<std::string_view, 3>{"peer", "--format", "json"}), "unknown option");
	{
		auto machine = dd::Machine{};
		machine.pending_queries = 2;
		auto const fake = dd::Fake{std::move(machine)};
		auto const report = tune_app::probe_peer_with(fake.driver(), policy, [](auto const&, auto const&, hp::AllocationPolicy) {
			return tune_app::PeerReport{.status = tune_app::CheckStatus::Pass, .summary = "test double"};
		});
		ctx.expect_eq(report.status, tune_app::CheckStatus::Pass);
		for (auto const ordinal : {0, 1}) {
			ctx.expect(std::ranges::count_if(fake.transfers(), [&](auto const& tfr) {
				return tfr.kind == dd::TransferKind::Peer && tfr.ordinal == ordinal && tfr.bytes == hp::page_bytes;
			}) == 1, "one full peer transfer into each card");
		}
		ctx.expect(fake.nothing_live() && fake.violations().empty(), "all transfer resources released");
	}
	{
		auto machine = dd::Machine{};
		machine.cards[1].links[2] = dd::LinkModel::Elsewhere;
		auto const fake = dd::Fake{std::move(machine)};
		ctx.expect_eq(tune_app::probe_peer(fake.driver(), policy).status, tune_app::CheckStatus::Fail);
		ctx.expect(fake.transfers().empty() && fake.nothing_live(), "wrong remote PCI endpoint refused before transfer");
	}
	{
		auto const fake = dd::Fake{dd::Machine{}};
		auto drv = fake.driver();
		drv.cuda.memcpy_peer_async.function = [](auto...) { return driver::Status::Success; };
		ctx.expect_eq(tune_app::probe_peer(drv, policy).status, tune_app::CheckStatus::Fail);
		ctx.expect(fake.nothing_live(), "a successful call that loses data fails verification");
	}
	{
		auto const fake = dd::Fake{dd::Machine{}};
		ctx.expect_eq(tune_app::probe_peer(fake.driver(), policy).status, tune_app::CheckStatus::Fail);
		ctx.expect(fake.launches().size() == 2 && fake.nothing_live() && fake.violations().empty(), "empty peer kernels cannot pass");
	}
}

auto hadal_tune_error_retry_classification(t::Context& ctx) -> void {
	for (auto const f : {tune_app::Failure::InvalidArguments, tune_app::Failure::Bar0NotFound, tune_app::Failure::Bar0ReadFailed,
	                     tune_app::Failure::Bar0Malformed, tune_app::Failure::Bar0OutOfRange}) {
		ctx.expect_eq(tune_app::Error{.failure = f, .detail = {}}.retry(), core::Retry::Permanent);
	}
	ctx.expect_eq(tune_app::Error{.failure = tune_app::Failure::Bar0ReadTransient, .detail = {}}.retry(), core::Retry::Transient);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "apps", {
	    t::test("hadal_bake_cli_valid_and_fail_closed", hadal_bake_cli_valid_and_fail_closed),
	    t::test("hadal_bake_plan_all_tier_kv_draft_combinations", hadal_bake_plan_all_tier_kv_draft_combinations),
	    t::test("hadal_bake_verify_synthetic_qw4i_and_refusals", hadal_bake_verify_synthetic_qw4i_and_refusals),
	    t::test("hadal_bake_verify_full_qwen4_inventory_gate", hadal_bake_verify_full_qwen4_inventory_gate),
	    t::test("hadal_bake_run_fail_closed_cases", hadal_bake_run_fail_closed_cases),
	    t::test("hadal_bake_error_retry_classification", hadal_bake_error_retry_classification),
	    t::test("hadal_tune_cli_valid_and_fail_closed", hadal_tune_cli_valid_and_fail_closed),
	    t::test("hadal_tune_bar0_parser_and_sysfs_probe", hadal_tune_bar0_parser_and_sysfs_probe),
	    t::test("hadal_tune_budget_matches_engine_model_and_json_parses", hadal_tune_budget_matches_engine_model_and_json_parses),
	    t::test("hadal_tune_check_topology_hugepages_bar0_and_json_report", hadal_tune_check_topology_hugepages_bar0_and_json_report),
	    t::test("hadal_tune_error_retry_classification", hadal_tune_error_retry_classification),
	    t::test("hadal_tune_peer_copies_both_directions", hadal_tune_peer_copies_both_directions),
	});
}
