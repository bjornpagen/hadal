// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake_app:cli;

import std;
import engine.bake;
import engine.cli;
import engine.core;
import engine.file;
import engine.file_write;
import engine.model;
import engine.safetensors;

namespace engine::bake_app {

export inline constexpr std::string_view app_name = "hadal-bake";
export inline constexpr std::string_view app_version = "0.1.0";

export enum class Failure : std::uint8_t {
	InvalidArguments, InputDirectoryMissing, NoSafetensorsFound, FileReadFailed, FileReadTransient,
	SafetensorsInvalid, BakeFailed, OutputDirectoryFailed, FileWriteFailed, FileWriteTransient, InventoryMismatch,
};

export struct [[nodiscard]] Error {
	Failure failure;
	std::string detail;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::FileReadTransient: case Failure::FileWriteTransient: return core::Retry::Transient;
		case Failure::InvalidArguments: case Failure::InputDirectoryMissing: case Failure::NoSafetensorsFound:
		case Failure::FileReadFailed: case Failure::SafetensorsInvalid: case Failure::BakeFailed:
		case Failure::OutputDirectoryFailed: case Failure::FileWriteFailed: case Failure::InventoryMismatch:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] auto operator==(Error const&) const -> bool = default;
};
static_assert(core::Classified<Error>);

export [[nodiscard]] auto fail(Failure failure, std::string detail) -> std::unexpected<Error> {
	return std::unexpected(Error{.failure = failure, .detail = std::move(detail)});
}

constexpr auto bake_failure_names = core::EnumMap<bake::Failure, 18>{{{
    {"truncated image", bake::Failure::TruncatedImage}, {"bad magic (expected \"QW4I\")", bake::Failure::BadMagic},
    {"unsupported image version", bake::Failure::UnsupportedVersion}, {"corrupt image header or directory", bake::Failure::CorruptHeader},
    {"misaligned tensor entry (must be 128-byte aligned)", bake::Failure::MisalignedEntry},
    {"out-of-bounds tensor entry", bake::Failure::OutOfBoundsEntry}, {"overlapping tensor entries", bake::Failure::OverlappingEntries},
    {"SHA-256 content digest mismatch", bake::Failure::DigestMismatch}, {"duplicate tensor name or hash", bake::Failure::DuplicateTensor},
    {"invalid tensor shape", bake::Failure::InvalidShape}, {"tensor byte length mismatch", bake::Failure::BufferSizeMismatch},
    {"non-finite weight value (NaN or Inf)", bake::Failure::NonFiniteWeight}, {"non-finite quantization scale", bake::Failure::NonFiniteScale},
    {"tensor row or column index out of range", bake::Failure::IndexOutOfRange},
    {"unknown non-visual tensor outside Qwen4-35B-A3B inventory", bake::Failure::UnknownTensor},
    {"missing required Qwen4-35B-A3B tensor", bake::Failure::MissingTensor},
    {"checkpoint tensor shape disagrees with Qwen4-35B-A3B specification", bake::Failure::ShapeMismatch},
    {"checkpoint tensor dtype disagrees with chosen precision tier", bake::Failure::DtypeMismatch},
}}};
constexpr auto safetensors_failure_names = core::EnumMap<safetensors::Failure, 10>{{{
    {"truncated safetensors file", safetensors::Failure::Truncated},
    {"safetensors header exceeds maximum bound", safetensors::Failure::HeaderTooLarge},
    {"safetensors header is not valid JSON", safetensors::Failure::HeaderNotJson},
    {"malformed safetensors tensor entry", safetensors::Failure::MalformedEntry},
    {"unsupported safetensors dtype", safetensors::Failure::UnknownDtype},
    {"duplicate tensor name in safetensors header", safetensors::Failure::DuplicateName},
    {"safetensors shape byte count overflow", safetensors::Failure::ShapeOverflow},
    {"safetensors data range length disagrees with shape", safetensors::Failure::SizeMismatch},
    {"safetensors data ranges do not tile the data section", safetensors::Failure::Untiled},
    {"malformed safetensors __metadata__ object", safetensors::Failure::MalformedMetadata},
}}};
constexpr auto write_failure_names = core::EnumMap<file_write::Failure, 6>{{{
    {"destination parent directory does not exist", file_write::Failure::NotFound},
    {"permission denied writing destination", file_write::Failure::Permission},
    {"no space left on device", file_write::Failure::NoSpace},
    {"process descriptor limit exhausted", file_write::Failure::Exhausted},
    {"destination path is an existing directory", file_write::Failure::IsDirectory},
    {"filesystem I/O error", file_write::Failure::Io},
}}};
static_assert(bake_failure_names.valid_unique() && safetensors_failure_names.valid_unique() && write_failure_names.valid_unique());

export [[nodiscard]] constexpr auto describe_bake_failure(bake::Failure f) -> std::string_view { return bake_failure_names.name(f); }
export [[nodiscard]] constexpr auto describe_safetensors_failure(safetensors::Failure f) -> std::string_view { return safetensors_failure_names.name(f); }
export [[nodiscard]] constexpr auto describe_write_failure(file_write::Failure f) -> std::string_view { return write_failure_names.name(f); }

export [[nodiscard]] auto from_file_error(std::filesystem::path const& path, file::FileError err) -> Error {
	return {.failure = err.retry() == core::Retry::Transient ? Failure::FileReadTransient : Failure::FileReadFailed,
	        .detail = std::format("'{}': {}", path.string(), file::describe(err))};
}
export [[nodiscard]] auto from_write_error(std::filesystem::path const& path, file_write::WriteError err) -> Error {
	return {.failure = err.retry() == core::Retry::Transient ? Failure::FileWriteTransient : Failure::FileWriteFailed,
	        .detail = std::format("'{}': {}", path.string(), describe_write_failure(err.failure))};
}

export enum class BakeCommand : std::uint8_t { Plan, Bake, Verify };
export enum class Dflash2Mode : std::uint8_t { Included, Omitted };
export enum class CardSelection : std::uint8_t { Zero, One, Both };
export enum class InventoryCheck : std::uint8_t { Auto, CoreOnly, WithMtp, WithMtpAndDflash2, ManifestOnly };

export struct PlanOptions {
	model::WeightTier tier;
	model::DenseFormat dense;
	model::KvFormat kv;
	bake::PleFormat ple;
	model::MtpMode mtp;
	Dflash2Mode dflash2;
	[[nodiscard]] constexpr auto operator==(PlanOptions const&) const -> bool = default;
};

export struct BakeOptions {
	std::filesystem::path input_dir;
	std::optional<std::filesystem::path> dflash2_dir;
	std::optional<std::filesystem::path> ple_from_dir;
	std::filesystem::path output_path;
	model::WeightTier tier;
	model::DenseFormat dense;
	model::KvFormat kv;
	bake::PleFormat ple;
	model::MtpMode mtp;
	Dflash2Mode dflash2;
	CardSelection cards;
	std::optional<std::size_t> threads;
	[[nodiscard]] auto operator==(BakeOptions const&) const -> bool = default;
};

export struct VerifyOptions {
	std::filesystem::path image_path;
	InventoryCheck inventory;
	[[nodiscard]] auto operator==(VerifyOptions const&) const -> bool = default;
};

export using cli::HelpRequested;
export using cli::VersionRequested;
export using CliAction = std::variant<HelpRequested, VersionRequested, PlanOptions, BakeOptions, VerifyOptions>;

// @limitKind provisional; @guards default/max offline bake worker pool sizing; @measure sweep 8..128 on dual EPYC 7v13
export inline constexpr std::size_t default_bake_threads = 8;
export inline constexpr std::size_t max_bake_threads = 256;

export [[nodiscard]] auto resolve_draft_inclusion(model::MtpMode mtp, Dflash2Mode dflash2) -> core::Result<bake::DraftInclusion, Error> {
	if (mtp == model::MtpMode::Omitted && dflash2 == Dflash2Mode::Included) {
		return fail(Failure::InvalidArguments, "--dflash2 included requires --mtp included (pass --mtp included or --dflash2 omitted)");
	}
	if (mtp == model::MtpMode::Omitted) { return bake::DraftInclusion::CoreOnly; }
	return dflash2 == Dflash2Mode::Included ? bake::DraftInclusion::WithMtpAndDflash2 : bake::DraftInclusion::WithMtp;
}

constexpr auto command_map = core::EnumMap<BakeCommand, 3>{{{{"plan", BakeCommand::Plan}, {"bake", BakeCommand::Bake}, {"verify", BakeCommand::Verify}}}};
constexpr auto dense_map = core::EnumMap<model::DenseFormat, 2>{{{{"int8", model::DenseFormat::Int8PerChan}, {"bf16", model::DenseFormat::Bf16}}}};
constexpr auto kv_map = core::EnumMap<model::KvFormat, 2>{{{{"bf16", model::KvFormat::Bf16}, {"fp8", model::KvFormat::Fp8E4m3}}}};
constexpr auto ple_map = core::EnumMap<bake::PleFormat, 2>{{{{"bf16", bake::PleFormat::Bf16}, {"fp8", bake::PleFormat::Fp8E4m3}}}};
constexpr auto mtp_map = core::EnumMap<model::MtpMode, 2>{{{{"included", model::MtpMode::Included}, {"omitted", model::MtpMode::Omitted}}}};
constexpr auto dflash2_map = core::EnumMap<Dflash2Mode, 2>{{{{"included", Dflash2Mode::Included}, {"omitted", Dflash2Mode::Omitted}}}};
constexpr auto card_map = core::EnumMap<CardSelection, 3>{{{{"0", CardSelection::Zero}, {"1", CardSelection::One}, {"both", CardSelection::Both}}}};
constexpr auto inventory_map = core::EnumMap<InventoryCheck, 5>{{{
    {"auto", InventoryCheck::Auto}, {"core", InventoryCheck::CoreOnly}, {"mtp", InventoryCheck::WithMtp},
    {"all", InventoryCheck::WithMtpAndDflash2}, {"manifest-only", InventoryCheck::ManifestOnly},
}}};
static_assert(command_map.valid_unique() && dense_map.valid_unique() && kv_map.valid_unique() && ple_map.valid_unique() &&
              mtp_map.valid_unique() && dflash2_map.valid_unique() && card_map.valid_unique() && inventory_map.valid_unique());

[[nodiscard]] auto map_cli(core::Result<void, cli::CliError> r) -> core::Result<void, Error> {
	return r ? core::Result<void, Error>{} : fail(Failure::InvalidArguments, std::move(r.error().message));
}

[[nodiscard]] constexpr auto parse_tier(std::string_view s) -> std::optional<model::WeightTier> {
	if (core::equal_ascii_fold(s, "a")) { return model::WeightTier::TierA_NvFp4; }
	if (core::equal_ascii_fold(s, "b")) { return model::WeightTier::TierB_OfficialFp8; }
	return std::nullopt;
}

template<class Handle>
[[nodiscard]] auto scan_flags(std::span<std::string_view const> args, Handle handle) -> core::Result<std::optional<CliAction>, Error> {
	auto cursor = cli::ArgCursor{args};
	while (!cursor.done()) {
		auto const flag = cursor.next();
		if (cli::is_help_flag(flag)) { return std::optional<CliAction>{HelpRequested{}}; }
		if (cli::is_version_flag(flag)) { return std::optional<CliAction>{VersionRequested{}}; }
		if (auto const ok = handle(cursor, flag); !ok) { return std::unexpected(ok.error()); }
	}
	return std::nullopt;
}

struct CommonPrecisionArgs {
	std::optional<model::WeightTier> tier;
	std::optional<model::DenseFormat> dense;
	std::optional<model::KvFormat> kv;
	std::optional<bake::PleFormat> ple;
	std::optional<model::MtpMode> mtp;
	std::optional<Dflash2Mode> dflash2;
};

[[nodiscard]] auto try_parse_common(cli::ArgCursor& cur, std::string_view flag, CommonPrecisionArgs& dst)
    -> std::optional<core::Result<void, Error>> {
	auto constexpr once = cli::RepeatPolicy::Once;
	if (flag == "--tier") { return map_cli(cli::parse_flag_value(cur, flag, dst.tier, once, parse_tier, "'a' or 'b'")); }
	if (flag == "--dense") { return map_cli(cli::parse_enum_flag(cur, flag, dense_map, dst.dense, once, "'int8' or 'bf16'")); }
	if (flag == "--kv") { return map_cli(cli::parse_enum_flag(cur, flag, kv_map, dst.kv, once, "'bf16' or 'fp8'")); }
	if (flag == "--ple") { return map_cli(cli::parse_enum_flag(cur, flag, ple_map, dst.ple, once, "'fp8' or 'bf16'")); }
	if (flag == "--mtp") { return map_cli(cli::parse_enum_flag(cur, flag, mtp_map, dst.mtp, once, "'included' or 'omitted'")); }
	if (flag == "--dflash2") { return map_cli(cli::parse_enum_flag(cur, flag, dflash2_map, dst.dflash2, once, "'included' or 'omitted'")); }
	return std::nullopt;
}

[[nodiscard]] auto parse_plan_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto common = CommonPrecisionArgs{};
	auto early = scan_flags(args, [&](cli::ArgCursor& cur, std::string_view flag) -> core::Result<void, Error> {
		auto const m = try_parse_common(cur, flag, common);
		return m ? *m : fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'plan'", flag));
	});
	if (!early) { return std::unexpected(early.error()); }
	if (*early) { return std::move(**early); }
	auto const mtp = common.mtp.value_or(model::MtpMode::Included);
	// Omitting --mtp without explicitly naming --dflash2 omits DFlash2 too; explicit contradictions fail closed.
	auto const df2 = common.dflash2.value_or(mtp == model::MtpMode::Omitted ? Dflash2Mode::Omitted : Dflash2Mode::Included);
	if (auto const ok = resolve_draft_inclusion(mtp, df2); !ok) { return std::unexpected(ok.error()); }
	return PlanOptions{.tier = common.tier.value_or(model::WeightTier::TierA_NvFp4), .dense = common.dense.value_or(model::DenseFormat::Int8PerChan),
	                   .kv = common.kv.value_or(model::KvFormat::Bf16), .ple = common.ple.value_or(bake::PleFormat::Fp8E4m3),
	                   .mtp = mtp, .dflash2 = df2};
}

[[nodiscard]] auto parse_bake_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto input_dir = std::optional<std::filesystem::path>{};
	auto dflash2_dir = std::optional<std::filesystem::path>{};
	auto ple_from_dir = std::optional<std::filesystem::path>{};
	auto output_path = std::optional<std::filesystem::path>{};
	auto common = CommonPrecisionArgs{};
	auto cards = std::optional<CardSelection>{};
	auto threads = std::optional<std::size_t>{};
	auto constexpr once = cli::RepeatPolicy::Once;
	auto const parse_threads = [](std::string_view raw) -> std::optional<std::size_t> {
		auto const n = cli::parse_uint<std::size_t>(raw);
		return n && *n >= 1 && *n <= max_bake_threads ? n : std::nullopt;
	};
	auto const tdesc = std::format("integer in [1, {}]", max_bake_threads);
	auto early = scan_flags(args, [&](cli::ArgCursor& cur, std::string_view flag) -> core::Result<void, Error> {
		if (auto const m = try_parse_common(cur, flag, common)) { return *m; }
		if (flag == "--input") { return map_cli(cli::parse_flag_value(cur, flag, input_dir, once, cli::parse_non_empty_path, "non-empty directory path")); }
		if (flag == "--dflash2-dir") { return map_cli(cli::parse_flag_value(cur, flag, dflash2_dir, once, cli::parse_non_empty_path, "non-empty directory path")); }
		if (flag == "--ple-from") { return map_cli(cli::parse_flag_value(cur, flag, ple_from_dir, once, cli::parse_non_empty_path, "non-empty directory path")); }
		if (flag == "--output") { return map_cli(cli::parse_flag_value(cur, flag, output_path, once, cli::parse_non_empty_path, "non-empty file path")); }
		if (flag == "--card") { return map_cli(cli::parse_enum_flag(cur, flag, card_map, cards, once, "'0', '1', or 'both'")); }
		if (flag == "--threads") { return map_cli(cli::parse_flag_value(cur, flag, threads, once, parse_threads, tdesc)); }
		return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'bake'", flag));
	});
	if (!early) { return std::unexpected(early.error()); }
	if (*early) { return std::move(**early); }
	if (!input_dir) { return fail(Failure::InvalidArguments, "subcommand 'bake' requires --input <hf-model-dir>"); }
	if (!output_path) { return fail(Failure::InvalidArguments, "subcommand 'bake' requires --output <path.qw4i>"); }
	auto const mtp = common.mtp.value_or(model::MtpMode::Included);
	auto const df2 = common.dflash2.value_or(
	    dflash2_dir.has_value() ? Dflash2Mode::Included : (mtp == model::MtpMode::Omitted ? Dflash2Mode::Omitted : Dflash2Mode::Included));
	if (dflash2_dir.has_value() && df2 == Dflash2Mode::Omitted) {
		return fail(Failure::InvalidArguments, "--dflash2-dir cannot be combined with --dflash2 omitted");
	}
	if (auto const ok = resolve_draft_inclusion(mtp, df2); !ok) { return std::unexpected(ok.error()); }
	// Default --ple to bf16 when --ple-from supplies separate BF16 shards, while honoring explicit --ple everywhere.
	auto const ple = common.ple.value_or(ple_from_dir.has_value() ? bake::PleFormat::Bf16 : bake::PleFormat::Fp8E4m3);
	return BakeOptions{
	    .input_dir = std::move(*input_dir), .dflash2_dir = std::move(dflash2_dir), .ple_from_dir = std::move(ple_from_dir),
	    .output_path = std::move(*output_path), .tier = common.tier.value_or(model::WeightTier::TierA_NvFp4),
	    .dense = common.dense.value_or(model::DenseFormat::Int8PerChan), .kv = common.kv.value_or(model::KvFormat::Bf16),
	    .ple = ple, .mtp = mtp, .dflash2 = df2, .cards = cards.value_or(CardSelection::Both), .threads = threads};
}

[[nodiscard]] auto parse_verify_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto image_path = std::optional<std::filesystem::path>{};
	auto inventory = std::optional<InventoryCheck>{};
	auto constexpr once = cli::RepeatPolicy::Once;
	auto early = scan_flags(args, [&](cli::ArgCursor& cur, std::string_view flag) -> core::Result<void, Error> {
		if (flag == "--image") { return map_cli(cli::parse_flag_value(cur, flag, image_path, once, cli::parse_non_empty_path, "non-empty file path")); }
		if (flag == "--inventory") { return map_cli(cli::parse_enum_flag(cur, flag, inventory_map, inventory, once, "auto, core, mtp, all, or manifest-only")); }
		return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'verify'", flag));
	});
	if (!early) { return std::unexpected(early.error()); }
	if (*early) { return std::move(**early); }
	if (!image_path) { return fail(Failure::InvalidArguments, "subcommand 'verify' requires --image <path.qw4i>"); }
	return VerifyOptions{.image_path = std::move(*image_path), .inventory = inventory.value_or(InventoryCheck::Auto)};
}

/** Pure, fail-closed CLI parser for `hadal-bake`. */
export [[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	if (args.empty()) { return fail(Failure::InvalidArguments, "missing subcommand (expected 'plan', 'bake', 'verify', '--help', or '--version')"); }
	auto const head = args[0];
	if (cli::is_help_flag(head)) { return HelpRequested{}; }
	if (cli::is_version_flag(head)) { return VersionRequested{}; }
	auto const cmd = command_map.parse(head);
	if (!cmd) { return fail(Failure::InvalidArguments, std::format("unknown subcommand '{}' (expected 'plan', 'bake', or 'verify')", head)); }
	switch (*cmd) {
	case BakeCommand::Plan: return parse_plan_args(args.subspan(1));
	case BakeCommand::Bake: return parse_bake_args(args.subspan(1));
	case BakeCommand::Verify: return parse_verify_args(args.subspan(1));
	}
	std::unreachable();
}

export [[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{0} {1} — Qwen4-35B-A3B Offline TP2 Weight Baker & \"QW4I\" Verifier\n\n"
	    "Usage:\n  {0} plan [options]\n  {0} bake --input <hf-model-dir> --output <path.qw4i> [options]\n"
	    "  {0} verify --image <path.qw4i> [--inventory <auto|core|mtp|all|manifest-only>]\n\n"
	    "Subcommands:\n"
	    "  plan    Print TP2 shard plan, per-card VRAM budget, 1M-context fit, and host 1 GiB PLE sizing.\n"
	    "  bake    Validate safetensors, repack TP2 slices & MMA tiles, and commit SHA-256 \"QW4I\" files.\n"
	    "  verify  Verify \"QW4I\" framing, 128 B alignment, Qwen4 inventory, and SHA-256 content digest.\n\n"
	    "Common Options (plan / bake):\n"
	    "  --tier <a|b>                  Routed experts: a = NVFP4 g16 (default), b = Official FP8 e4m3.\n"
	    "  --dense <int8|bf16>           Dense projections: int8 per-channel (default) or bf16.\n"
	    "  --kv <bf16|fp8>               QSA KV cache: bf16 lossless (default) or fp8 e4m3.\n"
	    "  --ple <fp8|bf16>              Host PLE table: fp8 (default, or bf16 with --ple-from) or bf16.\n"
	    "  --mtp <included|omitted>      Native MTP blk.40 layer inclusion (default: included).\n"
	    "  --dflash2 <included|omitted>  DFlash2 BF16 drafter inclusion (default: included with MTP).\n\n"
	    "Bake / Verify Options:\n"
	    "  --input <dir>                 HF Qwen4-35B-A3B safetensors checkpoint directory.\n"
	    "  --dflash2-dir <dir>           Optional RadixArk DFlash2 safetensors directory.\n"
	    "  --ple-from <dir>              Optional checkpoint dir supplying PLE shards (defaults --ple to bf16).\n"
	    "  --output <path.qw4i>          Output stem (<stem>.card0.qw4i, .card1.qw4i, .host.qw4i).\n"
	    "  --card <0|1|both>             Target TP2 GPU rank(s) emitted alongside .host.qw4i (default: both).\n"
	    "  --threads <n>                 Worker threads in [1, {2}] (default: {3}).\n"
	    "  --image <path.qw4i>           Baked \"QW4I\" image file to verify.\n"
	    "  --inventory <mode>            auto (default) | core | mtp | all | manifest-only.\n"
	    "  -h, --help / -V, --version    Show help or version and exit 0.\n",
	    app_name, app_version, max_bake_threads, default_bake_threads);
}

export [[nodiscard]] auto format_version() -> std::string {
	return std::format("{} {} (Qwen4-35B-A3B TP2 sm_86, QW4I v{})\n", app_name, app_version, bake::image_version);
}

}
