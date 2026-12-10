// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake_app:cli;

import std;
import engine.bake;
import engine.core;
import engine.model;
import :error;

namespace engine::bake_app {

export inline constexpr std::string_view app_name = "hadal-bake";
export inline constexpr std::string_view app_version = "0.1.0";

/** Top-level `hadal-bake` subcommands. */
export enum class BakeCommand : std::uint8_t {
	Plan,
	Bake,
	Verify,
};

/** Whether the RadixArk DFlash2 speculative drafter is included alongside the Qwen4 trunk. */
export enum class Dflash2Mode : std::uint8_t {
	Included,
	Omitted,
};

/** Which tensor-parallel GPU image(s) `bake` emits. */
export enum class CardSelection : std::uint8_t {
	Zero,
	One,
	Both,
};

/** How strictly `verify` checks the `"QW4I"` tensor directory against Qwen4-35B-A3B inventories. */
export enum class InventoryCheck : std::uint8_t {
	/** Requires the manifest to match one complete Qwen4 inventory (`CoreOnly`, `WithMtp`, or `WithMtpAndDflash2`). */
	Auto,
	/** Requires exact match against `DraftInclusion::CoreOnly`. */
	CoreOnly,
	/** Requires exact match against `DraftInclusion::WithMtp`. */
	WithMtp,
	/** Requires exact match against `DraftInclusion::WithMtpAndDflash2`. */
	WithMtpAndDflash2,
	/** Validates header, magic, version, alignment, bounds, and SHA-256 without requiring all Qwen4 tensors. */
	ManifestOnly,
};

/** Validated options for `hadal-bake plan`. */
export struct PlanOptions {
	bake::WeightTier tier;
	bake::DenseFormat dense;
	model::KvFormat kv;
	model::MtpMode mtp;
	Dflash2Mode dflash2;

	[[nodiscard]] constexpr auto operator==(PlanOptions const&) const -> bool = default;
};

/** Validated options for `hadal-bake bake`. */
export struct BakeOptions {
	std::filesystem::path input_dir;
	std::optional<std::filesystem::path> dflash2_dir;
	std::filesystem::path output_path;
	bake::WeightTier tier;
	bake::DenseFormat dense;
	model::KvFormat kv;
	model::MtpMode mtp;
	Dflash2Mode dflash2;
	CardSelection cards;
	std::optional<std::size_t> threads;

	[[nodiscard]] auto operator==(BakeOptions const&) const -> bool = default;
};

/** Validated options for `hadal-bake verify`. */
export struct VerifyOptions {
	std::filesystem::path image_path;
	InventoryCheck inventory;

	[[nodiscard]] auto operator==(VerifyOptions const&) const -> bool = default;
};

export struct HelpRequested {
	[[nodiscard]] constexpr auto operator==(HelpRequested const&) const -> bool = default;
};

export struct VersionRequested {
	[[nodiscard]] constexpr auto operator==(VersionRequested const&) const -> bool = default;
};

/** Closed action vocabulary returned by `parse_cli`. */
export using CliAction = std::variant<HelpRequested, VersionRequested, PlanOptions, BakeOptions, VerifyOptions>;

/**
 * Default worker threads used by `hadal-bake bake` when `--threads` is not explicitly specified.
 * @limitKind provisional
 * @owner apps/hadal-bake/cli.cc
 * @unit threads
 * @scope default offline bake worker pool sizing without invoking `std::thread` in dialect code
 * @guards Saturating NVMe/RAM bandwidth on both darwin arm64 dev hosts and dual EPYC 7v13 production hosts
 * @measure Sweep `--threads` in {8, 16, 32, 64} during real Qwen4-35B-A3B checkpoint bakes on EPYC 7v13
 */
export inline constexpr std::size_t default_bake_threads = 8;

/**
 * Maximum worker threads accepted by `--threads`.
 * @limitKind provisional
 * @owner apps/hadal-bake/cli.cc
 * @unit threads
 * @scope upper bound on offline bake worker pool sizing
 * @guards Rejecting absurd `--threads` values on dual-socket EPYC (up to 256 hardware threads)
 * @measure Confirm peak safetensors repack throughput across 16..128 threads on dual EPYC 7v13
 */
export inline constexpr std::size_t max_bake_threads = 256;

/** Maps `(MtpMode, Dflash2Mode)` to `bake::DraftInclusion`, failing closed when DFlash2 is requested without MTP. */
export [[nodiscard]] auto resolve_draft_inclusion(model::MtpMode mtp, Dflash2Mode dflash2) -> core::Result<bake::DraftInclusion, Error> {
	if (mtp == model::MtpMode::Omitted && dflash2 == Dflash2Mode::Included) {
		return fail(Failure::InvalidArguments,
		            "--dflash2 included requires --mtp included in the Qwen4-35B-A3B inventory (pass --mtp included or --dflash2 omitted)");
	}
	if (mtp == model::MtpMode::Omitted) {
		return bake::DraftInclusion::CoreOnly;
	}
	return dflash2 == Dflash2Mode::Included ? bake::DraftInclusion::WithMtpAndDflash2 : bake::DraftInclusion::WithMtp;
}

[[nodiscard]] auto parse_tier(std::string_view text) -> std::optional<bake::WeightTier> {
	if (text == "a" || text == "A") {
		return bake::WeightTier::TierA_NvFp4;
	}
	if (text == "b" || text == "B") {
		return bake::WeightTier::TierB_OfficialFp8;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_dense(std::string_view text) -> std::optional<bake::DenseFormat> {
	if (text == "int8") {
		return bake::DenseFormat::Int8PerChan;
	}
	if (text == "bf16") {
		return bake::DenseFormat::Bf16;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_kv(std::string_view text) -> std::optional<model::KvFormat> {
	if (text == "bf16") {
		return model::KvFormat::Bf16;
	}
	if (text == "fp8") {
		return model::KvFormat::Fp8E4m3;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_mtp(std::string_view text) -> std::optional<model::MtpMode> {
	if (text == "included") {
		return model::MtpMode::Included;
	}
	if (text == "omitted") {
		return model::MtpMode::Omitted;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_dflash2(std::string_view text) -> std::optional<Dflash2Mode> {
	if (text == "included") {
		return Dflash2Mode::Included;
	}
	if (text == "omitted") {
		return Dflash2Mode::Omitted;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_card_selection(std::string_view text) -> std::optional<CardSelection> {
	if (text == "0") {
		return CardSelection::Zero;
	}
	if (text == "1") {
		return CardSelection::One;
	}
	if (text == "both") {
		return CardSelection::Both;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_inventory_check(std::string_view text) -> std::optional<InventoryCheck> {
	if (text == "auto") {
		return InventoryCheck::Auto;
	}
	if (text == "core") {
		return InventoryCheck::CoreOnly;
	}
	if (text == "mtp") {
		return InventoryCheck::WithMtp;
	}
	if (text == "all") {
		return InventoryCheck::WithMtpAndDflash2;
	}
	if (text == "manifest-only") {
		return InventoryCheck::ManifestOnly;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_positive_size(std::string_view text) -> std::optional<std::size_t> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = std::size_t{0};
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(text.end()) || value == 0) {
		return std::nullopt;
	}
	return value;
}

[[nodiscard]] auto parse_command(std::string_view text) -> std::optional<BakeCommand> {
	if (text == "plan") {
		return BakeCommand::Plan;
	}
	if (text == "bake") {
		return BakeCommand::Bake;
	}
	if (text == "verify") {
		return BakeCommand::Verify;
	}
	return std::nullopt;
}

template<class T>
[[nodiscard]] auto assign_once(std::optional<T>& slot, T value, std::string_view flag) -> core::Result<void, Error> {
	if (slot.has_value()) {
		return fail(Failure::InvalidArguments, std::format("duplicate option '{}'", flag));
	}
	slot = std::move(value);
	return {};
}

[[nodiscard]] auto parse_plan_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto tier = std::optional<bake::WeightTier>{};
	auto dense = std::optional<bake::DenseFormat>{};
	auto kv = std::optional<model::KvFormat>{};
	auto mtp = std::optional<model::MtpMode>{};
	auto dflash2 = std::optional<Dflash2Mode>{};

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		auto const take = [&] -> core::Result<std::string_view, Error> {
			if (idx + 1 >= args.size()) {
				return fail(Failure::InvalidArguments, std::format("missing value after '{}'", flag));
			}
			++idx;
			return args[idx];
		};

		if (flag == "--tier") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_tier(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --tier '{}' (expected 'a' or 'b')", *raw));
			}
			if (auto const ok = assign_once(tier, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--dense") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_dense(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --dense '{}' (expected 'int8' or 'bf16')", *raw));
			}
			if (auto const ok = assign_once(dense, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--kv") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_kv(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --kv '{}' (expected 'bf16' or 'fp8')", *raw));
			}
			if (auto const ok = assign_once(kv, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--mtp") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_mtp(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --mtp '{}' (expected 'included' or 'omitted')", *raw));
			}
			if (auto const ok = assign_once(mtp, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--dflash2") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_dflash2(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --dflash2 '{}' (expected 'included' or 'omitted')", *raw));
			}
			if (auto const ok = assign_once(dflash2, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else {
			return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'plan'", flag));
		}
	}

	auto const resolved_mtp = mtp.value_or(model::MtpMode::Included);
	// When the caller omits --mtp without explicitly naming --dflash2, omit DFlash2 too; explicit contradictions fail closed.
	auto const resolved_df2 =
	    dflash2.value_or(resolved_mtp == model::MtpMode::Omitted ? Dflash2Mode::Omitted : Dflash2Mode::Included);
	if (auto const valid = resolve_draft_inclusion(resolved_mtp, resolved_df2); !valid) {
		return std::unexpected(valid.error());
	}

	return PlanOptions{
	    .tier = tier.value_or(bake::WeightTier::TierA_NvFp4),
	    .dense = dense.value_or(bake::DenseFormat::Int8PerChan),
	    .kv = kv.value_or(model::KvFormat::Bf16),
	    .mtp = resolved_mtp,
	    .dflash2 = resolved_df2,
	};
}

[[nodiscard]] auto parse_bake_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto input_dir = std::optional<std::filesystem::path>{};
	auto dflash2_dir = std::optional<std::filesystem::path>{};
	auto output_path = std::optional<std::filesystem::path>{};
	auto tier = std::optional<bake::WeightTier>{};
	auto dense = std::optional<bake::DenseFormat>{};
	auto kv = std::optional<model::KvFormat>{};
	auto mtp = std::optional<model::MtpMode>{};
	auto dflash2 = std::optional<Dflash2Mode>{};
	auto cards = std::optional<CardSelection>{};
	auto threads = std::optional<std::size_t>{};

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		auto const take = [&] -> core::Result<std::string_view, Error> {
			if (idx + 1 >= args.size()) {
				return fail(Failure::InvalidArguments, std::format("missing value after '{}'", flag));
			}
			++idx;
			return args[idx];
		};

		if (flag == "--input") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			if (raw->empty()) {
				return fail(Failure::InvalidArguments, "--input requires a non-empty directory path");
			}
			if (auto const ok = assign_once(input_dir, std::filesystem::path{*raw}, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--dflash2-dir") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			if (raw->empty()) {
				return fail(Failure::InvalidArguments, "--dflash2-dir requires a non-empty directory path");
			}
			if (auto const ok = assign_once(dflash2_dir, std::filesystem::path{*raw}, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--output") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			if (raw->empty()) {
				return fail(Failure::InvalidArguments, "--output requires a non-empty file path");
			}
			if (auto const ok = assign_once(output_path, std::filesystem::path{*raw}, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--tier") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_tier(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --tier '{}' (expected 'a' or 'b')", *raw));
			}
			if (auto const ok = assign_once(tier, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--dense") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_dense(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --dense '{}' (expected 'int8' or 'bf16')", *raw));
			}
			if (auto const ok = assign_once(dense, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--kv") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_kv(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --kv '{}' (expected 'bf16' or 'fp8')", *raw));
			}
			if (auto const ok = assign_once(kv, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--mtp") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_mtp(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --mtp '{}' (expected 'included' or 'omitted')", *raw));
			}
			if (auto const ok = assign_once(mtp, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--dflash2") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_dflash2(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --dflash2 '{}' (expected 'included' or 'omitted')", *raw));
			}
			if (auto const ok = assign_once(dflash2, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--card") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_card_selection(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --card '{}' (expected '0', '1', or 'both')", *raw));
			}
			if (auto const ok = assign_once(cards, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--threads") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_positive_size(*raw);
			if (!parsed || *parsed > max_bake_threads) {
				return fail(Failure::InvalidArguments,
				            std::format("invalid --threads '{}' (expected integer in [1, {}])", *raw, max_bake_threads));
			}
			if (auto const ok = assign_once(threads, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else {
			return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'bake'", flag));
		}
	}

	if (!input_dir) {
		return fail(Failure::InvalidArguments, "subcommand 'bake' requires --input <hf-model-dir>");
	}
	if (!output_path) {
		return fail(Failure::InvalidArguments, "subcommand 'bake' requires --output <path.qw4i>");
	}

	auto const resolved_mtp = mtp.value_or(model::MtpMode::Included);
	auto const resolved_df2 =
	    dflash2.value_or(dflash2_dir.has_value() ? Dflash2Mode::Included
	                                             : (resolved_mtp == model::MtpMode::Omitted ? Dflash2Mode::Omitted : Dflash2Mode::Included));
	if (dflash2_dir.has_value() && resolved_df2 == Dflash2Mode::Omitted) {
		return fail(Failure::InvalidArguments, "--dflash2-dir cannot be combined with --dflash2 omitted");
	}
	if (auto const valid = resolve_draft_inclusion(resolved_mtp, resolved_df2); !valid) {
		return std::unexpected(valid.error());
	}

	return BakeOptions{
	    .input_dir = std::move(*input_dir),
	    .dflash2_dir = std::move(dflash2_dir),
	    .output_path = std::move(*output_path),
	    .tier = tier.value_or(bake::WeightTier::TierA_NvFp4),
	    .dense = dense.value_or(bake::DenseFormat::Int8PerChan),
	    .kv = kv.value_or(model::KvFormat::Bf16),
	    .mtp = resolved_mtp,
	    .dflash2 = resolved_df2,
	    .cards = cards.value_or(CardSelection::Both),
	    .threads = threads,
	};
}

[[nodiscard]] auto parse_verify_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto image_path = std::optional<std::filesystem::path>{};
	auto inventory = std::optional<InventoryCheck>{};

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		auto const take = [&] -> core::Result<std::string_view, Error> {
			if (idx + 1 >= args.size()) {
				return fail(Failure::InvalidArguments, std::format("missing value after '{}'", flag));
			}
			++idx;
			return args[idx];
		};

		if (flag == "--image") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			if (raw->empty()) {
				return fail(Failure::InvalidArguments, "--image requires a non-empty file path");
			}
			if (auto const ok = assign_once(image_path, std::filesystem::path{*raw}, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--inventory") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_inventory_check(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments,
				            std::format("invalid --inventory '{}' (expected auto, core, mtp, all, or manifest-only)", *raw));
			}
			if (auto const ok = assign_once(inventory, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else {
			return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'verify'", flag));
		}
	}

	if (!image_path) {
		return fail(Failure::InvalidArguments, "subcommand 'verify' requires --image <path.qw4i>");
	}

	return VerifyOptions{
	    .image_path = std::move(*image_path),
	    .inventory = inventory.value_or(InventoryCheck::Auto),
	};
}

/** Pure, fail-closed CLI parser for `hadal-bake`. */
export [[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	if (args.empty()) {
		return fail(Failure::InvalidArguments, "missing subcommand (expected 'plan', 'bake', 'verify', '--help', or '--version')");
	}
	auto const head = args[0];
	if (head == "-h" || head == "--help") {
		return HelpRequested{};
	}
	if (head == "-V" || head == "--version") {
		return VersionRequested{};
	}
	auto const command = parse_command(head);
	if (!command) {
		return fail(Failure::InvalidArguments, std::format("unknown subcommand '{}' (expected 'plan', 'bake', or 'verify')", head));
	}
	auto const rest = args.subspan(1);
	switch (*command) {
	case BakeCommand::Plan:
		return parse_plan_args(rest);
	case BakeCommand::Bake:
		return parse_bake_args(rest);
	case BakeCommand::Verify:
		return parse_verify_args(rest);
	}
	std::unreachable();
}

/** Formats human-readable CLI usage text for `hadal-bake`. */
export [[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{} {} — Qwen4-35B-A3B Offline TP2 Weight Baker & \"QW4I\" Verifier\n"
	    "\n"
	    "Usage:\n"
	    "  {} plan [options]\n"
	    "  {} bake --input <hf-model-dir> --output <path.qw4i> [options]\n"
	    "  {} verify --image <path.qw4i> [--inventory <auto|core|mtp|all|manifest-only>]\n"
	    "\n"
	    "Subcommands:\n"
	    "  plan                    Print exact TP2 shard plan, per-card VRAM budget, 1M-context fit,\n"
	    "                          and host 1 GiB hugepage PLE sizing (requires no checkpoint files).\n"
	    "  bake                    Validate HF safetensors shards, execute parallel TP2 slicing and\n"
	    "                          MMA pre-permutation, and write atomic SHA-256 verified \"QW4I\" image(s).\n"
	    "  verify                  Verify \"QW4I\" magic, version, 128 B alignment, directory bounds,\n"
	    "                          Qwen4 tensor inventory completeness, and SHA-256 content digest.\n"
	    "\n"
	    "Common Options (plan / bake):\n"
	    "  --tier <a|b>            Routed-expert tier: a = NVFP4 g16 (default), b = Official FP8 e4m3.\n"
	    "  --dense <int8|bf16>     Dense projection format: int8 per-channel (default) or bf16.\n"
	    "  --kv <bf16|fp8>         QSA KV cache format: bf16 lossless (default) or fp8 e4m3.\n"
	    "  --mtp <included|omitted>\n"
	    "                          Native MTP blk.40 layer inclusion (default: included).\n"
	    "  --dflash2 <included|omitted>\n"
	    "                          RadixArk DFlash2 BF16 drafter inclusion (default: included with MTP).\n"
	    "\n"
	    "Bake Options:\n"
	    "  --input <dir>           Hugging Face Qwen4-35B-A3B safetensors checkpoint directory.\n"
	    "  --dflash2-dir <dir>     Optional RadixArk DFlash2 safetensors checkpoint directory.\n"
	    "  --output <path.qw4i>    Output image path (for --card both: emits <stem>.card0.qw4i & .card1.qw4i).\n"
	    "  --card <0|1|both>       Target TP2 GPU rank(s) to emit (default: both).\n"
	    "  --threads <n>           Worker thread count in [1, {}] (default: {}).\n"
	    "\n"
	    "Verify Options:\n"
	    "  --image <path.qw4i>     Baked \"QW4I\" image file to verify.\n"
	    "  --inventory <mode>      auto (default) | core | mtp | all | manifest-only.\n"
	    "\n"
	    "General:\n"
	    "  -h, --help              Show this help and exit 0.\n"
	    "  -V, --version           Print version and exit 0.\n",
	    app_name, app_version, app_name, app_name, app_name, max_bake_threads, default_bake_threads);
}

/** Formats version banner for `hadal-bake`. */
export [[nodiscard]] auto format_version() -> std::string {
	return std::format("{} {} (Qwen4-35B-A3B TP2 sm_86, QW4I v{})\n", app_name, app_version, bake::image_version);
}

}
