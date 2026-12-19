// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake_app:run;

import std;
import engine.bake;
import engine.core;
import engine.file;
import engine.file_write;
import engine.model;
import engine.safetensors;
import engine.sha256;
import engine.thread_pool;
import :cli;

namespace engine::bake_app {

export struct CardBakeOutcome {
	bake::Card card;
	std::filesystem::path output_path;
	std::uint32_t tensor_count;
	std::uint64_t total_bytes;
	sha256::Digest content_digest;
};

export struct BakeReport {
	model::WeightTier tier;
	model::DenseFormat dense;
	model::KvFormat kv;
	bake::PleFormat ple;
	bake::DraftInclusion drafts;
	std::size_t shards_loaded;
	std::size_t excluded_tensors;
	CardBakeOutcome host_image;
	std::vector<CardBakeOutcome> cards;
};

export struct VerifyReport {
	std::filesystem::path image_path;
	bake::ImageHeader header;
	InventoryCheck requested_check;
	std::optional<bake::DraftInclusion> matched_inventory;
	std::size_t verified_entries;
};

template<class WriteFn>
[[nodiscard]] auto commit_qw4i(std::filesystem::path const& path, std::uint64_t total_bytes, WriteFn write_fn)
    -> core::Result<CardBakeOutcome, Error> {
	auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(parent, ec);
	if (ec) { return fail(Failure::OutputDirectoryFailed, std::format("creating '{}': {}", parent.string(), ec.message())); }
	auto output = file_write::Output::create(path, total_bytes);
	if (!output) { return std::unexpected(from_write_error(path, output.error())); }
	auto const hdr = write_fn(*output);
	if (!hdr) { return std::unexpected(from_write_error(path, hdr.error())); }
	if (auto const ok = std::move(*output).install(); !ok) { return std::unexpected(from_write_error(path, ok.error())); }
	return CardBakeOutcome{.card = hdr->card, .output_path = path, .tensor_count = hdr->tensor_count,
	                       .total_bytes = hdr->total_bytes, .content_digest = hdr->content_digest};
}

export [[nodiscard]] auto check_inventory(std::filesystem::path const& path, bake::ImageManifest const& image, bake::DraftInclusion drafts)
    -> core::Result<void, Error> {
	auto const& h = image.header;
	auto const expected = h.card == bake::Card::Host ? bake::expected_baked_host_entries(h.ple_format, drafts)
	                                                : bake::expected_baked_card_entries(h.tier, h.dense_format, drafts);
	auto const plan = bake::plan_resident(image.entries, expected);
	if (!plan) {
		return fail(Failure::InventoryMismatch, std::format("'{}': directory ({} entries) does not match the Qwen4 inventory",
		                                                    path.string(), image.entries.size()));
	}
	if (h.card == bake::Card::Host) { return {}; }
	auto const& budget = bake::budget_table.at(bake::budget_index(h.tier, h.dense_format, h.kv_format));
	if (!budget) { return fail(Failure::BakeFailed, std::format("'{}' has no compiled target for its KV format", path.string())); }
	// Checkpoint-dependent row escapes count toward the slab, while file-only tensors and holes do not.
	if (plan->bytes > bake::weights_vmm_bytes(*budget)) {
		return fail(Failure::BakeFailed, std::format("'{}' exceeds the card weight allocation", path.string()));
	}
	return {};
}

/** Streams materialized `payloads` atomically to `path` via the single `engine.bake` streaming encoder. */
export [[nodiscard]] auto write_qw4i_file(std::filesystem::path const& path, PlanOptions const& profile, bake::Card card,
                                    std::span<bake::NamedPayload const> payloads) -> core::Result<CardBakeOutcome, Error> {
	auto const layout = bake::plan_image_layout(profile.tier, profile.dense, profile.kv, profile.ple, card, payloads);
	if (!layout) { return fail(Failure::BakeFailed, std::format("'{}': {}", path.string(), describe_bake_failure(layout.error().failure))); }
	if (auto const ok = check_inventory(path, *layout, profile.drafts); !ok) { return std::unexpected(ok.error()); }
	return commit_qw4i(path, layout->header.total_bytes, [&](file_write::Output& sink) { return bake::encode_image_to(sink, *layout, payloads); });
}

[[nodiscard]] auto suffixed_output_path(std::filesystem::path const& base, std::string_view suffix) -> std::filesystem::path {
	auto const stem = base.extension() == ".qw4i" ? base.stem() : base.filename();
	auto const name = std::format("{}{}.qw4i", stem.string(), suffix);
	return base.parent_path().empty() ? std::filesystem::path{name} : base.parent_path() / name;
}

export [[nodiscard]] auto card_output_path(std::filesystem::path const& base, CardSelection sel, bake::Card card) -> std::filesystem::path {
	if (card == bake::Card::Host) { return suffixed_output_path(base, ".host"); }
	return sel != CardSelection::Both ? base : suffixed_output_path(base, card == bake::Card::Zero ? ".card0" : ".card1");
}

export [[nodiscard]] auto host_output_path(std::filesystem::path const& base) -> std::filesystem::path { return suffixed_output_path(base, ".host"); }

struct MappedShard { std::filesystem::path path; file::Mapping mapping; safetensors::File decoded; };
struct TensorLocation { std::size_t shard_index; std::size_t tensor_index; };

struct ShardIndex {
	std::vector<MappedShard> shards;
	std::unordered_map<std::string_view, TensorLocation> locations;

	[[nodiscard]] auto tensor_of(TensorLocation loc) const -> safetensors::Tensor const& {
		return shards.at(loc.shard_index).decoded.tensors.at(loc.tensor_index);
	}
	[[nodiscard]] auto raw_of(TensorLocation loc) const -> std::span<std::byte const> {
		auto const& t = tensor_of(loc);
		return shards.at(loc.shard_index).mapping.bytes().subspan(t.bytes.begin, t.bytes.end - t.bytes.begin);
	}
	[[nodiscard]] auto raw_of(std::string_view name) const -> std::span<std::byte const> { return raw_of(locations.at(name)); }
};

[[nodiscard]] auto collect_safetensors_paths(std::filesystem::path const& dir) -> core::Result<std::vector<std::filesystem::path>, Error> {
	auto ec = std::error_code{};
	if (!std::filesystem::is_directory(dir, ec) || ec) {
		return fail(Failure::InputDirectoryMissing, std::format("directory '{}' does not exist or is unreadable", dir.string()));
	}
	auto it = std::filesystem::directory_iterator{dir, ec};
	if (ec) { return fail(Failure::InputDirectoryMissing, std::format("cannot enumerate '{}': {}", dir.string(), ec.message())); }
	auto paths = std::vector<std::filesystem::path>{};
	for (; it != std::filesystem::directory_iterator{}; it.increment(ec)) {
		if (ec) { return fail(Failure::InputDirectoryMissing, std::format("error reading '{}': {}", dir.string(), ec.message())); }
		auto file_ec = std::error_code{};
		if (it->is_regular_file(file_ec) && !file_ec && it->path().extension() == ".safetensors") { paths.push_back(it->path()); }
	}
	std::ranges::sort(paths);
	if (paths.empty()) { return fail(Failure::NoSafetensorsFound, std::format("no .safetensors shards found in '{}'", dir.string())); }
	return paths;
}

[[nodiscard]] auto slice_tensor_bytes(safetensors::Tensor const& tensor, std::span<std::byte const> raw, bake::CardSlice const& slice)
    -> core::Result<std::vector<std::byte>, Error> {
	auto const elem = safetensors::element_bytes(tensor.dtype);
	if (slice.placement == bake::Placement::Replicated) { return std::vector<std::byte>{raw.begin(), raw.end()}; }
	if (slice.split_axis == 0) {
		auto tail = std::size_t{1};
		for (auto d = std::size_t{1}; d < tensor.shape.size(); ++d) { tail *= tensor.shape.at(d); }
		auto const row_bytes = tail * elem;
		auto out = std::vector<std::byte>{};
		for (auto s = std::uint8_t{0}; s < slice.slice_count; ++s) {
			auto const off = std::size_t{slice.slices.at(s).begin} * row_bytes;
			auto const len = std::size_t{slice.slices.at(s).length} * row_bytes;
			if (off > raw.size() || len > raw.size() - off) { return fail(Failure::BakeFailed, std::format("row slice out of bounds for '{}'", tensor.name)); }
			auto const span = raw.subspan(off, len);
			out.insert(out.end(), span.begin(), span.end());
		}
		return out;
	}
	if (tensor.shape.size() != 2 || slice.slice_count != 1) {
		return fail(Failure::BakeFailed, std::format("column slice requires rank-2 tensor for '{}'", tensor.name));
	}
	auto const rows = tensor.shape.at(0);
	auto const full_cols = tensor.shape.at(1);
	auto const col_begin = std::size_t{slice.slices.at(0).begin};
	auto const col_len = std::size_t{slice.slices.at(0).length};
	if (col_begin > full_cols || col_len > full_cols - col_begin) {
		return fail(Failure::BakeFailed, std::format("column slice out of bounds for '{}'", tensor.name));
	}
	auto out = std::vector<std::byte>{};
	out.reserve(rows * col_len * elem);
	for (auto row = std::size_t{0}; row < rows; ++row) {
		auto const span = raw.subspan(((row * full_cols) + col_begin) * elem, col_len * elem);
		out.insert(out.end(), span.begin(), span.end());
	}
	return out;
}

[[nodiscard]] auto f32_vec_to_bytes(std::span<float const> values) -> std::vector<std::byte> {
	auto out = std::vector<std::byte>{};
	out.reserve(values.size() * sizeof(float));
	for (auto const v : values) { core::append_le<float>(out, v); }
	return out;
}

[[nodiscard]] auto serialize_lm_head_meta(bake::LmHeadPlanes const& planes) -> std::vector<std::byte> {
	auto out = std::vector<std::byte>{};
	out.reserve(planes.row_meta.size() * sizeof(bake::LmHeadRowMeta) + planes.exceptions.size() * sizeof(bake::LmHeadException));
	for (auto const& m : planes.row_meta) {
		core::append_le<float>(out, m.scale); core::append_le<float>(out, m.l2_err);
		core::append_le<float>(out, m.max_err); core::append_le<float>(out, m.row_l2);
		core::append_le<std::uint32_t>(out, m.exception_begin); core::append_le<std::uint16_t>(out, m.exception_count);
		out.push_back(static_cast<std::byte>(m.max_exp)); out.push_back(static_cast<std::byte>(m.pad));
	}
	for (auto const& exc : planes.exceptions) { core::append_le<std::uint16_t>(out, exc.col); core::append_le<std::uint16_t>(out, exc.bf16_bits); }
	return out;
}

[[nodiscard]] auto check_tensor_finiteness(safetensors::Tensor const& t, std::span<std::byte const> raw) -> core::Result<void, Error> {
	if (t.dtype == safetensors::Dtype::Bf16) {
		for (auto off = std::size_t{0}; off < raw.size(); off += 2) {
			if (!bake::bf16_is_finite(core::read_le<std::uint16_t>(raw, off))) { return fail(Failure::BakeFailed, std::format("non-finite BF16 weight in '{}'", t.name)); }
		}
	} else if (t.dtype == safetensors::Dtype::F8E4M3) {
		for (auto const b : raw) {
			if (!bake::e4m3_is_finite(std::to_integer<std::uint8_t>(b))) { return fail(Failure::BakeFailed, std::format("non-finite E4M3 weight in '{}'", t.name)); }
		}
	} else if (t.dtype == safetensors::Dtype::F32) {
		for (auto off = std::size_t{0}; off < raw.size(); off += 4) {
			if (!std::isfinite(core::read_le<float>(raw, off))) { return fail(Failure::BakeFailed, std::format("non-finite FP32 value in '{}'", t.name)); }
		}
	}
	return {};
}

[[nodiscard]] auto validate_ple_metadata(ShardIndex const& idx) -> core::Result<void, Error> {
	auto const check_i64 = [&]<class T, model::Count N>(std::string_view suffix, model::Array<T, N> const& want_arr) -> core::Result<void, Error> {
		auto const name = std::format("model.language_model.layers.1.ple.ple_embedding.{}", suffix);
		auto const found = idx.locations.find(name);
		if (found == idx.locations.end()) { return fail(Failure::BakeFailed, std::format("missing PLE metadata tensor '{}'", name)); }
		auto const raw = idx.raw_of(found->second);
		if (raw.size() != N * sizeof(std::int64_t)) { return fail(Failure::BakeFailed, std::format("unexpected byte size for PLE {}", suffix)); }
		for (auto i = std::size_t{0}; i < N; ++i) {
			auto const got = core::read_le<std::int64_t>(raw, i * sizeof(std::int64_t));
			auto const want = core::narrow<std::int64_t>(want_arr[i]);
			if (got != want) { return fail(Failure::BakeFailed, std::format("PLE {}[{}] mismatch: checkpoint has {}, model.h expects {}", suffix, i, got, want)); }
		}
		return {};
	};
	if (auto const ok = check_i64("layer_multipliers", model::ple_layer_multipliers); !ok) { return ok; }
	if (auto const ok = check_i64("ngram_heads_offsets", model::ple_head_offsets); !ok) { return ok; }
	return check_i64("ngram_heads_vocab_sizes", model::ple_primes);
}

enum class PleFilter : std::uint8_t { All, OnlyPle, ExcludePle };
enum class ExpertProj : std::uint8_t { Gate, Up, Down };
enum class ExpertSource : std::uint8_t { SplitPerExpert, FusedBf16Mtp };
constexpr auto expert_proj_names = core::EnumMap<ExpertProj, 3>{{{{"gate_proj", ExpertProj::Gate}, {"up_proj", ExpertProj::Up}, {"down_proj", ExpertProj::Down}}}};
static_assert(expert_proj_names.valid_unique());

struct ExpertGroupTask { std::string layer_prefix; ExpertProj proj; ExpertSource source; };

[[nodiscard]] auto pack_expert_group(ExpertGroupTask const& task, model::WeightTier tier, bake::Card card, ShardIndex const& idx,
                                     std::vector<bake::CardSlice> const& slices,
                                     std::unordered_map<std::string_view, std::size_t> const& slice_index)
    -> core::Result<std::vector<bake::NamedPayload>, Error> {
	auto const slice_named = [&](std::string_view name) {
		auto const loc = idx.locations.at(name);
		return slice_tensor_bytes(idx.tensor_of(loc), idx.raw_of(loc), slices.at(slice_index.at(name)));
	};
	auto constexpr num_experts = core::narrow<std::uint32_t>(model::num_experts);
	auto constexpr hidden_u32 = core::narrow<std::uint32_t>(model::hidden);
	auto constexpr half_inter = core::narrow<std::uint32_t>(model::moe_inter_per_card);
	auto const card_idx = card == bake::Card::Zero ? std::size_t{0} : std::size_t{1};
	auto const card_rows = task.proj == ExpertProj::Down ? hidden_u32 : half_inter;
	auto const card_cols = task.proj == ExpertProj::Down ? half_inter : hidden_u32;
	auto const proj_name = expert_proj_names.name(task.proj);
	auto const out_base = std::format("{}mlp.experts.{}", task.layer_prefix, proj_name);
	auto emitted = std::vector<bake::NamedPayload>{};

	if (tier == model::WeightTier::TierA_NvFp4) {
		auto const w_bytes = std::size_t{card_rows} * (std::size_t{card_cols} / 2);
		auto const s_bytes = std::size_t{card_rows} * (std::size_t{card_cols} / model::nvfp4_scale_group);
		auto all_w = std::vector<std::byte>(model::num_experts * w_bytes);
		auto all_s = std::vector<std::byte>(model::num_experts * s_bytes);
		auto all_s2 = std::vector<std::byte>{};
		all_s2.reserve(model::num_experts * sizeof(float));
		auto const append_nvfp4 = [&](std::size_t e, bake::PackedNvFp4 const& p) {
			core::invariant(p.packed_weights.size() == w_bytes && p.packed_scales.size() == s_bytes);
			std::ranges::copy(p.packed_weights, all_w.begin() + core::narrow<std::ptrdiff_t>(e * w_bytes));
			for (auto i = std::size_t{0}; i < s_bytes; ++i) { all_s.at((e * s_bytes) + i) = static_cast<std::byte>(p.packed_scales.at(i)); }
			core::append_le<float>(all_s2, p.scale_2);
		};
		if (task.source == ExpertSource::FusedBf16Mtp) {
			auto const raw = idx.raw_of(std::format("{}mlp.experts.{}", task.layer_prefix, task.proj == ExpertProj::Down ? "down_proj" : "gate_up_proj"));
			auto bf16 = std::vector<std::uint16_t>(std::size_t{card_rows} * card_cols, 0);
			for (auto e = std::size_t{0}; e < model::num_experts; ++e) {
				if (task.proj == ExpertProj::Down) {
					auto const e_off = e * model::hidden * model::moe_inter * 2;
					for (auto r = std::size_t{0}; r < model::hidden; ++r) {
						auto const r_off = e_off + (((r * model::moe_inter) + (card_idx * model::moe_inter_per_card)) * 2);
						for (auto c = std::size_t{0}; c < model::moe_inter_per_card; ++c) { bf16.at((r * model::moe_inter_per_card) + c) = core::read_le<std::uint16_t>(raw, r_off + (c * 2)); }
					}
				} else {
					auto const row_begin = (task.proj == ExpertProj::Up ? model::moe_inter : std::size_t{0}) + (card_idx * model::moe_inter_per_card);
					auto const off = ((e * 2 * model::moe_inter) + row_begin) * model::hidden * 2;
					for (auto i = std::size_t{0}; i < bf16.size(); ++i) { bf16.at(i) = core::read_le<std::uint16_t>(raw, off + (i * 2)); }
				}
				auto const p = bake::quantize_and_repack_nvfp4_g16(bf16, card_rows, card_cols);
				if (!p) { return fail(Failure::BakeFailed, std::format("quantize_and_repack_nvfp4_g16 '{}' expert {}: {}", out_base, e, describe_bake_failure(p.error().failure))); }
				append_nvfp4(e, *p);
			}
		} else {
			for (auto e = std::size_t{0}; e < model::num_experts; ++e) {
				auto const base = std::format("{}mlp.experts.{}.{}", task.layer_prefix, e, proj_name);
				auto const w_name = std::format("{}.weight", base);
				auto const w_sl = slice_named(w_name);
				if (!w_sl) { return std::unexpected(w_sl.error()); }
				auto const s_sl = slice_named(std::format("{}.weight_scale", base));
				if (!s_sl) { return std::unexpected(s_sl.error()); }
				auto const s2_name = std::format("{}.weight_scale_2", base);
				auto const s2_raw = idx.raw_of(s2_name);
				if (s2_raw.size() != sizeof(float)) { return fail(Failure::BakeFailed, std::format("invalid scalar size for '{}'", s2_name)); }
				auto const p = bake::repack_nvfp4_g16(core::decode_le_vec<std::uint8_t>(*w_sl), core::decode_le_vec<std::uint8_t>(*s_sl),
				                                      core::read_le<float>(s2_raw, 0), card_rows, card_cols);
				if (!p) { return fail(Failure::BakeFailed, std::format("repack_nvfp4_g16 '{}': {}", w_name, describe_bake_failure(p.error().failure))); }
				append_nvfp4(e, *p);
			}
		}
		emitted.reserve(3);
		emitted.push_back({.name = std::format("{}.weight", out_base), .kind = bake::TensorKind::NvFp4G16, .rows = num_experts * card_rows, .cols = card_cols, .payload = std::move(all_w)});
		emitted.push_back({.name = std::format("{}.weight_scale", out_base), .kind = bake::TensorKind::NvFp4G16, .rows = num_experts * card_rows,
		                   .cols = core::narrow<std::uint32_t>(std::size_t{card_cols} / model::nvfp4_scale_group), .payload = std::move(all_s)});
		emitted.push_back({.name = std::format("{}.weight_scale_2", out_base), .kind = bake::TensorKind::Fp32Raw, .rows = num_experts, .cols = 1, .payload = std::move(all_s2)});
		return emitted;
	}

	auto const w_bytes = std::size_t{card_rows} * card_cols;
	auto const s_rows = core::narrow<std::uint32_t>(model::divide_up(card_rows, model::fp8_scale_block));
	auto const s_cols = core::narrow<std::uint32_t>(model::divide_up(card_cols, model::fp8_scale_block));
	auto all_w = std::vector<std::byte>(model::num_experts * w_bytes);
	auto all_scales = std::vector<std::byte>{};
	all_scales.reserve(model::num_experts * s_rows * s_cols * sizeof(float));
	for (auto e = std::size_t{0}; e < model::num_experts; ++e) {
		auto const base = std::format("{}mlp.experts.{}.{}", task.layer_prefix, e, proj_name);
		auto const w_name = std::format("{}.weight", base);
		auto const w_sl = slice_named(w_name);
		if (!w_sl) { return std::unexpected(w_sl.error()); }
		auto const s_sl = slice_named(std::format("{}.weight_scale_inv", base));
		if (!s_sl) { return std::unexpected(s_sl.error()); }
		auto const p = bake::repack_fp8_e4m3(core::decode_le_vec<std::uint8_t>(*w_sl), core::decode_le_vec<float>(*s_sl), card_rows, card_cols);
		if (!p) { return fail(Failure::BakeFailed, std::format("repack_fp8_e4m3 '{}': {}", w_name, describe_bake_failure(p.error().failure))); }
		core::invariant(p->packed.size() == w_bytes);
		std::ranges::copy(p->packed, all_w.begin() + core::narrow<std::ptrdiff_t>(e * w_bytes));
		for (auto const sc : p->block_scales) { core::append_le<float>(all_scales, sc); }
	}
	emitted.reserve(2);
	emitted.push_back({.name = std::format("{}.weight", out_base), .kind = bake::TensorKind::Fp8E4m3Block128, .rows = num_experts * card_rows, .cols = card_cols, .payload = std::move(all_w)});
	emitted.push_back({.name = std::format("{}.weight_scale_inv", out_base), .kind = bake::TensorKind::Fp32Raw, .rows = num_experts * s_rows, .cols = s_cols, .payload = std::move(all_scales)});
	return emitted;
}

[[nodiscard]] auto pack_dense_slice(bake::CardSlice const& s, safetensors::Tensor const& tensor, std::span<std::byte const> raw)
    -> core::Result<std::vector<bake::NamedPayload>, Error> {
	auto sliced = slice_tensor_bytes(tensor, raw, s);
	if (!sliced) { return std::unexpected(std::move(sliced.error())); }
	auto emitted = std::vector<bake::NamedPayload>{};
	switch (s.target_kind) {
	case bake::TensorKind::Bf16Raw:
	case bake::TensorKind::Fp32Raw: {
		if (auto const ok = check_tensor_finiteness(tensor, *sliced); !ok) { return std::unexpected(ok.error()); }
		auto payload = std::move(*sliced);
		if (s.target_kind == bake::TensorKind::Fp32Raw && tensor.dtype == safetensors::Dtype::Bf16) {
			auto const words = core::decode_le_vec<std::uint16_t>(payload);
			auto floats = std::vector<float>{};
			floats.reserve(words.size());
			for (auto const bits : words) { floats.push_back(bake::bf16_to_float(bits)); }
			payload = f32_vec_to_bytes(floats);
		}
		emitted.push_back({.name = s.name, .kind = s.target_kind, .rows = s.card_rows, .cols = s.card_cols, .payload = std::move(payload)});
		return emitted;
	}
	case bake::TensorKind::Bf16Mma: {
		auto p = bake::repack_bf16(core::decode_le_vec<std::uint16_t>(*sliced), s.card_rows, s.card_cols);
		if (!p) { return fail(Failure::BakeFailed, std::format("repack_bf16 '{}': {}", s.name, describe_bake_failure(p.error().failure))); }
		emitted.push_back({.name = s.name, .kind = bake::TensorKind::Bf16Mma, .rows = p->rows, .cols = p->cols, .payload = std::move(p->packed)});
		return emitted;
	}
	case bake::TensorKind::Int8PerChan: {
		auto p = bake::quantize_and_repack_int8_per_chan(core::decode_le_vec<std::uint16_t>(*sliced), s.card_rows, s.card_cols);
		if (!p) { return fail(Failure::BakeFailed, std::format("quantize_int8 '{}': {}", s.name, describe_bake_failure(p.error().failure))); }
		emitted.reserve(2);
		emitted.push_back({.name = s.name, .kind = bake::TensorKind::Int8PerChan, .rows = p->rows, .cols = p->cols, .payload = std::move(p->packed)});
		emitted.push_back({.name = std::format("{}.row_scales", s.name), .kind = bake::TensorKind::Fp32Raw, .rows = p->rows, .cols = 1, .payload = f32_vec_to_bytes(p->row_scales)});
		return emitted;
	}
	case bake::TensorKind::LmHeadPlaneHi4: {
		auto p = bake::encode_lm_head_planes(core::decode_le_vec<std::uint16_t>(*sliced), s.card_rows, s.card_cols);
		if (!p) { return fail(Failure::BakeFailed, std::format("encode_lm_head_planes '{}': {}", s.name, describe_bake_failure(p.error().failure))); }
		auto meta = serialize_lm_head_meta(*p);
		emitted.reserve(4);
		emitted.push_back({.name = std::format("{}.hi4", s.name), .kind = bake::TensorKind::LmHeadPlaneHi4, .rows = p->rows, .cols = p->cols, .payload = std::move(p->hi4)});
		emitted.push_back({.name = std::format("{}.mid4", s.name), .kind = bake::TensorKind::LmHeadPlaneMid4, .rows = p->rows, .cols = p->cols, .payload = std::move(p->mid4)});
		emitted.push_back({.name = std::format("{}.lo8", s.name), .kind = bake::TensorKind::LmHeadPlaneLo8, .rows = p->rows, .cols = p->cols, .payload = std::move(p->lo8)});
		emitted.push_back({.name = std::format("{}.meta", s.name), .kind = bake::TensorKind::LmHeadMeta, .rows = p->rows,
		                   .cols = core::narrow<std::uint32_t>(p->exceptions.size()), .payload = std::move(meta)});
		return emitted;
	}
	case bake::TensorKind::NvFp4G16: case bake::TensorKind::Fp8E4m3Block128: case bake::TensorKind::LmHeadPlaneMid4:
	case bake::TensorKind::LmHeadPlaneLo8: case bake::TensorKind::LmHeadMeta: case bake::TensorKind::Fp8Raw:
		return fail(Failure::BakeFailed, std::format("unexpected standalone kind for '{}'", s.name));
	}
	std::unreachable();
}

/** Validates safetensors shards, streams `<stem>.host.qw4i`, repacks TP2 GPU slices in parallel, and commits card `.qw4i` image(s). */
export [[nodiscard]] auto run_bake(BakeOptions const& options) -> core::Result<BakeReport, Error> {
	auto const& profile = options.profile;
	auto const ple_format = profile.ple;

	struct ShardSource { std::vector<std::filesystem::path> paths; PleFilter filter; };
	auto sources = std::vector<ShardSource>{};
	auto total_shards = std::size_t{0};
	auto const add_source = [&](std::filesystem::path const& dir, PleFilter filter) -> core::Result<void, Error> {
		auto found = collect_safetensors_paths(dir);
		if (!found) { return std::unexpected(found.error()); }
		total_shards += found->size();
		sources.push_back({.paths = std::move(*found), .filter = filter});
		return {};
	};
	// Validate every configured input directory before mapping any shard.
	if (auto const ok = add_source(options.input_dir, options.ple_from_dir ? PleFilter::ExcludePle : PleFilter::All); !ok) { return std::unexpected(ok.error()); }
	if (options.dflash2_dir) { if (auto const ok = add_source(*options.dflash2_dir, PleFilter::All); !ok) { return std::unexpected(ok.error()); } }
	if (options.ple_from_dir) { if (auto const ok = add_source(*options.ple_from_dir, PleFilter::OnlyPle); !ok) { return std::unexpected(ok.error()); } }

	auto decoder = safetensors::Decoder::make();
	if (!decoder) {
		return fail(Failure::SafetensorsInvalid, std::format("creating safetensors decoder: {}", describe_safetensors_failure(decoder.error().failure)));
	}
	auto index = ShardIndex{};
	index.shards.reserve(total_shards);
	auto all_tensors = std::vector<safetensors::Tensor>{};
	for (auto const& src : sources) {
		for (auto const& path : src.paths) {
			auto mapped = file::Mapping::open(path);
			if (!mapped) { return std::unexpected(from_file_error(path, mapped.error())); }
			auto decoded = decoder->decode(mapped->bytes());
			if (!decoded) { return fail(Failure::SafetensorsInvalid, std::format("'{}': {}", path.string(), describe_safetensors_failure(decoded.error().failure))); }
			auto const shard_idx = index.shards.size();
			index.shards.push_back({.path = path, .mapping = std::move(*mapped), .decoded = std::move(*decoded)});
			auto const& tensors = index.shards.at(shard_idx).decoded.tensors;
			for (auto tidx = std::size_t{0}; tidx < tensors.size(); ++tidx) {
				auto const& t = tensors.at(tidx);
				auto const is_ple = t.name.starts_with("model.language_model.layers.1.ple.ple_embedding.");
				if ((src.filter == PleFilter::OnlyPle && !is_ple) || (src.filter == PleFilter::ExcludePle && is_ple)) { continue; }
				if (!index.locations.emplace(t.name, TensorLocation{.shard_index = shard_idx, .tensor_index = tidx}).second) {
					return fail(Failure::BakeFailed, std::format("duplicate tensor '{}' across safetensors shards", t.name));
				}
				all_tensors.push_back(t);
			}
		}
	}

	auto const plan = bake::plan_shards(all_tensors, profile.tier, profile.dense, ple_format, profile.drafts);
	if (!plan) { return fail(Failure::BakeFailed, std::format("shard planning failed: {}", describe_bake_failure(plan.error().failure))); }
	if (auto const ok = validate_ple_metadata(index); !ok) { return std::unexpected(ok.error()); }

	auto const target_threads = options.threads.value_or(default_bake_threads);
	auto pool = thread_pool::Pool{target_threads > 0 ? target_threads - 1 : std::size_t{0}};
	auto host_checks = std::vector<core::Result<void, Error>>(
	    plan->host_tensors.size(), std::unexpected(Error{.failure = Failure::BakeFailed, .detail = "uninitialized"}));
	pool.share(plan->host_tensors.size(), [&](std::size_t i) {
		auto const loc = index.locations.at(plan->host_tensors.at(i));
		host_checks.at(i) = check_tensor_finiteness(index.tensor_of(loc), index.raw_of(loc));
	});
	for (auto& chk : host_checks) { if (!chk) { return std::unexpected(std::move(chk.error())); } }

	auto ple_scale_val = 1.0F;
	if (ple_format == bake::PleFormat::Fp8E4m3) {
		auto const loc = index.locations.at(bake::host_ple_scale_name);
		auto const dtype = index.tensor_of(loc).dtype;
		auto const scale_raw = index.raw_of(loc);
		if (dtype == safetensors::Dtype::F32 && scale_raw.size() == sizeof(float)) { ple_scale_val = core::read_le<float>(scale_raw, 0); }
		else if (dtype == safetensors::Dtype::Bf16 && scale_raw.size() == sizeof(std::uint16_t)) { ple_scale_val = bake::bf16_to_float(core::read_le<std::uint16_t>(scale_raw, 0)); }
		else { return fail(Failure::BakeFailed, "unexpected dtype/size for PLE ngram_embedding.weight_scale"); }
		if (!std::isfinite(ple_scale_val) || ple_scale_val <= 0.0F) { return fail(Failure::BakeFailed, std::format("invalid PLE weight_scale {}", ple_scale_val)); }
	}
	auto ple_scale_bytes = std::vector<std::byte>{};
	core::append_le<float>(ple_scale_bytes, ple_scale_val);

	// Stream `<stem>.host.qw4i` directly from mmap'd safetensors shards through `bake::write_image_to` without copying 20-40 GiB to heap.
	auto host_metas = std::vector<bake::TensorMetaView>{};
	auto host_chunks = std::vector<std::vector<std::span<std::byte const>>>{};
	auto const add_host = [&](std::string_view name, bake::TensorKind kind, std::size_t rows, std::size_t cols, std::vector<std::span<std::byte const>> chunks) {
		auto total = std::uint64_t{0};
		for (auto const sp : chunks) { total += core::narrow<std::uint64_t>(sp.size()); }
		host_metas.push_back({.name = name, .kind = kind, .rows = core::narrow<std::uint32_t>(rows), .cols = core::narrow<std::uint32_t>(cols), .bytes = total});
		host_chunks.push_back(std::move(chunks));
	};
	add_host(bake::host_embed_tokens_name, bake::TensorKind::Bf16Raw, model::vocab, model::hidden, {index.raw_of(bake::host_embed_tokens_name)});
	auto ple_chunks = std::vector<std::span<std::byte const>>{};
	ple_chunks.reserve(model::ple_shard_count);
	for (auto i = std::size_t{0}; i < model::ple_shard_count; ++i) {
		ple_chunks.push_back(index.raw_of(std::format("model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_{}.weight", model::ple_layer_idx, i)));
	}
	add_host(bake::host_ple_table_name, ple_format == bake::PleFormat::Fp8E4m3 ? bake::TensorKind::Fp8Raw : bake::TensorKind::Bf16Raw,
	         model::ple_total_rows, model::ple_head_dim, std::move(ple_chunks));
	add_host(bake::host_ple_scale_name, bake::TensorKind::Fp32Raw, 1, 1, {ple_scale_bytes});
	if (profile.drafts == bake::DraftInclusion::WithMtpAndDflash2) {
		add_host(bake::host_df2_pred_codebook_name, bake::TensorKind::Bf16Raw, model::vocab, model::df2_sel_rank, {index.raw_of(bake::host_df2_pred_codebook_name)});
	}

	auto const host_path = host_output_path(options.output_path);
	auto const host_layout = bake::plan_image_layout(profile.tier, profile.dense, profile.kv, ple_format, bake::Card::Host, host_metas);
	if (!host_layout) { return fail(Failure::BakeFailed, std::format("'{}': {}", host_path.string(), describe_bake_failure(host_layout.error().failure))); }
	if (auto const ok = check_inventory(host_path, *host_layout, profile.drafts); !ok) { return std::unexpected(ok.error()); }
	auto host_outcome = commit_qw4i(host_path, host_layout->header.total_bytes, [&](file_write::Output& sink) {
		return bake::write_image_to(sink, *host_layout, [&](std::size_t i, bake::ChunkWriter<file_write::Output>& chunk) -> core::Result<void, file_write::WriteError> {
			for (auto const sp : host_chunks.at(i)) { if (auto const ok = chunk.write(sp); !ok) { return ok; } }
			return {};
		});
	});
	if (!host_outcome) { return std::unexpected(host_outcome.error()); }

	auto const target_cards = options.cards == CardSelection::Zero ? std::vector{bake::Card::Zero}
	                          : options.cards == CardSelection::One ? std::vector{bake::Card::One}
	                                                                : std::vector{bake::Card::Zero, bake::Card::One};
	auto expert_tasks = std::vector<ExpertGroupTask>{};
	expert_tasks.reserve((model::layers + 1) * 3);
	auto const push_experts = [&](std::string const& prefix, ExpertSource src) {
		for (auto const proj : {ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down}) { expert_tasks.push_back({.layer_prefix = prefix, .proj = proj, .source = src}); }
	};
	for (auto l = std::size_t{0}; l < model::layers; ++l) { push_experts(std::format("model.language_model.layers.{}.", l), ExpertSource::SplitPerExpert); }
	if (profile.drafts != bake::DraftInclusion::CoreOnly) {
		push_experts("mtp.layers.0.", profile.tier == model::WeightTier::TierA_NvFp4 ? ExpertSource::FusedBf16Mtp : ExpertSource::SplitPerExpert);
	}

	auto outcomes = std::vector<CardBakeOutcome>{};
	outcomes.reserve(target_cards.size());
	for (auto const card : target_cards) {
		auto const& slices = card == bake::Card::Zero ? plan->card_zero : plan->card_one;
		auto slice_index = std::unordered_map<std::string_view, std::size_t>{};
		slice_index.reserve(slices.size());
		auto dense_indices = std::vector<std::size_t>{};
		dense_indices.reserve(1024);
		for (auto i = std::size_t{0}; i < slices.size(); ++i) {
			slice_index.emplace(slices.at(i).name, i);
			if (!bake::is_routed_expert_source(slices.at(i).name)) { dense_indices.push_back(i); }
		}
		auto const total_tasks = dense_indices.size() + expert_tasks.size();
		auto task_outputs = std::vector<core::Result<std::vector<bake::NamedPayload>, Error>>(
		    total_tasks, std::unexpected(Error{.failure = Failure::BakeFailed, .detail = "uninitialized"}));
		pool.share(total_tasks, [&](std::size_t pos) {
			if (pos >= dense_indices.size()) {
				task_outputs.at(pos) = pack_expert_group(expert_tasks.at(pos - dense_indices.size()), profile.tier, card, index, slices, slice_index);
				return;
			}
			auto const& s = slices.at(dense_indices.at(pos));
			auto const loc = index.locations.at(s.name);
			task_outputs.at(pos) = pack_dense_slice(s, index.tensor_of(loc), index.raw_of(loc));
		});
		auto payloads = std::vector<bake::NamedPayload>{};
		payloads.reserve(2048);
		for (auto& res : task_outputs) {
			if (!res) { return std::unexpected(std::move(res.error())); }
			for (auto& item : *res) { payloads.push_back(std::move(item)); }
		}
		auto written = write_qw4i_file(card_output_path(options.output_path, options.cards, card), profile, card, payloads);
		if (!written) { return std::unexpected(std::move(written.error())); }
		outcomes.push_back(std::move(*written));
	}
	if (options.cards == CardSelection::Both) {
		auto source = sha256::Hasher{};
		for (auto const& shard : index.shards) { source.update(sha256::digest(shard.mapping.bytes()).bytes); }
		auto const record = bake::bundle_manifest({.zero = outcomes[0].content_digest, .one = outcomes[1].content_digest,
		                                           .host = host_outcome->content_digest}, std::move(source).finish());
		auto const path = suffixed_output_path(options.output_path, ".bundle");
		auto file = file_write::Output::create(path, record.size());
		if (!file) { return std::unexpected(from_write_error(path, file.error())); }
		if (auto const r = file->write(0, record); !r) { return std::unexpected(from_write_error(path, r.error())); }
		if (auto const r = std::move(*file).install(); !r) { return std::unexpected(from_write_error(path, r.error())); }
	}
	return BakeReport{.tier = profile.tier, .dense = profile.dense, .kv = profile.kv, .ple = ple_format, .drafts = profile.drafts,
	                  .shards_loaded = index.shards.size(), .excluded_tensors = plan->excluded_tensors.size(),
	                  .host_image = std::move(*host_outcome), .cards = std::move(outcomes)};
}

/** Opens and verifies a `"QW4I"` image's framing, alignment, SHA-256 digest, payload bounds, and Qwen4 inventory. */
export [[nodiscard]] auto verify_image(VerifyOptions const& options) -> core::Result<VerifyReport, Error> {
	auto const mapped = file::Mapping::open(options.image_path);
	if (!mapped) { return std::unexpected(from_file_error(options.image_path, mapped.error())); }
	auto const manifest = bake::decode_image_manifest(mapped->bytes());
	if (!manifest) { return fail(Failure::BakeFailed, std::format("'{}': {}", options.image_path.string(), describe_bake_failure(manifest.error().failure))); }
	auto matched = std::optional<bake::DraftInclusion>{};
	switch (options.inventory) {
	case InventoryCheck::ManifestOnly: break;
	case InventoryCheck::CoreOnly: matched = bake::DraftInclusion::CoreOnly; break;
	case InventoryCheck::WithMtp: matched = bake::DraftInclusion::WithMtp; break;
	case InventoryCheck::WithMtpAndDflash2: matched = bake::DraftInclusion::WithMtpAndDflash2; break;
	case InventoryCheck::Auto: {
		// Host inventories distinguish DFlash2 only. Core and MTP have identical host assets.
		constexpr auto codebook = bake::hash_tensor_name(bake::host_df2_pred_codebook_name);
		matched = manifest->header.card != bake::Card::Host ? bake::card_drafts(manifest->entries)
		          : std::ranges::contains(manifest->entries, codebook, &bake::TensorEntry::name_hash)
		              ? bake::DraftInclusion::WithMtpAndDflash2 : bake::DraftInclusion::WithMtp;
		break;
	}
	}
	if (matched) {
		if (auto const ok = check_inventory(options.image_path, *manifest, *matched); !ok) { return std::unexpected(ok.error()); }
	}
	return VerifyReport{.image_path = options.image_path, .header = manifest->header, .requested_check = options.inventory,
	                    .matched_inventory = matched, .verified_entries = manifest->entries.size()};
}

constexpr auto card_names = core::EnumMap<bake::Card, 3>{{{{"card0", bake::Card::Zero}, {"card1", bake::Card::One}, {"host", bake::Card::Host}}}};
constexpr auto tier_shorts = core::EnumMap<model::WeightTier, 2>{{{{"tier-a (nvfp4)", model::WeightTier::TierA_NvFp4}, {"tier-b (fp8)", model::WeightTier::TierB_OfficialFp8}}}};
constexpr auto dense_shorts = core::EnumMap<model::DenseFormat, 2>{{{{"int8", model::DenseFormat::Int8PerChan}, {"bf16", model::DenseFormat::Bf16}}}};
constexpr auto kv_shorts = core::EnumMap<model::KvFormat, 2>{{{{"bf16", model::KvFormat::Bf16}, {"fp8", model::KvFormat::Fp8E4m3}}}};
constexpr auto ple_shorts = core::EnumMap<bake::PleFormat, 2>{{{{"bf16", bake::PleFormat::Bf16}, {"fp8", bake::PleFormat::Fp8E4m3}}}};
constexpr auto inv_shorts = core::EnumMap<bake::DraftInclusion, 3>{{{
    {"core", bake::DraftInclusion::CoreOnly}, {"core+mtp", bake::DraftInclusion::WithMtp}, {"core+mtp+dflash2", bake::DraftInclusion::WithMtpAndDflash2},
}}};
static_assert(card_names.valid_unique() && tier_shorts.valid_unique() && dense_shorts.valid_unique() && kv_shorts.valid_unique() &&
              ple_shorts.valid_unique() && inv_shorts.valid_unique());

export [[nodiscard]] auto format_verify_report(VerifyReport const& r) -> std::string {
	return std::format(
	    "VERIFIED QW4I: {}\n  Version:      {}\n  Tier / Dense: {} / {}\n  KV / PLE:     {} / {}\n  Domain:       {}\n"
	    "  Entries:      {} (all 128 B aligned, non-overlapping, in-bounds)\n  Inventory:    {}\n  Total Bytes:  {} (payload offset {})\n  SHA-256:      {}\n",
	    r.image_path.string(), r.header.version, tier_shorts.name(r.header.tier), dense_shorts.name(r.header.dense_format),
	    kv_shorts.name(r.header.kv_format), ple_shorts.name(r.header.ple_format), card_names.name(r.header.card), r.verified_entries,
	    r.matched_inventory ? inv_shorts.name(*r.matched_inventory) : std::string_view{"manifest-only"},
	    r.header.total_bytes, r.header.payload_offset, r.header.content_digest);
}

export [[nodiscard]] auto format_bake_report(BakeReport const& r) -> std::string {
	auto out = std::format("BAKED QW4I: tier={}, dense={}, kv={}, ple={}, shards={}, excluded={}\n", tier_shorts.name(r.tier),
	                       dense_shorts.name(r.dense), kv_shorts.name(r.kv), ple_shorts.name(r.ple), r.shards_loaded, r.excluded_tensors);
	auto const line = [&](CardBakeOutcome const& item) {
		out.append(std::format("  {:<5} {} ({} entries, {} bytes, sha256={})\n", card_names.name(item.card), item.output_path.string(),
		                       item.tensor_count, item.total_bytes, item.content_digest));
	};
	line(r.host_image);
	for (auto const& c : r.cards) { line(c); }
	return out;
}

}
