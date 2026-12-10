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
import :error;
import :plan;

namespace engine::bake_app {

/** Outcome of baking one card's `"QW4I"` image to disk. */
export struct CardBakeOutcome {
	bake::Card card;
	std::filesystem::path output_path;
	std::uint32_t tensor_count;
	std::uint64_t total_bytes;
	sha256::Digest content_digest;
};

/** Validated host-pinned table digest summary produced alongside per-card `"QW4I"` images. */
export struct HostTensorDigest {
	std::string name;
	std::uint64_t bytes;
	sha256::Digest digest;
};

/** Complete result of `run_bake`. */
export struct BakeReport {
	bake::WeightTier tier;
	bake::DenseFormat dense;
	bake::DraftInclusion drafts;
	std::size_t shards_loaded;
	std::size_t excluded_visual_tensors;
	std::vector<HostTensorDigest> host_tensors;
	std::vector<CardBakeOutcome> cards;
};

/** Complete result of `verify_image`. */
export struct VerifyReport {
	std::filesystem::path image_path;
	bake::ImageHeader header;
	InventoryCheck requested_check;
	std::optional<bake::DraftInclusion> matched_inventory;
	std::size_t verified_entries;
};

[[nodiscard]] constexpr auto align_up_u64(std::uint64_t value, std::uint64_t alignment) -> std::uint64_t {
	return ((value + alignment - 1U) / alignment) * alignment;
}

auto append_u16_le(std::vector<std::byte>& out, std::uint16_t value) -> void {
	auto const widened = std::uint32_t{value};
	out.push_back(static_cast<std::byte>(widened & 0xffU));
	out.push_back(static_cast<std::byte>((widened >> 8U) & 0xffU));
}

auto append_u32_le(std::vector<std::byte>& out, std::uint32_t value) -> void {
	for (auto idx = std::size_t{0}; idx < 4; ++idx) {
		out.push_back(static_cast<std::byte>((value >> (std::size_t{8} * idx)) & 0xffU));
	}
}

auto append_u64_le(std::vector<std::byte>& out, std::uint64_t value) -> void {
	for (auto idx = std::size_t{0}; idx < 8; ++idx) {
		out.push_back(static_cast<std::byte>((value >> (std::size_t{8} * idx)) & 0xffU));
	}
}

auto append_f32_le(std::vector<std::byte>& out, float value) -> void {
	append_u32_le(out, std::bit_cast<std::uint32_t>(value));
}

[[nodiscard]] auto read_u16_le_bytes(std::span<std::byte const> bytes, std::size_t offset) -> std::uint16_t {
	auto const lo = std::to_integer<std::uint16_t>(bytes[offset]);
	auto const hi = std::to_integer<std::uint16_t>(bytes[offset + 1]);
	return core::narrow<std::uint16_t>(static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 8U));
}

[[nodiscard]] auto read_f32_le_bytes(std::span<std::byte const> bytes, std::size_t offset) -> float {
	auto word = std::uint32_t{0};
	for (auto idx = std::size_t{0}; idx < 4; ++idx) {
		word |= std::to_integer<std::uint32_t>(bytes[offset + idx]) << (std::size_t{8} * idx);
	}
	return std::bit_cast<float>(word);
}

/**
 * Streams `payloads` directly into an atomic `"QW4I"` file via `engine.file_write` while computing the exact SHA-256
 * content digest bit-for-bit identically to `engine::bake::encode_image`, without duplicating the whole image in RAM.
 */
export [[nodiscard]] auto write_qw4i_file(std::filesystem::path const& path, bake::WeightTier tier, bake::DenseFormat dense_format,
                                          bake::Card card, std::span<bake::NamedPayload const> payloads)
    -> core::Result<CardBakeOutcome, Error> {
	auto seen = std::unordered_set<std::uint64_t>{};
	seen.reserve(payloads.size());
	auto entries = std::vector<bake::TensorEntry>{};
	entries.reserve(payloads.size());

	auto const directory_bytes = std::uint64_t{payloads.size()} * bake::directory_entry_bytes;
	auto const payload_start = align_up_u64(bake::header_bytes + directory_bytes, bake::tensor_alignment);
	auto cursor = payload_start;

	for (auto const& item : payloads) {
		auto const name_hash = bake::hash_tensor_name(item.name);
		if (!seen.insert(name_hash).second) {
			return fail(Failure::BakeFailed, std::format("duplicate tensor '{}' in QW4I image", item.name));
		}
		cursor = align_up_u64(cursor, bake::tensor_alignment);
		entries.push_back(bake::TensorEntry{
		    .name_hash = name_hash,
		    .offset = cursor,
		    .bytes = core::narrow<std::uint64_t>(item.payload.size()),
		    .kind = item.kind,
		    .rows = item.rows,
		    .cols = item.cols,
		});
		cursor += core::narrow<std::uint64_t>(item.payload.size());
	}
	auto const total_bytes = align_up_u64(cursor, bake::tensor_alignment);

	auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(parent, ec);
	if (ec) {
		return fail(Failure::OutputDirectoryFailed, std::format("creating '{}': {}", parent.string(), ec.message()));
	}

	auto output = file_write::Output::create(path, total_bytes);
	if (!output) {
		return std::unexpected(from_write_error(path, output.error()));
	}

	auto header_prefix = std::vector<std::byte>{};
	header_prefix.reserve(32);
	header_prefix.insert(header_prefix.end(), bake::image_magic.begin(), bake::image_magic.end());
	append_u32_le(header_prefix, bake::image_version);
	header_prefix.push_back(static_cast<std::byte>(std::to_underlying(tier)));
	header_prefix.push_back(static_cast<std::byte>(std::to_underlying(dense_format)));
	header_prefix.push_back(static_cast<std::byte>(std::to_underlying(card)));
	header_prefix.push_back(std::byte{0});
	append_u32_le(header_prefix, core::narrow<std::uint32_t>(entries.size()));
	append_u64_le(header_prefix, payload_start);
	append_u64_le(header_prefix, total_bytes);
	core::invariant(header_prefix.size() == 32);

	auto directory = std::vector<std::byte>{};
	directory.reserve(core::narrow<std::size_t>(directory_bytes));
	for (auto const& entry : entries) {
		append_u64_le(directory, entry.name_hash);
		append_u64_le(directory, entry.offset);
		append_u64_le(directory, entry.bytes);
		append_u32_le(directory, entry.rows);
		append_u32_le(directory, entry.cols);
		directory.push_back(static_cast<std::byte>(std::to_underlying(entry.kind)));
		directory.insert(directory.end(), 3, std::byte{0});
	}

	auto hasher = sha256::Hasher{};
	hasher.update(header_prefix);
	hasher.update(directory);
	if (!directory.empty()) {
		if (auto const written = output->write(bake::header_bytes, directory); !written) {
			return std::unexpected(from_write_error(path, written.error()));
		}
	}

	auto const zero_pad = std::array<std::byte, bake::tensor_alignment>{};
	auto const hash_zeros = [&](std::uint64_t count) {
		auto remaining = count;
		while (remaining > 0) {
			auto const chunk = std::min<std::uint64_t>(remaining, zero_pad.size());
			hasher.update(std::span{zero_pad}.first(core::narrow<std::size_t>(chunk)));
			remaining -= chunk;
		}
	};

	auto hashed_cursor = bake::header_bytes + directory_bytes;
	for (auto idx = std::size_t{0}; idx < entries.size(); ++idx) {
		auto const& entry = entries.at(idx);
		auto const& payload = payloads[idx].payload;
		core::invariant(entry.offset >= hashed_cursor);
		hash_zeros(entry.offset - hashed_cursor);
		if (!payload.empty()) {
			hasher.update(payload);
			if (auto const written = output->write(entry.offset, payload); !written) {
				return std::unexpected(from_write_error(path, written.error()));
			}
		}
		hashed_cursor = entry.offset + entry.bytes;
	}
	core::invariant(total_bytes >= hashed_cursor);
	hash_zeros(total_bytes - hashed_cursor);

	auto const digest = std::move(hasher).finish();
	auto header = std::vector<std::byte>{};
	header.reserve(bake::header_bytes);
	header.insert(header.end(), header_prefix.begin(), header_prefix.end());
	header.insert(header.end(), digest.bytes.begin(), digest.bytes.end());
	core::invariant(header.size() == bake::header_bytes);

	if (auto const written = output->write(0, header); !written) {
		return std::unexpected(from_write_error(path, written.error()));
	}
	if (auto const committed = std::move(*output).commit(); !committed) {
		return std::unexpected(from_write_error(path, committed.error()));
	}

	return CardBakeOutcome{
	    .card = card,
	    .output_path = path,
	    .tensor_count = core::narrow<std::uint32_t>(entries.size()),
	    .total_bytes = total_bytes,
	    .content_digest = digest,
	};
}

/** Derives the per-card output path when `--card both` emits two `"QW4I"` files. */
export [[nodiscard]] auto card_output_path(std::filesystem::path const& base, CardSelection selection, bake::Card card)
    -> std::filesystem::path {
	if (selection != CardSelection::Both) {
		return base;
	}
	auto const suffix = card == bake::Card::Zero ? ".card0" : ".card1";
	auto const parent = base.parent_path();
	auto const stem = base.stem().string();
	auto const ext = base.extension().string();
	auto const name = std::format("{}{}{}", stem, suffix, ext);
	return parent.empty() ? std::filesystem::path{name} : parent / name;
}

struct MappedShard {
	std::filesystem::path path;
	file::Mapping mapping;
	safetensors::File decoded;
};

struct TensorLocation {
	std::size_t shard_index;
	std::size_t tensor_index;
};

[[nodiscard]] auto collect_safetensors_paths(std::filesystem::path const& dir) -> core::Result<std::vector<std::filesystem::path>, Error> {
	auto ec = std::error_code{};
	if (!std::filesystem::is_directory(dir, ec) || ec) {
		return fail(Failure::InputDirectoryMissing, std::format("directory '{}' does not exist or is unreadable", dir.string()));
	}
	auto paths = std::vector<std::filesystem::path>{};
	auto it = std::filesystem::directory_iterator{dir, ec};
	if (ec) {
		return fail(Failure::InputDirectoryMissing, std::format("cannot enumerate '{}': {}", dir.string(), ec.message()));
	}
	for (; it != std::filesystem::directory_iterator{}; it.increment(ec)) {
		if (ec) {
			return fail(Failure::InputDirectoryMissing, std::format("error reading '{}': {}", dir.string(), ec.message()));
		}
		auto const& entry = *it;
		auto file_ec = std::error_code{};
		if (entry.is_regular_file(file_ec) && !file_ec && entry.path().extension() == ".safetensors") {
			paths.push_back(entry.path());
		}
	}
	std::ranges::sort(paths);
	if (paths.empty()) {
		return fail(Failure::NoSafetensorsFound, std::format("no .safetensors shards found in '{}'", dir.string()));
	}
	return paths;
}

[[nodiscard]] auto slice_tensor_bytes(safetensors::Tensor const& tensor, std::span<std::byte const> raw_bytes,
                                      bake::CardSlice const& slice) -> core::Result<std::vector<std::byte>, Error> {
	auto const elem_size = safetensors::element_bytes(tensor.dtype);
	if (slice.placement == bake::Placement::Replicated) {
		return std::vector<std::byte>{raw_bytes.begin(), raw_bytes.end()};
	}
	if (slice.split_axis == 0) {
		auto tail_elems = std::size_t{1};
		for (auto dim = std::size_t{1}; dim < tensor.shape.size(); ++dim) {
			tail_elems *= tensor.shape.at(dim);
		}
		auto const row_bytes = tail_elems * elem_size;
		auto total = std::size_t{0};
		for (auto s = std::uint8_t{0}; s < slice.slice_count; ++s) {
			total += std::size_t{slice.slices.at(s).length} * row_bytes;
		}
		auto out = std::vector<std::byte>{};
		out.reserve(total);
		for (auto s = std::uint8_t{0}; s < slice.slice_count; ++s) {
			auto const off = std::size_t{slice.slices.at(s).begin} * row_bytes;
			auto const len = std::size_t{slice.slices.at(s).length} * row_bytes;
			if (off > raw_bytes.size() || len > raw_bytes.size() - off) {
				return fail(Failure::BakeFailed, std::format("row slice out of bounds for '{}'", tensor.name));
			}
			auto const span = raw_bytes.subspan(off, len);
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
	out.reserve(rows * col_len * elem_size);
	for (auto row = std::size_t{0}; row < rows; ++row) {
		auto const off = ((row * full_cols) + col_begin) * elem_size;
		auto const len = col_len * elem_size;
		auto const span = raw_bytes.subspan(off, len);
		out.insert(out.end(), span.begin(), span.end());
	}
	return out;
}

[[nodiscard]] auto bytes_to_u16_vec(std::span<std::byte const> bytes) -> std::vector<std::uint16_t> {
	core::invariant(bytes.size() % 2 == 0);
	auto const count = bytes.size() / 2;
	auto out = std::vector<std::uint16_t>(count, 0);
	for (auto idx = std::size_t{0}; idx < count; ++idx) {
		out.at(idx) = read_u16_le_bytes(bytes, idx * 2);
	}
	return out;
}

[[nodiscard]] auto bytes_to_u8_vec(std::span<std::byte const> bytes) -> std::vector<std::uint8_t> {
	auto out = std::vector<std::uint8_t>(bytes.size(), 0);
	for (auto idx = std::size_t{0}; idx < bytes.size(); ++idx) {
		out.at(idx) = std::to_integer<std::uint8_t>(bytes[idx]);
	}
	return out;
}

[[nodiscard]] auto bytes_to_f32_vec(std::span<std::byte const> bytes) -> std::vector<float> {
	core::invariant(bytes.size() % 4 == 0);
	auto const count = bytes.size() / 4;
	auto out = std::vector<float>(count, 0.0F);
	for (auto idx = std::size_t{0}; idx < count; ++idx) {
		out.at(idx) = read_f32_le_bytes(bytes, idx * 4);
	}
	return out;
}

[[nodiscard]] auto f32_vec_to_bytes(std::span<float const> values) -> std::vector<std::byte> {
	auto out = std::vector<std::byte>{};
	out.reserve(values.size() * 4);
	for (auto const value : values) {
		append_f32_le(out, value);
	}
	return out;
}

[[nodiscard]] auto serialize_lm_head_meta(bake::LmHeadPlanes const& planes) -> std::vector<std::byte> {
	auto constexpr row_meta_wire_bytes = std::size_t{24};
	auto constexpr exception_wire_bytes = std::size_t{4};
	auto out = std::vector<std::byte>{};
	out.reserve((planes.row_meta.size() * row_meta_wire_bytes) + (planes.exceptions.size() * exception_wire_bytes));
	for (auto const& meta : planes.row_meta) {
		append_f32_le(out, meta.scale);
		append_f32_le(out, meta.l2_err);
		append_f32_le(out, meta.max_err);
		append_f32_le(out, meta.row_l2);
		append_u32_le(out, meta.exception_begin);
		append_u16_le(out, meta.exception_count);
		out.push_back(static_cast<std::byte>(meta.max_exp));
		out.push_back(static_cast<std::byte>(meta.pad));
	}
	for (auto const& exc : planes.exceptions) {
		append_u16_le(out, exc.col);
		append_u16_le(out, exc.bf16_bits);
	}
	return out;
}

[[nodiscard]] auto is_companion_scale_slice(bake::CardSlice const& slice) -> bool {
	return slice.name.ends_with(".weight_scale") || slice.name.ends_with(".weight_scale_2") || slice.name.ends_with(".weight_scale_inv");
}

[[nodiscard]] auto validate_and_hash_host_tensor(safetensors::Tensor const& tensor, std::span<std::byte const> raw)
    -> core::Result<HostTensorDigest, Error> {
	if (tensor.dtype == safetensors::Dtype::Bf16) {
		for (auto off = std::size_t{0}; off < raw.size(); off += 2) {
			if (!bake::bf16_is_finite(read_u16_le_bytes(raw, off))) {
				return fail(Failure::BakeFailed, std::format("non-finite BF16 weight in host tensor '{}'", tensor.name));
			}
		}
	} else if (tensor.dtype == safetensors::Dtype::F8E4M3) {
		for (auto const byte : raw) {
			if (!bake::e4m3_is_finite(std::to_integer<std::uint8_t>(byte))) {
				return fail(Failure::BakeFailed, std::format("non-finite E4M3 weight in host tensor '{}'", tensor.name));
			}
		}
	}
	return HostTensorDigest{
	    .name = tensor.name,
	    .bytes = core::narrow<std::uint64_t>(raw.size()),
	    .digest = sha256::digest(raw),
	};
}

/**
 * Executes a full offline checkpoint bake: loads & validates safetensors shards (plus optional DFlash2 checkpoint),
 * validates host-pinned PLE/embedding tables, runs parallel `thread_pool::Pool` TP2 slicing + MMA pre-permutation +
 * 3-plane `lm_head` bit-splitting, and writes atomic SHA-256 verified `"QW4I"` card image(s).
 */
export [[nodiscard]] auto run_bake(BakeOptions const& options) -> core::Result<BakeReport, Error> {
	auto const drafts = resolve_draft_inclusion(options.mtp, options.dflash2);
	if (!drafts) {
		return std::unexpected(drafts.error());
	}

	auto shard_paths = collect_safetensors_paths(options.input_dir);
	if (!shard_paths) {
		return std::unexpected(shard_paths.error());
	}
	if (options.dflash2_dir) {
		auto df2_paths = collect_safetensors_paths(*options.dflash2_dir);
		if (!df2_paths) {
			return std::unexpected(df2_paths.error());
		}
		shard_paths->insert(shard_paths->end(), df2_paths->begin(), df2_paths->end());
	}

	auto decoder = safetensors::Decoder::make();
	if (!decoder) {
		return fail(Failure::SafetensorsInvalid, std::format("creating safetensors decoder: {}", describe_safetensors_failure(decoder.error().failure)));
	}

	auto shards = std::vector<MappedShard>{};
	shards.reserve(shard_paths->size());
	auto all_tensors = std::vector<safetensors::Tensor>{};
	auto locations = std::unordered_map<std::string_view, TensorLocation>{};

	for (auto const& path : *shard_paths) {
		auto mapped = file::Mapping::open(path);
		if (!mapped) {
			return std::unexpected(from_file_error(path, mapped.error()));
		}
		auto decoded = decoder->decode(mapped->bytes());
		if (!decoded) {
			return fail(Failure::SafetensorsInvalid,
			            std::format("'{}': {}", path.string(), describe_safetensors_failure(decoded.error().failure)));
		}
		shards.push_back(MappedShard{.path = path, .mapping = std::move(*mapped), .decoded = std::move(*decoded)});
	}

	auto total_tensor_count = std::size_t{0};
	for (auto const& shard : shards) {
		total_tensor_count += shard.decoded.tensors.size();
	}
	all_tensors.reserve(total_tensor_count);
	locations.reserve(total_tensor_count);

	for (auto shard_idx = std::size_t{0}; shard_idx < shards.size(); ++shard_idx) {
		auto const& tensors = shards.at(shard_idx).decoded.tensors;
		for (auto tensor_idx = std::size_t{0}; tensor_idx < tensors.size(); ++tensor_idx) {
			auto const& tensor = tensors.at(tensor_idx);
			if (!locations.emplace(tensor.name, TensorLocation{.shard_index = shard_idx, .tensor_index = tensor_idx}).second) {
				return fail(Failure::BakeFailed, std::format("duplicate tensor '{}' across safetensors shards", tensor.name));
			}
			all_tensors.push_back(tensor);
		}
	}

	auto const plan = bake::plan_shards(all_tensors, options.tier, options.dense, *drafts);
	if (!plan) {
		return fail(Failure::BakeFailed, std::format("shard planning failed: {}", describe_bake_failure(plan.error().failure)));
	}

	auto const target_threads = options.threads.value_or(default_bake_threads);
	auto pool = thread_pool::Pool{target_threads > 0 ? target_threads - 1 : std::size_t{0}};

	auto const raw_slice_for = [&](TensorLocation loc) -> std::span<std::byte const> {
		auto const& shard = shards.at(loc.shard_index);
		auto const& tensor = shard.decoded.tensors.at(loc.tensor_index);
		return shard.mapping.bytes().subspan(tensor.bytes.begin, tensor.bytes.end - tensor.bytes.begin);
	};

	// Validate and SHA-256 hash host-pinned tables (embed_tokens + Layer-2 PLE) in parallel.
	auto host_results = std::vector<core::Result<HostTensorDigest, Error>>(
	    plan->host_tensors.size(), std::unexpected(Error{.failure = Failure::BakeFailed, .detail = "uninitialized"}));
	pool.share(plan->host_tensors.size(), [&](std::size_t idx) {
		auto const& name = plan->host_tensors.at(idx);
		auto const loc = locations.at(name);
		auto const& tensor = shards.at(loc.shard_index).decoded.tensors.at(loc.tensor_index);
		host_results.at(idx) = validate_and_hash_host_tensor(tensor, raw_slice_for(loc));
	});
	auto host_digests = std::vector<HostTensorDigest>{};
	host_digests.reserve(host_results.size());
	for (auto& res : host_results) {
		if (!res) {
			return std::unexpected(std::move(res.error()));
		}
		host_digests.push_back(std::move(*res));
	}

	auto target_cards = std::vector<bake::Card>{};
	switch (options.cards) {
	case CardSelection::Zero:
		target_cards.push_back(bake::Card::Zero);
		break;
	case CardSelection::One:
		target_cards.push_back(bake::Card::One);
		break;
	case CardSelection::Both:
		target_cards.push_back(bake::Card::Zero);
		target_cards.push_back(bake::Card::One);
		break;
	}

	auto outcomes = std::vector<CardBakeOutcome>{};
	outcomes.reserve(target_cards.size());

	for (auto const card : target_cards) {
		auto const& slices = card == bake::Card::Zero ? plan->card_zero : plan->card_one;
		auto slice_index = std::unordered_map<std::string_view, std::size_t>{};
		slice_index.reserve(slices.size());
		auto work_indices = std::vector<std::size_t>{};
		work_indices.reserve(slices.size());
		for (auto idx = std::size_t{0}; idx < slices.size(); ++idx) {
			slice_index.emplace(slices.at(idx).name, idx);
			if (!is_companion_scale_slice(slices.at(idx))) {
				work_indices.push_back(idx);
			}
		}

		auto task_outputs = std::vector<core::Result<std::vector<bake::NamedPayload>, Error>>(
		    work_indices.size(), std::unexpected(Error{.failure = Failure::BakeFailed, .detail = "uninitialized"}));

		pool.share(work_indices.size(), [&](std::size_t work_pos) {
			auto const& slice = slices.at(work_indices.at(work_pos));
			auto const loc = locations.at(slice.name);
			auto const& tensor = shards.at(loc.shard_index).decoded.tensors.at(loc.tensor_index);
			auto sliced = slice_tensor_bytes(tensor, raw_slice_for(loc), slice);
			if (!sliced) {
				task_outputs.at(work_pos) = std::unexpected(std::move(sliced.error()));
				return;
			}

			auto emitted = std::vector<bake::NamedPayload>{};
			switch (slice.target_kind) {
			case bake::TensorKind::Bf16Raw: {
				auto const words = bytes_to_u16_vec(*sliced);
				if (!std::ranges::all_of(words, bake::bf16_is_finite)) {
					task_outputs.at(work_pos) = fail(Failure::BakeFailed, std::format("non-finite BF16 weight in '{}'", slice.name));
					return;
				}
				emitted.push_back(bake::NamedPayload{
				    .name = slice.name,
				    .kind = bake::TensorKind::Bf16Raw,
				    .rows = slice.card_rows,
				    .cols = slice.card_cols,
				    .payload = std::move(*sliced),
				});
				break;
			}
			case bake::TensorKind::Fp32Raw: {
				auto const floats = bytes_to_f32_vec(*sliced);
				if (!std::ranges::all_of(floats, [](float value) { return std::isfinite(value); })) {
					task_outputs.at(work_pos) = fail(Failure::BakeFailed, std::format("non-finite FP32 weight in '{}'", slice.name));
					return;
				}
				emitted.push_back(bake::NamedPayload{
				    .name = slice.name,
				    .kind = bake::TensorKind::Fp32Raw,
				    .rows = slice.card_rows,
				    .cols = slice.card_cols,
				    .payload = std::move(*sliced),
				});
				break;
			}
			case bake::TensorKind::Bf16Mma: {
				auto const words = bytes_to_u16_vec(*sliced);
				auto packed = bake::repack_bf16(words, slice.card_rows, slice.card_cols);
				if (!packed) {
					task_outputs.at(work_pos) =
					    fail(Failure::BakeFailed,
					         std::format("repack_bf16 '{}': {}", slice.name, describe_bake_failure(packed.error().failure)));
					return;
				}
				emitted.push_back(bake::NamedPayload{
				    .name = slice.name,
				    .kind = bake::TensorKind::Bf16Mma,
				    .rows = packed->rows,
				    .cols = packed->cols,
				    .payload = std::move(packed->packed),
				});
				break;
			}
			case bake::TensorKind::Int8PerChan: {
				auto const words = bytes_to_u16_vec(*sliced);
				auto packed = bake::quantize_and_repack_int8_per_chan(words, slice.card_rows, slice.card_cols);
				if (!packed) {
					task_outputs.at(work_pos) =
					    fail(Failure::BakeFailed,
					         std::format("quantize_int8 '{}': {}", slice.name, describe_bake_failure(packed.error().failure)));
					return;
				}
				emitted.push_back(bake::NamedPayload{
				    .name = slice.name,
				    .kind = bake::TensorKind::Int8PerChan,
				    .rows = packed->rows,
				    .cols = packed->cols,
				    .payload = std::move(packed->packed),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = std::format("{}.row_scales", slice.name),
				    .kind = bake::TensorKind::Fp32Raw,
				    .rows = packed->rows,
				    .cols = 1,
				    .payload = f32_vec_to_bytes(packed->row_scales),
				});
				break;
			}
			case bake::TensorKind::NvFp4G16: {
				auto const base = slice.name.substr(0, slice.name.size() - std::string_view{".weight"}.size());
				auto const scale_name = std::format("{}.weight_scale", base);
				auto const scale2_name = std::format("{}.weight_scale_2", base);
				auto const& scale_slice = slices.at(slice_index.at(scale_name));
				auto const scale_loc = locations.at(scale_name);
				auto const scale2_loc = locations.at(scale2_name);
				auto const& scale_tensor = shards.at(scale_loc.shard_index).decoded.tensors.at(scale_loc.tensor_index);
				auto const scale_sliced = slice_tensor_bytes(scale_tensor, raw_slice_for(scale_loc), scale_slice);
				if (!scale_sliced) {
					task_outputs.at(work_pos) = std::unexpected(scale_sliced.error());
					return;
				}
				auto const scale2_raw = raw_slice_for(scale2_loc);
				if (scale2_raw.size() != 4) {
					task_outputs.at(work_pos) = fail(Failure::BakeFailed, std::format("invalid scalar size for '{}'", scale2_name));
					return;
				}
				auto const scale2 = read_f32_le_bytes(scale2_raw, 0);
				auto const unpacked_cols = slice.card_cols * 2;
				auto const nibbles = bytes_to_u8_vec(*sliced);
				auto const group_scales = bytes_to_u8_vec(*scale_sliced);
				auto packed = bake::repack_nvfp4_g16(nibbles, group_scales, scale2, slice.card_rows, unpacked_cols);
				if (!packed) {
					task_outputs.at(work_pos) =
					    fail(Failure::BakeFailed,
					         std::format("repack_nvfp4_g16 '{}': {}", slice.name, describe_bake_failure(packed.error().failure)));
					return;
				}
				auto scale_bytes = std::vector<std::byte>(packed->packed_scales.size());
				for (auto i = std::size_t{0}; i < packed->packed_scales.size(); ++i) {
					scale_bytes.at(i) = static_cast<std::byte>(packed->packed_scales.at(i));
				}
				auto scale2_bytes = std::vector<std::byte>{};
				append_f32_le(scale2_bytes, packed->scale_2);
				emitted.push_back(bake::NamedPayload{
				    .name = slice.name,
				    .kind = bake::TensorKind::NvFp4G16,
				    .rows = packed->rows,
				    .cols = packed->cols,
				    .payload = std::move(packed->packed_weights),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = scale_name,
				    .kind = bake::TensorKind::NvFp4G16,
				    .rows = packed->rows,
				    .cols = packed->cols / bake::nvfp4_group_size,
				    .payload = std::move(scale_bytes),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = scale2_name,
				    .kind = bake::TensorKind::Fp32Raw,
				    .rows = 1,
				    .cols = 1,
				    .payload = std::move(scale2_bytes),
				});
				break;
			}
			case bake::TensorKind::Fp8E4m3Block128: {
				auto const base = slice.name.substr(0, slice.name.size() - std::string_view{".weight"}.size());
				auto const scale_name = std::format("{}.weight_scale_inv", base);
				auto const& scale_slice = slices.at(slice_index.at(scale_name));
				auto const scale_loc = locations.at(scale_name);
				auto const& scale_tensor = shards.at(scale_loc.shard_index).decoded.tensors.at(scale_loc.tensor_index);
				auto const scale_sliced = slice_tensor_bytes(scale_tensor, raw_slice_for(scale_loc), scale_slice);
				if (!scale_sliced) {
					task_outputs.at(work_pos) = std::unexpected(scale_sliced.error());
					return;
				}
				auto const codes = bytes_to_u8_vec(*sliced);
				auto const scales = bytes_to_f32_vec(*scale_sliced);
				auto packed = bake::repack_fp8_e4m3(codes, scales, slice.card_rows, slice.card_cols);
				if (!packed) {
					task_outputs.at(work_pos) =
					    fail(Failure::BakeFailed,
					         std::format("repack_fp8_e4m3 '{}': {}", slice.name, describe_bake_failure(packed.error().failure)));
					return;
				}
				emitted.push_back(bake::NamedPayload{
				    .name = slice.name,
				    .kind = bake::TensorKind::Fp8E4m3Block128,
				    .rows = packed->rows,
				    .cols = packed->cols,
				    .payload = std::move(packed->packed),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = scale_name,
				    .kind = bake::TensorKind::Fp32Raw,
				    .rows = packed->scale_rows,
				    .cols = packed->scale_cols,
				    .payload = f32_vec_to_bytes(packed->block_scales),
				});
				break;
			}
			case bake::TensorKind::LmHeadPlaneHi4: {
				auto const words = bytes_to_u16_vec(*sliced);
				auto planes = bake::encode_lm_head_planes(words, slice.card_rows, slice.card_cols);
				if (!planes) {
					task_outputs.at(work_pos) =
					    fail(Failure::BakeFailed,
					         std::format("encode_lm_head_planes '{}': {}", slice.name, describe_bake_failure(planes.error().failure)));
					return;
				}
				auto meta_bytes = serialize_lm_head_meta(*planes);
				auto const exc_count = core::narrow<std::uint32_t>(planes->exceptions.size());
				emitted.push_back(bake::NamedPayload{
				    .name = std::format("{}.hi4", slice.name),
				    .kind = bake::TensorKind::LmHeadPlaneHi4,
				    .rows = planes->rows,
				    .cols = planes->cols,
				    .payload = std::move(planes->hi4),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = std::format("{}.mid4", slice.name),
				    .kind = bake::TensorKind::LmHeadPlaneMid4,
				    .rows = planes->rows,
				    .cols = planes->cols,
				    .payload = std::move(planes->mid4),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = std::format("{}.lo8", slice.name),
				    .kind = bake::TensorKind::LmHeadPlaneLo8,
				    .rows = planes->rows,
				    .cols = planes->cols,
				    .payload = std::move(planes->lo8),
				});
				emitted.push_back(bake::NamedPayload{
				    .name = std::format("{}.meta", slice.name),
				    .kind = bake::TensorKind::LmHeadMeta,
				    .rows = planes->rows,
				    .cols = exc_count,
				    .payload = std::move(meta_bytes),
				});
				break;
			}
			case bake::TensorKind::LmHeadPlaneMid4:
			case bake::TensorKind::LmHeadPlaneLo8:
			case bake::TensorKind::LmHeadMeta:
				task_outputs.at(work_pos) = fail(Failure::BakeFailed, std::format("unexpected standalone plane kind for '{}'", slice.name));
				return;
			}

			task_outputs.at(work_pos) = std::move(emitted);
		});

		auto payloads = std::vector<bake::NamedPayload>{};
		payloads.reserve(slices.size() + 512);
		for (auto& res : task_outputs) {
			if (!res) {
				return std::unexpected(std::move(res.error()));
			}
			for (auto& item : *res) {
				payloads.push_back(std::move(item));
			}
		}

		auto const out_path = card_output_path(options.output_path, options.cards, card);
		auto written = write_qw4i_file(out_path, options.tier, options.dense, card, payloads);
		if (!written) {
			return std::unexpected(std::move(written.error()));
		}
		outcomes.push_back(std::move(*written));
	}

	return BakeReport{
	    .tier = options.tier,
	    .dense = options.dense,
	    .drafts = *drafts,
	    .shards_loaded = shards.size(),
	    .excluded_visual_tensors = plan->excluded_tensors.size(),
	    .host_tensors = std::move(host_digests),
	    .cards = std::move(outcomes),
	};
}

[[nodiscard]] auto manifest_matches_inventory(bake::ImageManifest const& manifest, bake::DraftInclusion drafts) -> bool {
	auto const expected = expected_card_entries(manifest.header.tier, manifest.header.dense_format, drafts);
	if (manifest.entries.size() != expected.size()) {
		return false;
	}
	auto lookup = std::unordered_map<std::uint64_t, bake::TensorKind>{};
	lookup.reserve(expected.size());
	for (auto const& item : expected) {
		lookup.emplace(item.name_hash, item.kind);
	}
	for (auto const& entry : manifest.entries) {
		auto const found = lookup.find(entry.name_hash);
		if (found == lookup.end() || found->second != entry.kind) {
			return false;
		}
	}
	return true;
}

/**
 * Opens a `"QW4I"` image through `engine.file::Mapping`, verifies magic, version, 128-byte alignment, directory bounds,
 * SHA-256 content digest, every entry's payload slice, and (according to `options.inventory`) Qwen4 inventory completeness.
 */
export [[nodiscard]] auto verify_image(VerifyOptions const& options) -> core::Result<VerifyReport, Error> {
	auto const mapped = file::Mapping::open(options.image_path);
	if (!mapped) {
		return std::unexpected(from_file_error(options.image_path, mapped.error()));
	}
	auto const manifest = bake::decode_image_manifest(mapped->bytes());
	if (!manifest) {
		return fail(Failure::BakeFailed,
		            std::format("'{}': {}", options.image_path.string(), describe_bake_failure(manifest.error().failure)));
	}
	for (auto const& entry : manifest->entries) {
		auto const slice = bake::tensor_bytes(mapped->bytes(), entry);
		if (!slice) {
			return fail(Failure::BakeFailed,
			            std::format("'{}': {}", options.image_path.string(), describe_bake_failure(slice.error().failure)));
		}
	}

	auto matched = std::optional<bake::DraftInclusion>{};
	switch (options.inventory) {
	case InventoryCheck::ManifestOnly:
		break;
	case InventoryCheck::CoreOnly:
		if (!manifest_matches_inventory(*manifest, bake::DraftInclusion::CoreOnly)) {
			return fail(Failure::InventoryMismatch,
			            std::format("'{}': directory ({} entries) does not match CoreOnly Qwen4 inventory", options.image_path.string(),
			                        manifest->entries.size()));
		}
		matched = bake::DraftInclusion::CoreOnly;
		break;
	case InventoryCheck::WithMtp:
		if (!manifest_matches_inventory(*manifest, bake::DraftInclusion::WithMtp)) {
			return fail(Failure::InventoryMismatch,
			            std::format("'{}': directory ({} entries) does not match WithMtp Qwen4 inventory", options.image_path.string(),
			                        manifest->entries.size()));
		}
		matched = bake::DraftInclusion::WithMtp;
		break;
	case InventoryCheck::WithMtpAndDflash2:
		if (!manifest_matches_inventory(*manifest, bake::DraftInclusion::WithMtpAndDflash2)) {
			return fail(Failure::InventoryMismatch,
			            std::format("'{}': directory ({} entries) does not match WithMtpAndDflash2 Qwen4 inventory",
			                        options.image_path.string(), manifest->entries.size()));
		}
		matched = bake::DraftInclusion::WithMtpAndDflash2;
		break;
	case InventoryCheck::Auto: {
		auto constexpr candidates = std::array{
		    bake::DraftInclusion::WithMtpAndDflash2,
		    bake::DraftInclusion::WithMtp,
		    bake::DraftInclusion::CoreOnly,
		};
		for (auto const candidate : candidates) {
			if (manifest_matches_inventory(*manifest, candidate)) {
				matched = candidate;
				break;
			}
		}
		if (!matched) {
			return fail(Failure::InventoryMismatch,
			            std::format("'{}': directory ({} entries) does not match any complete Qwen4-35B-A3B inventory "
			                        "(pass --inventory manifest-only for partial images)",
			                        options.image_path.string(), manifest->entries.size()));
		}
		break;
	}
	}

	return VerifyReport{
	    .image_path = options.image_path,
	    .header = manifest->header,
	    .requested_check = options.inventory,
	    .matched_inventory = matched,
	    .verified_entries = manifest->entries.size(),
	};
}

[[nodiscard]] constexpr auto card_name(bake::Card card) -> std::string_view {
	return card == bake::Card::Zero ? "card0" : "card1";
}

[[nodiscard]] constexpr auto tier_short(bake::WeightTier tier) -> std::string_view {
	return tier == bake::WeightTier::TierA_NvFp4 ? "tier-a (nvfp4)" : "tier-b (fp8)";
}

[[nodiscard]] constexpr auto dense_short(bake::DenseFormat dense) -> std::string_view {
	return dense == bake::DenseFormat::Int8PerChan ? "int8" : "bf16";
}

[[nodiscard]] constexpr auto inventory_short(std::optional<bake::DraftInclusion> inv) -> std::string_view {
	if (!inv) {
		return "manifest-only";
	}
	switch (*inv) {
	case bake::DraftInclusion::CoreOnly:
		return "core";
	case bake::DraftInclusion::WithMtp:
		return "core+mtp";
	case bake::DraftInclusion::WithMtpAndDflash2:
		return "core+mtp+dflash2";
	}
	std::unreachable();
}

/** Formats a concise verification summary for `hadal-bake verify`. */
export [[nodiscard]] auto format_verify_report(VerifyReport const& report) -> std::string {
	return std::format(
	    "VERIFIED QW4I: {}\n"
	    "  Version:      {}\n"
	    "  Tier / Dense: {} / {}\n"
	    "  Card:         {}\n"
	    "  Entries:      {} (all 128 B aligned, non-overlapping, in-bounds)\n"
	    "  Inventory:    {}\n"
	    "  Total Bytes:  {} (payload offset {})\n"
	    "  SHA-256:      {}\n",
	    report.image_path.string(), report.header.version, tier_short(report.header.tier), dense_short(report.header.dense_format),
	    card_name(report.header.card), report.verified_entries, inventory_short(report.matched_inventory), report.header.total_bytes,
	    report.header.payload_offset, report.header.content_digest);
}

/** Formats a concise bake summary for `hadal-bake bake`. */
export [[nodiscard]] auto format_bake_report(BakeReport const& report) -> std::string {
	auto out = std::format(
	    "BAKED QW4I: tier={}, dense={}, shards={}, excluded_visual={}\n",
	    tier_short(report.tier), dense_short(report.dense), report.shards_loaded, report.excluded_visual_tensors);
	for (auto const& host : report.host_tensors) {
		out.append(std::format("  host  {} ({} bytes, sha256={})\n", host.name, host.bytes, host.digest));
	}
	for (auto const& card : report.cards) {
		out.append(std::format("  {} {} ({} entries, {} bytes, sha256={})\n", card_name(card.card), card.output_path.string(),
		                       card.tensor_count, card.total_bytes, card.content_digest));
	}
	return out;
}

}
