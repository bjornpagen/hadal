// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake;
import engine.core;
import engine.safetensors;
import engine.testing;

namespace {

namespace bake = engine::bake;
namespace core = engine::core;
namespace safetensors = engine::safetensors;
namespace t = engine::testing;

auto image_format_round_trip_and_refusals(t::Context& ctx) -> void {
	auto rng = t::generator(0x4b41'4b45);
	auto payloads = std::vector<bake::NamedPayload>{};
	auto const sizes = std::array<std::size_t, 5>{0, 17, 128, 259, 4096};
	auto const kinds = std::array{
	    bake::TensorKind::NvFp4G16, bake::TensorKind::Fp8E4m3Block128, bake::TensorKind::Int8PerChan,
	    bake::TensorKind::Bf16Mma,  bake::TensorKind::LmHeadPlaneHi4,
	};
	for (auto index = std::size_t{0}; index < sizes.size(); ++index) {
		auto data = std::vector<std::byte>(sizes.at(index));
		for (auto& byte : data) {
			byte = static_cast<std::byte>(rng() & 0xffU);
		}
		payloads.push_back(bake::NamedPayload{
		    .name = std::format("model.layers.{}.w", index),
		    .kind = kinds.at(index),
		    .rows = core::narrow<std::uint32_t>(16 * (index + 1)),
		    .cols = 64,
		    .payload = std::move(data),
		});
	}
	auto const encoded = bake::encode_image(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::Card::Zero, payloads);
	if (!ctx.expect(encoded.has_value(), "encode_image succeeds")) {
		return;
	}
	auto const manifest = bake::decode_image_manifest(*encoded);
	if (!ctx.expect(manifest.has_value(), "decode_image_manifest succeeds")) {
		return;
	}
	ctx.expect_eq(manifest->header.magic, bake::image_magic);
	ctx.expect_eq(manifest->header.version, bake::image_version);
	ctx.expect_eq(manifest->header.tier, bake::WeightTier::TierA_NvFp4);
	ctx.expect_eq(manifest->header.dense_format, bake::DenseFormat::Int8PerChan);
	ctx.expect_eq(manifest->header.card, bake::Card::Zero);
	ctx.expect_eq(manifest->entries.size(), payloads.size());
	for (auto index = std::size_t{0}; index < payloads.size(); ++index) {
		auto const& entry = manifest->entries.at(index);
		ctx.expect_eq(entry.offset % bake::tensor_alignment, std::uint64_t{0});
		ctx.expect_eq(entry.name_hash, bake::hash_tensor_name(payloads.at(index).name));
		ctx.expect_eq(entry.bytes, payloads.at(index).payload.size());
		ctx.expect_eq(entry.kind, payloads.at(index).kind);
		auto const slice = bake::tensor_bytes(*encoded, entry);
		if (ctx.expect(slice.has_value(), "tensor_bytes returns slice")) {
			ctx.expect(std::ranges::equal(*slice, payloads.at(index).payload), "tensor bytes match payload");
		}
	}
	// Tampering any payload byte must fail SHA-256 verification.
	auto tampered = *encoded;
	tampered.back() ^= std::byte{0x01};
	auto const tampered_res = bake::decode_image_manifest(tampered);
	if (ctx.expect(!tampered_res.has_value(), "tampered payload refused")) {
		ctx.expect_eq(tampered_res.error().failure, bake::Failure::DigestMismatch);
	}
	// Bad magic, bad version, truncated, corrupt tier, and duplicate names must fail closed by kind.
	auto bad_magic = *encoded;
	bad_magic.at(0) = std::byte{'X'};
	ctx.expect_eq(bake::decode_image_manifest(bad_magic).error().failure, bake::Failure::BadMagic);
	auto bad_version = *encoded;
	bad_version.at(4) = std::byte{2};
	ctx.expect_eq(bake::decode_image_manifest(bad_version).error().failure, bake::Failure::UnsupportedVersion);
	auto bad_tier = *encoded;
	bad_tier.at(8) = std::byte{99};
	ctx.expect_eq(bake::decode_image_manifest(bad_tier).error().failure, bake::Failure::CorruptHeader);
	ctx.expect_eq(bake::decode_image_manifest(std::span{*encoded}.first(12)).error().failure, bake::Failure::TruncatedImage);
	auto dup_payloads = payloads;
	dup_payloads.push_back(payloads.front());
	auto const dup_res = bake::encode_image(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::Card::One, dup_payloads);
	if (ctx.expect(!dup_res.has_value(), "duplicate tensor refused")) {
		ctx.expect_eq(dup_res.error().failure, bake::Failure::DuplicateTensor);
	}
}

auto e4m3_and_e2m1_tables_are_exact(t::Context& ctx) -> void {
	auto finite_count = std::size_t{0};
	for (auto code = std::uint32_t{0}; code < 256; ++code) {
		auto const byte = core::narrow<std::uint8_t>(code);
		auto const is_nan_code = (code == 0x7fU || code == 0xffU);
		ctx.expect_eq(bake::e4m3_is_finite(byte), !is_nan_code);
		if (!is_nan_code) {
			++finite_count;
			ctx.expect(std::isfinite(bake::e4m3_to_float(byte)), "finite E4M3 code decodes finite");
		}
	}
	ctx.expect_eq(finite_count, std::size_t{254});
	// Spot-check E4M3 exact boundary values: max = 448.0, min normal = 2^-6, min subnormal = 2^-9.
	ctx.expect_eq(bake::e4m3_to_float(0x7eU), 448.0F);
	ctx.expect_eq(bake::e4m3_to_float(0xfeU), -448.0F);
	ctx.expect_eq(bake::e4m3_to_float(0x08U), 0x1p-6F);
	ctx.expect_eq(bake::e4m3_to_float(0x01U), 0x1p-9F);
	// Verify all 16 NVFP4 E2M1 codes.
	auto constexpr expected_e2m1 = std::array<float, 16>{
	    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F,
	};
	for (auto nib = std::uint8_t{0}; nib < 16; ++nib) {
		ctx.expect_eq(std::bit_cast<std::uint32_t>(bake::e2m1_to_float(nib)),
		              std::bit_cast<std::uint32_t>(expected_e2m1.at(nib)));
	}
}

auto mma_packers_round_trip_bijectively(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto const shapes = std::array<std::pair<std::uint32_t, std::uint32_t>, 3>{{{16, 16}, {32, 64}, {128, 256}}};
	for (auto const [rows, cols] : shapes) {
		auto const count = std::size_t{rows} * cols;

		// 1. BF16 MMA repack round-trip.
		auto bf16 = std::vector<std::uint16_t>(count);
		for (auto& value : bf16) {
			auto bits = core::narrow<std::uint16_t>(rng() & 0xffffU);
			while (!bake::bf16_is_finite(bits)) {
				bits = core::narrow<std::uint16_t>(rng() & 0xffffU);
			}
			value = bits;
		}
		auto const packed_bf16 = bake::repack_bf16(bf16, rows, cols);
		if (!ctx.expect(packed_bf16.has_value(), "repack_bf16 succeeds")) {
			return;
		}
		auto const unpacked_bf16 = bake::unpack_bf16(*packed_bf16);
		if (!ctx.expect(unpacked_bf16.has_value(), "unpack_bf16 succeeds") ||
		    !ctx.expect(*unpacked_bf16 == bf16, "BF16 MMA repack round-trips bit-exact")) {
			return;
		}

		// 2. INT8 per-channel quantization + MMA repack round-trip & error bound.
		auto normal_dist = std::normal_distribution<float>{0.0F, 0.25F};
		auto dense_bf16 = std::vector<std::uint16_t>(count);
		for (auto row = std::uint32_t{0}; row < rows; ++row) {
			for (auto col = std::uint32_t{0}; col < cols; ++col) {
				// Leave row 0 all zeros to exercise zero-scale edge case.
				auto const v = row == 0 ? 0.0F : normal_dist(rng);
				dense_bf16.at((std::size_t{row} * cols) + col) = bake::float_to_bf16(v);
			}
		}
		auto const packed_i8 = bake::quantize_and_repack_int8_per_chan(dense_bf16, rows, cols);
		if (!ctx.expect(packed_i8.has_value(), "quantize_and_repack_int8_per_chan succeeds")) {
			return;
		}
		ctx.expect_eq(packed_i8->row_scales.at(0), 0.0F);
		auto const unpacked_i8 = bake::unpack_int8_per_chan(*packed_i8);
		if (!ctx.expect(unpacked_i8.has_value(), "unpack_int8_per_chan succeeds")) {
			return;
		}
		for (auto row = std::uint32_t{0}; row < rows; ++row) {
			auto const scale = packed_i8->row_scales.at(row);
			for (auto col = std::uint32_t{0}; col < cols; ++col) {
				auto const idx = (std::size_t{row} * cols) + col;
				auto const orig = bake::bf16_to_float(dense_bf16.at(idx));
				auto const deq = static_cast<float>(unpacked_i8->at(idx)) * scale;
				if (!ctx.expect_near(static_cast<double>(deq), static_cast<double>(orig),
				                     static_cast<double>((0.5005F * scale) + 1e-7F))) {
					return;
				}
			}
		}

		// 3. FP8 E4M3 128x128 block-scaled MMA repack round-trip.
		auto fp8 = std::vector<std::uint8_t>(count);
		for (auto& code : fp8) {
			auto byte = core::narrow<std::uint8_t>(rng() & 0xffU);
			while (!bake::e4m3_is_finite(byte)) {
				byte = core::narrow<std::uint8_t>(rng() & 0xffU);
			}
			code = byte;
		}
		auto const s_rows = (rows + 127U) / 128U;
		auto const s_cols = (cols + 127U) / 128U;
		auto fp8_scales = std::vector<float>(std::size_t{s_rows} * s_cols, 0.125F);
		auto const packed_fp8 = bake::repack_fp8_e4m3(fp8, fp8_scales, rows, cols);
		if (!ctx.expect(packed_fp8.has_value(), "repack_fp8_e4m3 succeeds")) {
			return;
		}
		auto const unpacked_fp8 = bake::unpack_fp8_e4m3(*packed_fp8);
		if (!ctx.expect(unpacked_fp8.has_value(), "unpack_fp8_e4m3 succeeds") ||
		    !ctx.expect(*unpacked_fp8 == fp8, "FP8 E4M3 MMA repack round-trips bit-exact")) {
			return;
		}

		// 4. NVFP4 E2M1 group-16 MMA repack round-trip.
		auto nvfp4 = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 2));
		for (auto& byte : nvfp4) {
			byte = core::narrow<std::uint8_t>(rng() & 0xffU);
		}
		auto gscales = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 16));
		for (auto& byte : gscales) {
			auto code = core::narrow<std::uint8_t>(rng() & 0xffU);
			while (!bake::e4m3_is_finite(code)) {
				code = core::narrow<std::uint8_t>(rng() & 0xffU);
			}
			byte = code;
		}
		auto const packed_nvfp4 = bake::repack_nvfp4_g16(nvfp4, gscales, 0.0625F, rows, cols);
		if (!ctx.expect(packed_nvfp4.has_value(), "repack_nvfp4_g16 succeeds")) {
			return;
		}
		auto const unpacked_nvfp4 = bake::unpack_nvfp4_g16(*packed_nvfp4);
		if (!ctx.expect(unpacked_nvfp4.has_value(), "unpack_nvfp4_g16 succeeds") ||
		    !ctx.expect(unpacked_nvfp4->packed_nibbles == nvfp4, "NVFP4 nibbles round-trip bit-exact") ||
		    !ctx.expect(unpacked_nvfp4->group_scales == gscales, "NVFP4 group scales round-trip bit-exact")) {
			return;
		}
	}
	// Verify invalid shapes and NaN inputs fail closed.
	auto const bad_bf16 = std::vector<std::uint16_t>(std::size_t{16} * 16, 0x7fc0U);
	ctx.expect_eq(bake::repack_bf16(bad_bf16, 16, 16).error().failure, bake::Failure::NonFiniteWeight);
	auto const bad_fp8 = std::vector<std::uint8_t>(std::size_t{16} * 16, 0x7fU);
	auto const one_scale = std::array<float, 1>{1.0F};
	ctx.expect_eq(bake::repack_fp8_e4m3(bad_fp8, one_scale, 16, 16).error().failure, bake::Failure::NonFiniteWeight);
	auto const ok_nv = std::vector<std::uint8_t>(std::size_t{16} * 8, 0);
	auto const bad_gs = std::vector<std::uint8_t>(16, 0xffU);
	ctx.expect_eq(bake::repack_nvfp4_g16(ok_nv, bad_gs, 1.0F, 16, 16).error().failure, bake::Failure::NonFiniteScale);
	ctx.expect_eq(bake::repack_bf16(bad_bf16, 15, 16).error().failure, bake::Failure::InvalidShape);
}

/** Proves 0-ULP bit-exact decode across EVERY finite BF16 bit pattern (all 65,280 codes) plus extreme dynamic range. */
auto lm_head_bit_exact_across_all_finite_bf16(t::Context& ctx) -> void {
	// Collect all 65,280 finite BF16 values (exponents 0..254 across both signs and all 128 mantissas).
	auto all_finite = std::vector<std::uint16_t>{};
	all_finite.reserve(65'536);
	for (auto bits = std::uint32_t{0}; bits < 65'536; ++bits) {
		auto const raw = core::narrow<std::uint16_t>(bits);
		if (bake::bf16_is_finite(raw)) {
			all_finite.push_back(raw);
		}
	}
	// 255 finite exponents * 256 (sign, mantissa) pairs = 65,280 = 255 rows x 256 cols.
	if (!ctx.expect_eq(all_finite.size(), std::size_t{255} * 256)) {
		return;
	}
	// Mix extreme dynamic range inside each row by shuffling before splitting into 255 rows x 256 cols.
	auto rng = t::generator(0xbf16'0001);
	std::ranges::shuffle(all_finite, rng);
	// Append special edge rows: all +0, mixed +0/-0, tiny subnormals only, max finite + min subnormal.
	auto matrix = std::move(all_finite);
	auto const base_rows = std::uint32_t{255};
	auto const extra_rows = std::uint32_t{4};
	auto const cols = std::uint32_t{256};
	matrix.resize(std::size_t{base_rows + extra_rows} * cols, 0);
	for (auto col = std::uint32_t{0}; col < cols; ++col) {
		matrix.at((std::size_t{base_rows} * cols) + col) = 0x0000U;
		matrix.at((std::size_t{base_rows + 1} * cols) + col) = (col % 2 == 0) ? 0x0000U : 0x8000U;
		matrix.at((std::size_t{base_rows + 2} * cols) + col) = core::narrow<std::uint16_t>((col % 127) + 1);
		matrix.at((std::size_t{base_rows + 3} * cols) + col) = (col == 0) ? 0x7f7fU : (col == 1 ? 0x0001U : 0x8001U);
	}
	auto const total_rows = base_rows + extra_rows;
	auto const encoded = bake::encode_lm_head_planes(matrix, total_rows, cols);
	if (!ctx.expect(encoded.has_value(), "encode_lm_head_planes succeeds")) {
		return;
	}
	// Verify 3-plane storage equals plain BF16 bytes (16 bits/weight total).
	auto const plane_bytes = encoded->hi4.size() + encoded->mid4.size() + encoded->lo8.size();
	ctx.expect_eq(plane_bytes, matrix.size() * 2);
	auto const decoded = bake::decode_lm_head_exact(*encoded);
	if (ctx.expect(decoded.has_value(), "decode_lm_head_exact succeeds")) {
		ctx.expect(*decoded == matrix, "all 65,280 finite BF16 codes decode with 0 ULP error");
	}
}

/** Proves `bound.lower <= exact_bf16_dot <= bound.upper` holds for 100% of rows across random, outlier, and exact-quant cases. */
auto lm_head_bounds_are_100_percent_sound(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto const rows = std::uint32_t{512};
	auto const cols = std::uint32_t{2048};
	auto w_dist = std::normal_distribution<float>{0.0F, 0.02F};
	auto matrix = std::vector<std::uint16_t>(std::size_t{rows} * cols);
	for (auto row = std::uint32_t{0}; row < rows; ++row) {
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const idx = (std::size_t{row} * cols) + col;
			if (row == 0) {
				// All zeros.
				matrix.at(idx) = 0;
			} else if (row == 1) {
				// Exact multiples of scale (l2_err == 0): tests FP32 rounding safety slack!
				auto const q = static_cast<int>((rng() % 15) - 7);
				matrix.at(idx) = bake::float_to_bf16(static_cast<float>(q) * 0.125F);
			} else if (row == 2) {
				// Extreme outlier mixed with tiny weights.
				matrix.at(idx) = bake::float_to_bf16(col == 17 ? 12.0F : w_dist(rng) * 0.01F);
			} else {
				matrix.at(idx) = bake::float_to_bf16(w_dist(rng));
			}
		}
	}
	auto const encoded = bake::encode_lm_head_planes(matrix, rows, cols);
	if (!ctx.expect(encoded.has_value(), "encode_lm_head_planes succeeds")) {
		return;
	}
	// Test 3 activation shapes: dense Gaussian, sparse 1-hot, and heavy-outlier channel activation.
	auto x_dist = std::normal_distribution<float>{0.0F, 1.0F};
	for (auto mode = 0; mode < 3; ++mode) {
		auto x = std::vector<float>(cols, 0.0F);
		if (mode == 0) {
			for (auto& v : x) {
				v = x_dist(rng);
			}
		} else if (mode == 1) {
			x.at(17) = 7.5F;
			x.at(1023) = -4.25F;
		} else {
			for (auto& v : x) {
				v = x_dist(rng) * 0.5F;
			}
			x.at(0) = 25.0F;
			x.at(512) = -22.0F;
		}
		auto const norms = bake::activation_norms(x);
		if (!ctx.expect(norms.has_value(), "activation_norms succeeds")) {
			return;
		}
		for (auto row = std::uint32_t{0}; row < rows; ++row) {
			auto exact_dot = 0.0F;
			for (auto col = std::uint32_t{0}; col < cols; ++col) {
				exact_dot += x.at(col) * bake::bf16_to_float(matrix.at((std::size_t{row} * cols) + col));
			}
			auto const bound = bake::screen_lm_head_bound(*encoded, x, *norms, row);
			if (!ctx.expect(bound.has_value(), "screen_lm_head_bound succeeds")) {
				return;
			}
			if (!ctx.expect_ge(exact_dot, bound->lower) || !ctx.expect_le(exact_dot, bound->upper)) {
				return;
			}
		}
	}
}

/** Proves > 99% row elimination and exact top-1 / top-64 logit match on realistic peaky `lm_head` distributions. */
auto lm_head_screening_eliminates_over_99_percent(t::Context& ctx) -> void {
	auto rng = t::generator(0x1ead'5c4e);
	auto constexpr rows = std::uint32_t{8192};
	auto constexpr cols = std::uint32_t{2048};
	auto w_dist = std::normal_distribution<float>{0.0F, 0.02F};
	auto x_dist = std::normal_distribution<float>{0.0F, 1.0F};

	auto activation = std::vector<float>(cols);
	auto x_norm_sq = 0.0;
	for (auto& val : activation) {
		val = x_dist(rng);
		x_norm_sq += static_cast<double>(val) * static_cast<double>(val);
	}
	auto const x_norm = static_cast<float>(std::sqrt(x_norm_sq));

	auto matrix = std::vector<std::uint16_t>(std::size_t{rows} * cols);
	for (auto row = std::uint32_t{0}; row < rows; ++row) {
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			matrix.at((std::size_t{row} * cols) + col) = bake::float_to_bf16(w_dist(rng));
		}
	}
	// Plant a realistic peaky logit tail: 64 candidate tokens aligned with `activation` (logits ~14..24).
	for (auto rank = std::uint32_t{0}; rank < 64; ++rank) {
		auto const target_row = (rank * 127U) % rows;
		auto const signal = (24.0F - (0.15F * static_cast<float>(rank))) / (x_norm * x_norm);
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const base = bake::bf16_to_float(matrix.at((std::size_t{target_row} * cols) + col));
			matrix.at((std::size_t{target_row} * cols) + col) = bake::float_to_bf16(base + (signal * activation.at(col)));
		}
	}

	auto const encoded = bake::encode_lm_head_planes(matrix, rows, cols);
	if (!ctx.expect(encoded.has_value(), "encode_lm_head_planes succeeds")) {
		return;
	}
	// Exception rate on realistic Gaussian weights must be negligible (< 0.05%).
	auto const exc_ratio = static_cast<double>(encoded->exceptions.size()) / static_cast<double>(matrix.size());
	ctx.expect_le(exc_ratio, 0.0005);
	// Compute brute-force exact BF16 oracle top-64.
	auto exact_all = std::vector<bake::ScoredToken>{};
	exact_all.reserve(rows);
	for (auto row = std::uint32_t{0}; row < rows; ++row) {
		auto dot = 0.0F;
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			dot += activation.at(col) * bake::bf16_to_float(matrix.at((std::size_t{row} * cols) + col));
		}
		exact_all.push_back(bake::ScoredToken{.row = row, .logit = dot});
	}
	std::ranges::sort(exact_all, [](bake::ScoredToken const& lhs, bake::ScoredToken const& rhs) {
		return lhs.logit != rhs.logit ? lhs.logit > rhs.logit : lhs.row < rhs.row;
	});

	auto const top1 = bake::screen_and_rescore_topk(*encoded, activation, 1);
	auto const top64 = bake::screen_and_rescore_topk(*encoded, activation, 64);
	if (!ctx.expect(top1.has_value() && top64.has_value(), "screen_and_rescore_topk succeeds")) {
		return;
	}
	ctx.expect(top1->top_k.at(0) == exact_all.at(0), "top-1 matches exact BF16 oracle");
	ctx.expect(std::ranges::equal(top64->top_k, std::span{exact_all}.first(64)), "top-64 matches exact BF16 oracle");
	ctx.expect_gt(top1->eliminated_fraction, 0.99);
	ctx.expect_gt(top64->eliminated_fraction, 0.99);
}

[[nodiscard]] auto make_fake_checkpoint(bake::WeightTier tier, bake::DenseFormat dense, bake::DraftInclusion drafts)
    -> std::vector<safetensors::Tensor> {
	auto const inventory = bake::expected_inventory(tier, dense, drafts);
	auto out = std::vector<safetensors::Tensor>{};
	out.reserve(inventory.size() + 2);
	auto offset = std::size_t{0};
	for (auto const& spec : inventory) {
		out.push_back(safetensors::Tensor{
		    .name = spec.name,
		    .dtype = spec.expected_dtype,
		    .shape = spec.expected_shape,
		    .bytes = {.begin = offset, .end = offset + 16},
		});
		offset += 16;
	}
	// Include vision tower tensors to confirm they are cleanly excluded for text-only M0-M5.
	out.push_back(safetensors::Tensor{
	    .name = "model.visual.patch_embed.weight",
	    .dtype = safetensors::Dtype::Bf16,
	    .shape = {1280, 3, 14, 14},
	    .bytes = {.begin = offset, .end = offset + 16},
	});
	return out;
}

auto shard_planner_validates_qwen4_tiers_and_refusals(t::Context& ctx) -> void {
	// Verify exact compile-time tensor count formula across all (WeightTier, DraftInclusion) combinations.
	for (auto const tier : {bake::WeightTier::TierA_NvFp4, bake::WeightTier::TierB_OfficialFp8}) {
		for (auto const drafts : {bake::DraftInclusion::CoreOnly, bake::DraftInclusion::WithMtp, bake::DraftInclusion::WithMtpAndDflash2}) {
			auto const inv = bake::expected_inventory(tier, bake::DenseFormat::Int8PerChan, drafts);
			ctx.expect_eq(inv.size(), bake::expected_tensor_count(tier, drafts));
		}
	}

	// 1. Tier A (NVFP4 + INT8 dense + MTP + DFlash2).
	auto const ckpt_a =
	    make_fake_checkpoint(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::DraftInclusion::WithMtpAndDflash2);
	auto const plan_a =
	    bake::plan_shards(ckpt_a, bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::DraftInclusion::WithMtpAndDflash2);
	if (!ctx.expect(plan_a.has_value(), "Tier A shard plan succeeds")) {
		return;
	}
	ctx.expect_eq(plan_a->card_zero.size(), plan_a->card_one.size());
	ctx.expect_eq(plan_a->host_tensors.size(), std::size_t{2});
	ctx.expect_eq(plan_a->excluded_tensors.size(), std::size_t{1});
	// Verify every Card 0 / Card 1 slice pair is balanced and GDN QKV splits into 3 sections (Q, K, V).
	auto saw_gdn_qkv = false;
	auto saw_dflash_bf16 = false;
	auto saw_lm_head_split = false;
	for (auto index = std::size_t{0}; index < plan_a->card_zero.size(); ++index) {
		auto const& s0 = plan_a->card_zero.at(index);
		auto const& s1 = plan_a->card_one.at(index);
		ctx.expect_eq(s0.name, s1.name);
		ctx.expect_eq(s0.card_rows, s1.card_rows);
		ctx.expect_eq(s0.card_cols, s1.card_cols);
		if (s0.name == "model.layers.0.linear_attn.in_proj_qkv.weight") {
			saw_gdn_qkv = (s0.slice_count == 3 && s0.slices[0] == bake::AxisSlice{.begin = 0, .length = 1024} &&
			               s0.slices[1] == bake::AxisSlice{.begin = 2048, .length = 1024} &&
			               s0.slices[2] == bake::AxisSlice{.begin = 4096, .length = 2048} &&
			               s1.slices[0] == bake::AxisSlice{.begin = 1024, .length = 1024} &&
			               s1.slices[1] == bake::AxisSlice{.begin = 3072, .length = 1024} &&
			               s1.slices[2] == bake::AxisSlice{.begin = 6144, .length = 2048});
		}
		if (s0.name == "dflash.layers.0.mlp.gate_proj.weight") {
			saw_dflash_bf16 = (s0.target_kind == bake::TensorKind::Bf16Mma);
		}
		if (s0.name == "lm_head.weight") {
			saw_lm_head_split = (s0.card_rows == bake::qwen4_vocab_per_card && s1.card_rows == bake::qwen4_vocab_per_card &&
			                     s0.slices[0].begin == 0 && s1.slices[0].begin == bake::qwen4_vocab_per_card);
		}
	}
	ctx.expect(saw_gdn_qkv, "GDN QKV split into 3 sections across TP2");
	ctx.expect(saw_dflash_bf16, "DFlash2 layers stay BF16");
	ctx.expect(saw_lm_head_split, "lm_head splits vocab evenly across TP2");

	// 2. Tier B (Official FP8 + BF16 dense + MTP).
	auto const ckpt_b = make_fake_checkpoint(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp);
	auto const plan_b =
	    bake::plan_shards(ckpt_b, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp);
	if (ctx.expect(plan_b.has_value(), "Tier B shard plan succeeds")) {
		ctx.expect_eq(plan_b->card_zero.size(), plan_b->card_one.size());
	}

	// 3. Fail-closed refusals: missing, unknown, duplicate, dtype mismatch, shape mismatch.
	auto missing = ckpt_b;
	missing.erase(missing.begin());
	ctx.expect_eq(
	    bake::plan_shards(missing, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp)
	        .error()
	        .failure,
	    bake::Failure::MissingTensor);
	auto unknown = ckpt_b;
	unknown.push_back(
	    safetensors::Tensor{.name = "model.unexpected.weight", .dtype = safetensors::Dtype::Bf16, .shape = {16}, .bytes = {}});
	ctx.expect_eq(
	    bake::plan_shards(unknown, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp)
	        .error()
	        .failure,
	    bake::Failure::UnknownTensor);
	auto duplicate = ckpt_b;
	duplicate.push_back(ckpt_b.front());
	ctx.expect_eq(
	    bake::plan_shards(duplicate, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp)
	        .error()
	        .failure,
	    bake::Failure::DuplicateTensor);
	auto wrong_dtype = ckpt_b;
	wrong_dtype.front().dtype = safetensors::Dtype::F32;
	ctx.expect_eq(
	    bake::plan_shards(wrong_dtype, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp)
	        .error()
	        .failure,
	    bake::Failure::DtypeMismatch);
	auto wrong_shape = ckpt_b;
	wrong_shape.front().shape = {1, 1};
	ctx.expect_eq(
	    bake::plan_shards(wrong_shape, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::DraftInclusion::WithMtp)
	        .error()
	        .failure,
	    bake::Failure::ShapeMismatch);
}

auto every_bake_failure_is_classified_permanent(t::Context& ctx) -> void {
	auto constexpr failures = std::array{
	    bake::Failure::TruncatedImage,  bake::Failure::BadMagic,         bake::Failure::UnsupportedVersion, bake::Failure::CorruptHeader,
	    bake::Failure::MisalignedEntry, bake::Failure::OutOfBoundsEntry, bake::Failure::OverlappingEntries, bake::Failure::DigestMismatch,
	    bake::Failure::DuplicateTensor, bake::Failure::InvalidShape,     bake::Failure::BufferSizeMismatch, bake::Failure::NonFiniteWeight,
	    bake::Failure::NonFiniteScale,  bake::Failure::IndexOutOfRange,  bake::Failure::UnknownTensor,      bake::Failure::MissingTensor,
	    bake::Failure::ShapeMismatch,   bake::Failure::DtypeMismatch,
	};
	for (auto const failure : failures) {
		ctx.expect_eq(bake::BakeError{.failure = failure}.retry(), core::Retry::Permanent);
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "bake",
	              {
	                  t::test("image_format_round_trip_and_refusals", image_format_round_trip_and_refusals),
	                  t::test("e4m3_and_e2m1_tables_are_exact", e4m3_and_e2m1_tables_are_exact),
	                  t::test("mma_packers_round_trip_seed_1", [](t::Context& ctx) { mma_packers_round_trip_bijectively(ctx, 1); }),
	                  t::test("mma_packers_round_trip_seed_2", [](t::Context& ctx) { mma_packers_round_trip_bijectively(ctx, 2); }),
	                  t::test("lm_head_bit_exact_all_finite_bf16", lm_head_bit_exact_across_all_finite_bf16),
	                  t::test("lm_head_bounds_sound_seed_11", [](t::Context& ctx) { lm_head_bounds_are_100_percent_sound(ctx, 11); }),
	                  t::test("lm_head_bounds_sound_seed_22", [](t::Context& ctx) { lm_head_bounds_are_100_percent_sound(ctx, 22); }),
	                  t::test("lm_head_screening_eliminates_over_99_percent", lm_head_screening_eliminates_over_99_percent),
	                  t::test("shard_planner_validates_qwen4_tiers_and_refusals", shard_planner_validates_qwen4_tiers_and_refusals),
	                  t::test("every_bake_failure_is_permanent", every_bake_failure_is_classified_permanent),
	              });
}
