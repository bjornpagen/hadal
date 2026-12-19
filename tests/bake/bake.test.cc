// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake;
import engine.core;
import engine.model;
import engine.prims;
import engine.safetensors;
import engine.testing;
import engine.sha256;

namespace {

namespace bake = engine::bake;
namespace core = engine::core;
namespace dprims = engine::device::prims;
namespace dtile = engine::device::prims::tile;
namespace model = engine::model;
namespace safetensors = engine::safetensors;
namespace t = engine::testing;

struct [[nodiscard]] MockSinkError {
	std::uint32_t code;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Transient; }
	[[nodiscard]] constexpr auto operator==(MockSinkError const&) const -> bool = default;
};

struct RecordingSink {
	std::vector<std::byte> storage;
	std::optional<std::size_t> fail_on_call;
	std::size_t calls = 0;

	[[nodiscard]] auto write(std::uint64_t offset, std::span<std::byte const> data) -> core::Result<void, MockSinkError> {
		if (fail_on_call && calls == *fail_on_call) { return std::unexpected(MockSinkError{.code = 42}); }
		++calls;
		auto const pos = core::narrow<std::size_t>(offset);
		core::invariant(pos <= storage.size() && data.size() <= storage.size() - pos);
		std::ranges::copy(data, storage.begin() + core::narrow<std::ptrdiff_t>(pos));
		return {};
	}
};

static_assert(bake::WriteSink<RecordingSink>);

auto image_format_round_trip_streaming_and_refusals(t::Context& ctx) -> void {
	auto rng = t::generator(0x4b41'4b45);
	auto payloads = std::vector<bake::NamedPayload>{};
	auto constexpr sizes = std::array<std::size_t, 5>{0, 17, 128, 259, 4096};
	auto constexpr kinds = std::array{bake::TensorKind::NvFp4G16, bake::TensorKind::Fp8E4m3Block128, bake::TensorKind::Int8PerChan,
	                                  bake::TensorKind::Bf16Mma, bake::TensorKind::LmHeadPlaneHi4};
	for (auto i = std::size_t{0}; i < sizes.size(); ++i) {
		auto data = std::vector<std::byte>(sizes.at(i));
		for (auto& b : data) { b = static_cast<std::byte>(rng() & 0xffU); }
		payloads.push_back({.name = std::format("model.layers.{}.w", i), .kind = kinds.at(i),
		                    .rows = core::narrow<std::uint32_t>(16 * (i + 1)), .cols = 64, .payload = std::move(data)});
	}
	auto const encoded = bake::encode_image(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, model::KvFormat::Bf16,
	                                        bake::PleFormat::Fp8E4m3, bake::Card::Zero, payloads);
	auto const manifest = encoded ? bake::decode_image_manifest(*encoded) : std::unexpected(encoded.error());
	if (!ctx.expect(manifest.has_value(), "encode + decode manifest succeeds")) { return; }
	ctx.expect(manifest->header.magic == bake::image_magic && manifest->header.version == bake::image_version &&
	               manifest->header.tier == bake::WeightTier::TierA_NvFp4 && manifest->header.dense_format == bake::DenseFormat::Int8PerChan &&
	               manifest->header.card == bake::Card::Zero && manifest->header.kv_format == model::KvFormat::Bf16 &&
	               manifest->header.ple_format == bake::PleFormat::Fp8E4m3 && manifest->entries.size() == payloads.size(),
	           "header fields and count round-trip");
	for (auto i = std::size_t{0}; i < payloads.size(); ++i) {
		auto const& e = manifest->entries.at(i);
		auto const slice = bake::tensor_bytes(*encoded, e);
		ctx.expect(e.offset % bake::tensor_alignment == 0 && e.name_hash == bake::hash_tensor_name(payloads.at(i).name) &&
		               e.bytes == payloads.at(i).payload.size() && e.kind == payloads.at(i).kind && slice.has_value() &&
		               std::ranges::equal(*slice, payloads.at(i).payload),
		           "entry metadata and payload bytes round-trip");
	}
	auto const layout = bake::plan_image_layout(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, model::KvFormat::Bf16,
	                                            bake::PleFormat::Fp8E4m3, bake::Card::Zero, payloads);
	if (ctx.expect(layout.has_value(), "plan_image_layout succeeds")) {
		auto sink = RecordingSink{.storage = std::vector<std::byte>(core::narrow<std::size_t>(layout->header.total_bytes), std::byte{0xaa}),
		                          .fail_on_call = std::nullopt};
		auto const streamed = bake::write_image_to(sink, *layout, [&](std::size_t idx, bake::ChunkWriter<RecordingSink>& chunk) {
			auto const b = std::span<std::byte const>{payloads.at(idx).payload};
			auto const mid = b.size() / 3;
			auto const first = chunk.write(b.first(mid));
			return first ? chunk.write(b.subspan(mid)) : first;
		});
		ctx.expect(streamed.has_value() && sink.storage == *encoded && *streamed == manifest->header,
		           "multi-chunk streaming WriteSink matches encode_image bit-for-bit");
		auto failing = RecordingSink{.storage = std::vector<std::byte>(core::narrow<std::size_t>(layout->header.total_bytes), std::byte{0}),
		                             .fail_on_call = std::size_t{2}};
		auto const err = bake::encode_image_to(failing, *layout, payloads);
		ctx.expect(!err.has_value() && err.error() == MockSinkError{.code = 42}, "WriteSink error propagates");
	}
	auto const empty_img = bake::encode_image(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, model::KvFormat::Bf16,
	                                          bake::PleFormat::Bf16, bake::Card::Host, std::span<bake::NamedPayload const>{});
	ctx.expect(empty_img.has_value() && bake::decode_image_manifest(*empty_img).has_value(), "empty QW4I image round-trips");
	auto const host_payload = std::array{bake::NamedPayload{.name = std::string{bake::host_ple_table_name}, .kind = bake::TensorKind::Fp8Raw,
	                                                        .rows = 16, .cols = 128, .payload = std::vector<std::byte>(64, std::byte{0x38})}};
	auto const host_enc = bake::encode_image(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, model::KvFormat::Fp8E4m3,
	                                         bake::PleFormat::Bf16, bake::Card::Host, host_payload);
	auto const host_man = host_enc ? bake::decode_image_manifest(*host_enc) : std::unexpected(host_enc.error());
	ctx.expect(host_man.has_value() && host_man->header.card == bake::Card::Host && host_man->header.kv_format == model::KvFormat::Fp8E4m3 &&
	               host_man->header.ple_format == bake::PleFormat::Bf16 && host_man->entries.at(0).kind == bake::TensorKind::Fp8Raw,
	           "host image round-trips");
	auto tampered = *encoded;
	tampered.back() ^= std::byte{0x01};
	ctx.expect_eq(bake::decode_image_manifest(tampered).error().failure, bake::Failure::DigestMismatch);
	for (auto const [off, val, expected] : std::array<std::tuple<std::size_t, std::byte, bake::Failure>, 4>{{
	         {0, std::byte{'X'}, bake::Failure::BadMagic}, {4, std::byte{99}, bake::Failure::UnsupportedVersion},
	         {8, std::byte{99}, bake::Failure::CorruptHeader}, {11, std::byte{0x80}, bake::Failure::CorruptHeader},
	     }}) {
		auto m = *encoded;
		m.at(off) = val;
		ctx.expect_eq(bake::decode_image_manifest(m).error().failure, expected);
	}
	ctx.expect_eq(bake::decode_image_manifest(std::span{*encoded}.first(12)).error().failure, bake::Failure::TruncatedImage);
	auto dup = payloads;
	dup.push_back(payloads.front());
	ctx.expect_eq(bake::encode_image(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, model::KvFormat::Bf16,
	                                 bake::PleFormat::Fp8E4m3, bake::Card::One, dup).error().failure, bake::Failure::DuplicateTensor);
}

auto e4m3_and_e2m1_tables_are_exact(t::Context& ctx) -> void {
	auto finite = std::size_t{0};
	for (auto code = std::uint32_t{0}; code < 256; ++code) {
		auto const b = core::narrow<std::uint8_t>(code);
		auto const nan = (code == 0x7fU || code == 0xffU);
		ctx.expect_eq(bake::e4m3_is_finite(b), !nan);
		if (!nan) { ++finite; ctx.expect(std::isfinite(bake::e4m3_to_float(b)), "finite E4M3 decodes finite"); }
	}
	ctx.expect(finite == 254 && bake::e4m3_to_float(0x7eU) == 448.0F && bake::e4m3_to_float(0xfeU) == -448.0F &&
	               bake::e4m3_to_float(0x08U) == 0x1p-6F && bake::e4m3_to_float(0x01U) == 0x1p-9F, "E4M3 boundaries exact");
	auto constexpr e2m1 = std::array<float, 16>{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
	for (auto n = std::uint8_t{0}; n < 16; ++n) {
		ctx.expect_eq(std::bit_cast<std::uint32_t>(bake::e2m1_to_float(n)), std::bit_cast<std::uint32_t>(e2m1.at(n)));
	}
}

[[nodiscard]] auto rand_e4m3(std::mt19937_64& rng, std::uint8_t mask) -> std::uint8_t {
	auto code = core::narrow<std::uint8_t>(rng() & mask);
	while (!bake::e4m3_is_finite(code)) { code = core::narrow<std::uint8_t>(rng() & mask); }
	return code;
}

auto mma_packers_round_trip_bijectively(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto norm = std::normal_distribution<float>{0.0F, 0.25F};
	for (auto const [rows, cols] : std::array<std::pair<std::uint32_t, std::uint32_t>, 3>{{{16, 16}, {32, 64}, {128, 256}}}) {
		auto bf16 = std::vector<std::uint16_t>(std::size_t{rows} * cols);
		for (auto& v : bf16) {
			do { v = core::narrow<std::uint16_t>(rng() & 0xffffU); } while (!bake::bf16_is_finite(v));
		}
		auto const p = bake::repack_bf16(bf16, rows, cols);
		auto const u = p ? bake::unpack_bf16(*p) : std::unexpected(p.error());
		if (!ctx.expect(u.has_value() && *u == bf16, "BF16 MMA round-trips bit-exact")) { return; }
	}
	for (auto const [rows, cols] : std::array<std::pair<std::uint32_t, std::uint32_t>, 3>{{{16, 32}, {32, 64}, {128, 256}}}) {
		auto const n = std::size_t{rows} * cols;
		auto dense = std::vector<std::uint16_t>(n);
		for (auto r = std::uint32_t{0}; r < rows; ++r) {
			for (auto c = std::uint32_t{0}; c < cols; ++c) { dense.at((std::size_t{r} * cols) + c) = bake::float_to_bf16(r == 0 ? 0.0F : norm(rng)); }
		}
		auto const pi8 = bake::quantize_and_repack_int8_per_chan(dense, rows, cols);
		auto const ui8 = pi8 ? bake::unpack_int8_per_chan(*pi8) : std::unexpected(pi8.error());
		if (!ctx.expect(ui8.has_value() && pi8->row_scales.at(0) == 0.0F, "INT8 pack/unpack succeeds")) { return; }
		for (auto r = std::uint32_t{0}; r < rows; ++r) {
			auto const sc = pi8->row_scales.at(r);
			for (auto c = std::uint32_t{0}; c < cols; ++c) {
				auto const idx = (std::size_t{r} * cols) + c;
				if (!ctx.expect_near(static_cast<double>(static_cast<float>(ui8->at(idx)) * sc),
				                     static_cast<double>(bake::bf16_to_float(dense.at(idx))), static_cast<double>((0.5005F * sc) + 1e-7F))) { return; }
			}
		}
		auto fp8 = std::vector<std::uint8_t>(n);
		for (auto& code : fp8) { code = rand_e4m3(rng, 0xffU); }
		auto const scales = std::vector<float>(model::divide_up(rows, 128) * model::divide_up(cols, 128), 0.125F);
		auto const pf8 = bake::repack_fp8_e4m3(fp8, scales, rows, cols);
		auto const uf8 = pf8 ? bake::unpack_fp8_e4m3(*pf8) : std::unexpected(pf8.error());
		if (!ctx.expect(uf8.has_value() && *uf8 == fp8, "FP8 E4M3 MMA round-trips bit-exact")) { return; }
	}
	for (auto const [rows, cols] : std::array<std::pair<std::uint32_t, std::uint32_t>, 3>{{{16, 64}, {32, 128}, {128, 256}}}) {
		auto nv = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 2));
		for (auto& b : nv) { b = core::narrow<std::uint8_t>(rng() & 0xffU); }
		auto gs = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 16));
		for (auto& b : gs) { b = rand_e4m3(rng, 0xffU); }
		auto const p = bake::repack_nvfp4_g16(nv, gs, 0.0625F, rows, cols);
		auto const u = p ? bake::unpack_nvfp4_g16(*p) : std::unexpected(p.error());
		if (!ctx.expect(u.has_value() && u->packed_nibbles == nv && u->group_scales == gs, "NVFP4 round-trips bit-exact")) { return; }
		auto src = std::vector<std::uint16_t>(std::size_t{rows} * cols);
		for (auto& v : src) { v = bake::float_to_bf16(norm(rng)); }
		auto const q = bake::quantize_and_repack_nvfp4_g16(src, rows, cols);
		if (!ctx.expect(q.has_value() && std::isfinite(q->scale_2) && q->scale_2 > 0.0F && bake::unpack_nvfp4_g16(*q).has_value(), "BF16->NVFP4 succeeds")) {
			return;
		}
	}
	auto const bad_bf16 = std::vector<std::uint16_t>(256, 0x7fc0U);
	auto const bad_fp8 = std::vector<std::uint8_t>(512, 0x7fU);
	auto const one_s = std::array<float, 1>{1.0F};
	auto const ok_nv = std::vector<std::uint8_t>(512, 0);
	auto const bad_gs = std::vector<std::uint8_t>(64, 0xffU);
	ctx.expect_eq(bake::repack_bf16(bad_bf16, 16, 16).error().failure, bake::Failure::NonFiniteWeight);
	ctx.expect_eq(bake::repack_bf16(bad_bf16, 15, 16).error().failure, bake::Failure::InvalidShape);
	ctx.expect_eq(bake::quantize_and_repack_int8_per_chan(std::vector<std::uint16_t>(256, 0), 16, 16).error().failure, bake::Failure::InvalidShape);
	ctx.expect_eq(bake::repack_fp8_e4m3(bad_fp8, one_s, 16, 32).error().failure, bake::Failure::NonFiniteWeight);
	ctx.expect_eq(bake::repack_fp8_e4m3(std::span{bad_fp8}.first(256), one_s, 16, 16).error().failure, bake::Failure::InvalidShape);
	ctx.expect_eq(bake::repack_nvfp4_g16(ok_nv, bad_gs, 1.0F, 16, 64).error().failure, bake::Failure::NonFiniteScale);
	ctx.expect_eq(bake::repack_nvfp4_g16(std::span{ok_nv}.first(256), std::span{bad_gs}.first(32), 1.0F, 16, 32).error().failure, bake::Failure::InvalidShape);
}

/** Unified compile-time verifier for any `WeightTileDecoder`: bit-exact element decode + FP32 matvec check. */
template<dprims::WeightTileDecoder Tile, class StepScaleFn, class CheckElemFn, class EpilogueFn>
[[nodiscard]] auto verify_tile_decoder(t::Context& ctx, std::span<std::byte const> packed, std::span<float const> x,
                                       std::span<float const> ref_y, std::uint32_t rows, std::uint32_t cols, double tol,
                                       StepScaleFn step_scale_of, CheckElemFn check_elem, EpilogueFn epilogue_of) -> bool {
	auto const k_chunks = core::narrow<std::uint32_t>(dtile::k_chunks_of<Tile>(cols));
	auto constexpr k_stride = core::narrow<std::uint32_t>(Tile::tile_k_per_chunk);
	auto constexpr steps = core::narrow<std::uint32_t>(Tile::k_steps_per_chunk);
	auto got_y = std::vector<float>(rows, 0.0F);
	for (auto rt = std::uint32_t{0}; rt < rows / bake::mma_tile_m; ++rt) {
		for (auto lane = std::uint32_t{0}; lane < bake::warp_lanes; ++lane) {
			auto const g = lane / 4U;
			auto const run_chunk = [&](std::uint32_t kc, dprims::Accumulator& acc) -> bool {
				auto const base = core::narrow<std::size_t>(dtile::chunk_index<Tile>(rt, kc, lane, cols)) * sizeof(dprims::Chunk);
				auto chunk = dprims::Chunk{};
				for (auto w = std::size_t{0}; w < 4; ++w) { chunk.word[w] = core::read_le<std::uint32_t>(packed, base + (w * 4)); }
				auto const dec = Tile::decode_model(chunk);
				for (auto step = std::uint32_t{0}; step < steps; ++step) {
					auto const frag = Tile::apply_step_scale_model(dec.step[step], step_scale_of(rt, kc, step, g));
					for (auto reg = std::uint32_t{0}; reg < 4U; ++reg) {
						auto const pair = dprims::Bf16x2{.bits = frag.reg[reg]};
						for (auto half = std::uint32_t{0}; half < 2U; ++half) {
							auto const coord = dprims::fragment::a(static_cast<int>(lane), static_cast<int>(reg), static_cast<int>(half));
							auto const abs_r = (rt * bake::mma_tile_m) + core::narrow<std::uint32_t>(coord.row);
							auto const abs_c = (kc * k_stride) + (step * 16U) + core::narrow<std::uint32_t>(coord.column);
							auto const got = half == 0U ? dprims::first(pair) : dprims::second(pair);
							if (!check_elem(abs_r, abs_c, got)) { return false; }
							acc.reg[reg % 2U == 0U ? 0U : 2U] += dprims::widen(got) * x.at(abs_c);
						}
					}
				}
				return true;
			};
			auto const finish = [&](dprims::Accumulator acc, std::uint32_t kb) {
				acc = Tile::apply_epilogue(acc, epilogue_of(rt, kb, g));
				got_y.at((rt * 16U) + g) += acc.reg[0];
				got_y.at((rt * 16U) + g + 8U) += acc.reg[2];
			};
			if constexpr (dprims::HasBlockScaleEpilogue<Tile>) {
				for (auto kb = std::uint32_t{0}; kb < cols / 128U; ++kb) {
					auto blk = dprims::Accumulator{.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
					for (auto sub = std::uint32_t{0}; sub < 4U; ++sub) {
						if (!run_chunk((kb * 4U) + sub, blk)) { return false; }
					}
					finish(blk, kb);
				}
			} else {
				auto acc = dprims::Accumulator{.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
				for (auto kc = std::uint32_t{0}; kc < k_chunks; ++kc) {
					if (!run_chunk(kc, acc)) { return false; }
				}
				finish(acc, 0U);
			}
		}
	}
	for (auto r = std::uint32_t{0}; r < rows; ++r) {
		if (!ctx.expect_near(static_cast<double>(got_y.at(r)), static_cast<double>(ref_y[r]), tol)) { return false; }
	}
	return true;
}

auto packed_weights_decode_via_device_tile_decoders(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto constexpr rows = std::uint32_t{128};
	auto constexpr cols = std::uint32_t{256};
	auto dist = std::normal_distribution<float>{0.0F, 0.5F};
	auto x = std::vector<float>(cols);
	for (auto& v : x) { v = bake::bf16_to_float(bake::float_to_bf16(dist(rng))); }
	auto const make_ref = [&](auto val_at) {
		auto ref = std::vector<float>(rows, 0.0F);
		for (auto r = std::uint32_t{0}; r < rows; ++r) {
			for (auto c = std::uint32_t{0}; c < cols; ++c) { ref.at(r) += val_at(r, c) * x.at(c); }
		}
		return ref;
	};
	auto w_bf16 = std::vector<std::uint16_t>(std::size_t{rows} * cols);
	for (auto& b : w_bf16) { b = bake::float_to_bf16(dist(rng)); }
	auto const p_bf16 = bake::repack_bf16(w_bf16, rows, cols);
	if (!ctx.expect(p_bf16.has_value(), "repack_bf16 succeeds") ||
	    !verify_tile_decoder<dprims::Bf16Tile>(
	        ctx, p_bf16->packed, x, make_ref([&](auto r, auto c) { return bake::bf16_to_float(w_bf16.at((std::size_t{r} * cols) + c)); }),
	        rows, cols, 1e-4, [](auto, auto, auto, auto) { return dprims::Bf16Tile::StepScale{}; },
	        [&](auto r, auto c, dprims::Bf16 got) { return ctx.expect_eq(got.bits, w_bf16.at((std::size_t{r} * cols) + c)); },
	        [](auto, auto, auto) { return dprims::Bf16Tile::EpilogueScale{}; })) { return; }

	auto const p_i8 = bake::quantize_and_repack_int8_per_chan(w_bf16, rows, cols);
	auto const q_i8 = p_i8 ? bake::unpack_int8_per_chan(*p_i8) : std::unexpected(p_i8.error());
	if (!ctx.expect(q_i8.has_value(), "INT8 pack/unpack succeeds") ||
	    !verify_tile_decoder<dprims::Int8PerChanTile>(
	        ctx, p_i8->packed, x,
	        make_ref([&](auto r, auto c) { return static_cast<float>(q_i8->at((std::size_t{r} * cols) + c)) * p_i8->row_scales.at(r); }),
	        rows, cols, 1e-4, [](auto, auto, auto, auto) { return dprims::Int8PerChanTile::StepScale{}; },
	        [&](auto r, auto c, dprims::Bf16 got) { return ctx.expect_eq(dprims::widen(got), static_cast<float>(q_i8->at((std::size_t{r} * cols) + c))); },
	        [&](auto rt, auto, auto g) {
		        return dprims::Int8PerChanTile::EpilogueScale{.row_top = p_i8->row_scales.at((rt * 16U) + g), .row_bottom = p_i8->row_scales.at((rt * 16U) + g + 8U)};
	        })) {
		return;
	}
	auto w_fp8 = std::vector<std::uint8_t>(std::size_t{rows} * cols);
	for (auto& code : w_fp8) { code = rand_e4m3(rng, 0xffU); }
	auto constexpr bscales = std::array<float, 2>{0.125F, 0.375F};
	auto const p_fp8 = bake::repack_fp8_e4m3(w_fp8, bscales, rows, cols);
	if (!ctx.expect(p_fp8.has_value(), "repack_fp8_e4m3 succeeds") ||
	    !verify_tile_decoder<dprims::Fp8E4m3Tile>(
	        ctx, p_fp8->packed, x,
	        make_ref([&](auto r, auto c) { return bake::e4m3_to_float(w_fp8.at((std::size_t{r} * cols) + c)) * bscales.at(c / 128U); }),
	        rows, cols, 2e-2, [](auto, auto, auto, auto) { return dprims::Fp8E4m3Tile::StepScale{}; },
	        [&](auto r, auto c, dprims::Bf16 got) { return ctx.expect(got == dprims::to_bf16(dprims::E4m3{.bits = w_fp8.at((std::size_t{r} * cols) + c)}), "FP8 bit-exact"); },
	        [&](auto rt, auto kb, auto) {
		        return dprims::Fp8E4m3Tile::EpilogueScale{.block_scale = p_fp8->block_scales.at(core::narrow<std::size_t>(dtile::fp8_block_scale_index((rt * 16U) / 128U, kb, cols)))};
	        })) {
		return;
	}
	auto w_nib = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 2));
	for (auto& b : w_nib) { b = core::narrow<std::uint8_t>(rng() & 0xffU); }
	auto g_scales = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 16));
	for (auto& b : g_scales) { b = rand_e4m3(rng, 0x5fU); }
	auto constexpr scale_2 = 0.03125F;
	auto const p_nv = bake::repack_nvfp4_g16(w_nib, g_scales, scale_2, rows, cols);
	auto const nv_val = [&](std::uint32_t r, std::uint32_t c) {
		auto const b = w_nib.at((std::size_t{r} * (cols / 2)) + (c / 2));
		auto const nib = core::narrow<std::uint8_t>(c % 2 == 0 ? (std::uint32_t{b} & 0xfU) : (std::uint32_t{b} >> 4U));
		return bake::e2m1_to_float(nib) * bake::e4m3_to_float(g_scales.at((std::size_t{r} * (cols / 16)) + (c / 16)));
	};
	std::ignore = ctx.expect(p_nv.has_value(), "repack_nvfp4_g16 succeeds") &&
	              verify_tile_decoder<dprims::NvFp4Tile>(
	                  ctx, p_nv->packed_weights, x, make_ref([&](auto r, auto c) { return nv_val(r, c) * scale_2; }), rows, cols, 2e-3,
	                  [&](auto rt, auto kc, auto step, auto g) {
		                  auto const sb = core::narrow<std::size_t>(dtile::nvfp4_scale_index(rt, (kc * 4U) + step, 0, cols));
		                  return dprims::NvFp4Tile::StepScale{.row_top = {.bits = p_nv->packed_scales.at(sb + g)}, .row_bottom = {.bits = p_nv->packed_scales.at(sb + g + 8U)}};
	                  },
	                  [&](auto r, auto c, dprims::Bf16 got) { return ctx.expect_eq(dprims::widen(got), nv_val(r, c)); },
	                  [&](auto, auto, auto) { return dprims::NvFp4Tile::EpilogueScale{.scale_2 = p_nv->scale_2}; });
}

auto lm_head_bit_exact_across_all_finite_bf16(t::Context& ctx) -> void {
	auto matrix = std::vector<std::uint16_t>{};
	matrix.reserve(65'536);
	for (auto bits = std::uint32_t{0}; bits < 65'536; ++bits) {
		if (auto const raw = core::narrow<std::uint16_t>(bits); bake::bf16_is_finite(raw)) { matrix.push_back(raw); }
	}
	if (!ctx.expect_eq(matrix.size(), std::size_t{255} * 256)) { return; }
	auto rng = t::generator(0xbf16'0001);
	std::ranges::shuffle(matrix, rng);
	auto constexpr base_rows = std::uint32_t{255};
	auto constexpr cols = std::uint32_t{256};
	matrix.resize(std::size_t{base_rows + 4U} * cols, 0);
	for (auto c = std::uint32_t{0}; c < cols; ++c) {
		matrix.at((std::size_t{base_rows + 1} * cols) + c) = c % 2 == 0 ? 0x0000U : 0x8000U;
		matrix.at((std::size_t{base_rows + 2} * cols) + c) = core::narrow<std::uint16_t>((c % 127) + 1);
		matrix.at((std::size_t{base_rows + 3} * cols) + c) = c == 0 ? 0x7f7fU : (c == 1 ? 0x0001U : 0x8001U);
	}
	auto const encoded = bake::encode_lm_head_planes(matrix, base_rows + 4U, cols);
	auto const decoded = encoded ? bake::decode_lm_head_exact(*encoded) : std::unexpected(encoded.error());
	ctx.expect(encoded.has_value() && encoded->hi4.size() + encoded->mid4.size() + encoded->lo8.size() == matrix.size() * 2 &&
	               decoded.has_value() && *decoded == matrix,
	           "all 65,280 finite BF16 codes decode bit-exact in 16 bits/weight");
}

auto lm_head_bounds_are_100_percent_sound(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto constexpr rows = std::uint32_t{512};
	auto constexpr cols = std::uint32_t{2048};
	auto w_dist = std::normal_distribution<float>{0.0F, 0.02F};
	auto matrix = std::vector<std::uint16_t>(std::size_t{rows} * cols);
	for (auto r = std::uint32_t{0}; r < rows; ++r) {
		for (auto c = std::uint32_t{0}; c < cols; ++c) {
			auto const v = r == 0 ? 0.0F : r == 1 ? static_cast<float>(static_cast<int>((rng() % 15) - 7)) * 0.125F
			             : r == 2 ? (c == 17 ? 12.0F : w_dist(rng) * 0.01F) : w_dist(rng);
			matrix.at((std::size_t{r} * cols) + c) = bake::float_to_bf16(v);
		}
	}
	auto const encoded = bake::encode_lm_head_planes(matrix, rows, cols);
	if (!ctx.expect(encoded.has_value(), "encode_lm_head_planes succeeds")) { return; }
	auto x_dist = std::normal_distribution<float>{0.0F, 1.0F};
	for (auto mode = 0; mode < 3; ++mode) {
		auto x = std::vector<float>(cols, 0.0F);
		if (mode != 1) { for (auto& v : x) { v = x_dist(rng) * (mode == 2 ? 0.5F : 1.0F); } }
		if (mode == 1) { x.at(17) = 7.5F; x.at(1023) = -4.25F; } else if (mode == 2) { x.at(0) = 25.0F; x.at(512) = -22.0F; }
		auto const norms = bake::activation_norms(x);
		if (!ctx.expect(norms.has_value(), "activation_norms succeeds")) { return; }
		for (auto r = std::uint32_t{0}; r < rows; ++r) {
			auto dot = 0.0F;
			for (auto c = std::uint32_t{0}; c < cols; ++c) { dot += x.at(c) * bake::bf16_to_float(matrix.at((std::size_t{r} * cols) + c)); }
			auto const b = bake::screen_lm_head_bound(*encoded, x, *norms, r);
			if (!ctx.expect(b.has_value() && dot >= b->lower && dot <= b->upper, "sound [lower, upper] bound")) { return; }
		}
	}
}

auto lm_head_screening_eliminates_over_99_percent(t::Context& ctx) -> void {
	auto rng = t::generator(0x1ead'5c4e);
	auto constexpr rows = std::uint32_t{8192};
	auto constexpr cols = std::uint32_t{2048};
	auto w_dist = std::normal_distribution<float>{0.0F, 0.02F};
	auto x_dist = std::normal_distribution<float>{0.0F, 1.0F};
	auto activation = std::vector<float>(cols);
	auto x_norm_sq = 0.0;
	for (auto& v : activation) { v = x_dist(rng); x_norm_sq += static_cast<double>(v) * static_cast<double>(v); }
	auto matrix = std::vector<std::uint16_t>(std::size_t{rows} * cols);
	for (auto& b : matrix) { b = bake::float_to_bf16(w_dist(rng)); }
	for (auto rank = std::uint32_t{0}; rank < 64; ++rank) {
		auto const target = (rank * 127U) % rows;
		auto const sig = (24.0F - (0.15F * static_cast<float>(rank))) / static_cast<float>(x_norm_sq);
		for (auto c = std::uint32_t{0}; c < cols; ++c) {
			auto& cell = matrix.at((std::size_t{target} * cols) + c);
			cell = bake::float_to_bf16(bake::bf16_to_float(cell) + (sig * activation.at(c)));
		}
	}
	auto const encoded = bake::encode_lm_head_planes(matrix, rows, cols);
	if (!ctx.expect(encoded.has_value(), "encode_lm_head_planes succeeds")) { return; }
	ctx.expect_le(static_cast<double>(encoded->exceptions.size()) / static_cast<double>(matrix.size()), 0.0005);
	auto exact = std::vector<bake::ScoredToken>{};
	exact.reserve(rows);
	for (auto r = std::uint32_t{0}; r < rows; ++r) {
		auto dot = 0.0F;
		for (auto c = std::uint32_t{0}; c < cols; ++c) { dot += activation.at(c) * bake::bf16_to_float(matrix.at((std::size_t{r} * cols) + c)); }
		exact.push_back({.row = r, .logit = dot});
	}
	std::ranges::sort(exact, [](bake::ScoredToken const& l, bake::ScoredToken const& r) { return l.logit != r.logit ? l.logit > r.logit : l.row < r.row; });
	auto const top1 = bake::screen_and_rescore_topk(*encoded, activation, 1);
	auto const top64 = bake::screen_and_rescore_topk(*encoded, activation, 64);
	ctx.expect(top1.has_value() && top64.has_value() && top1->top_k.at(0) == exact.at(0) &&
	               std::ranges::equal(top64->top_k, std::span{exact}.first(64)) && top1->eliminated_fraction > 0.99 &&
	               top64->eliminated_fraction > 0.99,
	           "screened top-1 and top-64 match exact oracle with >99% elimination");
}

[[nodiscard]] auto make_fake_checkpoint(bake::WeightTier tier, bake::DenseFormat dense, bake::PleFormat ple, bake::DraftInclusion drafts)
    -> std::vector<safetensors::Tensor> {
	auto const inv = bake::expected_inventory(tier, dense, ple, drafts);
	auto out = std::vector<safetensors::Tensor>{};
	out.reserve(inv.size() + 2);
	auto off = std::size_t{0};
	for (auto const& s : inv) {
		out.push_back({.name = s.name, .dtype = s.expected_dtype, .shape = s.expected_shape, .bytes = {.begin = off, .end = off + 16}});
		off += 16;
	}
	out.push_back({.name = "model.visual.patch_embed.weight", .dtype = safetensors::Dtype::Bf16, .shape = {1280, 3, 14, 14}, .bytes = {.begin = off, .end = off + 16}});
	if (tier == bake::WeightTier::TierA_NvFp4) {
		out.push_back({.name = "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale", .dtype = safetensors::Dtype::F32, .shape = {}, .bytes = {.begin = off + 16, .end = off + 20}});
	}
	return out;
}

auto shard_planner_validates_qwen4_tiers_and_refusals(t::Context& ctx) -> void {
	for (auto const tier : {bake::WeightTier::TierA_NvFp4, bake::WeightTier::TierB_OfficialFp8}) {
		for (auto const ple : {bake::PleFormat::Fp8E4m3, bake::PleFormat::Bf16}) {
			for (auto const d : {bake::DraftInclusion::CoreOnly, bake::DraftInclusion::WithMtp, bake::DraftInclusion::WithMtpAndDflash2}) {
				ctx.expect_eq(bake::expected_inventory(tier, bake::DenseFormat::Int8PerChan, ple, d).size(), bake::expected_tensor_count(tier, ple, d));
			}
		}
	}
	auto const ckpt_a = make_fake_checkpoint(bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::PleFormat::Fp8E4m3, bake::DraftInclusion::WithMtpAndDflash2);
	auto const plan_a = bake::plan_shards(ckpt_a, bake::WeightTier::TierA_NvFp4, bake::DenseFormat::Int8PerChan, bake::PleFormat::Fp8E4m3, bake::DraftInclusion::WithMtpAndDflash2);
	if (!ctx.expect(plan_a.has_value(), "Tier A shard plan succeeds")) { return; }
	ctx.expect(plan_a->card_zero.size() == plan_a->card_one.size() && plan_a->host_tensors.size() == 131 &&
	               plan_a->metadata_tensors.size() == 3 && plan_a->excluded_tensors.size() == 2, "Tier A counts match");
	auto flags = std::array<bool, 4>{};
	for (auto i = std::size_t{0}; i < plan_a->card_zero.size(); ++i) {
		auto const& s0 = plan_a->card_zero.at(i);
		auto const& s1 = plan_a->card_one.at(i);
		ctx.expect(s0.name == s1.name && s0.card_rows == s1.card_rows && s0.card_cols == s1.card_cols, "balanced TP2 slice");
		if (s0.name == "model.language_model.layers.0.linear_attn.in_proj_qkv.weight") {
			flags[0] = (s0.slice_count == 3 &&
			            s0.slices == std::array<bake::AxisSlice, 3>{{{.begin = 0, .length = 1024}, {.begin = 2048, .length = 1024}, {.begin = 4096, .length = 2048}}} &&
			            s1.slices == std::array<bake::AxisSlice, 3>{{{.begin = 1024, .length = 1024}, {.begin = 3072, .length = 1024}, {.begin = 6144, .length = 2048}}});
		} else if (s0.name == "layers.0.mlp.gate_proj.weight") { flags[1] = (s0.target_kind == bake::TensorKind::Bf16Mma); }
		else if (s0.name == "lm_head.weight") { flags[2] = (s0.card_rows == model::vocab_per_card && s0.slices[0].begin == 0 && s1.slices[0].begin == model::vocab_per_card); }
		else if (s0.name == "mtp.layers.0.mlp.experts.gate_up_proj") { flags[3] = (s0.target_kind == bake::TensorKind::NvFp4G16); }
	}
	ctx.expect(std::ranges::all_of(flags, std::identity{}), "GDN QKV, DFlash2 BF16, lm_head split, and MTP fused verified");
	auto const ckpt_b = make_fake_checkpoint(bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::PleFormat::Bf16, bake::DraftInclusion::WithMtp);
	auto const plan_b = bake::plan_shards(ckpt_b, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::PleFormat::Bf16, bake::DraftInclusion::WithMtp);
	ctx.expect(plan_b.has_value() && plan_b->card_zero.size() == plan_b->card_one.size() && plan_b->host_tensors.size() == 129, "Tier B succeeds");
	auto const check_fail = [&](std::vector<safetensors::Tensor> bad, bake::Failure f) {
		ctx.expect_eq(bake::plan_shards(bad, bake::WeightTier::TierB_OfficialFp8, bake::DenseFormat::Bf16, bake::PleFormat::Bf16, bake::DraftInclusion::WithMtp).error().failure, f);
	};
	auto m = ckpt_b; m.erase(m.begin()); check_fail(std::move(m), bake::Failure::MissingTensor);
	auto u = ckpt_b; u.push_back({.name = "model.unexpected.weight", .dtype = safetensors::Dtype::Bf16, .shape = {16}, .bytes = {}}); check_fail(std::move(u), bake::Failure::UnknownTensor);
	auto d = ckpt_b; d.push_back(ckpt_b.front()); check_fail(std::move(d), bake::Failure::DuplicateTensor);
	auto dt = ckpt_b; dt.front().dtype = safetensors::Dtype::F32; check_fail(std::move(dt), bake::Failure::DtypeMismatch);
	auto sh = ckpt_b; sh.front().shape = {1, 1}; check_fail(std::move(sh), bake::Failure::ShapeMismatch);
}

auto complete_bundle_identity(t::Context& ctx) -> void {
	auto members = bake::BundleMembers{.zero = engine::sha256::digest("card zero"), .one = engine::sha256::digest("card one"),
	                                   .host = engine::sha256::digest("host")};
	auto const sources = engine::sha256::digest("ordered shards");
	auto manifest = bake::bundle_manifest(members, sources);
	ctx.expect(bake::verify_bundle(manifest, members) == sources, "manifest identifies the source checkpoint");
	ctx.expect(!bake::verify_bundle(std::span{manifest}.first(63), members), "truncated manifest refused");
	std::swap(members.zero, members.one);
	ctx.expect(!bake::verify_bundle(manifest, members), "the rank order is significant");
	std::swap(members.zero, members.one);
	manifest.front() ^= std::byte{1};
	ctx.expect(!bake::verify_bundle(manifest, members), "changing source identity breaks the seal");
	manifest.front() ^= std::byte{1};
	manifest.back() ^= std::byte{1};
	ctx.expect(!bake::verify_bundle(manifest, members), "changing the seal is detected");
}

auto every_bake_failure_is_classified_permanent(t::Context& ctx) -> void {
	for (auto const f : {bake::Failure::TruncatedImage, bake::Failure::BadMagic, bake::Failure::UnsupportedVersion, bake::Failure::CorruptHeader,
	                     bake::Failure::MisalignedEntry, bake::Failure::OutOfBoundsEntry, bake::Failure::OverlappingEntries,
	                     bake::Failure::DigestMismatch, bake::Failure::DuplicateTensor, bake::Failure::InvalidShape,
	                     bake::Failure::BufferSizeMismatch, bake::Failure::NonFiniteWeight, bake::Failure::NonFiniteScale,
	                     bake::Failure::IndexOutOfRange, bake::Failure::UnknownTensor, bake::Failure::MissingTensor,
	                     bake::Failure::ShapeMismatch, bake::Failure::DtypeMismatch}) {
		ctx.expect_eq(bake::BakeError{.failure = f}.retry(), core::Retry::Permanent);
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "bake", {
	    t::test("complete_bundle_identity", complete_bundle_identity),
	    t::test("image_format_round_trip_streaming_and_refusals", image_format_round_trip_streaming_and_refusals),
	    t::test("e4m3_and_e2m1_tables_are_exact", e4m3_and_e2m1_tables_are_exact),
	    t::test("mma_packers_round_trip_seed_1", [](t::Context& ctx) { mma_packers_round_trip_bijectively(ctx, 1); }),
	    t::test("mma_packers_round_trip_seed_2", [](t::Context& ctx) { mma_packers_round_trip_bijectively(ctx, 2); }),
	    t::test("packed_weights_decode_via_device_tile_decoders", [](t::Context& ctx) { packed_weights_decode_via_device_tile_decoders(ctx, 42); }),
	    t::test("lm_head_bit_exact_all_finite_bf16", lm_head_bit_exact_across_all_finite_bf16),
	    t::test("lm_head_bounds_sound_seed_11", [](t::Context& ctx) { lm_head_bounds_are_100_percent_sound(ctx, 11); }),
	    t::test("lm_head_bounds_sound_seed_22", [](t::Context& ctx) { lm_head_bounds_are_100_percent_sound(ctx, 22); }),
	    t::test("lm_head_screening_eliminates_over_99_percent", lm_head_screening_eliminates_over_99_percent),
	    t::test("shard_planner_validates_qwen4_tiers_and_refusals", shard_planner_validates_qwen4_tiers_and_refusals),
	    t::test("every_bake_failure_is_permanent", every_bake_failure_is_classified_permanent),
	});
}
