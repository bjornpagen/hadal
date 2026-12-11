// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.safetensors;
import engine.testing;

namespace {

namespace core = engine::core;
namespace safetensors = engine::safetensors;
namespace t = engine::testing;

using safetensors::Dtype;
using safetensors::Failure;

constexpr auto all_dtypes = std::array{Dtype::Bf16, Dtype::F8E4M3, Dtype::U8, Dtype::F32, Dtype::F16, Dtype::I8, Dtype::I32, Dtype::I64};
constexpr auto unknown_dtype_names = std::array<std::string_view, 6>{"F64", "U64", "U16", "BOOL", "F8_E5M2", "U32"};

enum class BreakKind : std::uint8_t { Gap, Leftover, Size, UnknownDtype, Duplicate, MalformedMetadata };
struct BreakCase { BreakKind kind; std::string_view suffix; Failure failure; };

constexpr auto break_cases = std::array<BreakCase, 6>{{
    {.kind = BreakKind::Gap, .suffix = "gap", .failure = Failure::Untiled},
    {.kind = BreakKind::Leftover, .suffix = "leftover", .failure = Failure::Untiled},
    {.kind = BreakKind::Size, .suffix = "size_mismatch", .failure = Failure::SizeMismatch},
    {.kind = BreakKind::UnknownDtype, .suffix = "unknown_dtype", .failure = Failure::UnknownDtype},
    {.kind = BreakKind::Duplicate, .suffix = "duplicate_name", .failure = Failure::DuplicateName},
    {.kind = BreakKind::MalformedMetadata, .suffix = "non_string_metadata", .failure = Failure::MalformedMetadata},
}};

struct Planned {
	std::string name;
	std::string dtype;
	std::vector<std::size_t> shape;
	std::size_t begin;
	std::size_t end;
};

[[nodiscard]] auto make_decoder() -> safetensors::Decoder {
	auto decoder = safetensors::Decoder::make();
	core::invariant(decoder.has_value());
	return std::move(*decoder);
}

[[nodiscard]] auto plan(std::mt19937_64& rng) -> std::vector<Planned> {
	auto const count = std::uniform_int_distribution<std::size_t>{1, 16}(rng);
	auto tensors = std::vector<Planned>{};
	tensors.reserve(count);
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const dtype = all_dtypes.at(std::uniform_int_distribution<std::size_t>{0, all_dtypes.size() - 1}(rng));
		auto const rank = std::uniform_int_distribution<std::size_t>{0, 3}(rng);
		auto shape = std::vector<std::size_t>{};
		auto bytes = safetensors::element_bytes(dtype);
		for (auto a = std::size_t{0}; a < rank; ++a) {
			shape.push_back(std::uniform_int_distribution<std::size_t>{0, 5}(rng));
			bytes *= shape.back();
		}
		tensors.push_back({.name = std::format("t{}.w", i), .dtype = std::string{safetensors::dtype_name(dtype)}, .shape = std::move(shape), .begin = 0, .end = bytes});
	}
	std::ranges::shuffle(tensors, rng);
	auto offset = std::size_t{0};
	for (auto& item : tensors) {
		auto const bytes = item.end;
		item.begin = offset;
		item.end = offset + bytes;
		offset = item.end;
	}
	std::ranges::shuffle(tensors, rng);
	return tensors;
}

[[nodiscard]] auto header_text(std::span<Planned const> tensors, std::string_view metadata) -> std::string {
	auto text = std::string{"{"};
	if (!metadata.empty()) { text += std::format("\"__metadata__\":{},", metadata); }
	for (auto const& item : tensors) {
		auto shape = std::string{};
		for (auto const e : item.shape) { shape += std::format("{}{}", shape.empty() ? "" : ",", e); }
		text += std::format(R"("{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{},{}]}},)", item.name, item.dtype, shape, item.begin, item.end);
	}
	text.back() = '}';
	return text;
}

[[nodiscard]] auto encode(std::string_view header, std::size_t data_bytes, std::size_t padding) -> std::vector<std::byte> {
	auto file = std::vector<std::byte>{};
	file.reserve(8 + header.size() + padding + data_bytes);
	core::append_le<std::uint64_t>(file, core::narrow<std::uint64_t>(header.size() + padding));
	for (auto const ch : header) { file.push_back(static_cast<std::byte>(ch)); }
	file.insert(file.end(), padding, std::byte{' '});
	file.insert(file.end(), data_bytes, std::byte{0x5a});
	return file;
}

[[nodiscard]] auto data_size(std::span<Planned const> tensors) -> std::size_t {
	auto total = std::size_t{0};
	for (auto const& item : tensors) { total = std::max(total, item.end); }
	return total;
}

[[nodiscard]] auto failure_of(safetensors::Decoder& decoder, std::span<std::byte const> file) -> std::optional<Failure> {
	auto const decoded = decoder.decode(file);
	return decoded ? std::nullopt : std::optional{decoded.error().failure};
}

constexpr auto seeds = std::array<std::uint64_t, 4>{1, 2, 3, 0x5afe'7e45};
constexpr auto rounds = 200;

auto every_dtype_round_trips_name_and_size(t::Context& ctx) -> void {
	auto constexpr expected = std::array<std::pair<Dtype, std::size_t>, 8>{{
	    {Dtype::Bf16, 2}, {Dtype::F8E4M3, 1}, {Dtype::U8, 1}, {Dtype::F32, 4},
	    {Dtype::F16, 2},  {Dtype::I8, 1},     {Dtype::I32, 4}, {Dtype::I64, 8},
	}};
	for (auto const& [dtype, bytes] : expected) {
		ctx.expect_eq(safetensors::element_bytes(dtype), bytes);
		ctx.expect_eq(safetensors::dtype_named(safetensors::dtype_name(dtype)), std::optional{dtype});
	}
	for (auto const name : unknown_dtype_names) { ctx.expect(!safetensors::dtype_named(name).has_value(), "unknown dtype rejected"); }
}

auto decode_recovers_every_tensor(t::Context& ctx, safetensors::Decoder& decoder, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto round = 0; round < rounds; ++round) {
		auto const tensors = plan(rng);
		auto const header = header_text(tensors, R"({"format":"pt"})");
		auto const pad = std::uniform_int_distribution<std::size_t>{0, 7}(rng);
		auto const decoded = decoder.decode(encode(header, data_size(tensors), pad));
		if (!ctx.expect(decoded.has_value(), "generated safetensors file decodes")) { return; }
		auto expected = tensors;
		std::ranges::sort(expected, std::ranges::less{}, [](Planned const& p) { return std::pair{p.begin, p.end}; });
		auto const ds = 8 + header.size() + pad;
		auto const ok = std::ranges::equal(decoded->tensors, expected, [ds](safetensors::Tensor const& g, Planned const& w) {
			return g.name == w.name && safetensors::dtype_name(g.dtype) == w.dtype && g.shape == w.shape &&
			       g.bytes == safetensors::ByteRange{.begin = ds + w.begin, .end = ds + w.end};
		});
		if (!ctx.expect(ok && decoded->metadata == std::vector{safetensors::Metadata{.key = "format", .value = "pt"}}, "layout and metadata match")) { return; }
	}
}

auto breaks(t::Context& ctx, safetensors::Decoder& decoder, std::uint64_t seed, BreakCase const& breakage) -> void {
	auto rng = t::generator(seed);
	for (auto round = 0; round < rounds; ++round) {
		auto tensors = plan(rng);
		auto const victim = std::uniform_int_distribution<std::size_t>{0, tensors.size() - 1}(rng);
		auto extra = std::size_t{0};
		auto metadata = std::string{};
		switch (breakage.kind) {
		case BreakKind::Gap:
			for (auto const open = tensors[victim].begin; auto& item : tensors) {
				auto const shift = item.begin >= open ? std::size_t{1} : std::size_t{0};
				item.begin += shift;
				item.end += shift;
			}
			break;
		case BreakKind::Size: tensors[victim].end += 1; break;
		case BreakKind::UnknownDtype:
			tensors[victim].dtype = std::string{unknown_dtype_names.at(std::uniform_int_distribution<std::size_t>{0, unknown_dtype_names.size() - 1}(rng))};
			break;
		case BreakKind::Duplicate: {
			auto dup = tensors[victim];
			auto const bytes = dup.end - dup.begin;
			dup.begin = data_size(tensors);
			dup.end = dup.begin + bytes;
			tensors.push_back(std::move(dup));
			break;
		}
		case BreakKind::Leftover: extra = 1; break;
		case BreakKind::MalformedMetadata: metadata = R"({"format":1})"; break;
		}
		if (!ctx.expect_eq(failure_of(decoder, encode(header_text(tensors, metadata), data_size(tensors) + extra, 0)), std::optional{breakage.failure})) {
			return;
		}
	}
}

auto decodes_large_qwen4_moe_header(t::Context& ctx, safetensors::Decoder& decoder) -> void {
	auto constexpr n = std::size_t{20'000};
	auto header = std::string{"{"};
	header.reserve(n * 128);
	auto offset = std::size_t{0};
	for (auto i = std::size_t{0}; i < n; ++i) {
		auto const dt = all_dtypes.at(i % all_dtypes.size());
		auto const end = offset + safetensors::element_bytes(dt);
		header += std::format(R"("model.layers.{}.mlp.experts.{}.{}.s{}":{{"dtype":"{}","shape":[1],"data_offsets":[{},{}]}},)",
		                      i / 512, (i / 2) % 256, i % 2 == 0 ? "gate_proj.weight" : "gate_proj.weight_scale", i,
		                      safetensors::dtype_name(dt), offset, end);
		offset = end;
	}
	header.back() = '}';
	ctx.expect_gt(header.size(), std::size_t{2} << 20U);
	ctx.expect_le(header.size(), safetensors::max_header_bytes);
	auto const file = encode(header, offset, 0);
	auto const decoded = decoder.decode(file);
	if (!ctx.expect(decoded.has_value() && decoded->tensors.size() == n, "large 2+ MiB MoE header decodes")) { return; }
	auto const ds = 8 + header.size();
	for (auto i = std::size_t{0}; i < n; ++i) {
		auto const dt = all_dtypes.at(i % all_dtypes.size());
		auto const& item = decoded->tensors.at(i);
		if (!ctx.expect(item.dtype == dt && item.shape == std::vector<std::size_t>{1} &&
		                    item.bytes.begin == (i == 0 ? ds : decoded->tensors.at(i - 1).bytes.end) &&
		                    item.bytes.end - item.bytes.begin == safetensors::element_bytes(dt),
		                "large header entry valid")) { return; }
	}
	ctx.expect_eq(decoded->tensors.back().bytes.end, file.size());
}

auto free_decode_handles_all_dtypes(t::Context& ctx) -> void {
	auto planned = std::vector<Planned>{};
	auto offset = std::size_t{0};
	for (auto i = std::size_t{0}; i < all_dtypes.size(); ++i) {
		auto const bytes = 4 * safetensors::element_bytes(all_dtypes.at(i));
		planned.push_back({.name = std::format("all.{}.w", i), .dtype = std::string{safetensors::dtype_name(all_dtypes.at(i))}, .shape = {2, 2}, .begin = offset, .end = offset + bytes});
		offset += bytes;
	}
	auto const decoded = safetensors::decode(encode(header_text(planned, R"({"tier":"qwen4"})"), offset, 3));
	if (!ctx.expect(decoded.has_value() && decoded->tensors.size() == all_dtypes.size(), "free decode succeeds")) { return; }
	for (auto i = std::size_t{0}; i < all_dtypes.size(); ++i) { ctx.expect_eq(decoded->tensors.at(i).dtype, all_dtypes.at(i)); }
	ctx.expect(decoded->metadata == std::vector{safetensors::Metadata{.key = "tier", .value = "qwen4"}}, "metadata preserved");
}

auto refuses_malformed_and_truncated_files(t::Context& ctx, safetensors::Decoder& decoder) -> void {
	auto const tiny = encode(R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})", 2, 0);
	ctx.expect_eq(failure_of(decoder, std::span{tiny}.first(7)), std::optional{Failure::Truncated});
	ctx.expect_eq(failure_of(decoder, std::span{tiny}.first(tiny.size() - 3)), std::optional{Failure::Truncated});
	static_assert(safetensors::max_header_bytes == std::size_t{16} << 20U);
	auto oversized = encode("{}", 0, 0);
	core::write_le<std::uint64_t>(oversized, 0, core::narrow<std::uint64_t>(safetensors::max_header_bytes + 1));
	ctx.expect_eq(failure_of(decoder, oversized), std::optional{Failure::HeaderTooLarge});
	auto const free_res = safetensors::decode(oversized);
	ctx.expect(!free_res.has_value() && free_res.error().failure == Failure::HeaderTooLarge, "free decode refuses oversized");
	for (auto const& [text, expected_failure] : std::array<std::pair<std::string_view, Failure>, 6>{{
	         {R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]})", Failure::HeaderNotJson},
	         {R"([1,2])", Failure::MalformedEntry},
	         {R"({"a":{"shape":[1],"data_offsets":[0,2]}})", Failure::MalformedEntry},
	         {R"({"a":{"dtype":"BF16","shape":[-1],"data_offsets":[0,2]}})", Failure::MalformedEntry},
	         {R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0]}})", Failure::MalformedEntry},
	         {R"({"a":{"dtype":"BF16","shape":[4611686018427387904,4],"data_offsets":[0,2]}})", Failure::ShapeOverflow},
	     }}) {
		ctx.expect_eq(failure_of(decoder, encode(text, 2, 0)), std::optional{expected_failure});
	}
}

auto every_failure_is_classified_permanent(t::Context& ctx) -> void {
	for (auto const f : {Failure::Truncated, Failure::HeaderTooLarge, Failure::HeaderNotJson, Failure::MalformedEntry, Failure::UnknownDtype,
	                     Failure::DuplicateName, Failure::ShapeOverflow, Failure::SizeMismatch, Failure::Untiled, Failure::MalformedMetadata}) {
		ctx.expect_eq(safetensors::Error{.failure = f}.retry(), core::Retry::Permanent);
	}
}

}

auto main(int argc, char** argv) -> int {
	auto decoder = std::optional<safetensors::Decoder>{};
	auto const get = [&] -> safetensors::Decoder& { return decoder ? *decoder : decoder.emplace(make_decoder()); };
	auto suite = t::Suite{"safetensors"};
	suite.add("every_dtype_round_trips_name_and_size", every_dtype_round_trips_name_and_size);
	suite.add("free_decode_handles_all_dtypes", free_decode_handles_all_dtypes);
	suite.add("decodes_large_qwen4_moe_header", [&](t::Context& ctx) { decodes_large_qwen4_moe_header(ctx, get()); });
	for (auto const seed : seeds) {
		suite.add(std::format("decode_recovers_every_tensor_seed_{:x}", seed), [&, seed](t::Context& ctx) { decode_recovers_every_tensor(ctx, get(), seed); });
		for (auto const& bc : break_cases) {
			suite.add(std::format("refuses_{}_seed_{:x}", bc.suffix, seed), [&, seed, bc](t::Context& ctx) { breaks(ctx, get(), seed, bc); });
		}
	}
	suite.add("refuses_malformed_and_truncated_files", [&](t::Context& ctx) { refuses_malformed_and_truncated_files(ctx, get()); });
	suite.add("every_failure_is_permanent", every_failure_is_classified_permanent);
	return suite.run(argc, argv);
}
