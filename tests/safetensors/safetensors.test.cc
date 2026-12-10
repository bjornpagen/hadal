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

constexpr auto all_dtypes = std::array{
    Dtype::Bf16, Dtype::F8E4M3, Dtype::U8, Dtype::F32, Dtype::F16, Dtype::I8,
};

constexpr auto unknown_dtype_names = std::array<std::string_view, 6>{
    "F64", "I64", "U16", "BOOL", "F8_E5M2", "I32",
};

/** A tensor the generator lays out, with its data offsets relative to the data section. */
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

/** A small random tensor list across all Qwen4 dtypes, laid out back to back in a random order. */
[[nodiscard]] auto plan(std::mt19937_64& random) -> std::vector<Planned> {
	auto const count = std::uniform_int_distribution<std::size_t>{1, 16}(random);
	auto tensors = std::vector<Planned>{};
	tensors.reserve(count);
	for (auto index = std::size_t{0}; index < count; ++index) {
		auto const dtype = all_dtypes.at(std::uniform_int_distribution<std::size_t>{0, all_dtypes.size() - 1}(random));
		auto const rank = std::uniform_int_distribution<std::size_t>{0, 3}(random);
		auto shape = std::vector<std::size_t>{};
		auto bytes = safetensors::element_bytes(dtype);
		for (auto axis = std::size_t{0}; axis < rank; ++axis) {
			shape.push_back(std::uniform_int_distribution<std::size_t>{0, 5}(random));
			bytes *= shape.back();
		}
		tensors.push_back({
		    .name = std::format("t{}.w", index),
		    .dtype = std::string{safetensors::dtype_name(dtype)},
		    .shape = shape,
		    .begin = 0,
		    .end = bytes,
		});
	}
	std::ranges::shuffle(tensors, random);
	auto offset = std::size_t{0};
	for (auto& tensor : tensors) {
		auto const bytes = tensor.end;
		tensor.begin = offset;
		tensor.end = offset + bytes;
		offset = tensor.end;
	}
	std::ranges::shuffle(tensors, random);
	return tensors;
}

[[nodiscard]] auto header_text(std::span<Planned const> tensors, std::string_view metadata) -> std::string {
	auto text = std::string{"{"};
	if (!metadata.empty()) {
		text += std::format("\"__metadata__\":{},", metadata);
	}
	for (auto const& tensor : tensors) {
		auto shape = std::string{};
		for (auto const extent : tensor.shape) {
			shape += std::format("{}{}", shape.empty() ? "" : ",", extent);
		}
		text += std::format(R"("{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{},{}]}},)", tensor.name, tensor.dtype, shape, tensor.begin,
		                    tensor.end);
	}
	text.back() = '}';
	return text;
}

/** A whole file: the 8-byte little-endian header length, the header padded with spaces, then the data bytes. */
[[nodiscard]] auto encode(std::string_view header, std::size_t data_bytes, std::size_t padding) -> std::vector<std::byte> {
	auto const length = header.size() + padding;
	auto file = std::vector<std::byte>{};
	file.reserve(8 + length + data_bytes);
	for (auto index = std::size_t{0}; index < 8; ++index) {
		file.push_back(static_cast<std::byte>((length >> (std::size_t{8} * index)) & std::size_t{0xff}));
	}
	for (auto const character : header) {
		file.push_back(static_cast<std::byte>(character));
	}
	file.insert(file.end(), padding, std::byte{' '});
	file.insert(file.end(), data_bytes, std::byte{0x5a});
	return file;
}

[[nodiscard]] auto data_size(std::span<Planned const> tensors) -> std::size_t {
	auto total = std::size_t{0};
	for (auto const& tensor : tensors) {
		total = std::max(total, tensor.end);
	}
	return total;
}

[[nodiscard]] auto failure_of(safetensors::Decoder& decoder, std::span<std::byte const> file) -> std::optional<Failure> {
	auto const decoded = decoder.decode(file);
	if (decoded) {
		return std::nullopt;
	}
	return decoded.error().failure;
}

constexpr auto seeds = std::array<std::uint64_t, 4>{1, 2, 3, 0x5afe'7e45};
constexpr auto rounds = 200;

auto every_dtype_round_trips_name_and_size(t::Context& ctx) -> void {
	auto const expected_sizes = std::array<std::pair<Dtype, std::size_t>, 6>{{
	    {Dtype::Bf16, 2},
	    {Dtype::F8E4M3, 1},
	    {Dtype::U8, 1},
	    {Dtype::F32, 4},
	    {Dtype::F16, 2},
	    {Dtype::I8, 1},
	}};
	for (auto const& [dtype, bytes] : expected_sizes) {
		ctx.expect_eq(safetensors::element_bytes(dtype), bytes);
		ctx.expect_eq(safetensors::dtype_named(safetensors::dtype_name(dtype)), std::optional{dtype});
	}
	for (auto const name : unknown_dtype_names) {
		ctx.expect(!safetensors::dtype_named(name).has_value(), "unknown dtype name rejected");
	}
}

/** Every generated file decodes to its tensors, in data order, at absolute file offsets, with its metadata. */
auto decode_recovers_every_tensor(t::Context& ctx, safetensors::Decoder& decoder, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto round = 0; round < rounds; ++round) {
		auto const tensors = plan(random);
		auto const header = header_text(tensors, R"({"format":"pt"})");
		auto const padding = std::uniform_int_distribution<std::size_t>{0, 7}(random);
		auto const file = encode(header, data_size(tensors), padding);
		auto const decoded = decoder.decode(file);
		if (!ctx.expect(decoded.has_value(), "generated safetensors file decodes")) {
			return;
		}
		auto expected = tensors;
		std::ranges::sort(expected, std::ranges::less{}, [](Planned const& tensor) {
			return std::pair{tensor.begin, tensor.end};
		});
		auto const data_start = 8 + header.size() + padding;
		auto const matches =
		    std::ranges::equal(decoded->tensors, expected, [data_start](safetensors::Tensor const& got, Planned const& want) {
			    return got.name == want.name && safetensors::dtype_name(got.dtype) == want.dtype && got.shape == want.shape &&
			           got.bytes == safetensors::ByteRange{.begin = data_start + want.begin, .end = data_start + want.end};
		    });
		auto const metadata = decoded->metadata == std::vector{safetensors::Metadata{.key = "format", .value = "pt"}};
		if (!ctx.expect(matches, "decoded tensors match planned layout") ||
		    !ctx.expect(metadata, "decoded metadata matches header")) {
			return;
		}
	}
}

/** A mutation of one generated layout, and the failure the format law requires for it. */
struct Breakage {
	std::string_view what;
	Failure failure;
};

auto breaks(t::Context& ctx, safetensors::Decoder& decoder, std::uint64_t seed, Breakage const& breakage) -> void {
	auto random = t::generator(seed);
	for (auto round = 0; round < rounds; ++round) {
		auto tensors = plan(random);
		auto const victim = std::uniform_int_distribution<std::size_t>{0, tensors.size() - 1}(random);
		auto extra = std::size_t{0};
		auto metadata = std::string{};
		if (breakage.what == "gap") {
			auto const opening = tensors[victim].begin;
			for (auto& tensor : tensors) {
				auto const shift = tensor.begin >= opening ? std::size_t{1} : std::size_t{0};
				tensor.begin += shift;
				tensor.end += shift;
			}
		} else if (breakage.what == "size") {
			tensors[victim].end += 1;
		} else if (breakage.what == "dtype") {
			auto const pick = std::uniform_int_distribution<std::size_t>{0, unknown_dtype_names.size() - 1}(random);
			tensors[victim].dtype = std::string{unknown_dtype_names.at(pick)};
		} else if (breakage.what == "duplicate") {
			tensors.push_back(tensors[victim]);
			auto const bytes = tensors.back().end - tensors.back().begin;
			tensors.back().begin = data_size(tensors);
			tensors.back().end = tensors.back().begin + bytes;
		} else if (breakage.what == "leftover") {
			extra = 1;
		} else if (breakage.what == "metadata") {
			metadata = R"({"format":1})";
		}
		auto const header = header_text(tensors, metadata);
		auto const file = encode(header, data_size(tensors) + extra, 0);
		if (!ctx.expect_eq(failure_of(decoder, file), std::optional{breakage.failure})) {
			return;
		}
	}
}

/** A Qwen4-sized multi-megabyte header (> 2 MiB, 20,000 MoE expert tensors across all six dtypes) decodes cleanly. */
auto decodes_large_qwen4_moe_header(t::Context& ctx, safetensors::Decoder& decoder) -> void {
	auto constexpr tensor_count = std::size_t{20'000};
	auto header = std::string{"{"};
	header.reserve(tensor_count * 128);
	auto offset = std::size_t{0};
	for (auto index = std::size_t{0}; index < tensor_count; ++index) {
		auto const dtype = all_dtypes.at(index % all_dtypes.size());
		auto const elem = safetensors::element_bytes(dtype);
		auto const layer = index / 512;
		auto const expert = (index / 2) % 256;
		auto const kind = (index % 2 == 0) ? "gate_proj.weight" : "gate_proj.weight_scale";
		auto const name = std::format("model.layers.{}.mlp.experts.{}.{}.s{}", layer, expert, kind, index);
		auto const end = offset + elem;
		header +=
		    std::format(R"("{}":{{"dtype":"{}","shape":[1],"data_offsets":[{},{}]}},)", name, safetensors::dtype_name(dtype), offset, end);
		offset = end;
	}
	header.back() = '}';
	// Must exceed the previous 1 MiB ceiling so the 16 MiB upgrade is actually exercised.
	ctx.expect_gt(header.size(), std::size_t{2} << 20U);
	ctx.expect_le(header.size(), safetensors::max_header_bytes);
	auto const file = encode(header, offset, 0);
	auto const decoded = decoder.decode(file);
	if (!ctx.expect(decoded.has_value(), "large 2+ MiB MoE header decodes")) {
		return;
	}
	if (!ctx.expect_eq(decoded->tensors.size(), tensor_count)) {
		return;
	}
	auto const data_start = 8 + header.size();
	for (auto index = std::size_t{0}; index < tensor_count; ++index) {
		auto const dtype = all_dtypes.at(index % all_dtypes.size());
		auto const& tensor = decoded->tensors.at(index);
		if (!ctx.expect_eq(tensor.dtype, dtype) || !ctx.expect_eq(tensor.shape, std::vector<std::size_t>{1}) ||
		    !ctx.expect_eq(tensor.bytes.end - tensor.bytes.begin, safetensors::element_bytes(dtype))) {
			return;
		}
		if (index == 0 && !ctx.expect_eq(tensor.bytes.begin, data_start)) {
			return;
		}
		if (index > 0 && !ctx.expect_eq(tensor.bytes.begin, decoded->tensors.at(index - 1).bytes.end)) {
			return;
		}
	}
	ctx.expect_eq(decoded->tensors.back().bytes.end, file.size());
}

/** Free `decode()` matches `Decoder::decode()` across all six dtypes in one file. */
auto free_decode_handles_all_six_dtypes(t::Context& ctx) -> void {
	auto planned = std::vector<Planned>{};
	auto offset = std::size_t{0};
	for (auto index = std::size_t{0}; index < all_dtypes.size(); ++index) {
		auto const dtype = all_dtypes.at(index);
		auto const bytes = 4 * safetensors::element_bytes(dtype);
		planned.push_back({
		    .name = std::format("all.{}.w", index),
		    .dtype = std::string{safetensors::dtype_name(dtype)},
		    .shape = {2, 2},
		    .begin = offset,
		    .end = offset + bytes,
		});
		offset += bytes;
	}
	auto const file = encode(header_text(planned, R"({"tier":"qwen4"})"), offset, 3);
	auto const decoded = safetensors::decode(file);
	if (!ctx.expect(decoded.has_value(), "free decode succeeds") || !ctx.expect_eq(decoded->tensors.size(), all_dtypes.size())) {
		return;
	}
	for (auto index = std::size_t{0}; index < all_dtypes.size(); ++index) {
		ctx.expect_eq(decoded->tensors.at(index).dtype, all_dtypes.at(index));
	}
	ctx.expect(decoded->metadata == std::vector{safetensors::Metadata{.key = "tier", .value = "qwen4"}},
	           "metadata preserved");
}

auto refuses_a_file_shorter_than_its_header(t::Context& ctx, safetensors::Decoder& decoder) -> void {
	auto const file = encode(R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})", 2, 0);
	auto const cut = std::span{file}.first(file.size() - 2 - 1);
	ctx.expect_eq(failure_of(decoder, std::span{file}.first(7)), std::optional{Failure::Truncated});
	ctx.expect_eq(failure_of(decoder, cut), std::optional{Failure::Truncated});
}

auto refuses_an_oversized_header_length(t::Context& ctx, safetensors::Decoder& decoder) -> void {
	static_assert(safetensors::max_header_bytes == std::size_t{16} << 20U);
	auto file = encode("{}", 0, 0);
	auto const length = safetensors::max_header_bytes + 1;
	for (auto index = std::size_t{0}; index < 8; ++index) {
		file[index] = static_cast<std::byte>((length >> (std::size_t{8} * index)) & std::size_t{0xff});
	}
	ctx.expect_eq(failure_of(decoder, file), std::optional{Failure::HeaderTooLarge});
	auto const free_res = safetensors::decode(file);
	if (ctx.expect(!free_res.has_value(), "free decode refuses oversized header")) {
		ctx.expect_eq(free_res.error().failure, Failure::HeaderTooLarge);
	}
}

auto refuses_headers_that_are_not_tensor_tables(t::Context& ctx, safetensors::Decoder& decoder) -> void {
	auto const refused = std::array<std::pair<std::string_view, Failure>, 6>{{
	    {R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]})", Failure::HeaderNotJson},
	    {R"([1,2])", Failure::MalformedEntry},
	    {R"({"a":{"shape":[1],"data_offsets":[0,2]}})", Failure::MalformedEntry},
	    {R"({"a":{"dtype":"BF16","shape":[-1],"data_offsets":[0,2]}})", Failure::MalformedEntry},
	    {R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0]}})", Failure::MalformedEntry},
	    {R"({"a":{"dtype":"BF16","shape":[4611686018427387904,4],"data_offsets":[0,2]}})", Failure::ShapeOverflow},
	}};
	for (auto const& [text, expected_failure] : refused) {
		ctx.expect_eq(failure_of(decoder, encode(text, 2, 0)), std::optional{expected_failure});
	}
}

auto every_failure_is_classified_permanent(t::Context& ctx) -> void {
	auto constexpr failures = std::array{
	    Failure::Truncated,     Failure::HeaderTooLarge, Failure::HeaderNotJson, Failure::MalformedEntry, Failure::UnknownDtype,
	    Failure::DuplicateName, Failure::ShapeOverflow,  Failure::SizeMismatch,  Failure::Untiled,        Failure::MalformedMetadata,
	};
	for (auto const failure : failures) {
		ctx.expect_eq(safetensors::Error{.failure = failure}.retry(), core::Retry::Permanent);
	}
}

}

auto main(int argc, char** argv) -> int {
	auto decoder = std::optional<safetensors::Decoder>{};
	auto const get_decoder = [&] -> safetensors::Decoder& {
		if (!decoder) {
			decoder.emplace(make_decoder());
		}
		return *decoder;
	};
	auto suite = t::Suite{"safetensors"};
	suite.add("every_dtype_round_trips_name_and_size", every_dtype_round_trips_name_and_size);
	suite.add("free_decode_handles_all_six_dtypes", free_decode_handles_all_six_dtypes);
	suite.add("decodes_large_qwen4_moe_header", [&](t::Context& ctx) { decodes_large_qwen4_moe_header(ctx, get_decoder()); });
	for (auto const seed : seeds) {
		suite.add(std::format("decode_recovers_every_tensor_seed_{:x}", seed),
		          [&, seed](t::Context& ctx) { decode_recovers_every_tensor(ctx, get_decoder(), seed); });
		suite.add(std::format("refuses_gap_seed_{:x}", seed),
		          [&, seed](t::Context& ctx) { breaks(ctx, get_decoder(), seed, {.what = "gap", .failure = Failure::Untiled}); });
		suite.add(std::format("refuses_leftover_seed_{:x}", seed),
		          [&, seed](t::Context& ctx) { breaks(ctx, get_decoder(), seed, {.what = "leftover", .failure = Failure::Untiled}); });
		suite.add(std::format("refuses_size_mismatch_seed_{:x}", seed),
		          [&, seed](t::Context& ctx) { breaks(ctx, get_decoder(), seed, {.what = "size", .failure = Failure::SizeMismatch}); });
		suite.add(std::format("refuses_unknown_dtype_seed_{:x}", seed),
		          [&, seed](t::Context& ctx) { breaks(ctx, get_decoder(), seed, {.what = "dtype", .failure = Failure::UnknownDtype}); });
		suite.add(std::format("refuses_duplicate_name_seed_{:x}", seed), [&, seed](t::Context& ctx) {
			breaks(ctx, get_decoder(), seed, {.what = "duplicate", .failure = Failure::DuplicateName});
		});
		suite.add(std::format("refuses_non_string_metadata_seed_{:x}", seed), [&, seed](t::Context& ctx) {
			breaks(ctx, get_decoder(), seed, {.what = "metadata", .failure = Failure::MalformedMetadata});
		});
	}
	suite.add("refuses_file_shorter_than_header",
	          [&](t::Context& ctx) { refuses_a_file_shorter_than_its_header(ctx, get_decoder()); });
	suite.add("refuses_oversized_header_length", [&](t::Context& ctx) { refuses_an_oversized_header_length(ctx, get_decoder()); });
	suite.add("refuses_non_tensor_table_headers",
	          [&](t::Context& ctx) { refuses_headers_that_are_not_tensor_tables(ctx, get_decoder()); });
	suite.add("every_failure_is_permanent", every_failure_is_classified_permanent);
	return suite.run(argc, argv);
}
