// SPDX-License-Identifier: AGPL-3.0-only
export module engine.safetensors;

import std;
import engine.core;
import engine.json;

namespace engine::safetensors {

/** Why bytes are not a safetensors file the engine reads. Every kind is a property of the file, never of the moment. */
export enum class Failure : std::uint8_t {
	Truncated, HeaderTooLarge, HeaderNotJson, MalformedEntry, UnknownDtype,
	DuplicateName, ShapeOverflow, SizeMismatch, Untiled, MalformedMetadata,
};

export struct [[nodiscard]] Error {
	Failure failure;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::Truncated: case Failure::HeaderTooLarge: case Failure::HeaderNotJson: case Failure::MalformedEntry:
		case Failure::UnknownDtype: case Failure::DuplicateName: case Failure::ShapeOverflow: case Failure::SizeMismatch:
		case Failure::Untiled: case Failure::MalformedMetadata:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] constexpr auto operator==(Error const&) const -> bool = default;
};

/** The element types Qwen4 checkpoints hold; any other dtype is refused at decode. */
export enum class Dtype : std::uint8_t { Bf16, F8E4M3, U8, F32, F16, I8, I32, I64 };

struct DtypeInfo {
	Dtype dtype;
	std::string_view name;
	std::size_t bytes;
};

inline constexpr std::array<DtypeInfo, 8> dtype_table = {{
    {.dtype = Dtype::Bf16, .name = "BF16", .bytes = 2}, {.dtype = Dtype::F8E4M3, .name = "F8_E4M3", .bytes = 1},
    {.dtype = Dtype::U8, .name = "U8", .bytes = 1},     {.dtype = Dtype::F32, .name = "F32", .bytes = 4},
    {.dtype = Dtype::F16, .name = "F16", .bytes = 2},   {.dtype = Dtype::I8, .name = "I8", .bytes = 1},
    {.dtype = Dtype::I32, .name = "I32", .bytes = 4},   {.dtype = Dtype::I64, .name = "I64", .bytes = 8},
}};

static_assert([] consteval {
	for (auto i = std::size_t{0}; i < dtype_table.size(); ++i) {
		if (std::to_underlying(dtype_table[i].dtype) != i || dtype_table[i].bytes == 0) { return false; }
		for (auto j = i + 1; j < dtype_table.size(); ++j) {
			if (dtype_table[i].name == dtype_table[j].name) { return false; }
		}
	}
	return true;
}());

export [[nodiscard]] constexpr auto element_bytes(Dtype dtype) -> std::size_t { return dtype_table.at(std::to_underlying(dtype)).bytes; }
export [[nodiscard]] constexpr auto dtype_name(Dtype dtype) -> std::string_view { return dtype_table.at(std::to_underlying(dtype)).name; }
export [[nodiscard]] constexpr auto dtype_named(std::string_view name) -> std::optional<Dtype> {
	for (auto const& info : dtype_table) {
		if (info.name == name) { return info.dtype; }
	}
	return std::nullopt;
}

/** A half-open byte range of the whole file, so a reader slices the mapped file with it directly. */
export struct ByteRange {
	std::size_t begin;
	std::size_t end;
	[[nodiscard]] constexpr auto operator==(ByteRange const&) const -> bool = default;
};

/** One tensor: row-major, little-endian, its bytes exactly `bytes`. */
export struct Tensor {
	std::string name;
	Dtype dtype;
	std::vector<std::size_t> shape;
	ByteRange bytes;
	[[nodiscard]] auto operator==(Tensor const&) const -> bool = default;
};

export struct Metadata {
	std::string key;
	std::string value;
	[[nodiscard]] auto operator==(Metadata const&) const -> bool = default;
};

/** A decoded file: its tensors in data order, tiling the data section, and its free-form metadata. */
export struct File {
	std::vector<Tensor> tensors;
	std::vector<Metadata> metadata;
};

/** Longest header the engine reads: 16 MiB fits MoE shards holding tens of thousands of routed expert tensors. */
export inline constexpr std::size_t max_header_bytes = std::size_t{16} << 20U;
export inline constexpr std::size_t max_header_members = std::size_t{1} << 19U;

inline constexpr std::size_t length_bytes = 8;
inline constexpr json::Bounds header_bounds{
    .document_bytes = max_header_bytes, .depth = 3, .string_bytes = 4096, .members = max_header_members, .number_chars = 20,
};
static_assert(json::Enforceable<header_bounds>);

using Reader = json::Reader<header_bounds>;
using Value = json::Value<header_bounds>;

[[nodiscard]] constexpr auto refuse(Failure failure) -> std::unexpected<Error> { return std::unexpected(Error{.failure = failure}); }

[[nodiscard]] auto header_length(std::span<std::byte const> file) -> core::Result<std::size_t, Error> {
	if (file.size() < length_bytes) { return refuse(Failure::Truncated); }
	auto const length = core::read_le<std::uint64_t>(file, 0);
	if (length > max_header_bytes) { return refuse(Failure::HeaderTooLarge); }
	auto const header = core::narrow<std::size_t>(length);
	return file.size() - length_bytes < header ? core::Result<std::size_t, Error>{refuse(Failure::Truncated)} : header;
}

[[nodiscard]] auto shape_bytes(std::span<std::size_t const> shape, Dtype dtype) -> std::optional<std::size_t> {
	auto total = element_bytes(dtype);
	for (auto const extent : shape) {
		if (extent != 0 && total > std::numeric_limits<std::size_t>::max() / extent) { return std::nullopt; }
		total *= extent;
	}
	return total;
}

[[nodiscard]] auto arrange(std::vector<Tensor> tensors, std::size_t data_start, std::size_t file_size)
    -> core::Result<std::vector<Tensor>, Error> {
	for (auto const& t : tensors) {
		auto const bytes = shape_bytes(t.shape, t.dtype);
		if (!bytes) { return refuse(Failure::ShapeOverflow); }
		if (t.bytes.end < t.bytes.begin || t.bytes.end - t.bytes.begin != *bytes) { return refuse(Failure::SizeMismatch); }
	}
	std::ranges::sort(tensors, std::ranges::less{}, [](Tensor const& t) { return std::pair{t.bytes.begin, t.bytes.end}; });
	auto const data_size = file_size - data_start;
	auto next = std::size_t{0};
	for (auto& t : tensors) {
		if (t.bytes.begin != next || t.bytes.end > data_size) { return refuse(Failure::Untiled); }
		next = t.bytes.end;
		t.bytes = {.begin = data_start + t.bytes.begin, .end = data_start + t.bytes.end};
	}
	return next == data_size ? core::Result<std::vector<Tensor>, Error>{std::move(tensors)} : refuse(Failure::Untiled);
}

template<class Cursor, class Fn>
[[nodiscard]] auto drain_json(Cursor& cursor, Failure on_error, Fn body) -> core::Result<void, Error> {
	while (true) {
		auto item = cursor.next();
		if (!item) { return refuse(on_error); }
		if (!*item) { return {}; }
		if (auto const ok = body(std::move(**item)); !ok) { return std::unexpected(ok.error()); }
	}
}

[[nodiscard]] auto read_sizes(Value value) -> core::Result<std::vector<std::size_t>, Error> {
	auto array = value.as_array();
	if (!array) { return refuse(Failure::MalformedEntry); }
	auto out = std::vector<std::size_t>{};
	auto const ok = drain_json(*array, Failure::MalformedEntry, [&](Value elem) -> core::Result<void, Error> {
		auto const integer = elem.as_integer();
		if (!integer) { return refuse(Failure::MalformedEntry); }
		auto const size = core::try_narrow<std::size_t>(*integer);
		if (!size) { return refuse(Failure::MalformedEntry); }
		out.push_back(*size);
		return {};
	});
	return ok ? core::Result<std::vector<std::size_t>, Error>{std::move(out)} : std::unexpected(ok.error());
}

[[nodiscard]] auto read_entry(std::string_view name, Value value) -> core::Result<Tensor, Error> {
	auto object = value.as_object();
	if (!object) { return refuse(Failure::MalformedEntry); }
	auto dtype = std::optional<Dtype>{};
	auto shape = std::optional<std::vector<std::size_t>>{};
	auto offsets = std::optional<std::vector<std::size_t>>{};
	auto const ok = drain_json(*object, Failure::MalformedEntry, [&](auto member) -> core::Result<void, Error> {
		if (member.name == "dtype") {
			auto const text = member.value.as_string();
			if (!text) { return refuse(Failure::MalformedEntry); }
			dtype = dtype_named(*text);
			return dtype ? core::Result<void, Error>{} : refuse(Failure::UnknownDtype);
		}
		if (member.name == "shape" || member.name == "data_offsets") {
			auto read = read_sizes(std::move(member.value));
			if (!read) { return std::unexpected(read.error()); }
			(member.name == "shape" ? shape : offsets) = std::move(*read);
			return {};
		}
		return refuse(Failure::MalformedEntry);
	});
	if (!ok) { return std::unexpected(ok.error()); }
	if (!dtype || !shape || !offsets || offsets->size() != 2) { return refuse(Failure::MalformedEntry); }
	return Tensor{.name = std::string{name}, .dtype = *dtype, .shape = std::move(*shape), .bytes = {.begin = (*offsets)[0], .end = (*offsets)[1]}};
}

[[nodiscard]] auto decode_with(Reader& reader, std::span<std::byte const> file) -> core::Result<File, Error> {
	auto const length = header_length(file);
	if (!length) { return std::unexpected(length.error()); }
	auto header = std::string(*length, '\0');
	std::ranges::transform(file.subspan(length_bytes, *length), header.begin(), [](std::byte b) { return static_cast<char>(b); });
	if (auto const strict = json::check_text(reader, header); !strict) {
		auto const parse = core::alternative<json::ParseError>(strict.error().cause);
		return refuse(parse && parse->fault == json::ParseFault::DuplicateKey ? Failure::DuplicateName : Failure::HeaderNotJson);
	}
	auto root = reader.read_copy(header);
	if (!root) { return refuse(Failure::HeaderNotJson); }
	auto object = root->as_object();
	if (!object) { return refuse(Failure::MalformedEntry); }
	auto tensors = std::vector<Tensor>{};
	auto metadata = std::vector<Metadata>{};
	auto const ok = drain_json(*object, Failure::MalformedEntry, [&](auto member) -> core::Result<void, Error> {
		// The one member that is not a tensor: the format reserves its name.
		if (member.name == "__metadata__") {
			auto meta_obj = member.value.as_object();
			if (!meta_obj) { return refuse(Failure::MalformedMetadata); }
			return drain_json(*meta_obj, Failure::MalformedMetadata, [&](auto kv) -> core::Result<void, Error> {
				auto const text = kv.value.as_string();
				if (!text) { return refuse(Failure::MalformedMetadata); }
				metadata.push_back({.key = std::string{kv.name}, .value = std::string{*text}});
				return {};
			});
		}
		auto entry = read_entry(member.name, std::move(member.value));
		if (!entry) { return std::unexpected(entry.error()); }
		tensors.push_back(std::move(*entry));
		return {};
	});
	if (!ok) { return std::unexpected(ok.error()); }
	auto arranged = arrange(std::move(tensors), length_bytes + *length, file.size());
	return arranged ? core::Result<File, Error>{File{.tensors = std::move(*arranged), .metadata = std::move(metadata)}}
	                : std::unexpected(arranged.error());
}

/** Reusable safetensors header decoder: allocates the 16 MiB JSON parser once across multi-shard checkpoints. */
export class Decoder {
public:
	[[nodiscard]] static auto make() -> core::Result<Decoder, Error> {
		auto reader = Reader::make();
		return reader ? core::Result<Decoder, Error>{Decoder{std::make_unique<Reader>(std::move(*reader))}}
		              : refuse(Failure::HeaderNotJson);
	}
	[[nodiscard]] auto decode(std::span<std::byte const> file) -> core::Result<File, Error> { return decode_with(*reader_, file); }

private:
	explicit Decoder(std::unique_ptr<Reader> reader) : reader_{std::move(reader)} {}
	std::unique_ptr<Reader> reader_;
};

/** Decodes a whole safetensors file: its tensors in data order, each with its file byte range, and its metadata. */
export [[nodiscard]] auto decode(std::span<std::byte const> file) -> core::Result<File, Error> {
	if (auto const length = header_length(file); !length) { return std::unexpected(length.error()); }
	auto decoder = Decoder::make();
	return decoder ? decoder->decode(file) : std::unexpected(decoder.error());
}

}
