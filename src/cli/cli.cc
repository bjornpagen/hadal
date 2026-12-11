// SPDX-License-Identifier: AGPL-3.0-only
export module engine.cli;

import std;
import engine.core;
import engine.file;
import engine.file_write;
import engine.net;

namespace engine::cli {

/** Converts a `main` argv span into argument views, skipping `argv[0]` and mapping null entries to empty views. */
export template<class Arg, std::size_t Extent>
    requires std::convertible_to<Arg, std::string_view> && std::equality_comparable_with<Arg, std::nullptr_t>
[[nodiscard]] auto args_from(std::span<Arg, Extent> raw) -> std::vector<std::string_view> {
	auto out = std::vector<std::string_view>{};
	if (raw.size() <= 1) {
		return out;
	}
	out.reserve(raw.size() - 1);
	for (auto const entry : raw.subspan(1)) {
		out.push_back(entry != nullptr ? std::string_view{entry} : std::string_view{});
	}
	return out;
}

template<class T>
[[nodiscard]] constexpr auto parse_chars(std::string_view text) -> std::optional<T> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = T{0};
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (!res || res.ptr != std::to_address(text.end())) {
		return std::nullopt;
	}
	return value;
}

export template<std::unsigned_integral T>
[[nodiscard]] constexpr auto parse_uint(std::string_view text) -> std::optional<T> {
	return parse_chars<T>(text);
}

export template<std::signed_integral T>
[[nodiscard]] constexpr auto parse_int(std::string_view text) -> std::optional<T> {
	return parse_chars<T>(text);
}

/** Parses an entire non-empty finite floating-point string into `double`. */
export [[nodiscard]] auto parse_double(std::string_view text) -> std::optional<double> {
	auto const value = parse_chars<double>(text);
	return value && std::isfinite(*value) ? value : std::nullopt;
}

export [[nodiscard]] auto parse_non_empty_string(std::string_view text) -> std::optional<std::string> {
	return text.empty() ? std::nullopt : std::optional<std::string>{std::in_place, text};
}

export [[nodiscard]] auto parse_non_empty_path(std::string_view text) -> std::optional<std::filesystem::path> {
	return text.empty() ? std::nullopt : std::optional<std::filesystem::path>{std::in_place, text};
}

/** Parses `"localhost"` (mapped to `net::loopback`) or dotted-quad IPv4 `a.b.c.d`. */
export [[nodiscard]] constexpr auto parse_ipv4(std::string_view text) -> std::optional<net::Address> {
	if (text == "localhost") {
		return net::loopback;
	}
	auto address = net::Address{};
	auto index = std::size_t{0};
	for (auto const part : std::views::split(text, '.')) {
		auto const octet = parse_uint<std::uint8_t>(std::string_view{part.begin(), part.end()});
		if (!octet || index == address.size()) {
			return std::nullopt;
		}
		address.at(index++) = *octet;
	}
	return index == address.size() ? std::optional{address} : std::nullopt;
}

/** Parsed `host:port`, `http://host:port`, or `http://host:port/path`; `path` borrows the input slice. */
export struct ParsedEndpoint {
	net::Address address;
	std::uint16_t port;
	std::string_view path;

	[[nodiscard]] constexpr auto endpoint() const -> net::Endpoint {
		return net::Endpoint{.address = address, .port = port};
	}

	[[nodiscard]] constexpr auto operator==(ParsedEndpoint const&) const -> bool = default;
};

/** Parses `host:port`, `http://host:port`, or `http://host:port/path` with port in `[1, 65535]`. */
export [[nodiscard]] constexpr auto parse_endpoint(std::string_view text) -> std::optional<ParsedEndpoint> {
	constexpr auto scheme = std::string_view{"http://"};
	auto const has_scheme = text.starts_with(scheme);
	if (has_scheme) {
		text.remove_prefix(scheme.size());
	}
	auto path = std::string_view{};
	if (auto const slash = text.find('/'); slash != std::string_view::npos) {
		// Reject paths when no `http://` scheme was given so bare `host:port` flags fail closed on trailing paths.
		if (!has_scheme) {
			return std::nullopt;
		}
		path = text.substr(slash);
		text = text.substr(0, slash);
	}
	auto const colon = text.find(':');
	if (colon == std::string_view::npos) {
		return std::nullopt;
	}
	auto const address = parse_ipv4(text.substr(0, colon));
	auto const port = parse_uint<std::uint16_t>(text.substr(colon + 1));
	return address && port && *port != 0 ? std::optional{ParsedEndpoint{.address = *address, .port = *port, .path = path}} : std::nullopt;
}

export [[nodiscard]] auto format_address(net::Address address) -> std::string {
	return std::format("{}.{}.{}.{}", address[0], address[1], address[2], address[3]);
}

export [[nodiscard]] auto format_endpoint(net::Address address, std::uint16_t port) -> std::string {
	return std::format("{}:{}", format_address(address), port);
}

export [[nodiscard]] auto format_endpoint(net::Endpoint endpoint) -> std::string {
	return format_endpoint(endpoint.address, endpoint.port);
}

export struct HelpRequested {
	[[nodiscard]] constexpr auto operator==(HelpRequested const&) const -> bool = default;
};

export struct VersionRequested {
	[[nodiscard]] constexpr auto operator==(VersionRequested const&) const -> bool = default;
};

/** Classified CLI parsing or operator-I/O error (`Retry::Permanent`: bad input never succeeds unchanged). */
export struct [[nodiscard]] CliError {
	std::string message;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return core::Retry::Permanent;
	}

	[[nodiscard]] constexpr auto operator==(CliError const&) const -> bool = default;
};

static_assert(core::Classified<CliError>);

[[nodiscard]] auto cli_fail(std::string message) -> std::unexpected<CliError> {
	return std::unexpected(CliError{.message = std::move(message)});
}

export enum class RepeatPolicy : std::uint8_t { Once, Overwrite };

export [[nodiscard]] constexpr auto is_help_flag(std::string_view flag) -> bool {
	return flag == "-h" || flag == "--help";
}

export [[nodiscard]] constexpr auto is_version_flag(std::string_view flag) -> bool {
	return flag == "-V" || flag == "--version";
}

/** Ephemeral cursor over CLI argument tokens scoped to a single synchronous parse call. */
export class ArgCursor {
public:
	explicit constexpr ArgCursor(std::span<std::string_view const> args) noexcept : args_{args} {}

	[[nodiscard]] constexpr auto done() const noexcept -> bool {
		return index_ >= args_.size();
	}

	[[nodiscard]] constexpr auto remaining() const noexcept -> std::size_t {
		return args_.size() - index_;
	}

	[[nodiscard]] constexpr auto peek() const -> std::string_view {
		core::invariant(index_ < args_.size());
		return args_[index_];
	}

	[[nodiscard]] constexpr auto next() -> std::string_view {
		core::invariant(index_ < args_.size());
		return args_[index_++];
	}

	[[nodiscard]] auto take_value(std::string_view flag) -> core::Result<std::string_view, CliError> {
		if (done()) {
			return cli_fail(std::format("missing value after '{}'", flag));
		}
		return args_[index_++];
	}

private:
	std::span<std::string_view const> args_;
	std::size_t index_ = 0;
};

/** Assigns `value` to `target` under `policy`, leaving `target` untouched on failure. */
export template<class T>
[[nodiscard]] auto assign_option(std::optional<T>& target, std::type_identity_t<T> value, std::string_view flag, RepeatPolicy policy)
    -> core::Result<void, CliError> {
	switch (policy) {
	case RepeatPolicy::Once:
		if (target.has_value()) {
			return cli_fail(std::format("duplicate option '{}'", flag));
		}
		break;
	case RepeatPolicy::Overwrite:
		break;
	}
	target = std::move(value);
	return {};
}

export template<class Parse, class T>
concept ValueParser = requires(Parse const& parse, std::string_view text) {
	{ std::invoke(parse, text) } -> std::same_as<std::optional<T>>;
};

export template<class T, class Parse>
    requires ValueParser<Parse, T>
[[nodiscard]] auto parse_flag_value(ArgCursor& cursor, std::string_view flag, std::optional<T>& target, RepeatPolicy policy,
                                    Parse const& parse, std::string_view expected_desc) -> core::Result<void, CliError> {
	auto const raw = cursor.take_value(flag);
	if (!raw) {
		return std::unexpected(raw.error());
	}
	auto parsed = std::invoke(parse, *raw);
	if (!parsed) {
		return cli_fail(std::format("invalid {} '{}' (expected {})", flag, *raw, expected_desc));
	}
	return assign_option(target, std::move(*parsed), flag, policy);
}

export template<class E, std::size_t N>
    requires std::is_enum_v<E>
[[nodiscard]] auto parse_enum_flag(ArgCursor& cursor, std::string_view flag, core::EnumMap<E, N> const& map, std::optional<E>& target,
                                   RepeatPolicy policy, std::string_view expected_desc) -> core::Result<void, CliError> {
	return parse_flag_value(
	    cursor, flag, target, policy,
	    [&](std::string_view raw) {
		    return map.parse(raw);
	    },
	    expected_desc);
}

export [[nodiscard]] auto read_text_file(std::filesystem::path const& path) -> core::Result<std::string, CliError> {
	auto const mapped = file::Mapping::open(path);
	if (!mapped) {
		return cli_fail(std::format("cannot read '{}': {}", path.string(), file::describe(mapped.error())));
	}
	auto const bytes = mapped->bytes();
	auto text = std::string{};
	text.reserve(bytes.size());
	for (auto const byte : bytes) {
		text.push_back(std::bit_cast<char>(byte));
	}
	return text;
}

/** Reads up to `max_bytes` via `engine.file::read_small_file` (works on Linux sysfs/procfs virtual files). */
export [[nodiscard]] auto read_small_text_file(std::filesystem::path const& path, std::size_t max_bytes)
    -> core::Result<std::string, CliError> {
	auto loaded = file::read_small_file(path, max_bytes);
	if (!loaded) {
		return cli_fail(std::format("cannot read '{}': {}", path.string(), file::describe(loaded.error())));
	}
	return std::move(*loaded);
}

constexpr auto write_descriptions = std::array<std::string_view, 6>{
    "parent directory does not exist",           "permission denied",
    "no space left on device or file too large", "process file descriptor limit exhausted",
    "destination path is a directory",           "i/o error",
};
static_assert(std::to_underlying(file_write::Failure::Io) + 1 == write_descriptions.size());

export [[nodiscard]] auto write_all_bytes(std::filesystem::path const& path, std::span<std::byte const> bytes)
    -> core::Result<void, CliError> {
	auto const write_fail = [&](std::string_view op, file_write::WriteError err) {
		return cli_fail(std::format("cannot {} '{}': {}", op, path.string(), write_descriptions.at(std::to_underlying(err.failure))));
	};
	auto out = file_write::Output::create(path, bytes.size());
	if (!out) {
		return write_fail("create", out.error());
	}
	if (auto const written = out->write(0, bytes); !written) {
		return write_fail("write", written.error());
	}
	if (auto const committed = std::move(*out).commit(); !committed) {
		return write_fail("commit", committed.error());
	}
	return {};
}

export [[nodiscard]] auto write_text_file(std::filesystem::path const& path, std::string_view text) -> core::Result<void, CliError> {
	return write_all_bytes(path, std::as_bytes(std::span{text}));
}

inline constexpr auto bytes_per_mib = std::uint64_t{1} << 20U;
inline constexpr auto bytes_per_gib = std::uint64_t{1} << 30U;

export [[nodiscard]] auto format_gib(std::uint64_t bytes) -> std::string {
	return std::format("{:.2f} GiB", static_cast<double>(bytes) / static_cast<double>(bytes_per_gib));
}

export [[nodiscard]] auto format_mib(std::uint64_t bytes) -> std::string {
	return std::format("{:.2f} MiB", static_cast<double>(bytes) / static_cast<double>(bytes_per_mib));
}

}
