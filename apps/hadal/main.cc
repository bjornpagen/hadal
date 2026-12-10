// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.engine;
import engine.exec;
import engine.file;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import engine.openai;
import engine.sampling;
import engine.sha256;
import engine.simdjson;

namespace {

namespace core = engine::core;
namespace eng = engine::engine;
namespace ex = engine::exec;
namespace http = engine::http;
namespace json = engine::json;
namespace model = engine::model;
namespace net = engine::net;
namespace openai = engine::openai;
namespace sampling = engine::sampling;

constexpr std::string_view app_name = "hadal";
constexpr std::string_view app_version = "hadal 0.1.0 (Qwen4-35B-A3B CLI client and QW4I inspector)";
constexpr std::size_t socket_chunk_bytes = http::max_stream_buffer_bytes;

constexpr json::Bounds client_json_bounds{
    .document_bytes = http::max_event_bytes,
    .depth = json::request_bounds.depth,
    .string_bytes = http::max_event_bytes,
    .members = json::request_bounds.members,
    .number_chars = json::request_bounds.number_chars,
};
static_assert(json::Enforceable<client_json_bounds>);

using ClientReader = json::Reader<client_json_bounds>;
using ClientObject = json::Object<client_json_bounds>;

/** Explicit top-level CLI mode: live streaming chat client vs local QW4I image verification/inspection. */
enum class CliMode : std::uint8_t {
	Chat,
	Inspect,
};

enum class ClientFault : std::uint8_t {
	Network,
	Disconnected,
	Timeout,
	HttpProtocol,
	JsonDecode,
	ServerError,
	StreamError,
};

struct [[nodiscard]] ClientError {
	ClientFault fault;
	std::string detail;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case ClientFault::Network:
		case ClientFault::Disconnected:
		case ClientFault::Timeout:
			return core::Retry::Transient;
		case ClientFault::HttpProtocol:
		case ClientFault::JsonDecode:
		case ClientFault::ServerError:
		case ClientFault::StreamError:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] auto operator==(ClientError const&) const -> bool = default;
};

static_assert(core::Classified<ClientError>);

template<class T>
using ClientResult = core::Result<T, ClientError>;

[[nodiscard]] auto fail_client(ClientFault fault, std::string detail) -> std::unexpected<ClientError> {
	return std::unexpected(ClientError{.fault = fault, .detail = std::move(detail)});
}

struct HelpRequested {};
struct VersionRequested {};

struct CliError {
	std::string message;
};

struct ChatOptions {
	CliMode mode;
	net::Endpoint server;
	std::string prompt;
	sampling::ReplyMode reply_mode;
	json::Effort effort;
	std::optional<std::uint32_t> max_tokens;
	std::optional<double> temperature;
	std::optional<json::JsonText> json_schema;
	std::chrono::milliseconds timeout;
};

struct InspectOptions {
	CliMode mode;
	std::string image_path;
};

using CliOutcome = std::variant<HelpRequested, VersionRequested, CliError, ChatOptions, InspectOptions>;

[[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{} — Qwen4-35B-A3B CLI client and baked QW4I image inspector\n"
	    "\n"
	    "Usage:\n"
	    "  {} chat --prompt <text> [options]\n"
	    "  {} ask  --prompt <text> [options]\n"
	    "  {} inspect --image <path.qw4i>\n"
	    "\n"
	    "Chat / Ask Options:\n"
	    "  --url <http://ip:port>     Server URL (default: http://127.0.0.1:8080).\n"
	    "  --prompt <text>            User prompt (required, UTF-8).\n"
	    "  --mode <thinking|non-thinking>\n"
	    "                             Reply mode (default: thinking).\n"
	    "  --effort <none|low|medium|high|xhigh>\n"
	    "                             Reasoning effort (default: high for thinking, none for non-thinking).\n"
	    "  --max-tokens <n>           Maximum completion tokens in [1, {}].\n"
	    "  --temperature <f>          Sampling temperature in [0.0, {}].\n"
	    "  --json-schema <file>       Constrain reply to a JSON Schema file.\n"
	    "\n"
	    "Inspect Options:\n"
	    "  --image <path.qw4i>        Verify and inspect a baked QW4I weight image locally.\n"
	    "\n"
	    "General:\n"
	    "  -h, --help                 Show this help text and exit 0.\n"
	    "  -V, --version              Show version information and exit 0.\n",
	    app_name, app_name, app_name, app_name, model::max_positions, sampling::temperature_maximum);
}

template<std::unsigned_integral T>
[[nodiscard]] auto parse_uint(std::string_view text) -> std::optional<T> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = T{0};
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(text.end())) {
		return std::nullopt;
	}
	return value;
}

[[nodiscard]] auto parse_double(std::string_view text) -> std::optional<double> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = 0.0;
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(text.end()) || !std::isfinite(value)) {
		return std::nullopt;
	}
	return value;
}

[[nodiscard]] auto parse_url(std::string_view text) -> std::optional<net::Endpoint> {
	constexpr std::string_view scheme = "http://";
	if (!text.starts_with(scheme)) {
		return std::nullopt;
	}
	auto rest = text.substr(scheme.size());
	while (rest.ends_with('/')) {
		rest.remove_suffix(1);
	}
	auto const colon = rest.rfind(':');
	auto const host = colon == std::string_view::npos ? rest : rest.substr(0, colon);
	auto const port = colon == std::string_view::npos ? std::optional<std::uint16_t>{80} : parse_uint<std::uint16_t>(rest.substr(colon + 1));
	if (!port || *port == 0 || host.empty()) {
		return std::nullopt;
	}
	if (host == "localhost") {
		return net::Endpoint{.address = net::loopback, .port = *port};
	}
	auto addr = net::Address{};
	auto index = std::size_t{0};
	for (auto const part : std::views::split(host, '.')) {
		auto const octet = parse_uint<std::uint8_t>(std::string_view{part.begin(), part.end()});
		if (!octet || index == addr.size()) {
			return std::nullopt;
		}
		addr.at(index) = *octet;
		++index;
	}
	if (index != addr.size()) {
		return std::nullopt;
	}
	return net::Endpoint{.address = addr, .port = *port};
}

[[nodiscard]] auto parse_reply_mode(std::string_view text) -> std::optional<sampling::ReplyMode> {
	if (text == "thinking") {
		return sampling::ReplyMode::Thinking;
	}
	if (text == "non-thinking") {
		return sampling::ReplyMode::NonThinking;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_effort(std::string_view text) -> std::optional<json::Effort> {
	if (text == "none" || text == "off") {
		return json::Effort::None;
	}
	if (text == "low") {
		return json::Effort::Low;
	}
	if (text == "medium") {
		return json::Effort::Medium;
	}
	if (text == "high") {
		return json::Effort::High;
	}
	if (text == "xhigh") {
		return json::Effort::XHigh;
	}
	return std::nullopt;
}

[[nodiscard]] constexpr auto effort_spelling(json::Effort effort) -> std::string_view {
	switch (effort) {
	case json::Effort::None:
		return "none";
	case json::Effort::Low:
		return "low";
	case json::Effort::Medium:
		return "medium";
	case json::Effort::High:
		return "high";
	case json::Effort::XHigh:
		return "xhigh";
	}
	std::unreachable();
}

[[nodiscard]] auto load_json_schema_file(std::string_view path) -> std::expected<json::JsonText, std::string> {
	auto mapped = engine::file::Mapping::open(std::filesystem::path{path});
	if (!mapped) {
		return std::unexpected(std::format("cannot open --json-schema '{}': {}", path, engine::file::describe(mapped.error())));
	}
	auto text = std::string{};
	text.reserve(mapped->bytes().size());
	for (auto const byte : mapped->bytes()) {
		text.push_back(std::bit_cast<char>(byte));
	}
	auto reader = ClientReader::make();
	if (!reader) {
		return std::unexpected("failed initializing JSON validator");
	}
	auto parsed = json::JsonText::from(*reader, text);
	if (!parsed) {
		return std::unexpected(std::format("--json-schema '{}' is not valid JSON", path));
	}
	return std::move(*parsed);
}

[[nodiscard]] auto parse_chat_args(std::span<std::string_view const> args) -> CliOutcome {
	auto server = net::Endpoint{.address = net::loopback, .port = 8080};
	auto prompt = std::optional<std::string>{};
	auto mode = std::optional<sampling::ReplyMode>{};
	auto effort = std::optional<json::Effort>{};
	auto max_tokens = std::optional<std::uint32_t>{};
	auto temperature = std::optional<double>{};
	auto schema_path = std::optional<std::string_view>{};

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		auto const take = [&] -> std::optional<std::string_view> {
			if (idx + 1 >= args.size()) {
				return std::nullopt;
			}
			++idx;
			return args[idx];
		};

		if (flag == "--url") {
			auto const val = take();
			auto const ep = val ? parse_url(*val) : std::nullopt;
			if (!ep) {
				return CliError{.message = "invalid --url (expected http://<ipv4|localhost>:<port>)"};
			}
			server = *ep;
		} else if (flag == "--prompt") {
			auto const val = take();
			if (!val || val->empty() || !engine::simdjson::valid_utf8(*val)) {
				return CliError{.message = "invalid or empty --prompt (must be non-empty UTF-8)"};
			}
			prompt = std::string{*val};
		} else if (flag == "--mode") {
			auto const val = take();
			auto const parsed = val ? parse_reply_mode(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --mode (expected 'thinking' or 'non-thinking')"};
			}
			mode = *parsed;
		} else if (flag == "--effort") {
			auto const val = take();
			auto const parsed = val ? parse_effort(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --effort (expected none, low, medium, high, or xhigh)"};
			}
			effort = *parsed;
		} else if (flag == "--max-tokens") {
			auto const val = take();
			auto const parsed = val ? parse_uint<std::uint32_t>(*val) : std::nullopt;
			if (!parsed || *parsed == 0 || *parsed > model::max_positions) {
				return CliError{.message = std::format("invalid --max-tokens (expected integer in [1, {}])", model::max_positions)};
			}
			max_tokens = *parsed;
		} else if (flag == "--temperature") {
			auto const val = take();
			auto const parsed = val ? parse_double(*val) : std::nullopt;
			if (!parsed || *parsed < 0.0 || *parsed > sampling::temperature_maximum) {
				return CliError{
				    .message = std::format("invalid --temperature (expected number in [0.0, {}])", sampling::temperature_maximum)};
			}
			temperature = *parsed;
		} else if (flag == "--json-schema") {
			auto const val = take();
			if (!val || val->empty()) {
				return CliError{.message = "--json-schema requires a file path"};
			}
			schema_path = *val;
		} else {
			return CliError{.message = std::format("unknown argument '{}' for chat mode", flag)};
		}
	}

	if (!prompt) {
		return CliError{.message = "missing required --prompt <text>"};
	}

	auto const resolved_mode = mode.value_or(effort == json::Effort::None ? sampling::ReplyMode::NonThinking : sampling::ReplyMode::Thinking);
	auto const resolved_effort = effort.value_or(resolved_mode == sampling::ReplyMode::NonThinking ? json::Effort::None : json::Effort::High);
	if (resolved_mode == sampling::ReplyMode::NonThinking && resolved_effort != json::Effort::None) {
		return CliError{.message = "--mode non-thinking conflicts with non-none --effort"};
	}
	if (resolved_mode == sampling::ReplyMode::Thinking && resolved_effort == json::Effort::None) {
		return CliError{.message = "--mode thinking conflicts with --effort none"};
	}

	auto schema = std::optional<json::JsonText>{};
	if (schema_path) {
		auto loaded = load_json_schema_file(*schema_path);
		if (!loaded) {
			return CliError{.message = std::move(loaded.error())};
		}
		schema = std::move(*loaded);
	}

	return ChatOptions{
	    .mode = CliMode::Chat,
	    .server = server,
	    .prompt = std::move(*prompt),
	    .reply_mode = resolved_mode,
	    .effort = resolved_effort,
	    .max_tokens = max_tokens,
	    .temperature = temperature,
	    .json_schema = std::move(schema),
	    .timeout = openai::read_timeout,
	};
}

[[nodiscard]] auto parse_inspect_args(std::span<std::string_view const> args) -> CliOutcome {
	auto image_path = std::optional<std::string>{};
	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		if (flag == "--image") {
			if (idx + 1 >= args.size() || args[idx + 1].empty()) {
				return CliError{.message = "--image requires a path to a QW4I file"};
			}
			++idx;
			image_path = std::string{args[idx]};
		} else {
			return CliError{.message = std::format("unknown argument '{}' for inspect mode", flag)};
		}
	}
	if (!image_path) {
		return CliError{.message = "inspect mode requires --image <path.qw4i>"};
	}
	return InspectOptions{.mode = CliMode::Inspect, .image_path = std::move(*image_path)};
}

[[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> CliOutcome {
	if (args.empty()) {
		return CliError{.message = "missing mode ('chat', 'ask', or 'inspect')"};
	}
	auto const command = args.front();
	if (command == "-h" || command == "--help") {
		return HelpRequested{};
	}
	if (command == "-V" || command == "--version") {
		return VersionRequested{};
	}
	if (command == "chat" || command == "ask") {
		return parse_chat_args(args.subspan(1));
	}
	if (command == "inspect") {
		return parse_inspect_args(args.subspan(1));
	}
	return CliError{.message = std::format("unknown command '{}' (expected 'chat', 'ask', or 'inspect')", command)};
}

[[nodiscard]] auto encode_chat_request(ChatOptions const& opts) -> std::string {
	return json::encode([&opts](auto& out) {
		json::write_object(out, [&opts]<class O>(json::Members<O>& body) {
			body.string("model", openai::model_id);
			body.array("messages", [&opts](json::Elements<O>& msgs) {
				msgs.object([&opts](json::Members<O>& msg) {
					msg.string("role", "user");
					msg.string("content", opts.prompt);
				});
			});
			body.boolean("stream", true);
			body.object("stream_options", [](json::Members<O>& so) {
				so.boolean("include_usage", true);
			});
			body.string("reasoning_effort", effort_spelling(opts.effort));
			if (opts.max_tokens) {
				body.integer("max_completion_tokens", *opts.max_tokens);
			}
			if (opts.temperature) {
				body.real("temperature", *opts.temperature);
			}
			if (opts.json_schema) {
				auto const& raw = *opts.json_schema;
				body.object("response_format", [&raw](json::Members<O>& rf) {
					rf.string("type", "json_schema");
					rf.object("json_schema", [&raw](json::Members<O>& js) {
						js.string("name", "cli_response");
						js.boolean("strict", true);
						js.json("schema", raw);
					});
				});
			}
		});
	});
}

[[nodiscard]] auto format_endpoint(net::Endpoint endpoint) -> std::string {
	auto const a = endpoint.address;
	return std::format("{}.{}.{}.{}:{}", a[0], a[1], a[2], a[3], endpoint.port);
}

enum class BodyState : std::uint8_t {
	Open,
	Complete,
};

[[nodiscard]] constexpr auto ascii_lower(char c) -> char {
	return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
}

[[nodiscard]] constexpr auto equal_fold(std::string_view lhs, std::string_view rhs) -> bool {
	return std::ranges::equal(lhs, rhs, {}, ascii_lower, ascii_lower);
}

[[nodiscard]] constexpr auto trim_ws(std::string_view text) -> std::string_view {
	auto const first = text.find_first_not_of(" \t");
	if (first == std::string_view::npos) {
		return {};
	}
	return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

[[nodiscard]] constexpr auto hex_digit(char c) -> std::optional<std::size_t> {
	if (c >= '0' && c <= '9') {
		return static_cast<std::size_t>(c - '0');
	}
	auto const low = ascii_lower(c);
	if (low >= 'a' && low <= 'f') {
		return static_cast<std::size_t>(low - 'a') + 10;
	}
	return std::nullopt;
}

class ChunkedBodyDecoder {
public:
	struct Fed {
		std::string data;
		BodyState state;
	};

	[[nodiscard]] auto feed(std::string_view bytes) -> ClientResult<Fed> {
		auto out = Fed{.data = {}, .state = BodyState::Open};
		auto pos = std::size_t{0};
		while (pos < bytes.size() && phase_ != Phase::Done) {
			if (phase_ == Phase::Data) {
				auto const take = std::min(remaining_, bytes.size() - pos);
				out.data.append(bytes.substr(pos, take));
				pos += take;
				remaining_ -= take;
				if (remaining_ == 0) {
					phase_ = Phase::DataCr;
				}
				continue;
			}
			auto const ch = bytes[pos++];
			switch (phase_) {
			case Phase::SizeHex:
				if (auto const d = hex_digit(ch)) {
					if (digits_ >= 16) {
						return fail_client(ClientFault::HttpProtocol, "chunk size overflow");
					}
					chunk_size_ = (chunk_size_ * 16) + *d;
					++digits_;
				} else if (ch == '\r' && digits_ > 0) {
					phase_ = Phase::SizeLf;
				} else {
					return fail_client(ClientFault::HttpProtocol, "malformed HTTP chunk header");
				}
				break;
			case Phase::SizeLf:
				if (ch != '\n') {
					return fail_client(ClientFault::HttpProtocol, "expected LF after chunk size");
				}
				if (chunk_size_ == 0) {
					phase_ = Phase::TrailerCr;
				} else {
					remaining_ = chunk_size_;
					chunk_size_ = 0;
					digits_ = 0;
					phase_ = Phase::Data;
				}
				break;
			case Phase::DataCr:
				if (ch != '\r') {
					return fail_client(ClientFault::HttpProtocol, "expected CR after chunk body");
				}
				phase_ = Phase::DataLf;
				break;
			case Phase::DataLf:
				if (ch != '\n') {
					return fail_client(ClientFault::HttpProtocol, "expected LF after chunk body");
				}
				phase_ = Phase::SizeHex;
				break;
			case Phase::TrailerCr:
				if (ch != '\r') {
					return fail_client(ClientFault::HttpProtocol, "expected final CRLF");
				}
				phase_ = Phase::TrailerLf;
				break;
			case Phase::TrailerLf:
				if (ch != '\n') {
					return fail_client(ClientFault::HttpProtocol, "expected final LF");
				}
				phase_ = Phase::Done;
				break;
			case Phase::Data:
			case Phase::Done:
				std::unreachable();
			}
		}
		if (phase_ == Phase::Done) {
			out.state = BodyState::Complete;
		}
		return out;
	}

private:
	enum class Phase : std::uint8_t {
		SizeHex,
		SizeLf,
		Data,
		DataCr,
		DataLf,
		TrailerCr,
		TrailerLf,
		Done,
	};

	Phase phase_ = Phase::SizeHex;
	std::size_t chunk_size_ = 0;
	std::size_t digits_ = 0;
	std::size_t remaining_ = 0;
};

class SseEventParser {
public:
	[[nodiscard]] auto feed(std::string_view bytes) -> std::vector<std::string> {
		auto events = std::vector<std::string>{};
		while (!bytes.empty()) {
			auto const nl = bytes.find('\n');
			if (nl == std::string_view::npos) {
				line_.append(bytes);
				break;
			}
			line_.append(bytes.substr(0, nl));
			bytes.remove_prefix(nl + 1);
			if (!line_.empty() && line_.back() == '\r') {
				line_.pop_back();
			}
			if (line_.empty()) {
				if (!data_.empty()) {
					data_.pop_back();
					events.push_back(std::exchange(data_, std::string{}));
				}
				continue;
			}
			auto const view = std::string_view{line_};
			if (view.starts_with("data:")) {
				auto payload = view.substr(5);
				if (payload.starts_with(' ')) {
					payload.remove_prefix(1);
				}
				data_.append(payload);
				data_.push_back('\n');
			}
			line_.clear();
		}
		return events;
	}

private:
	std::string line_;
	std::string data_;
};

[[nodiscard]] auto find_text(ClientObject& obj, std::string_view key) -> ClientResult<std::optional<std::string>> {
	auto found = obj.find(key);
	if (!found) {
		return fail_client(ClientFault::JsonDecode, std::format("JSON parse error reading '{}'", key));
	}
	if (!*found) {
		return std::nullopt;
	}
	auto val = std::move(**found);
	auto const kind = val.kind();
	if (!kind || *kind == json::Kind::Null) {
		return std::nullopt;
	}
	auto const str = val.as_string();
	if (!str) {
		return fail_client(ClientFault::JsonDecode, std::format("expected string for '{}'", key));
	}
	return std::string{*str};
}

enum class ThinkPrintState : std::uint8_t {
	Closed,
	Open,
};

struct StreamSummary {
	std::uint64_t chunks = 0;
	ThinkPrintState think_state = ThinkPrintState::Closed;
	enum class DoneFlag : std::uint8_t { Open, Received } done = DoneFlag::Open;
};

[[nodiscard]] auto handle_sse_event(ClientReader& reader, std::string_view data, StreamSummary& summary) -> ClientResult<void> {
	if (data == json::chat_stream_done) {
		if (summary.think_state == ThinkPrintState::Open) {
			std::println("\n</think>");
			summary.think_state = ThinkPrintState::Closed;
		}
		std::println("");
		summary.done = StreamSummary::DoneFlag::Received;
		return {};
	}
	auto root = reader.read_copy(data);
	if (!root) {
		return fail_client(ClientFault::JsonDecode, "invalid JSON in chat.completion.chunk");
	}
	auto obj = root->as_object();
	if (!obj) {
		return fail_client(ClientFault::JsonDecode, "SSE chunk is not a JSON object");
	}
	if (auto err = obj->find("error"); err && *err) {
		auto val = std::move(**err);
		if (auto err_obj = val.as_object()) {
			auto const msg = find_text(*err_obj, "message");
			return fail_client(ClientFault::StreamError, msg && *msg ? **msg : std::string{"stream error"});
		}
	}
	auto choices_field = obj->find("choices");
	if (!choices_field || !*choices_field) {
		return {};
	}
	auto choices_val = std::move(**choices_field);
	auto choices = choices_val.as_array();
	if (!choices) {
		return {};
	}
	auto first = choices->next();
	if (!first || !*first) {
		return {};
	}
	auto c0_val = std::move(**first);
	auto c0 = c0_val.as_object();
	if (!c0) {
		return {};
	}
	auto delta_field = c0->find("delta");
	if (!delta_field || !*delta_field) {
		return {};
	}
	auto dval = std::move(**delta_field);
	auto delta = dval.as_object();
	if (!delta) {
		return {};
	}

	auto const reasoning = find_text(*delta, "reasoning_content");
	if (!reasoning) {
		return std::unexpected(reasoning.error());
	}
	if (*reasoning && !(*reasoning)->empty()) {
		if (summary.think_state == ThinkPrintState::Closed) {
			std::println("<think>");
			summary.think_state = ThinkPrintState::Open;
		}
		std::print("{}", **reasoning);
		summary.chunks += 1;
	}

	auto const content = find_text(*delta, "content");
	if (!content) {
		return std::unexpected(content.error());
	}
	if (*content && !(*content)->empty()) {
		if (summary.think_state == ThinkPrintState::Open) {
			std::println("\n</think>");
			summary.think_state = ThinkPrintState::Closed;
		}
		std::print("{}", **content);
		summary.chunks += 1;
	}
	return {};
}

[[nodiscard]] auto execute_chat_stream(ChatOptions const& opts) -> ClientResult<StreamSummary> {
	auto poller = net::Poller::open();
	if (!poller) {
		return fail_client(ClientFault::Network, net::describe(poller.error()));
	}
	auto sock = net::Socket::connect(opts.server);
	if (!sock) {
		return fail_client(ClientFault::Network, net::describe(sock.error()));
	}
	auto reader = ClientReader::make();
	if (!reader) {
		return fail_client(ClientFault::JsonDecode, "failed allocating JSON reader");
	}

	auto const body = encode_chat_request(opts);
	auto const request =
	    std::format("POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n"
	                "Connection: close\r\n\r\n{}",
	                format_endpoint(opts.server), body.size(), body);

	auto sent = std::size_t{0};
	auto head_buf = std::string{};
	auto parsed_status = std::optional<std::uint16_t>{};
	enum class TransferMode : std::uint8_t { FixedOrClose, Chunked };
	auto transfer_mode = TransferMode::FixedOrClose;
	auto content_length = std::optional<std::size_t>{};
	auto body_seen = std::size_t{0};
	auto chunk_decoder = ChunkedBodyDecoder{};
	auto sse = SseEventParser{};
	auto error_body = std::string{};
	auto summary = StreamSummary{};
	auto recv_buf = std::make_unique<std::array<char, socket_chunk_bytes>>();
	auto quiet_by = net::Clock::now() + opts.timeout;

	auto const absorb_body = [&](std::string_view piece) -> ClientResult<BodyState> {
		if (!parsed_status) {
			return BodyState::Open;
		}
		if (*parsed_status != std::to_underlying(http::StatusCode::Ok)) {
			error_body.append(piece);
			body_seen += piece.size();
			if (content_length && body_seen >= *content_length) {
				return BodyState::Complete;
			}
			return BodyState::Open;
		}
		auto payload = std::string{};
		auto state = BodyState::Open;
		if (transfer_mode == TransferMode::Chunked) {
			auto decoded = chunk_decoder.feed(piece);
			if (!decoded) {
				return std::unexpected(decoded.error());
			}
			payload = std::move(decoded->data);
			state = decoded->state;
		} else {
			payload.assign(piece);
			body_seen += piece.size();
			if (content_length && body_seen >= *content_length) {
				state = BodyState::Complete;
			}
		}
		if (!payload.empty()) {
			for (auto const& ev : sse.feed(payload)) {
				if (auto const ok = handle_sse_event(*reader, ev, summary); !ok) {
					return std::unexpected(ok.error());
				}
			}
		}
		return state;
	};

	for (;;) {
		while (sent < request.size()) {
			auto const res = sock->send(std::string_view{request}.substr(sent));
			if (auto const xfer = core::alternative<net::Transferred>(res)) {
				sent += xfer->count;
				quiet_by = net::Clock::now() + opts.timeout;
				continue;
			}
			if (std::holds_alternative<net::WouldBlock>(res)) {
				break;
			}
			return fail_client(ClientFault::Disconnected, "connection closed while sending request");
		}

		for (;;) {
			auto const recv = sock->receive(*recv_buf);
			if (auto const xfer = core::alternative<net::Transferred>(recv)) {
				quiet_by = net::Clock::now() + opts.timeout;
				auto const slice = std::string_view{recv_buf->data(), xfer->count};
				if (!parsed_status) {
					head_buf.append(slice);
					auto const sep = head_buf.find("\r\n\r\n");
					if (sep == std::string::npos) {
						if (head_buf.size() > http::max_head_bytes) {
							return fail_client(ClientFault::HttpProtocol, "HTTP response head exceeded bound");
						}
						continue;
					}
					auto const head_view = std::string_view{head_buf}.substr(0, sep);
					auto lines = std::views::split(head_view, std::string_view{"\r\n"});
					auto line = lines.begin();
					auto const status_line = std::string_view{*line};
					constexpr std::string_view http11 = "HTTP/1.1 ";
					if (!status_line.starts_with(http11) || status_line.size() < http11.size() + 3) {
						return fail_client(ClientFault::HttpProtocol, "malformed HTTP status line");
					}
					auto const code = parse_uint<std::uint16_t>(status_line.substr(http11.size(), 3));
					if (!code) {
						return fail_client(ClientFault::HttpProtocol, "invalid HTTP status code");
					}
					parsed_status = *code;
					for (++line; line != lines.end(); ++line) {
						auto const hdr = std::string_view{*line};
						auto const colon = hdr.find(':');
						if (colon == std::string_view::npos) {
							continue;
						}
						auto const name = hdr.substr(0, colon);
						auto const val = trim_ws(hdr.substr(colon + 1));
						if (equal_fold(name, "Transfer-Encoding") && equal_fold(val, "chunked")) {
							transfer_mode = TransferMode::Chunked;
						} else if (equal_fold(name, "Content-Length")) {
							content_length = parse_uint<std::size_t>(val);
						}
					}
					auto const tail = std::string_view{head_buf}.substr(sep + 4);
					if (!tail.empty()) {
						auto const state = absorb_body(tail);
						if (!state) {
							return std::unexpected(state.error());
						}
						if (*state == BodyState::Complete) {
							if (*parsed_status != std::to_underlying(http::StatusCode::Ok)) {
								return fail_client(ClientFault::ServerError,
								                   std::format("HTTP {}: {}", *parsed_status, error_body));
							}
							return summary;
						}
					}
					continue;
				}
				auto const state = absorb_body(slice);
				if (!state) {
					return std::unexpected(state.error());
				}
				if (*state == BodyState::Complete) {
					if (*parsed_status != std::to_underlying(http::StatusCode::Ok)) {
						return fail_client(ClientFault::ServerError, std::format("HTTP {}: {}", *parsed_status, error_body));
					}
					return summary;
				}
				continue;
			}
			if (std::holds_alternative<net::EndOfStream>(recv)) {
				if (!parsed_status) {
					return fail_client(ClientFault::Disconnected, "server closed connection before response head");
				}
				if (*parsed_status != std::to_underlying(http::StatusCode::Ok)) {
					return fail_client(ClientFault::ServerError, std::format("HTTP {}: {}", *parsed_status, error_body));
				}
				if (summary.think_state == ThinkPrintState::Open) {
					std::println("\n</think>");
					summary.think_state = ThinkPrintState::Closed;
				}
				return summary;
			}
			if (std::holds_alternative<net::Broken>(recv)) {
				return fail_client(ClientFault::Disconnected, "connection reset while streaming response");
			}
			break;
		}

		if (net::Clock::now() >= quiet_by) {
			return fail_client(ClientFault::Timeout, "server stream timed out");
		}
		auto const interest = sent < request.size() ? net::Interest::ReadWrite : net::Interest::Read;
		if (auto const watched = poller->watch(*sock, 1, interest); !watched) {
			return fail_client(ClientFault::Network, net::describe(watched.error()));
		}
		auto const facts = poller->wait_until(quiet_by);
		if (!facts) {
			return fail_client(ClientFault::Network, net::describe(facts.error()));
		}
	}
}

template<class T, class Fn>
    requires std::invocable<Fn> && std::same_as<std::invoke_result_t<Fn>, ClientResult<T>>
struct ClientSender {
	using sender_concept = ex::sender_t;
	using completion_signatures = ex::completion_signatures<ex::set_value_t(T), ex::set_error_t(ClientError)>;

	Fn work;

	template<class Receiver>
	struct Operation {
		Receiver receiver;
		Fn work;

		auto start() & noexcept -> void {
			auto outcome = std::invoke(std::move(work));
			if (outcome) {
				ex::set_value(std::move(receiver), std::move(*outcome));
				return;
			}
			ex::set_error(std::move(receiver), std::move(outcome.error()));
		}
	};

	template<class Receiver>
	[[nodiscard]] auto connect(Receiver receiver) && noexcept -> Operation<Receiver> {
		return Operation<Receiver>{.receiver = std::move(receiver), .work = std::move(work)};
	}
};

[[nodiscard]] auto run_chat_pipeline(ChatOptions opts) -> int {
	auto pipeline = ex::just(std::move(opts)) | ex::let_value([](ChatOptions chat) {
		                auto fn = [cfg = std::move(chat)] -> ClientResult<StreamSummary> {
			                return execute_chat_stream(cfg);
		                };
		                return ClientSender<StreamSummary, decltype(fn)>{.work = std::move(fn)};
	                }) |
	                ex::then([](StreamSummary summary) {
		                return summary;
	                });
	auto waited = ex::wait<ClientError>(std::move(pipeline));
	if (!waited) {
		std::println("ERROR: chat request stopped unexpectedly");
		return 1;
	}
	if (!*waited) {
		std::println("ERROR: {}", waited->error().detail);
		return 1;
	}
	return 0;
}

auto print_vram_footprint(model::VramBudget const& b) -> void {
	auto const mib = [](model::Count bytes) -> double {
		return static_cast<double>(bytes) / static_cast<double>(std::size_t{1} << 20U);
	};
	std::println("  TP2 Footprint: {:.1f} MiB/card fixed ({:.1f} MiB/card VMM total, {} max KV tokens)", mib(b.fixed_total),
	             mib(eng::vmm_slab_bytes(b)), b.max_kv_tokens);
}

[[nodiscard]] auto run_inspect_mode(InspectOptions const& opts) -> int {
	auto const summary = eng::BakedImage::inspect(opts.image_path);
	if (!summary) {
		std::println("FAIL: {}", eng::describe(summary.error()));
		return 1;
	}

	auto const profile = eng::ExpectedProfile{
	    .weight_tier = summary->weight_tier,
	    .dense_format = summary->dense_format,
	    .kv_format = summary->default_kv_format,
	    .mtp = summary->mtp,
	    .dflash2 = summary->dflash2,
	};
	auto const budget = eng::budget_for(profile);

	std::println("QW4I Image Inspection: {}", opts.image_path);
	std::println("  Format:        QW4I v{}", summary->header.version);
	std::println("  Weight Tier:   {}", eng::tier_name(summary->weight_tier));
	std::println("  Dense Format:  {}", eng::dense_name(summary->dense_format));
	std::println("  KV Format:     {}", eng::kv_format_name(summary->default_kv_format));
	std::println("  Card Rank:     {}", std::to_underlying(summary->card));
	std::println("  Native MTP:    {}", eng::mtp_mode_name(summary->mtp));
	std::println("  DFlash2:       {}", eng::dflash2_mode_name(summary->dflash2));
	std::println("  Tensor Count:  {}", summary->tensor_count);
	std::println("  File Bytes:    {}", summary->file_bytes);
	std::println("  Card 0 Shard:  offset={} bytes={}", summary->card_shards[0].offset, summary->card_shards[0].bytes);
	std::println("  Card 1 Shard:  offset={} bytes={}", summary->card_shards[1].offset, summary->card_shards[1].bytes);
	if (summary->ple_table) {
		std::println("  PLE Table:     offset={} bytes={}", summary->ple_table->offset, summary->ple_table->bytes);
	} else {
		std::println("  PLE Table:     absent");
	}
	if (summary->embed_tokens) {
		std::println("  Embed Tokens:  offset={} bytes={}", summary->embed_tokens->offset, summary->embed_tokens->bytes);
	}
	if (budget) {
		print_vram_footprint(*budget);
	}
	std::println("  SHA-256:       {} (VERIFIED)", summary->content_digest);
	return 0;
}

}

auto main(int argc, char** argv) -> int {
	auto const arg_count = argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0};
	auto const raw_args = std::span{argv, arg_count};
	auto args = std::vector<std::string_view>{};
	if (arg_count > 1) {
		args.reserve(arg_count - 1);
		std::ranges::transform(raw_args.subspan(1), std::back_inserter(args), [](auto const entry) {
			return entry != nullptr ? std::string_view{entry} : std::string_view{};
		});
	}

	auto const parsed = parse_cli(args);
	if (std::holds_alternative<HelpRequested>(parsed)) {
		std::print("{}", format_help());
		return 0;
	}
	if (std::holds_alternative<VersionRequested>(parsed)) {
		std::println("{}", app_version);
		return 0;
	}
	if (auto const err = core::alternative<CliError>(parsed)) {
		std::println("ERROR: {}", err->message);
		std::println("Run `{} --help` for usage.", app_name);
		return 2;
	}
	if (auto const inspect = core::alternative<InspectOptions>(parsed)) {
		return run_inspect_mode(*inspect);
	}
	return run_chat_pipeline(std::get<ChatOptions>(parsed));
}
