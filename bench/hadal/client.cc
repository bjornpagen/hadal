// SPDX-License-Identifier: AGPL-3.0-only
export module engine.hadal:client;

import std;
import engine.core;
import engine.exec;
import engine.handle;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import engine.simdjson;
import :stats;

namespace engine::hadal {

namespace ex = engine::exec;

/** Bounds for wire JSON parsing derived from `engine.http` and `engine.json`. */
inline constexpr json::Bounds wire_json_bounds{
    .document_bytes = http::max_event_bytes,
    .depth = json::request_bounds.depth,
    .string_bytes = http::max_event_bytes,
    .members = json::request_bounds.members,
    .number_chars = json::request_bounds.number_chars,
};

static_assert(json::Enforceable<wire_json_bounds>);

using WireReader = json::Reader<wire_json_bounds>;
using WireObject = json::Object<wire_json_bounds>;

/**
 * Maximum whole-body size read for non-streamed responses (`/status`, `/health`, error refusals).
 * @limitKind provisional
 * @guards Unbounded memory allocation on malformed non-SSE responses.
 * @measure Live `/status` and refusal body sizes from `hadal-server`.
 */
inline constexpr std::size_t max_whole_body_bytes = std::size_t{256} << 10U;

/** Per-recv socket read chunk matching the HTTP server's stream buffer quantum. */
inline constexpr std::size_t socket_read_bytes = http::max_stream_buffer_bytes;

/**
 * Maximum text bytes placed inside a single JSON string part when building long prompts (`<= 1/4` of `request_bounds.string_bytes`).
 * Derived from `json::request_bounds.string_bytes` so 1M-token requests never breach per-string parser limits.
 */
inline constexpr std::size_t max_prompt_part_bytes = json::request_bounds.string_bytes / 4;

static_assert(max_prompt_part_bytes > 0 && max_prompt_part_bytes < json::request_bounds.string_bytes);

/** Why a benchmark request or verification stage failed. */
export enum class BenchFault : std::uint8_t {
	Network,
	NoMemory,
	Disconnected,
	Timeout,
	HttpProtocol,
	JsonDecode,
	ServerRefused,
	StreamError,
	EmptyOutput,
	DeterministicDivergence,
};

/** Classified benchmark error propagating cleanly through `core::Result` and `engine.exec`. */
export struct [[nodiscard]] BenchError {
	BenchFault fault;
	std::uint16_t http_status;
	std::optional<net::NetError> net_error;
	std::string message;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case BenchFault::Network:
			return net_error ? net_error->retry() : core::Retry::Transient;
		case BenchFault::NoMemory:
		case BenchFault::Disconnected:
		case BenchFault::Timeout:
			return core::Retry::Transient;
		case BenchFault::ServerRefused:
			return http_status == std::to_underlying(http::StatusCode::TooManyRequests) ||
			               http_status == std::to_underlying(http::StatusCode::ServiceUnavailable)
			           ? core::Retry::Transient
			           : core::Retry::Permanent;
		case BenchFault::HttpProtocol:
		case BenchFault::JsonDecode:
		case BenchFault::StreamError:
		case BenchFault::EmptyOutput:
		case BenchFault::DeterministicDivergence:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] auto operator==(BenchError const&) const -> bool = default;
};

static_assert(core::Classified<BenchError>);

export template<class T>
using BenchResult = core::Result<T, BenchError>;

[[nodiscard]] auto fail_bench(BenchFault fault, std::string message) -> std::unexpected<BenchError> {
	return std::unexpected(BenchError{.fault = fault, .http_status = 0, .net_error = std::nullopt, .message = std::move(message)});
}

[[nodiscard]] auto fail_net(net::NetError error) -> std::unexpected<BenchError> {
	return std::unexpected(BenchError{
	    .fault = BenchFault::Network,
	    .http_status = 0,
	    .net_error = error,
	    .message = net::describe(error),
	});
}

[[nodiscard]] auto fail_refusal(std::uint16_t status, std::string message) -> std::unexpected<BenchError> {
	return std::unexpected(
	    BenchError{.fault = BenchFault::ServerRefused, .http_status = status, .net_error = std::nullopt, .message = std::move(message)});
}

/** One chat turn sent inside a multi-turn or single-turn prompt payload. */
struct MessageTurn {
	std::string role;
	std::string content;
};

/** Optional structured-output or forced-tool constraint attached to a request. */
enum class ConstraintKind : std::uint8_t {
	None,
	JsonSchema,
	ForcedTool,
};

/** Complete description of one HTTP inference request sent by a lane. */
struct RequestSpec {
	std::vector<MessageTurn> turns;
	ConstraintKind constraint;
	std::uint32_t max_tokens;
	double temperature;
	std::int64_t seed;
	EffortKind effort;
	std::string model;
};

/**
 * Generates deterministic UTF-8 technical corpus sized to approximate `target_tokens` tokens (calibrated at ~4 ASCII
 * bytes/token, stamped with a unique `nonce` so cold prefill never silently hits prefix cache). Actual server-reported
 * `prompt_tokens` is always used in throughput calculations.
 * @limitKind provisional
 * @guards Deterministic prompt sizing when running without a local tokenizer binary.
 * @measure Compare `target_prompt_tokens` against server-reported `prompt_tokens` on Qwen4 BPE tokenizer.
 */
[[nodiscard]] auto build_sized_prompt(std::size_t target_tokens, std::uint64_t nonce, std::string_view task_footer) -> std::string {
	core::invariant(target_tokens > 0 && target_tokens <= model::max_positions);
	// Reserve ~3.6 bytes per token so a 1,048,576-token prompt stays comfortably below `json::request_bounds.document_bytes`.
	constexpr std::size_t bytes_per_token_num = 18;
	constexpr std::size_t bytes_per_token_den = 5;
	auto const target_bytes = (target_tokens * bytes_per_token_num) / bytes_per_token_den;
	auto text = std::string{};
	text.reserve(target_bytes + task_footer.size() + 128);
	text += std::format("Session nonce {:016x} for Qwen4-35B-A3B benchmark.\n", nonce);
	auto block = std::size_t{0};
	while (text.size() + task_footer.size() < target_bytes) {
		text += std::format(
		    "Block {:06}: In a dual-3090 NVLink4 tensor-parallel persistent kernel, layer {} routes eight experts across "
		    "256 hidden columns with XOR-swizzled shared memory and FP32 accumulation.\n",
		    block, block % model::layers);
		++block;
	}
	if (text.size() > target_bytes && target_bytes > task_footer.size() + 32) {
		text.resize(target_bytes - task_footer.size());
	}
	text += '\n';
	text += task_footer;
	return text;
}

[[nodiscard]] auto workload_prompt(WorkloadKind workload, std::optional<std::string> const& custom) -> std::string {
	switch (workload) {
	case WorkloadKind::Plain:
		return "Explain how NVLink4 peer-to-peer memory transfers coordinate tensor-parallel reductions between two GPUs in clear, "
		       "concise technical prose.";
	case WorkloadKind::Prose:
		return "Write a detailed historical and architectural essay tracing how memory bandwidth, cache hierarchies, and speculative "
		       "execution shaped modern GPU inference engines from Volta through Ampere and Hopper. Include concrete tradeoffs.";
	case WorkloadKind::Code:
		return "Write a complete, standalone C++26 module implementing a lock-free single-producer single-consumer ring buffer with "
		       "power-of-two capacity, cache-line padding, acquire/release memory ordering, batch push/pop over std::span, and "
		       "compile-time static_assert proofs of its invariants.";
	case WorkloadKind::Wide64:
		return "Refactor the following C++26 module verbatim, changing ONLY the ring buffer capacity constant from 64 to 128 and "
		       "renaming `StageRing` to `PipelineRing`, while keeping every other line, comment, function, and static_assert intact:\n\n"
		       "```cpp\n"
		       "// SPDX-License-Identifier: AGPL-3.0-only\n"
		       "export module engine.pipeline_ring;\n"
		       "import std;\n"
		       "namespace engine::ring {\n"
		       "export inline constexpr std::size_t ring_capacity = 64;\n"
		       "export struct StageSlot {\n"
		       "    std::uint64_t sequence;\n"
		       "    std::uint32_t layer;\n"
		       "    std::uint32_t tile;\n"
		       "    std::array<std::uint32_t, 8> payload;\n"
		       "};\n"
		       "export class StageRing {\n"
		       "public:\n"
		       "    [[nodiscard]] constexpr auto capacity() const -> std::size_t { return ring_capacity; }\n"
		       "    [[nodiscard]] constexpr auto empty() const -> bool { return head_ == tail_; }\n"
		       "    [[nodiscard]] constexpr auto full() const -> bool { return tail_ - head_ == ring_capacity; }\n"
		       "    [[nodiscard]] constexpr auto size() const -> std::size_t { return tail_ - head_; }\n"
		       "    [[nodiscard]] constexpr auto push(StageSlot slot) -> bool {\n"
		       "        if (full()) { return false; }\n"
		       "        slots_[tail_ % ring_capacity] = slot;\n"
		       "        ++tail_;\n"
		       "        return true;\n"
		       "    }\n"
		       "    [[nodiscard]] constexpr auto pop() -> std::optional<StageSlot> {\n"
		       "        if (empty()) { return std::nullopt; }\n"
		       "        auto const item = slots_[head_ % ring_capacity];\n"
		       "        ++head_;\n"
		       "        return item;\n"
		       "    }\n"
		       "private:\n"
		       "    std::array<StageSlot, ring_capacity> slots_{};\n"
		       "    std::size_t head_ = 0;\n"
		       "    std::size_t tail_ = 0;\n"
		       "};\n"
		       "static_assert(ring_capacity > 0 && (ring_capacity & (ring_capacity - 1)) == 0);\n"
		       "}\n"
		       "```\n"
		       "Output the complete refactored C++26 module with no omissions.";
	case WorkloadKind::GrammarJson:
		return "Produce a structured JSON hardware kernel execution plan for a 40-layer Qwen4-35B-A3B decode step on 2x RTX 3090 "
		       "covering GDN layers, QSA layers, MoE routing, and NVLink4 synchronization.";
	case WorkloadKind::GrammarTool:
		return "Call the edit_kernel_schedule tool to configure the persistent dual-3090 megakernel with 82 CTAs, 256 threads per "
		       "CTA, NVFP4 routed experts, and BF16 KV cache.";
	case WorkloadKind::CustomPrompt:
		core::invariant(custom.has_value());
		return custom.value();
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto constraint_of(WorkloadKind workload) -> ConstraintKind {
	switch (workload) {
	case WorkloadKind::GrammarJson:
		return ConstraintKind::JsonSchema;
	case WorkloadKind::GrammarTool:
		return ConstraintKind::ForcedTool;
	case WorkloadKind::Plain:
	case WorkloadKind::Prose:
	case WorkloadKind::Code:
	case WorkloadKind::Wide64:
	case WorkloadKind::CustomPrompt:
		return ConstraintKind::None;
	}
	std::unreachable();
}

template<json::Sink O>
auto put_chunked_text_content(json::Members<O>& msg, std::string_view text, std::string_view part_type) -> void {
	if (text.size() <= max_prompt_part_bytes) {
		msg.string("content", text);
		return;
	}
	msg.array("content", [text, part_type](json::Elements<O>& parts) {
		auto offset = std::size_t{0};
		while (offset < text.size()) {
			auto const len = std::min(max_prompt_part_bytes, text.size() - offset);
			auto const piece = text.substr(offset, len);
			parts.object([piece, part_type](json::Members<O>& part) {
				part.string("type", part_type);
				part.string("text", piece);
			});
			offset += len;
		}
	});
}

template<json::Sink O>
auto put_benchmark_json_schema(json::Members<O>& schema) -> void {
	schema.string("type", "object");
	schema.boolean("additionalProperties", false);
	schema.array("required", [](json::Elements<O>& req) {
		req.string("architecture");
		req.string("precision_tier");
		req.string("cta_count");
		req.string("stages");
	});
	schema.object("properties", [](json::Members<O>& props) {
		props.object("architecture", [](json::Members<O>& f) {
			f.string("type", "string");
		});
		props.object("precision_tier", [](json::Members<O>& f) {
			f.string("type", "string");
			f.array("enum", [](json::Elements<O>& vals) {
				vals.string("tier_a_nvfp4");
				vals.string("tier_b_fp8");
			});
		});
		props.object("cta_count", [](json::Members<O>& f) {
			f.string("type", "integer");
		});
		props.object("stages", [](json::Members<O>& f) {
			f.string("type", "array");
			f.object("items", [](json::Members<O>& item) {
				item.string("type", "object");
				item.boolean("additionalProperties", false);
				item.array("required", [](json::Elements<O>& r) {
					r.string("name");
					r.string("nvlink_sync");
				});
				item.object("properties", [](json::Members<O>& ip) {
					ip.object("name", [](json::Members<O>& p) {
						p.string("type", "string");
					});
					ip.object("nvlink_sync", [](json::Members<O>& p) {
						p.string("type", "boolean");
					});
				});
			});
		});
	});
}

template<json::Sink O>
auto put_tool_parameters_schema(json::Members<O>& schema) -> void {
	schema.string("type", "object");
	schema.boolean("additionalProperties", false);
	schema.array("required", [](json::Elements<O>& req) {
		req.string("cta_count");
		req.string("threads_per_cta");
		req.string("weight_tier");
		req.string("kv_format");
	});
	schema.object("properties", [](json::Members<O>& props) {
		props.object("cta_count", [](json::Members<O>& f) {
			f.string("type", "integer");
		});
		props.object("threads_per_cta", [](json::Members<O>& f) {
			f.string("type", "integer");
		});
		props.object("weight_tier", [](json::Members<O>& f) {
			f.string("type", "string");
			f.array("enum", [](json::Elements<O>& vals) {
				vals.string("nvfp4");
				vals.string("fp8");
			});
		});
		props.object("kv_format", [](json::Members<O>& f) {
			f.string("type", "string");
			f.array("enum", [](json::Elements<O>& vals) {
				vals.string("bf16");
				vals.string("fp8_e4m3");
			});
		});
	});
}

[[nodiscard]] auto encode_chat_body(RequestSpec const& spec) -> std::string {
	return json::encode([&spec](auto& out) {
		json::write_object(out, [&spec]<class O>(json::Members<O>& body) {
			body.string("model", spec.model);
			body.array("messages", [&spec](json::Elements<O>& msgs) {
				for (auto const& turn : spec.turns) {
					msgs.object([&turn](json::Members<O>& msg) {
						msg.string("role", turn.role);
						put_chunked_text_content(msg, turn.content, "text");
					});
				}
			});
			body.boolean("stream", true);
			body.object("stream_options", [](json::Members<O>& opts) {
				opts.boolean("include_usage", true);
			});
			body.real("temperature", spec.temperature);
			body.integer("seed", spec.seed);
			body.integer("max_completion_tokens", spec.max_tokens);
			body.string("reasoning_effort", spelling(spec.effort, ApiEndpoint::ChatCompletions));
			if (spec.constraint == ConstraintKind::JsonSchema) {
				body.object("response_format", [](json::Members<O>& rf) {
					rf.string("type", "json_schema");
					rf.object("json_schema", [](json::Members<O>& js) {
						js.string("name", "kernel_execution_plan");
						js.boolean("strict", true);
						js.object("schema", [](json::Members<O>& schema) {
							put_benchmark_json_schema(schema);
						});
					});
				});
			} else if (spec.constraint == ConstraintKind::ForcedTool) {
				body.array("tools", [](json::Elements<O>& tools) {
					tools.object([](json::Members<O>& tool) {
						tool.string("type", "function");
						tool.object("function", [](json::Members<O>& fn) {
							fn.string("name", "edit_kernel_schedule");
							fn.string("description", "Configure persistent dual-3090 kernel schedule parameters.");
							fn.boolean("strict", true);
							fn.object("parameters", [](json::Members<O>& schema) {
								put_tool_parameters_schema(schema);
							});
						});
					});
				});
				body.object("tool_choice", [](json::Members<O>& choice) {
					choice.string("type", "function");
					choice.object("function", [](json::Members<O>& fn) {
						fn.string("name", "edit_kernel_schedule");
					});
				});
			}
		});
	});
}

[[nodiscard]] auto encode_responses_body(RequestSpec const& spec) -> std::string {
	return json::encode([&spec](auto& out) {
		json::write_object(out, [&spec]<class O>(json::Members<O>& body) {
			body.string("model", spec.model);
			body.array("input", [&spec](json::Elements<O>& items) {
				for (auto const& turn : spec.turns) {
					items.object([&turn](json::Members<O>& item) {
						item.string("type", "message");
						item.string("role", turn.role);
						auto const part_type = turn.role == "assistant" ? std::string_view{"output_text"} : std::string_view{"input_text"};
						put_chunked_text_content(item, turn.content, part_type);
					});
				}
			});
			body.boolean("stream", true);
			body.boolean("store", false);
			body.real("temperature", spec.temperature);
			body.integer("max_output_tokens", spec.max_tokens);
			body.object("reasoning", [&spec](json::Members<O>& r) {
				r.string("effort", spelling(spec.effort, ApiEndpoint::Responses));
			});
			if (spec.constraint == ConstraintKind::JsonSchema) {
				body.object("text", [](json::Members<O>& text) {
					text.object("format", [](json::Members<O>& fmt) {
						fmt.string("type", "json_schema");
						fmt.string("name", "kernel_execution_plan");
						fmt.boolean("strict", true);
						fmt.object("schema", [](json::Members<O>& schema) {
							put_benchmark_json_schema(schema);
						});
					});
				});
			} else if (spec.constraint == ConstraintKind::ForcedTool) {
				body.array("tools", [](json::Elements<O>& tools) {
					tools.object([](json::Members<O>& tool) {
						tool.string("type", "function");
						tool.string("name", "edit_kernel_schedule");
						tool.string("description", "Configure persistent dual-3090 kernel schedule parameters.");
						tool.boolean("strict", true);
						tool.object("parameters", [](json::Members<O>& schema) {
							put_tool_parameters_schema(schema);
						});
					});
				});
				body.object("tool_choice", [](json::Members<O>& choice) {
					choice.string("type", "function");
					choice.string("name", "edit_kernel_schedule");
				});
			}
		});
	});
}

[[nodiscard]] auto build_http_post(net::Endpoint server, ApiEndpoint api, RequestSpec const& spec) -> std::string {
	auto const body = api == ApiEndpoint::ChatCompletions ? encode_chat_body(spec) : encode_responses_body(spec);
	return std::format("POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n"
	                   "Connection: close\r\n\r\n{}",
	                   api_path(api), format_endpoint(server), body.size(), body);
}

[[nodiscard]] auto build_http_get(net::Endpoint server, std::string_view path) -> std::string {
	return std::format("GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", path, format_endpoint(server));
}

enum class MediaKind : std::uint8_t {
	Json,
	EventStream,
	Other,
};

enum class BodyExtent : std::uint8_t {
	Open,
	Complete,
};

struct ResponseHead {
	std::uint16_t status;
	MediaKind media;
};

[[nodiscard]] constexpr auto ascii_lower(char c) -> char {
	return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
}

[[nodiscard]] constexpr auto equal_fold(std::string_view left, std::string_view right) -> bool {
	return std::ranges::equal(left, right, {}, ascii_lower, ascii_lower);
}

[[nodiscard]] constexpr auto trim_ws(std::string_view text) -> std::string_view {
	auto const first = text.find_first_not_of(" \t");
	if (first == std::string_view::npos) {
		return {};
	}
	return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

[[nodiscard]] constexpr auto parse_decimal_size(std::string_view text) -> std::optional<std::size_t> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = std::size_t{0};
	for (auto const c : text) {
		if (c < '0' || c > '9') {
			return std::nullopt;
		}
		auto const digit = static_cast<std::size_t>(c - '0');
		if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
			return std::nullopt;
		}
		value = (value * 10) + digit;
	}
	return value;
}

[[nodiscard]] constexpr auto parse_hex_digit(char c) -> std::optional<std::size_t> {
	if (c >= '0' && c <= '9') {
		return static_cast<std::size_t>(c - '0');
	}
	auto const low = ascii_lower(c);
	if (low >= 'a' && low <= 'f') {
		return static_cast<std::size_t>(low - 'a') + 10;
	}
	return std::nullopt;
}

[[nodiscard]] constexpr auto media_of(std::string_view content_type) -> MediaKind {
	auto const starts_fold = [content_type](std::string_view prefix) {
		return content_type.size() >= prefix.size() && equal_fold(content_type.substr(0, prefix.size()), prefix);
	};
	if (starts_fold("application/json")) {
		return MediaKind::Json;
	}
	if (starts_fold("text/event-stream")) {
		return MediaKind::EventStream;
	}
	return MediaKind::Other;
}

struct SizedFraming {
	std::size_t length;
};

struct ChunkedFraming {};

struct CloseDelimitedFraming {};

using ResponseFraming = std::variant<SizedFraming, ChunkedFraming, CloseDelimitedFraming>;

struct ParsedHead {
	ResponseHead head;
	ResponseFraming framing;
};

[[nodiscard]] auto parse_response_head(std::string_view text) -> BenchResult<ParsedHead> {
	constexpr std::string_view prefix = "HTTP/1.1 ";
	if (text.empty()) {
		return fail_bench(BenchFault::HttpProtocol, "empty HTTP response head");
	}
	auto lines = std::views::split(text, std::string_view{"\r\n"});
	auto line = lines.begin();
	auto const status_line = std::string_view{*line};
	if (!status_line.starts_with(prefix) || status_line.size() < prefix.size() + 3) {
		return fail_bench(BenchFault::HttpProtocol, "malformed HTTP status line");
	}
	auto const code_text = status_line.substr(prefix.size(), 3);
	auto const code = parse_decimal_size(code_text);
	if (!code || *code < 200 || *code > 599) {
		return fail_bench(BenchFault::HttpProtocol, "unsupported HTTP status code");
	}

	auto length_count = std::size_t{0};
	auto length_text = std::string_view{};
	auto transfer = std::optional<std::string_view>{};
	auto media = MediaKind::Other;
	for (++line; line != lines.end(); ++line) {
		auto const field = std::string_view{*line};
		auto const colon = field.find(':');
		if (colon == std::string_view::npos || colon == 0) {
			return fail_bench(BenchFault::HttpProtocol, "malformed HTTP response header");
		}
		auto const name = field.substr(0, colon);
		auto const value = trim_ws(field.substr(colon + 1));
		if (equal_fold(name, "Content-Length")) {
			++length_count;
			length_text = value;
		} else if (equal_fold(name, "Transfer-Encoding")) {
			transfer = value;
		} else if (equal_fold(name, "Content-Type")) {
			media = media_of(value);
		}
	}

	auto const head = ResponseHead{.status = core::narrow<std::uint16_t>(*code), .media = media};
	if (transfer) {
		if (length_count != 0 || !equal_fold(*transfer, "chunked")) {
			return fail_bench(BenchFault::HttpProtocol, "unsupported or ambiguous Transfer-Encoding");
		}
		return ParsedHead{.head = head, .framing = ChunkedFraming{}};
	}
	if (length_count == 1) {
		auto const len = parse_decimal_size(length_text);
		if (!len) {
			return fail_bench(BenchFault::HttpProtocol, "invalid Content-Length header");
		}
		return ParsedHead{.head = head, .framing = SizedFraming{.length = *len}};
	}
	if (length_count > 1) {
		return fail_bench(BenchFault::HttpProtocol, "duplicate Content-Length headers");
	}
	return ParsedHead{.head = head, .framing = CloseDelimitedFraming{}};
}

/** Incremental HTTP/1.1 chunked transfer decoder. */
class ChunkDecoder {
public:
	struct Output {
		std::string data;
		std::size_t consumed;
		BodyExtent extent;
	};

	[[nodiscard]] auto feed(std::string_view bytes) -> BenchResult<Output> {
		auto out = Output{.data = {}, .consumed = 0, .extent = BodyExtent::Open};
		while (out.consumed < bytes.size() && state_ != State::Done) {
			if (state_ == State::Data) {
				auto const take = std::min(remaining_, bytes.size() - out.consumed);
				out.data.append(bytes.substr(out.consumed, take));
				out.consumed += take;
				remaining_ -= take;
				if (remaining_ == 0) {
					state_ = State::DataCr;
				}
				continue;
			}
			auto const byte = bytes[out.consumed];
			++out.consumed;
			switch (state_) {
			case State::SizeHex:
				if (auto const digit = parse_hex_digit(byte)) {
					if (hex_digits_ >= 16) {
						return fail_bench(BenchFault::HttpProtocol, "chunk size overflow");
					}
					chunk_size_ = (chunk_size_ * 16) + *digit;
					++hex_digits_;
				} else if (byte == '\r' && hex_digits_ > 0) {
					state_ = State::SizeLf;
				} else {
					return fail_bench(BenchFault::HttpProtocol, "malformed chunk size line");
				}
				break;
			case State::SizeLf:
				if (byte != '\n') {
					return fail_bench(BenchFault::HttpProtocol, "expected LF after chunk size CR");
				}
				if (chunk_size_ == 0) {
					state_ = State::TrailerCr;
				} else {
					remaining_ = chunk_size_;
					chunk_size_ = 0;
					hex_digits_ = 0;
					state_ = State::Data;
				}
				break;
			case State::DataCr:
				if (byte != '\r') {
					return fail_bench(BenchFault::HttpProtocol, "expected CR after chunk payload");
				}
				state_ = State::DataLf;
				break;
			case State::DataLf:
				if (byte != '\n') {
					return fail_bench(BenchFault::HttpProtocol, "expected LF after chunk payload CR");
				}
				state_ = State::SizeHex;
				break;
			case State::TrailerCr:
				if (byte != '\r') {
					return fail_bench(BenchFault::HttpProtocol, "expected final CRLF after zero chunk");
				}
				state_ = State::TrailerLf;
				break;
			case State::TrailerLf:
				if (byte != '\n') {
					return fail_bench(BenchFault::HttpProtocol, "expected final LF after zero chunk");
				}
				state_ = State::Done;
				break;
			case State::Data:
			case State::Done:
				std::unreachable();
			}
		}
		if (state_ == State::Done) {
			out.extent = BodyExtent::Complete;
		}
		return out;
	}

private:
	enum class State : std::uint8_t {
		SizeHex,
		SizeLf,
		Data,
		DataCr,
		DataLf,
		TrailerCr,
		TrailerLf,
		Done,
	};

	State state_ = State::SizeHex;
	std::size_t chunk_size_ = 0;
	std::size_t hex_digits_ = 0;
	std::size_t remaining_ = 0;
};

/** Incremental HTTP/1.1 response parser yielding unframed body slices as bytes arrive. */
class HttpResponseReader {
public:
	struct Fed {
		std::string body;
		BodyExtent extent;
	};

	[[nodiscard]] auto feed(std::string_view bytes) -> BenchResult<Fed> {
		if (auto const heading = core::alternative<Heading>(stage_)) {
			constexpr std::string_view blank = "\r\n\r\n";
			heading->held.append(bytes);
			auto const end = heading->held.find(blank);
			if (end == std::string::npos) {
				if (heading->held.size() >= http::max_head_bytes) {
					return fail_bench(BenchFault::HttpProtocol, "HTTP response head exceeded http::max_head_bytes");
				}
				return Fed{.body = {}, .extent = BodyExtent::Open};
			}
			if (end + blank.size() > http::max_head_bytes) {
				return fail_bench(BenchFault::HttpProtocol, "HTTP response head exceeded http::max_head_bytes");
			}
			auto const parsed = parse_response_head(std::string_view{heading->held}.substr(0, end));
			if (!parsed) {
				return std::unexpected(parsed.error());
			}
			auto const rest = heading->held.substr(end + blank.size());
			if (auto const sized = core::alternative<SizedFraming>(parsed->framing)) {
				if (sized->length == 0) {
					stage_ = Done{.head = parsed->head};
				} else {
					stage_ = Counting{.head = parsed->head, .remaining = sized->length};
				}
			} else if (std::holds_alternative<ChunkedFraming>(parsed->framing)) {
				stage_ = Chunking{.head = parsed->head, .decoder = {}};
			} else {
				stage_ = UntilClose{.head = parsed->head};
			}
			return feed_body(rest);
		}
		return feed_body(bytes);
	}

	/** Marks TCP EOF; only legal for close-delimited responses once head arrived. */
	[[nodiscard]] auto on_eof() -> BenchResult<BodyExtent> {
		if (std::holds_alternative<Done>(stage_)) {
			return BodyExtent::Complete;
		}
		if (auto const until_close = core::alternative<UntilClose>(stage_)) {
			auto const head = until_close->head;
			stage_ = Done{.head = head};
			return BodyExtent::Complete;
		}
		return fail_bench(BenchFault::Disconnected, "server closed connection before response completed");
	}

	[[nodiscard]] auto head() const -> std::optional<ResponseHead> {
		if (auto const counting = core::alternative<Counting>(stage_)) {
			return counting->head;
		}
		if (auto const chunking = core::alternative<Chunking>(stage_)) {
			return chunking->head;
		}
		if (auto const until_close = core::alternative<UntilClose>(stage_)) {
			return until_close->head;
		}
		if (auto const done = core::alternative<Done>(stage_)) {
			return done->head;
		}
		return std::nullopt;
	}

private:
	struct Heading {
		std::string held;
	};

	struct Counting {
		ResponseHead head;
		std::size_t remaining;
	};

	struct Chunking {
		ResponseHead head;
		ChunkDecoder decoder;
	};

	struct UntilClose {
		ResponseHead head;
	};

	struct Done {
		ResponseHead head;
	};

	[[nodiscard]] auto feed_body(std::string_view bytes) -> BenchResult<Fed> {
		if (auto const counting = core::alternative<Counting>(stage_)) {
			auto const take = std::min(counting->remaining, bytes.size());
			auto body = std::string{bytes.substr(0, take)};
			counting->remaining -= take;
			if (counting->remaining == 0) {
				auto const head = counting->head;
				stage_ = Done{.head = head};
			}
			if (take != bytes.size()) {
				return fail_bench(BenchFault::HttpProtocol, "trailing bytes after Content-Length response");
			}
			return Fed{.body = std::move(body),
			           .extent = std::holds_alternative<Done>(stage_) ? BodyExtent::Complete : BodyExtent::Open};
		}
		if (auto const chunking = core::alternative<Chunking>(stage_)) {
			auto decoded = chunking->decoder.feed(bytes);
			if (!decoded) {
				return std::unexpected(decoded.error());
			}
			if (decoded->consumed != bytes.size()) {
				return fail_bench(BenchFault::HttpProtocol, "trailing bytes after chunked response");
			}
			if (decoded->extent == BodyExtent::Complete) {
				auto const head = chunking->head;
				stage_ = Done{.head = head};
			}
			return Fed{.body = std::move(decoded->data), .extent = decoded->extent};
		}
		if (std::holds_alternative<UntilClose>(stage_)) {
			return Fed{.body = std::string{bytes}, .extent = BodyExtent::Open};
		}
		if (!bytes.empty()) {
			return fail_bench(BenchFault::HttpProtocol, "trailing bytes after completed HTTP response");
		}
		return Fed{.body = {}, .extent = BodyExtent::Complete};
	}

	std::variant<Heading, Counting, Chunking, UntilClose, Done> stage_ = Heading{.held = {}};
};

/** Incremental WHATWG Server-Sent Events decoder bounded by `http::max_event_bytes`. */
class SseDecoder {
public:
	[[nodiscard]] auto feed(std::string_view bytes) -> BenchResult<std::vector<std::string>> {
		constexpr std::size_t max_line_bytes = http::max_event_bytes + 8;
		auto events = std::vector<std::string>{};
		while (!bytes.empty()) {
			if (std::exchange(after_cr_, CrState::None) == CrState::SawCr && bytes.front() == '\n') {
				bytes.remove_prefix(1);
				continue;
			}
			auto const end = bytes.find_first_of("\r\n");
			auto const piece = bytes.substr(0, end);
			if (line_.size() + piece.size() > max_line_bytes) {
				return fail_bench(BenchFault::HttpProtocol, "SSE line exceeded http::max_event_bytes");
			}
			line_.append(piece);
			if (end == std::string_view::npos) {
				break;
			}
			after_cr_ = bytes[end] == '\r' ? CrState::SawCr : CrState::None;
			bytes.remove_prefix(end + 1);
			if (line_.empty()) {
				if (!data_.empty()) {
					data_.pop_back();
					events.push_back(std::exchange(data_, std::string{}));
				}
				continue;
			}
			if (auto const ok = absorb_line(); !ok) {
				return std::unexpected(ok.error());
			}
			line_.clear();
		}
		return events;
	}

private:
	enum class CrState : std::uint8_t {
		None,
		SawCr,
	};

	[[nodiscard]] auto absorb_line() -> BenchResult<void> {
		auto const view = std::string_view{line_};
		auto const colon = view.find(':');
		if (view.substr(0, colon) != "data") {
			return {};
		}
		auto value = colon == std::string_view::npos ? std::string_view{} : view.substr(colon + 1);
		if (value.starts_with(' ')) {
			value.remove_prefix(1);
		}
		if (data_.size() + value.size() > http::max_event_bytes) {
			return fail_bench(BenchFault::HttpProtocol, "SSE event data exceeded http::max_event_bytes");
		}
		data_.append(value);
		data_.push_back('\n');
		return {};
	}

	std::string line_;
	std::string data_;
	CrState after_cr_ = CrState::None;
};

/** Helpers for safe `engine.json` reading without dereferenced-optional member access. */
[[nodiscard]] auto find_uint64(WireObject& object, std::string_view name) -> BenchResult<std::optional<std::uint64_t>> {
	auto found = object.find(name);
	if (!found) {
		return fail_bench(BenchFault::JsonDecode, std::format("JSON parse error reading '{}'", name));
	}
	if (!*found) {
		return std::nullopt;
	}
	auto val = std::move(**found);
	auto const kind = val.kind();
	if (!kind) {
		return fail_bench(BenchFault::JsonDecode, std::format("JSON kind error reading '{}'", name));
	}
	if (*kind == json::Kind::Null) {
		return std::nullopt;
	}
	auto const num = val.as_integer();
	if (!num) {
		return fail_bench(BenchFault::JsonDecode, std::format("expected integer for '{}'", name));
	}
	auto const narrowed = core::try_narrow<std::uint64_t>(*num);
	if (!narrowed) {
		return fail_bench(BenchFault::JsonDecode, std::format("negative integer for '{}'", name));
	}
	return *narrowed;
}

[[nodiscard]] auto find_string(WireObject& object, std::string_view name) -> BenchResult<std::optional<std::string>> {
	auto found = object.find(name);
	if (!found) {
		return fail_bench(BenchFault::JsonDecode, std::format("JSON parse error reading '{}'", name));
	}
	if (!*found) {
		return std::nullopt;
	}
	auto val = std::move(**found);
	auto const kind = val.kind();
	if (!kind) {
		return fail_bench(BenchFault::JsonDecode, std::format("JSON kind error reading '{}'", name));
	}
	if (*kind == json::Kind::Null) {
		return std::nullopt;
	}
	auto const str = val.as_string();
	if (!str) {
		return fail_bench(BenchFault::JsonDecode, std::format("expected string for '{}'", name));
	}
	return std::string{*str};
}

/** Parses `usage` from either Chat Completions or Responses payloads. */
[[nodiscard]] auto parse_usage_object(WireObject& usage, ApiEndpoint api) -> BenchResult<TokenUsage> {
	auto const in_key = api == ApiEndpoint::ChatCompletions ? std::string_view{"prompt_tokens"} : std::string_view{"input_tokens"};
	auto const out_key = api == ApiEndpoint::ChatCompletions ? std::string_view{"completion_tokens"} : std::string_view{"output_tokens"};
	auto const in_det_key =
	    api == ApiEndpoint::ChatCompletions ? std::string_view{"prompt_tokens_details"} : std::string_view{"input_tokens_details"};
	auto const out_det_key =
	    api == ApiEndpoint::ChatCompletions ? std::string_view{"completion_tokens_details"} : std::string_view{"output_tokens_details"};

	auto const prompt_tok = find_uint64(usage, in_key);
	auto const output_tok = find_uint64(usage, out_key);
	if (!prompt_tok || !output_tok) {
		return fail_bench(BenchFault::JsonDecode, "malformed token counts in usage object");
	}
	auto cached = std::uint64_t{0};
	auto in_details = usage.find(in_det_key);
	if (!in_details) {
		return fail_bench(BenchFault::JsonDecode, "malformed input_tokens_details in usage object");
	}
	if (*in_details) {
		auto val = std::move(**in_details);
		auto const kind = val.kind();
		if (kind && *kind == json::Kind::Object) {
			auto obj = val.as_object();
			if (!obj) {
				return fail_bench(BenchFault::JsonDecode, "malformed input details object");
			}
			auto const c = find_uint64(*obj, "cached_tokens");
			if (!c) {
				return std::unexpected(c.error());
			}
			cached = c->value_or(0);
		}
	}
	auto reasoning = std::uint64_t{0};
	auto out_details = usage.find(out_det_key);
	if (!out_details) {
		return fail_bench(BenchFault::JsonDecode, "malformed output_tokens_details in usage object");
	}
	if (*out_details) {
		auto val = std::move(**out_details);
		auto const kind = val.kind();
		if (kind && *kind == json::Kind::Object) {
			auto obj = val.as_object();
			if (!obj) {
				return fail_bench(BenchFault::JsonDecode, "malformed output details object");
			}
			auto const r = find_uint64(*obj, "reasoning_tokens");
			if (!r) {
				return std::unexpected(r.error());
			}
			reasoning = r->value_or(0);
		}
	}
	return TokenUsage{
	    .prompt_tokens = prompt_tok->value_or(0),
	    .cached_tokens = cached,
	    .output_tokens = output_tok->value_or(0),
	    .reasoning_tokens = reasoning,
	};
}

/** Parses one SSE event payload into lane timing and transcript updates. */
struct StreamAccumulator {
	std::optional<net::Deadline> first_token;
	std::optional<net::Deadline> last_delta;
	std::optional<net::Deadline> finished;
	std::vector<double> itl_ms;
	TokenUsage usage{.prompt_tokens = 0, .cached_tokens = 0, .output_tokens = 0, .reasoning_tokens = 0};
	std::string finish_reason;
	std::string transcript;
	std::uint64_t delta_events = 0;
	enum class Terminal : std::uint8_t {
		Open,
		Closed,
	} terminal = Terminal::Open;

	auto record_output_tick(net::Deadline now) -> void {
		if (!first_token) {
			first_token = now;
		} else if (last_delta) {
			itl_ms.push_back(elapsed_ms(*last_delta, now));
		}
		last_delta = now;
		++delta_events;
	}
};

[[nodiscard]] auto absorb_chat_event(WireReader& reader, std::string_view data, net::Deadline now, StreamAccumulator& acc)
    -> BenchResult<void> {
	if (data == json::chat_stream_done) {
		acc.terminal = StreamAccumulator::Terminal::Closed;
		if (!acc.finished) {
			acc.finished = now;
		}
		return {};
	}
	auto root = reader.read_copy(data);
	if (!root) {
		return fail_bench(BenchFault::JsonDecode, "invalid JSON in chat.completion.chunk");
	}
	auto obj = root->as_object();
	if (!obj) {
		return fail_bench(BenchFault::JsonDecode, "chat SSE payload is not an object");
	}
	auto err_field = obj->find("error");
	if (!err_field) {
		return fail_bench(BenchFault::JsonDecode, "failed scanning error field in chat SSE");
	}
	if (*err_field) {
		auto err_val = std::move(**err_field);
		auto const err_kind = err_val.kind();
		if (err_kind && *err_kind == json::Kind::Object) {
			auto err_obj = err_val.as_object();
			auto msg = std::string{"stream error"};
			if (err_obj) {
				auto const m = find_string(*err_obj, "message");
				if (m && *m) {
					msg = **m;
				}
			}
			return fail_bench(BenchFault::StreamError, std::move(msg));
		}
	}

	auto usage_field = obj->find("usage");
	if (!usage_field) {
		return fail_bench(BenchFault::JsonDecode, "failed scanning usage field in chat SSE");
	}
	if (*usage_field) {
		auto uval = std::move(**usage_field);
		auto const ukind = uval.kind();
		if (ukind && *ukind == json::Kind::Object) {
			auto uobj = uval.as_object();
			if (!uobj) {
				return fail_bench(BenchFault::JsonDecode, "malformed usage object in chat SSE");
			}
			auto const parsed_usage = parse_usage_object(*uobj, ApiEndpoint::ChatCompletions);
			if (!parsed_usage) {
				return std::unexpected(parsed_usage.error());
			}
			acc.usage = *parsed_usage;
		}
	}

	auto choices_field = obj->find("choices");
	if (!choices_field) {
		return fail_bench(BenchFault::JsonDecode, "failed scanning choices field in chat SSE");
	}
	if (!*choices_field) {
		return {};
	}
	auto cval = std::move(**choices_field);
	auto choices = cval.as_array();
	if (!choices) {
		return fail_bench(BenchFault::JsonDecode, "choices is not an array");
	}
	auto first = choices->next();
	if (!first) {
		return fail_bench(BenchFault::JsonDecode, "malformed choices array");
	}
	if (!*first) {
		return {};
	}
	auto c0_val = std::move(**first);
	auto c0 = c0_val.as_object();
	if (!c0) {
		return fail_bench(BenchFault::JsonDecode, "choices[0] is not an object");
	}
	auto const fr = find_string(*c0, "finish_reason");
	if (!fr) {
		return std::unexpected(fr.error());
	}
	if (*fr) {
		acc.finish_reason = **fr;
		acc.finished = now;
	}

	auto delta_field = c0->find("delta");
	if (!delta_field) {
		return fail_bench(BenchFault::JsonDecode, "failed scanning delta in choices[0]");
	}
	if (!*delta_field) {
		return {};
	}
	auto dval = std::move(**delta_field);
	auto delta = dval.as_object();
	if (!delta) {
		return fail_bench(BenchFault::JsonDecode, "delta is not an object");
	}

	auto emitted = std::size_t{0};
	auto const reasoning = find_string(*delta, "reasoning_content");
	if (!reasoning) {
		return std::unexpected(reasoning.error());
	}
	if (*reasoning && !(*reasoning)->empty()) {
		acc.transcript += **reasoning;
		emitted += (*reasoning)->size();
	}
	auto const content = find_string(*delta, "content");
	if (!content) {
		return std::unexpected(content.error());
	}
	if (*content && !(*content)->empty()) {
		acc.transcript += **content;
		emitted += (*content)->size();
	}
	auto calls_field = delta->find("tool_calls");
	if (!calls_field) {
		return fail_bench(BenchFault::JsonDecode, "failed scanning tool_calls in delta");
	}
	if (*calls_field) {
		auto tc_val = std::move(**calls_field);
		auto const tc_kind = tc_val.kind();
		if (tc_kind && *tc_kind == json::Kind::Array) {
			auto arr = tc_val.as_array();
			if (!arr) {
				return fail_bench(BenchFault::JsonDecode, "tool_calls is not an array");
			}
			for (;;) {
				auto elem = arr->next();
				if (!elem) {
					return fail_bench(BenchFault::JsonDecode, "malformed tool_calls element");
				}
				if (!*elem) {
					break;
				}
				auto item_val = std::move(**elem);
				auto item = item_val.as_object();
				if (!item) {
					continue;
				}
				auto fn_field = item->find("function");
				if (fn_field && *fn_field) {
					auto fn_val = std::move(**fn_field);
					auto fn = fn_val.as_object();
					if (fn) {
						auto const fn_name = find_string(*fn, "name");
						if (fn_name && *fn_name && !(*fn_name)->empty()) {
							acc.transcript += std::format("<tool:{}>", **fn_name);
							emitted += (*fn_name)->size();
						}
						auto const fn_args = find_string(*fn, "arguments");
						if (fn_args && *fn_args && !(*fn_args)->empty()) {
							acc.transcript += **fn_args;
							emitted += (*fn_args)->size();
						}
					}
				}
			}
		}
	}
	if (emitted > 0) {
		acc.record_output_tick(now);
	}
	return {};
}

[[nodiscard]] auto absorb_responses_event(WireReader& reader, std::string_view data, net::Deadline now, StreamAccumulator& acc)
    -> BenchResult<void> {
	auto root = reader.read_copy(data);
	if (!root) {
		return fail_bench(BenchFault::JsonDecode, "invalid JSON in Responses SSE event");
	}
	auto obj = root->as_object();
	if (!obj) {
		return fail_bench(BenchFault::JsonDecode, "Responses SSE payload is not an object");
	}
	auto const type = find_string(*obj, "type");
	if (!type || !*type) {
		return fail_bench(BenchFault::JsonDecode, "Responses SSE event missing 'type'");
	}
	auto const& ev_type = **type;
	if (ev_type == "response.output_text.delta" || ev_type == "response.reasoning_text.delta" ||
	    ev_type == "response.function_call_arguments.delta" || ev_type == "response.custom_tool_call_input.delta") {
		auto const delta = find_string(*obj, "delta");
		if (!delta) {
			return std::unexpected(delta.error());
		}
		if (*delta && !(*delta)->empty()) {
			acc.transcript += **delta;
			acc.record_output_tick(now);
		}
		return {};
	}
	if (ev_type == "response.completed" || ev_type == "response.incomplete") {
		acc.finish_reason = ev_type == "response.completed" ? "completed" : "incomplete";
		acc.finished = now;
		acc.terminal = StreamAccumulator::Terminal::Closed;
		auto resp_field = obj->find("response");
		if (!resp_field || !*resp_field) {
			return fail_bench(BenchFault::JsonDecode, "terminal Responses event missing 'response'");
		}
		auto resp_val = std::move(**resp_field);
		auto resp = resp_val.as_object();
		if (!resp) {
			return fail_bench(BenchFault::JsonDecode, "terminal Responses event 'response' is not an object");
		}
		auto usage_field = resp->find("usage");
		if (usage_field && *usage_field) {
			auto uval = std::move(**usage_field);
			auto const ukind = uval.kind();
			if (ukind && *ukind == json::Kind::Object) {
				auto uobj = uval.as_object();
				if (!uobj) {
					return fail_bench(BenchFault::JsonDecode, "malformed usage in terminal Responses event");
				}
				auto const parsed_usage = parse_usage_object(*uobj, ApiEndpoint::Responses);
				if (!parsed_usage) {
					return std::unexpected(parsed_usage.error());
				}
				acc.usage = *parsed_usage;
			}
		}
		return {};
	}
	if (ev_type == "response.failed") {
		return fail_bench(BenchFault::StreamError, "server emitted response.failed");
	}
	if (ev_type == "error") {
		auto const msg = find_string(*obj, "message");
		return fail_bench(BenchFault::StreamError, msg && *msg ? **msg : std::string{"Responses error event"});
	}
	return {};
}

struct ConnHandle {
	std::uint64_t bits;

	[[nodiscard]] constexpr auto operator<=>(ConnHandle const&) const = default;
};

struct ActiveConn {
	std::size_t lane;
	net::Socket socket;
	std::string request;
	std::size_t sent_bytes;
	HttpResponseReader http_reader;
	SseDecoder sse;
	std::string error_body;
	StreamAccumulator acc;
	net::Deadline quiet_by;
};

constexpr std::uint8_t conn_gen_bits = 40;
using ConnTable = handle::Table<ActiveConn, ConnHandle, max_concurrency, conn_gen_bits>;
static_assert(std::bit_width(max_concurrency - 1) + conn_gen_bits < 63);

enum class ByteProgress : std::uint8_t {
	None,
	Moved,
};

[[nodiscard]] auto push_request_bytes(ActiveConn& conn) -> BenchResult<ByteProgress> {
	auto moved = ByteProgress::None;
	while (conn.sent_bytes < conn.request.size()) {
		auto const chunk = std::string_view{conn.request}.substr(conn.sent_bytes);
		auto const sent = conn.socket.send(chunk);
		if (auto const xfer = core::alternative<net::Transferred>(sent)) {
			conn.sent_bytes += xfer->count;
			moved = ByteProgress::Moved;
			continue;
		}
		if (std::holds_alternative<net::WouldBlock>(sent)) {
			break;
		}
		return fail_bench(BenchFault::Disconnected, "connection closed while sending request");
	}
	return moved;
}

/** Runs one concurrent wave of `requests.size()` HTTP/SSE streams on a single owner-driven `net::Poller`. */
[[nodiscard]] auto run_wave(net::Endpoint server, ApiEndpoint api, std::span<RequestSpec const> requests,
                            std::chrono::milliseconds timeout) -> BenchResult<std::vector<StreamSample>> {
	core::invariant(!requests.empty() && requests.size() <= max_concurrency);
	auto poller = net::Poller::open();
	if (!poller) {
		return fail_net(poller.error());
	}
	auto reader = WireReader::make();
	if (!reader) {
		return fail_bench(BenchFault::NoMemory, "failed to allocate simdjson wire reader");
	}
	auto table = std::make_unique<ConnTable>();
	auto recv_buf = std::make_unique<std::array<char, socket_read_bytes>>();
	auto handles = std::vector<ConnHandle>{};
	handles.reserve(requests.size());

	for (auto const [idx, spec] : std::views::enumerate(requests)) {
		auto sock = net::Socket::connect(server);
		if (!sock) {
			return fail_net(sock.error());
		}
		auto const lane = core::narrow<std::size_t>(idx);
		auto const handle = table->insert(ActiveConn{
		    .lane = lane,
		    .socket = std::move(*sock),
		    .request = build_http_post(server, api, spec),
		    .sent_bytes = 0,
		    .http_reader = {},
		    .sse = {},
		    .error_body = {},
		    .acc = {},
		    .quiet_by = net::Clock::now() + timeout,
		});
		core::invariant(handle.has_value());
		handles.push_back(handle.value());
	}

	auto const wave_sent = net::Clock::now();
	auto samples = std::vector<std::optional<StreamSample>>(requests.size());
	auto completed = std::size_t{0};

	auto const drain_one = [&](ConnHandle handle, net::Deadline now) -> BenchResult<void> {
		if (!table->try_get(handle)) {
			return {};
		}
		for (;;) {
			auto& conn = table->get(handle);
			auto const pushed = push_request_bytes(conn);
			if (!pushed) {
				return std::unexpected(pushed.error());
			}
			auto const recv = conn.socket.receive(*recv_buf);
			auto moved = *pushed;
			auto extent = BodyExtent::Open;
			auto piece = std::string{};
			if (auto const xfer = core::alternative<net::Transferred>(recv)) {
				moved = ByteProgress::Moved;
				auto fed = conn.http_reader.feed(std::string_view{recv_buf->data(), xfer->count});
				if (!fed) {
					return std::unexpected(fed.error());
				}
				piece = std::move(fed->body);
				extent = fed->extent;
			} else if (std::holds_alternative<net::EndOfStream>(recv)) {
				auto const eof = conn.http_reader.on_eof();
				if (!eof) {
					return std::unexpected(eof.error());
				}
				extent = *eof;
			} else if (std::holds_alternative<net::Broken>(recv)) {
				return fail_bench(BenchFault::Disconnected, "connection reset while reading SSE stream");
			}
			if (moved == ByteProgress::Moved) {
				conn.quiet_by = now + timeout;
			}

			if (auto const head = conn.http_reader.head()) {
				auto const ok_code = std::to_underlying(http::StatusCode::Ok);
				if (head->status != ok_code) {
					if (conn.error_body.size() + piece.size() > max_whole_body_bytes) {
						return fail_bench(BenchFault::HttpProtocol, "error response body exceeded bound");
					}
					conn.error_body.append(piece);
				} else {
					if (head->media != MediaKind::EventStream) {
						return fail_bench(BenchFault::HttpProtocol, "expected text/event-stream response from streaming request");
					}
					if (!piece.empty()) {
						auto events = conn.sse.feed(piece);
						if (!events) {
							return std::unexpected(events.error());
						}
						for (auto const& ev : *events) {
							auto const absorbed = api == ApiEndpoint::ChatCompletions
							                          ? absorb_chat_event(*reader, ev, now, conn.acc)
							                          : absorb_responses_event(*reader, ev, now, conn.acc);
							if (!absorbed) {
								return absorbed;
							}
						}
					}
				}
				if (extent == BodyExtent::Complete) {
					if (head->status != ok_code) {
						return fail_refusal(head->status,
						                    std::format("HTTP {} from {}: {}", head->status, api_path(api), conn.error_body));
					}
					if (conn.acc.terminal != StreamAccumulator::Terminal::Closed) {
						return fail_bench(BenchFault::HttpProtocol, "SSE stream ended without terminal event");
					}
					auto const finish_at = conn.acc.finished.value_or(now);
					auto const first_at = conn.acc.first_token.value_or(finish_at);
					if (conn.acc.usage.output_tokens == 0 && conn.acc.delta_events > 0) {
						conn.acc.usage.output_tokens = conn.acc.delta_events;
					}
					samples[conn.lane] = StreamSample{
					    .lane = conn.lane,
					    .sent = wave_sent,
					    .first_token = first_at,
					    .finished = finish_at,
					    .itl_ms = std::move(conn.acc.itl_ms),
					    .usage = conn.acc.usage,
					    .finish_reason = std::move(conn.acc.finish_reason),
					    .transcript = std::move(conn.acc.transcript),
					};
					table->release(handle);
					++completed;
					return {};
				}
			}

			if (std::holds_alternative<net::WouldBlock>(recv)) {
				auto const interest =
				    conn.sent_bytes < conn.request.size() ? net::Interest::ReadWrite : net::Interest::Read;
				if (auto const watched = poller->watch(conn.socket, handle.bits, interest); !watched) {
					return fail_net(watched.error());
				}
				return {};
			}
		}
	};

	for (auto const handle : handles) {
		if (auto const drained = drain_one(handle, wave_sent); !drained) {
			return std::unexpected(drained.error());
		}
	}

	while (completed < requests.size()) {
		auto nearest = std::optional<net::Deadline>{};
		for (auto const handle : table->handles()) {
			auto const deadline = table->get(handle).quiet_by;
			if (!nearest || deadline < *nearest) {
				nearest = deadline;
			}
		}
		auto const facts = poller->wait_until(nearest);
		if (!facts) {
			return fail_net(facts.error());
		}
		auto const now = net::Clock::now();
		for (auto const& fact : facts->view()) {
			if (auto const ready = core::alternative<net::Ready>(fact)) {
				if (auto const drained = drain_one(ConnHandle{.bits = ready->token}, now); !drained) {
					return std::unexpected(drained.error());
				}
			}
		}
		for (auto const handle : table->handles()) {
			if (table->get(handle).quiet_by <= now) {
				return fail_bench(BenchFault::Timeout,
				                  std::format("stream lane {} timed out after {} ms without activity", table->get(handle).lane,
				                              timeout.count()));
			}
		}
	}

	auto out = std::vector<StreamSample>{};
	out.reserve(samples.size());
	for (auto& sample : samples) {
		core::invariant(sample.has_value());
		out.push_back(std::move(sample).value());
	}
	return out;
}

/** Performs one bounded `GET` request (used for `/status` and `/health`), returning status code and body. */
struct GetResponse {
	std::uint16_t status;
	std::string body;
};

[[nodiscard]] auto http_get_once(net::Endpoint server, std::string_view path, std::chrono::milliseconds timeout)
    -> BenchResult<GetResponse> {
	auto poller = net::Poller::open();
	if (!poller) {
		return fail_net(poller.error());
	}
	auto sock = net::Socket::connect(server);
	if (!sock) {
		return fail_net(sock.error());
	}
	auto const req = build_http_get(server, path);
	auto sent = std::size_t{0};
	auto reader = HttpResponseReader{};
	auto body = std::string{};
	auto buf = std::make_unique<std::array<char, socket_read_bytes>>();
	auto const deadline = net::Clock::now() + timeout;

	for (;;) {
		while (sent < req.size()) {
			auto const res = sock->send(std::string_view{req}.substr(sent));
			if (auto const xfer = core::alternative<net::Transferred>(res)) {
				sent += xfer->count;
				continue;
			}
			if (std::holds_alternative<net::WouldBlock>(res)) {
				break;
			}
			return fail_bench(BenchFault::Disconnected, std::format("disconnected sending GET {}", path));
		}
		for (;;) {
			auto const recv = sock->receive(*buf);
			if (auto const xfer = core::alternative<net::Transferred>(recv)) {
				auto fed = reader.feed(std::string_view{buf->data(), xfer->count});
				if (!fed) {
					return std::unexpected(fed.error());
				}
				if (body.size() + fed->body.size() > max_whole_body_bytes) {
					return fail_bench(BenchFault::HttpProtocol, std::format("GET {} body exceeded bound", path));
				}
				body.append(fed->body);
				if (fed->extent == BodyExtent::Complete) {
					auto const head = reader.head();
					core::invariant(head.has_value());
					return GetResponse{.status = head.value().status, .body = std::move(body)};
				}
				continue;
			}
			if (std::holds_alternative<net::EndOfStream>(recv)) {
				auto const eof = reader.on_eof();
				if (!eof) {
					return std::unexpected(eof.error());
				}
				auto const head = reader.head();
				core::invariant(head.has_value());
				return GetResponse{.status = head.value().status, .body = std::move(body)};
			}
			if (std::holds_alternative<net::Broken>(recv)) {
				return fail_bench(BenchFault::Disconnected, std::format("connection reset on GET {}", path));
			}
			break;
		}
		if (net::Clock::now() >= deadline) {
			return fail_bench(BenchFault::Timeout, std::format("GET {} timed out after {} ms", path, timeout.count()));
		}
		auto const interest = sent < req.size() ? net::Interest::ReadWrite : net::Interest::Read;
		if (auto const watched = poller->watch(*sock, 1, interest); !watched) {
			return fail_net(watched.error());
		}
		auto const facts = poller->wait_until(deadline);
		if (!facts) {
			return fail_net(facts.error());
		}
	}
}

/** Reads engine counters from `GET /status` if available; returns `nullopt` when `/status` is absent or unreported. */
[[nodiscard]] auto read_status_counters(net::Endpoint server, std::chrono::milliseconds timeout, StatusProbe probe)
    -> BenchResult<std::optional<EngineCounters>> {
	if (probe == StatusProbe::Disabled) {
		return std::nullopt;
	}
	auto const resp = http_get_once(server, "/status", timeout);
	if (!resp) {
		return std::unexpected(resp.error());
	}
	if (resp->status != std::to_underlying(http::StatusCode::Ok)) {
		return std::nullopt;
	}
	auto reader = WireReader::make();
	if (!reader) {
		return fail_bench(BenchFault::NoMemory, "failed allocating JSON reader for /status");
	}
	auto root = reader->read_copy(resp->body);
	if (!root) {
		return std::nullopt;
	}
	auto obj = root->as_object();
	if (!obj) {
		return std::nullopt;
	}
	auto eng_field = obj->find("engine");
	if (!eng_field || !*eng_field) {
		return std::nullopt;
	}
	auto eng_val = std::move(**eng_field);
	auto const eng_kind = eng_val.kind();
	if (!eng_kind || *eng_kind != json::Kind::Object) {
		return std::nullopt;
	}
	auto eng = eng_val.as_object();
	if (!eng) {
		return std::nullopt;
	}
	auto cnt_field = eng->find("counters");
	if (!cnt_field || !*cnt_field) {
		return std::nullopt;
	}
	auto cnt_val = std::move(**cnt_field);
	auto cnt = cnt_val.as_object();
	if (!cnt) {
		return std::nullopt;
	}
	auto const cycles = find_uint64(*cnt, "cycles");
	auto const drafted = find_uint64(*cnt, "drafted_tokens");
	auto const accepted = find_uint64(*cnt, "accepted_tokens");
	auto const prefill_chunks = find_uint64(*cnt, "prefill_chunks");
	auto const prefill_tokens = find_uint64(*cnt, "prefill_tokens");
	if (!cycles || !drafted || !accepted || !prefill_chunks || !prefill_tokens) {
		return std::nullopt;
	}
	return EngineCounters{
	    .cycles = cycles->value_or(0),
	    .drafted_tokens = drafted->value_or(0),
	    .accepted_tokens = accepted->value_or(0),
	    .prefill_chunks = prefill_chunks->value_or(0),
	    .prefill_tokens = prefill_tokens->value_or(0),
	};
}

[[nodiscard]] auto subtract_counters(std::optional<EngineCounters> const& before, std::optional<EngineCounters> const& after)
    -> std::optional<EngineCounters> {
	if (!before || !after) {
		return std::nullopt;
	}
	if (after->cycles < before->cycles || after->drafted_tokens < before->drafted_tokens ||
	    after->accepted_tokens < before->accepted_tokens || after->prefill_chunks < before->prefill_chunks ||
	    after->prefill_tokens < before->prefill_tokens) {
		return std::nullopt;
	}
	return EngineCounters{
	    .cycles = after->cycles - before->cycles,
	    .drafted_tokens = after->drafted_tokens - before->drafted_tokens,
	    .accepted_tokens = after->accepted_tokens - before->accepted_tokens,
	    .prefill_chunks = after->prefill_chunks - before->prefill_chunks,
	    .prefill_tokens = after->prefill_tokens - before->prefill_tokens,
	};
}

/** Sender executing a fallible synchronous benchmark action and routing its `BenchError` onto the sender error channel. */
template<class T, class Fn>
    requires std::invocable<Fn> && std::same_as<std::invoke_result_t<Fn>, BenchResult<T>>
struct ResultSender {
	using sender_concept = ex::sender_t;
	using completion_signatures = ex::completion_signatures<ex::set_value_t(T), ex::set_error_t(BenchError), ex::set_stopped_t()>;

	Fn work;

	template<class Receiver>
	struct Operation {
		Receiver receiver;
		Fn work;

		auto start() & noexcept -> void {
			auto result = std::invoke(std::move(work));
			if (result) {
				ex::set_value(std::move(receiver), std::move(*result));
				return;
			}
			ex::set_error(std::move(receiver), std::move(result.error()));
		}
	};

	template<class Receiver>
	[[nodiscard]] auto connect(Receiver receiver) && noexcept -> Operation<Receiver> {
		return Operation<Receiver>{.receiver = std::move(receiver), .work = std::move(work)};
	}
};

template<class T, class Fn>
[[nodiscard]] auto make_sender(Fn work) -> ResultSender<T, Fn> {
	return ResultSender<T, Fn>{.work = std::move(work)};
}

struct MeasuredWave {
	std::vector<StreamSample> samples;
	std::optional<EngineCounters> counter_delta;
};

/** Composes `/status` before + concurrent wave execution + `/status` after as one `engine.exec` sender chain. */
[[nodiscard]] auto measure_wave_sender(net::Endpoint server, ApiEndpoint api, std::vector<RequestSpec> requests,
                                       std::chrono::milliseconds timeout, StatusProbe probe) {
	return make_sender<std::optional<EngineCounters>>([server, timeout, probe] {
		return read_status_counters(server, timeout, probe);
	}) | ex::let_value([server, api, wave_reqs = std::move(requests), timeout, probe](std::optional<EngineCounters> before) mutable {
		return make_sender<std::vector<StreamSample>>([server, api, post_reqs = std::move(wave_reqs), timeout] {
			return run_wave(server, api, post_reqs, timeout);
		}) | ex::let_value([server, timeout, probe, before](std::vector<StreamSample> samples) {
			return make_sender<std::optional<EngineCounters>>([server, timeout, probe] {
				return read_status_counters(server, timeout, probe);
			}) | ex::then([before, collected = std::move(samples)](std::optional<EngineCounters> after) mutable {
				return MeasuredWave{
				    .samples = std::move(collected),
				    .counter_delta = subtract_counters(before, after),
				};
			});
		});
	});
}

[[nodiscard]] auto aggregate_waves(std::string label, std::size_t concurrency, std::size_t target_prompt_tokens,
                                   std::span<MeasuredWave const> waves) -> CaseRecord {
	core::invariant(!waves.empty());
	auto ttfts = std::vector<double>{};
	auto itls = std::vector<double>{};
	auto tpots = std::vector<double>{};
	auto run_decode_rates = std::vector<double>{};
	auto run_prefill_rates = std::vector<double>{};
	auto run_total_rates = std::vector<double>{};
	auto per_stream_rates = std::vector<double>{};

	auto total_usage = TokenUsage{.prompt_tokens = 0, .cached_tokens = 0, .output_tokens = 0, .reasoning_tokens = 0};
	auto summed_counters = std::optional<EngineCounters>{};

	for (auto const& wave : waves) {
		core::invariant(!wave.samples.empty());
		auto earliest_sent = wave.samples.front().sent;
		auto earliest_first = wave.samples.front().first_token;
		auto latest_finish = wave.samples.front().finished;
		auto wave_output = std::uint64_t{0};
		auto wave_prompt = std::uint64_t{0};
		auto wave_cached = std::uint64_t{0};

		for (auto const& s : wave.samples) {
			earliest_sent = std::min(earliest_sent, s.sent);
			earliest_first = std::min(earliest_first, s.first_token);
			latest_finish = std::max(latest_finish, s.finished);

			auto const ttft_ms = elapsed_ms(s.sent, s.first_token);
			auto const decode_ms = elapsed_ms(s.first_token, s.finished);
			ttfts.push_back(ttft_ms);
			itls.insert(itls.end(), s.itl_ms.begin(), s.itl_ms.end());
			if (s.usage.output_tokens > 1 && decode_ms > 0.0) {
				auto const tpot = decode_ms / static_cast<double>(s.usage.output_tokens - 1);
				tpots.push_back(tpot);
				per_stream_rates.push_back(static_cast<double>(s.usage.output_tokens) / (decode_ms / 1000.0));
			} else if (s.usage.output_tokens > 0 && ttft_ms > 0.0) {
				tpots.push_back(ttft_ms);
			}

			wave_prompt += s.usage.prompt_tokens;
			wave_cached += s.usage.cached_tokens;
			wave_output += s.usage.output_tokens;
			total_usage.prompt_tokens += s.usage.prompt_tokens;
			total_usage.cached_tokens += s.usage.cached_tokens;
			total_usage.output_tokens += s.usage.output_tokens;
			total_usage.reasoning_tokens += s.usage.reasoning_tokens;
		}

		auto const decode_sec = elapsed_seconds(earliest_first, latest_finish);
		auto const total_sec = elapsed_seconds(earliest_sent, latest_finish);
		auto const ttft_sec = elapsed_seconds(earliest_sent, earliest_first);
		run_decode_rates.push_back(decode_sec > 0.0 ? static_cast<double>(wave_output) / decode_sec : 0.0);
		run_total_rates.push_back(total_sec > 0.0 ? static_cast<double>(wave_output) / total_sec : 0.0);
		auto const uncached = wave_prompt > wave_cached ? wave_prompt - wave_cached : std::uint64_t{0};
		run_prefill_rates.push_back(ttft_sec > 0.0 ? static_cast<double>(uncached) / ttft_sec : 0.0);

		if (wave.counter_delta.has_value()) {
			auto const& delta = wave.counter_delta.value();
			if (!summed_counters) {
				summed_counters = delta;
			} else {
				summed_counters->cycles += delta.cycles;
				summed_counters->drafted_tokens += delta.drafted_tokens;
				summed_counters->accepted_tokens += delta.accepted_tokens;
				summed_counters->prefill_chunks += delta.prefill_chunks;
				summed_counters->prefill_tokens += delta.prefill_tokens;
			}
		}
	}

	auto const dec_dist = summarize(run_decode_rates);
	auto const pre_dist = summarize(run_prefill_rates);
	auto const tot_dist = summarize(run_total_rates);
	auto const ps_dist = summarize(per_stream_rates);
	auto const spread = dec_dist.max > 0.0 ? (dec_dist.max - dec_dist.min) / dec_dist.max : 0.0;
	auto const cache_ratio = total_usage.prompt_tokens > 0
	                             ? static_cast<double>(total_usage.cached_tokens) / static_cast<double>(total_usage.prompt_tokens)
	                             : 0.0;
	auto const run_count = waves.size();
	auto const avg_usage = TokenUsage{
	    .prompt_tokens = total_usage.prompt_tokens / run_count,
	    .cached_tokens = total_usage.cached_tokens / run_count,
	    .output_tokens = total_usage.output_tokens / run_count,
	    .reasoning_tokens = total_usage.reasoning_tokens / run_count,
	};

	return CaseRecord{
	    .label = std::move(label),
	    .concurrency = concurrency,
	    .target_prompt_tokens = target_prompt_tokens,
	    .runs = run_count,
	    .usage = avg_usage,
	    .ttft_ms = summarize(ttfts),
	    .itl_ms = summarize(itls),
	    .tpot_ms = summarize(tpots),
	    .prefill_tok_s = pre_dist.mean,
	    .decode_tok_s_aggregate = dec_dist.mean,
	    .decode_tok_s_per_stream = ps_dist.mean,
	    .decode_tok_s_best = dec_dist.max,
	    .decode_tok_s_spread = spread,
	    .total_tok_s = tot_dist.mean,
	    .cache_hit_ratio = cache_ratio,
	    .engine_counters = summed_counters,
	    .repeat_detail = std::nullopt,
	    .outcome = Outcome::Passed,
	};
}

[[nodiscard]] auto run_single_wave_sync(net::Endpoint server, ApiEndpoint api, std::vector<RequestSpec> requests,
                                        std::chrono::milliseconds timeout, StatusProbe probe) -> BenchResult<MeasuredWave> {
	auto waited = ex::wait<BenchError>(measure_wave_sender(server, api, std::move(requests), timeout, probe));
	if (!waited) {
		return fail_bench(BenchFault::Disconnected, "benchmark sender stopped unexpectedly");
	}
	if (!*waited) {
		return std::unexpected(waited->error());
	}
	return std::get<0>(std::move(**waited));
}

[[nodiscard]] auto run_prefill_mode(BenchConfig const& config) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(config.prompt_tokens.size());
	auto nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	for (auto const target_len : config.prompt_tokens) {
		auto waves = std::vector<MeasuredWave>{};
		waves.reserve(config.runs);
		for (auto run_idx = std::size_t{0}; run_idx < config.runs; ++run_idx) {
			++nonce;
			auto prompt = build_sized_prompt(target_len, nonce, "Reply with the single word OK.");
			auto reqs = std::vector<RequestSpec>{RequestSpec{
			    .turns = {MessageTurn{.role = "user", .content = std::move(prompt)}},
			    .constraint = ConstraintKind::None,
			    .max_tokens = config.max_tokens,
			    .temperature = config.temperature,
			    .seed = config.seed,
			    .effort = config.effort,
			    .model = config.model,
			}};
			auto wave = run_single_wave_sync(config.server, config.api, std::move(reqs), config.timeout, config.status_probe);
			if (!wave) {
				return std::unexpected(wave.error());
			}
			waves.push_back(std::move(*wave));
		}
		auto rec = aggregate_waves(std::format("prefill_{}", target_len), 1, target_len, waves);
		if (rec.usage.prompt_tokens > 0 && rec.usage.cached_tokens == rec.usage.prompt_tokens) {
			rec.outcome = Outcome::Failed;
		}
		records.push_back(std::move(rec));
	}
	return records;
}

[[nodiscard]] auto run_prefix_cache_mode(BenchConfig const& config) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(config.turns + 1);
	auto const nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	auto history = std::vector<MessageTurn>{
	    MessageTurn{
	        .role = "system",
	        .content = "You are a senior CUDA/C++26 kernel engineer reviewing a dual-3090 inference codebase. Be concise.",
	    },
	    MessageTurn{
	        .role = "user",
	        .content = build_sized_prompt(config.context_tokens, nonce,
	                                      "Turn 0: Summarize the memory layout of the persistent kernel in two sentences."),
	    },
	};

	for (auto turn = std::size_t{0}; turn <= config.turns; ++turn) {
		if (turn > 0) {
			history.push_back(MessageTurn{
			    .role = "user",
			    .content = std::format(
			        "Turn {}: Focusing on layer {}, explain how the NVLink4 sentinel avoids an extra grid barrier in two sentences.",
			        turn, (turn * 3) % model::layers),
			});
		}
		auto reqs = std::vector<RequestSpec>{RequestSpec{
		    .turns = history,
		    .constraint = ConstraintKind::None,
		    .max_tokens = config.max_tokens,
		    .temperature = config.temperature,
		    .seed = config.seed,
		    .effort = config.effort,
		    .model = config.model,
		}};
		auto wave = run_single_wave_sync(config.server, config.api, std::move(reqs), config.timeout, config.status_probe);
		if (!wave) {
			return std::unexpected(wave.error());
		}
		auto const reply = wave->samples.front().transcript;
		auto const label = turn == 0 ? std::string{"turn_0_cold"} : std::format("turn_{}_warm", turn);
		auto const single = std::array<MeasuredWave, 1>{std::move(*wave)};
		records.push_back(aggregate_waves(label, 1, config.context_tokens, single));
		history.push_back(MessageTurn{.role = "assistant", .content = reply.empty() ? std::string{"Acknowledged."} : reply});
	}
	return records;
}

[[nodiscard]] auto run_decode_mode(BenchConfig const& config) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(config.concurrency.size());
	auto const base_prompt = workload_prompt(config.workload, config.custom_prompt);
	auto const constraint = constraint_of(config.workload);
	auto nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

	for (auto const conc : config.concurrency) {
		auto waves = std::vector<MeasuredWave>{};
		waves.reserve(config.runs);
		for (auto run_idx = std::size_t{0}; run_idx < config.runs; ++run_idx) {
			auto reqs = std::vector<RequestSpec>{};
			reqs.reserve(conc);
			for (auto lane = std::size_t{0}; lane < conc; ++lane) {
				++nonce;
				auto lane_prompt = conc == 1 ? base_prompt
				                             : std::format("[stream {} run {} nonce {:08x}]\n{}", lane, run_idx, nonce & 0xffffffffU,
				                                           base_prompt);
				reqs.push_back(RequestSpec{
				    .turns = {MessageTurn{.role = "user", .content = std::move(lane_prompt)}},
				    .constraint = constraint,
				    .max_tokens = config.max_tokens,
				    .temperature = config.temperature,
				    .seed = config.seed,
				    .effort = config.effort,
				    .model = config.model,
				});
			}
			auto wave = run_single_wave_sync(config.server, config.api, std::move(reqs), config.timeout, config.status_probe);
			if (!wave) {
				return std::unexpected(wave.error());
			}
			waves.push_back(std::move(*wave));
		}
		records.push_back(aggregate_waves(std::format("{}_c{}", spelling(config.workload), conc), conc, 0, waves));
	}
	return records;
}

[[nodiscard]] auto find_first_mismatch_byte(std::string_view a, std::string_view b) -> std::optional<std::size_t> {
	auto const shared = std::min(a.size(), b.size());
	for (auto idx = std::size_t{0}; idx < shared; ++idx) {
		if (a[idx] != b[idx]) {
			return idx;
		}
	}
	if (a.size() != b.size()) {
		return shared;
	}
	return std::nullopt;
}

[[nodiscard]] auto run_repeat_check_mode(BenchConfig const& config) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(config.prompt_tokens.size());
	auto const constraint = constraint_of(config.workload);

	for (auto const target_len : config.prompt_tokens) {
		// Deterministic prompt derived solely from target_len and seed so every repeat sends identical bytes.
		auto const prompt =
		    build_sized_prompt(target_len, static_cast<std::uint64_t>(config.seed) ^ static_cast<std::uint64_t>(target_len),
		                       "List the exact prime numbers between 100 and 150 and explain how each is verified.");
		auto waves = std::vector<MeasuredWave>{};
		waves.reserve(config.repeats);
		auto baseline_text = std::string{};
		auto baseline_tokens = std::uint64_t{0};
		auto detail = RepeatDetail{
		    .repeats = config.repeats,
		    .outcome = Outcome::Passed,
		    .first_mismatch_run = std::nullopt,
		    .first_mismatch_byte = std::nullopt,
		    .baseline_output_tokens = 0,
		    .observed_output_tokens = 0,
		    .baseline_prefix = {},
		    .observed_prefix = {},
		};

		for (auto rep = std::size_t{0}; rep < config.repeats; ++rep) {
			auto reqs = std::vector<RequestSpec>{RequestSpec{
			    .turns = {MessageTurn{.role = "user", .content = prompt}},
			    .constraint = constraint,
			    .max_tokens = config.max_tokens,
			    .temperature = 0.0,
			    .seed = config.seed,
			    .effort = config.effort,
			    .model = config.model,
			}};
			auto wave = run_single_wave_sync(config.server, config.api, std::move(reqs), config.timeout, config.status_probe);
			if (!wave) {
				return std::unexpected(wave.error());
			}
			auto const& sample = wave->samples.front();
			if (rep == 0) {
				baseline_text = sample.transcript;
				baseline_tokens = sample.usage.output_tokens;
				detail.baseline_output_tokens = baseline_tokens;
				detail.observed_output_tokens = baseline_tokens;
			} else if (detail.outcome == Outcome::Passed) {
				auto const mismatch = find_first_mismatch_byte(baseline_text, sample.transcript);
				if (mismatch || sample.usage.output_tokens != baseline_tokens) {
					detail.outcome = Outcome::Failed;
					detail.first_mismatch_run = rep;
					detail.first_mismatch_byte = mismatch.value_or(baseline_text.size());
					detail.observed_output_tokens = sample.usage.output_tokens;
					auto const preview = std::min<std::size_t>(160, baseline_text.size());
					detail.baseline_prefix = baseline_text.substr(0, preview);
					detail.observed_prefix = sample.transcript.substr(0, std::min<std::size_t>(160, sample.transcript.size()));
				}
			}
			waves.push_back(std::move(*wave));
		}

		auto rec = aggregate_waves(std::format("repeat_{}", target_len), 1, target_len, waves);
		rec.outcome = detail.outcome;
		rec.repeat_detail = std::move(detail);
		records.push_back(std::move(rec));
	}
	return records;
}

/**
 * Executes a validated benchmark configuration through an `engine.exec` sender pipeline, returning the complete ledger
 * (whose `outcome` is `Outcome::Failed` if any gate such as `repeat-check` diverged).
 */
export [[nodiscard]] auto run_benchmark(BenchConfig const& config) -> BenchResult<Ledger> {
	auto pipeline = ex::just(config) | ex::let_value([](BenchConfig cfg) {
		                return make_sender<std::vector<CaseRecord>>([run_cfg = std::move(cfg)] {
			                switch (run_cfg.mode) {
			                case Mode::Prefill:
				                return run_prefill_mode(run_cfg);
			                case Mode::PrefixCache:
				                return run_prefix_cache_mode(run_cfg);
			                case Mode::Decode:
				                return run_decode_mode(run_cfg);
			                case Mode::RepeatCheck:
				                return run_repeat_check_mode(run_cfg);
			                }
			                std::unreachable();
		                });
	                }) |
	                ex::then([config](std::vector<CaseRecord> records) {
		                auto const any_failed = std::ranges::any_of(records, [](CaseRecord const& rec) {
			                return rec.outcome == Outcome::Failed;
		                });
		                return Ledger{
		                    .timestamp_utc = utc_timestamp_compact(),
		                    .server_text = format_endpoint(config.server),
		                    .api = config.api,
		                    .mode = config.mode,
		                    .preset = config.preset,
		                    .workload = config.workload,
		                    .model = config.model,
		                    .effort = config.effort,
		                    .temperature = config.mode == Mode::RepeatCheck ? 0.0 : config.temperature,
		                    .seed = config.seed,
		                    .max_tokens = config.max_tokens,
		                    .runs = config.mode == Mode::RepeatCheck ? config.repeats : config.runs,
		                    .timeout = config.timeout,
		                    .outcome = any_failed ? Outcome::Failed : Outcome::Passed,
		                    .records = std::move(records),
		                };
	                });
	auto waited = ex::wait<BenchError>(std::move(pipeline));
	if (!waited) {
		return fail_bench(BenchFault::Disconnected, "benchmark execution stopped");
	}
	if (!*waited) {
		return std::unexpected(waited->error());
	}
	return std::get<0>(std::move(**waited));
}

}
