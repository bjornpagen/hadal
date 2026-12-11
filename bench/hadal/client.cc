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
import :stats;

namespace engine::hadal {

namespace ex = engine::exec;

inline constexpr json::Bounds wire_json_bounds{
    .document_bytes = http::max_event_bytes, .depth = json::request_bounds.depth, .string_bytes = http::max_event_bytes,
    .members = json::request_bounds.members, .number_chars = json::request_bounds.number_chars,
};
static_assert(json::Enforceable<wire_json_bounds>);

using WireReader = json::Reader<wire_json_bounds>;
using WireObject = json::Object<wire_json_bounds>;

// @limitKind provisional: caps non-SSE error response body accumulation in `run_wave`.
inline constexpr std::size_t max_whole_body_bytes = std::size_t{256} << 10U;
inline constexpr std::size_t socket_read_bytes = http::max_stream_buffer_bytes;
// Kept <= 1/4 of `request_bounds.string_bytes` so 1M-token prompts never breach per-string parser limits.
inline constexpr std::size_t max_prompt_part_bytes = json::request_bounds.string_bytes / 4;
static_assert(max_prompt_part_bytes > 0 && max_prompt_part_bytes < json::request_bounds.string_bytes);

export enum class BenchFault : std::uint8_t {
	Network, NoMemory, Disconnected, Timeout, HttpProtocol, JsonDecode, ServerRefused, StreamError,
};

export struct [[nodiscard]] BenchError {
	BenchFault fault;
	std::uint16_t http_status = 0;
	std::optional<net::NetError> net_error = std::nullopt;
	std::string message;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case BenchFault::Network: return net_error ? net_error->retry() : core::Retry::Transient;
		case BenchFault::NoMemory:
		case BenchFault::Disconnected:
		case BenchFault::Timeout: return core::Retry::Transient;
		case BenchFault::ServerRefused:
			return http_status == std::to_underlying(http::StatusCode::TooManyRequests) ||
			               http_status == std::to_underlying(http::StatusCode::ServiceUnavailable)
			           ? core::Retry::Transient
			           : core::Retry::Permanent;
		case BenchFault::HttpProtocol:
		case BenchFault::JsonDecode:
		case BenchFault::StreamError: return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] auto operator==(BenchError const&) const -> bool = default;
};
static_assert(core::Classified<BenchError>);

export template<class T>
using BenchResult = core::Result<T, BenchError>;

[[nodiscard]] auto fail_bench(BenchFault fault, std::string message) -> std::unexpected<BenchError> {
	return std::unexpected(BenchError{.fault = fault, .message = std::move(message)});
}
[[nodiscard]] auto fail_net(net::NetError err) -> std::unexpected<BenchError> {
	return std::unexpected(BenchError{.fault = BenchFault::Network, .net_error = err, .message = net::describe(err)});
}
[[nodiscard]] auto from_http_error(http::ClientError err) -> std::unexpected<BenchError> {
	auto const fault = [&] {
		switch (err.fault) {
		case http::ClientFault::Network: return BenchFault::Network;
		case http::ClientFault::Disconnected: return BenchFault::Disconnected;
		case http::ClientFault::Timeout: return BenchFault::Timeout;
		case http::ClientFault::Protocol:
		case http::ClientFault::BodyTooLarge: return BenchFault::HttpProtocol;
		case http::ClientFault::UnexpectedStatus: return BenchFault::ServerRefused;
		}
		std::unreachable();
	}();
	return std::unexpected(BenchError{.fault = fault, .http_status = err.http_status, .net_error = err.net_error,
	                                  .message = std::move(err.detail)});
}

struct MessageTurn { std::string role; std::string content; };
enum class ConstraintKind : std::uint8_t { None, JsonSchema, ForcedTool };

struct RequestSpec {
	std::vector<MessageTurn> turns;
	ConstraintKind constraint;
	std::uint32_t max_tokens;
	double temperature;
	std::int64_t seed;
	EffortKind effort;
	std::string model;
};

[[nodiscard]] auto make_request(BenchConfig const& c, std::vector<MessageTurn> turns, ConstraintKind constraint) -> RequestSpec {
	return {.turns = std::move(turns), .constraint = constraint, .max_tokens = c.max_tokens, .temperature = c.temperature,
	        .seed = c.seed, .effort = c.effort, .model = c.model};
}

/** Deterministic UTF-8 prompt sized to ~3.6 bytes/token; stamped with `nonce` to defeat prefix cache on cold prefill. */
[[nodiscard]] auto build_sized_prompt(std::size_t target_tokens, std::uint64_t nonce, std::string_view task_footer) -> std::string {
	core::invariant(target_tokens > 0 && target_tokens <= model::max_positions);
	// 3.6 bytes/token keeps 1,048,576-token prompts comfortably below `json::request_bounds.document_bytes`.
	auto const target_bytes = (target_tokens * 18) / 5;
	auto text = std::string{};
	text.reserve(target_bytes + task_footer.size() + 128);
	text += std::format("Session nonce {:016x} for Qwen4-35B-A3B benchmark.\n", nonce);
	for (auto block = std::size_t{0}; text.size() + task_footer.size() < target_bytes; ++block) {
		text += std::format("Block {:06}: In a dual-3090 NVLink4 tensor-parallel persistent kernel, layer {} routes eight experts "
		                    "across 256 hidden columns with XOR-swizzled shared memory and FP32 accumulation.\n",
		                    block, block % model::layers);
	}
	if (text.size() > target_bytes && target_bytes > task_footer.size() + 32) { text.resize(target_bytes - task_footer.size()); }
	return text + '\n' + std::string{task_footer};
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

[[nodiscard]] constexpr auto constraint_of(WorkloadKind w) -> ConstraintKind {
	if (w == WorkloadKind::GrammarJson) { return ConstraintKind::JsonSchema; }
	if (w == WorkloadKind::GrammarTool) { return ConstraintKind::ForcedTool; }
	return ConstraintKind::None;
}

template<json::Sink O>
auto put_chunked_text_content(json::Members<O>& msg, std::string_view text, std::string_view part_type) -> void {
	if (text.size() <= max_prompt_part_bytes) { msg.string("content", text); return; }
	msg.array("content", [text, part_type](json::Elements<O>& parts) {
		for (auto offset = std::size_t{0}; offset < text.size(); offset += max_prompt_part_bytes) {
			auto const piece = text.substr(offset, std::min(max_prompt_part_bytes, text.size() - offset));
			parts.object([piece, part_type](json::Members<O>& p) { p.string("type", part_type); p.string("text", piece); });
		}
	});
}

template<json::Sink O>
auto put_str_array(json::Members<O>& obj, std::string_view key, std::initializer_list<std::string_view> items) -> void {
	obj.array(key, [items](json::Elements<O>& out) { for (auto const item : items) { out.string(item); } });
}
template<json::Sink O, class Fill>
auto put_schema_obj(json::Members<O>& s, std::initializer_list<std::string_view> req, Fill const& fill) -> void {
	s.string("type", "object"); s.boolean("additionalProperties", false); put_str_array(s, "required", req); s.object("properties", fill);
}
template<json::Sink O>
auto put_prop(json::Members<O>& p, std::string_view key, std::string_view type) -> void {
	p.object(key, [type](json::Members<O>& f) { f.string("type", type); });
}
template<json::Sink O>
auto put_enum_prop(json::Members<O>& p, std::string_view key, std::initializer_list<std::string_view> vals) -> void {
	p.object(key, [vals](json::Members<O>& f) { f.string("type", "string"); put_str_array(f, "enum", vals); });
}

template<json::Sink O>
auto put_json_schema_format(json::Members<O>& obj) -> void {
	obj.string("name", "kernel_execution_plan"); obj.boolean("strict", true);
	obj.object("schema", [](json::Members<O>& s) {
		put_schema_obj(s, {"architecture", "precision_tier", "cta_count", "stages"}, [](json::Members<O>& props) {
			put_prop(props, "architecture", "string");
			put_enum_prop(props, "precision_tier", {"tier_a_nvfp4", "tier_b_fp8"});
			put_prop(props, "cta_count", "integer");
			props.object("stages", [](json::Members<O>& f) {
				f.string("type", "array");
				f.object("items", [](json::Members<O>& item) {
					put_schema_obj(item, {"name", "nvlink_sync"}, [](json::Members<O>& ip) {
						put_prop(ip, "name", "string"); put_prop(ip, "nvlink_sync", "boolean");
					});
				});
			});
		});
	});
}

template<json::Sink O>
auto put_tool_fn_fields(json::Members<O>& obj) -> void {
	obj.string("name", "edit_kernel_schedule");
	obj.string("description", "Configure persistent dual-3090 kernel schedule parameters.");
	obj.boolean("strict", true);
	obj.object("parameters", [](json::Members<O>& s) {
		put_schema_obj(s, {"cta_count", "threads_per_cta", "weight_tier", "kv_format"}, [](json::Members<O>& props) {
			put_prop(props, "cta_count", "integer"); put_prop(props, "threads_per_cta", "integer");
			put_enum_prop(props, "weight_tier", {"nvfp4", "fp8"}); put_enum_prop(props, "kv_format", {"bf16", "fp8_e4m3"});
		});
	});
}

[[nodiscard]] auto encode_request_body(ApiEndpoint api, RequestSpec const& spec) -> std::string {
	return json::encode([api, &spec](auto& out) {
		json::write_object(out, [api, &spec]<class O>(json::Members<O>& body) {
			auto const chat = api == ApiEndpoint::ChatCompletions;
			body.string("model", spec.model);
			body.array(chat ? "messages" : "input", [chat, &spec](json::Elements<O>& items) {
				for (auto const& turn : spec.turns) {
					items.object([chat, &turn](json::Members<O>& item) {
						if (!chat) { item.string("type", "message"); }
						item.string("role", turn.role);
						auto const pt = chat ? std::string_view{"text"}
						                     : (turn.role == "assistant" ? std::string_view{"output_text"} : std::string_view{"input_text"});
						put_chunked_text_content(item, turn.content, pt);
					});
				}
			});
			body.boolean("stream", true);
			body.real("temperature", spec.temperature);
			if (chat) {
				body.object("stream_options", [](json::Members<O>& opts) { opts.boolean("include_usage", true); });
				body.integer("seed", spec.seed);
				body.integer("max_completion_tokens", spec.max_tokens);
				body.string("reasoning_effort", spelling(spec.effort, api));
			} else {
				body.boolean("store", false);
				body.integer("max_output_tokens", spec.max_tokens);
				body.object("reasoning", [api, &spec](json::Members<O>& r) { r.string("effort", spelling(spec.effort, api)); });
			}
			if (spec.constraint == ConstraintKind::JsonSchema) {
				auto const put_fmt = [](json::Members<O>& f) { f.string("type", "json_schema"); put_json_schema_format(f); };
				if (chat) {
					body.object("response_format", [](json::Members<O>& rf) {
						rf.string("type", "json_schema"); rf.object("json_schema", [](json::Members<O>& js) { put_json_schema_format(js); });
					});
				} else {
					body.object("text", [&](json::Members<O>& t) { t.object("format", put_fmt); });
				}
			} else if (spec.constraint == ConstraintKind::ForcedTool) {
				auto const put_fn_or_flat = [chat](json::Members<O>& obj, auto const& fill) {
					obj.string("type", "function");
					if (chat) { obj.object("function", fill); } else { fill(obj); }
				};
				body.array("tools", [&](json::Elements<O>& tools) {
					tools.object([&](json::Members<O>& tool) { put_fn_or_flat(tool, [](json::Members<O>& f) { put_tool_fn_fields(f); }); });
				});
				body.object("tool_choice", [&](json::Members<O>& choice) {
					put_fn_or_flat(choice, [](json::Members<O>& f) { f.string("name", "edit_kernel_schedule"); });
				});
			}
		});
	});
}

[[nodiscard]] auto build_http_post(net::Endpoint server, ApiEndpoint api, RequestSpec const& spec) -> std::string {
	auto req = http::ClientRequest::post_json(std::string{api_path(api)}, encode_request_body(api, spec));
	req.host = http::format_endpoint(server);
	return http::format_http_request(req);
}

[[nodiscard]] auto read_root_object(WireReader& reader, std::string_view text, std::string_view ctx) -> BenchResult<WireObject> {
	auto root = reader.read_copy(text);
	auto obj = root ? root->as_object() : std::unexpected(root.error());
	if (!obj) { return fail_bench(BenchFault::JsonDecode, std::format("invalid JSON object in {}", ctx)); }
	return std::move(*obj);
}

[[nodiscard]] auto read_uint64_at(WireObject& obj, std::initializer_list<json::Step> path, std::string_view label)
    -> BenchResult<std::optional<std::uint64_t>> {
	auto const num = json::integer_at(obj, path);
	if (!num) { return fail_bench(BenchFault::JsonDecode, std::format("expected integer for '{}'", label)); }
	if (!*num) { return std::nullopt; }
	auto const narrowed = core::try_narrow<std::uint64_t>(**num);
	if (!narrowed) { return fail_bench(BenchFault::JsonDecode, std::format("negative integer for '{}'", label)); }
	return *narrowed;
}

[[nodiscard]] auto read_string_at(WireObject& obj, std::initializer_list<json::Step> path, std::string_view label)
    -> BenchResult<std::optional<std::string>> {
	auto str = json::string_at(obj, path);
	if (!str) { return fail_bench(BenchFault::JsonDecode, std::format("expected string for '{}'", label)); }
	return std::move(*str);
}

struct UsageKeys { std::string_view in, out, in_det, out_det; };
constexpr auto chat_usage_keys = UsageKeys{.in = "prompt_tokens", .out = "completion_tokens",
                                           .in_det = "prompt_tokens_details", .out_det = "completion_tokens_details"};
constexpr auto resp_usage_keys = UsageKeys{.in = "input_tokens", .out = "output_tokens",
                                           .in_det = "input_tokens_details", .out_det = "output_tokens_details"};

[[nodiscard]] auto absorb_usage(WireObject& owner, std::initializer_list<json::Step> path, ApiEndpoint api, TokenUsage& dst)
    -> BenchResult<void> {
	auto usage_opt = json::object_at(owner, path);
	if (!usage_opt) { return fail_bench(BenchFault::JsonDecode, "malformed usage object"); }
	if (!*usage_opt) { return {}; }
	auto& u = **usage_opt;
	auto const& k = api == ApiEndpoint::ChatCompletions ? chat_usage_keys : resp_usage_keys;
	auto const prompt = read_uint64_at(u, {k.in}, k.in);
	auto const output = read_uint64_at(u, {k.out}, k.out);
	auto const cached = read_uint64_at(u, {k.in_det, "cached_tokens"}, "cached_tokens");
	auto const reasoning = read_uint64_at(u, {k.out_det, "reasoning_tokens"}, "reasoning_tokens");
	if (!prompt || !output || !cached || !reasoning) { return fail_bench(BenchFault::JsonDecode, "malformed token counts in usage object"); }
	dst = {.prompt_tokens = prompt->value_or(0), .cached_tokens = cached->value_or(0),
	       .output_tokens = output->value_or(0), .reasoning_tokens = reasoning->value_or(0)};
	return {};
}

struct StreamAccumulator {
	enum class Terminal : std::uint8_t { Open, Closed };
	std::optional<net::Deadline> first_token;
	std::optional<net::Deadline> last_delta;
	std::optional<net::Deadline> finished;
	std::vector<double> itl_ms;
	TokenUsage usage;
	std::string finish_reason;
	std::string transcript;
	std::uint64_t delta_events = 0;
	Terminal terminal = Terminal::Open;

	auto record_output_tick(net::Deadline now) -> void {
		if (!first_token) { first_token = now; }
		else if (last_delta) { itl_ms.push_back(elapsed_ms(*last_delta, now)); }
		last_delta = now;
		++delta_events;
	}
};

[[nodiscard]] auto absorb_chat_event(WireReader& reader, std::string_view data, net::Deadline now, StreamAccumulator& acc)
    -> BenchResult<void> {
	if (data == json::chat_stream_done) {
		acc.terminal = StreamAccumulator::Terminal::Closed;
		if (!acc.finished) { acc.finished = now; }
		return {};
	}
	auto obj_res = read_root_object(reader, data, "chat.completion.chunk");
	if (!obj_res) { return std::unexpected(obj_res.error()); }
	auto& obj = *obj_res;

	auto const err_kind = json::kind_at(obj, {"error"});
	if (!err_kind) { return fail_bench(BenchFault::JsonDecode, "failed scanning error field in chat SSE"); }
	if (*err_kind == json::Kind::Object) {
		auto msg = json::string_at(obj, {"error", "message"});
		return fail_bench(BenchFault::StreamError, msg && *msg ? std::move(**msg) : std::string{"stream error"});
	}
	if (auto const ok = absorb_usage(obj, {"usage"}, ApiEndpoint::ChatCompletions, acc.usage); !ok) { return ok; }

	auto choice_opt = json::object_at(obj, {"choices", std::size_t{0}});
	if (!choice_opt) { return fail_bench(BenchFault::JsonDecode, "malformed choices array in chat SSE"); }
	if (!*choice_opt) { return {}; }
	auto& choice = **choice_opt;
	auto const fr = read_string_at(choice, {"finish_reason"}, "finish_reason");
	if (!fr) { return std::unexpected(fr.error()); }
	if (*fr) { acc.finish_reason = **fr; acc.finished = now; }

	auto delta_opt = json::object_at(choice, {"delta"});
	if (!delta_opt) { return fail_bench(BenchFault::JsonDecode, "malformed delta in choices[0]"); }
	if (!*delta_opt) { return {}; }
	auto& delta = **delta_opt;
	auto emitted = std::size_t{0};
	auto const add_text = [&](std::string_view s) { if (!s.empty()) { acc.transcript += s; emitted += s.size(); } };
	for (auto const field : std::array<std::string_view, 2>{"reasoning_content", "content"}) {
		auto const text = read_string_at(delta, {field}, field);
		if (!text) { return std::unexpected(text.error()); }
		if (*text) { add_text(**text); }
	}
	auto calls = json::array_at(delta, {"tool_calls"});
	if (!calls) { return fail_bench(BenchFault::JsonDecode, "malformed tool_calls in delta"); }
	if (*calls) {
		auto& arr = **calls;
		for (;;) {
			auto elem = arr.next();
			if (!elem) { return fail_bench(BenchFault::JsonDecode, "malformed tool_calls element"); }
			if (!*elem) { break; }
			auto item = elem->value().as_object();
			auto fn = item ? json::object_at(*item, {"function"}) : core::Result<std::optional<WireObject>, json::ReadError>{std::nullopt};
			if (!fn || !*fn) { continue; }
			auto& fn_obj = **fn;
			if (auto const name = json::string_at(fn_obj, {"name"}); name && *name && !(*name)->empty()) {
				acc.transcript += std::format("<tool:{}>", **name); emitted += (*name)->size();
			}
			if (auto const args = json::string_at(fn_obj, {"arguments"}); args && *args) { add_text(**args); }
		}
	}
	if (emitted > 0) { acc.record_output_tick(now); }
	return {};
}

[[nodiscard]] auto absorb_responses_event(WireReader& reader, std::string_view data, net::Deadline now, StreamAccumulator& acc)
    -> BenchResult<void> {
	auto obj_res = read_root_object(reader, data, "Responses SSE event");
	if (!obj_res) { return std::unexpected(obj_res.error()); }
	auto& obj = *obj_res;
	auto const type = read_string_at(obj, {"type"}, "type");
	if (!type || !*type) { return fail_bench(BenchFault::JsonDecode, "Responses SSE event missing 'type'"); }
	auto const& ev = **type;
	if (ev == "response.output_text.delta" || ev == "response.reasoning_text.delta" ||
	    ev == "response.function_call_arguments.delta" || ev == "response.custom_tool_call_input.delta") {
		auto const delta = read_string_at(obj, {"delta"}, "delta");
		if (!delta) { return std::unexpected(delta.error()); }
		if (*delta && !(*delta)->empty()) { acc.transcript += **delta; acc.record_output_tick(now); }
		return {};
	}
	if (ev == "response.completed" || ev == "response.incomplete") {
		acc.finish_reason = ev == "response.completed" ? "completed" : "incomplete";
		acc.finished = now;
		acc.terminal = StreamAccumulator::Terminal::Closed;
		auto resp = json::object_at(obj, {"response"});
		if (!resp || !*resp) { return fail_bench(BenchFault::JsonDecode, "terminal Responses event missing 'response' object"); }
		return absorb_usage(**resp, {"usage"}, ApiEndpoint::Responses, acc.usage);
	}
	if (ev == "response.failed") { return fail_bench(BenchFault::StreamError, "server emitted response.failed"); }
	if (ev == "error") {
		auto msg = json::string_at(obj, {"message"});
		return fail_bench(BenchFault::StreamError, msg && *msg ? std::move(**msg) : std::string{"Responses error event"});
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
	std::size_t sent_bytes = 0;
	http::HttpResponseParser http_parser;
	http::SseDecoder sse;
	std::string error_body;
	StreamAccumulator acc;
	net::Deadline quiet_by;
};

constexpr std::uint8_t conn_gen_bits = 40;
using ConnTable = handle::Table<ActiveConn, ConnHandle, max_concurrency, conn_gen_bits>;
static_assert(std::bit_width(max_concurrency - 1) + conn_gen_bits < 63);

enum class ByteProgress : std::uint8_t { None, Moved };

[[nodiscard]] auto push_request_bytes(ActiveConn& conn) -> BenchResult<ByteProgress> {
	auto moved = ByteProgress::None;
	while (conn.sent_bytes < conn.request.size()) {
		auto const sent = conn.socket.send(std::string_view{conn.request}.substr(conn.sent_bytes));
		if (auto const xfer = core::alternative<net::Transferred>(sent)) { conn.sent_bytes += xfer->count; moved = ByteProgress::Moved; continue; }
		if (std::holds_alternative<net::WouldBlock>(sent)) { break; }
		return fail_bench(BenchFault::Disconnected, "connection closed while sending request");
	}
	return moved;
}

/** Runs one concurrent wave of `requests.size()` HTTP/SSE streams on a single owner-driven `net::Poller`. */
[[nodiscard]] auto run_wave(net::Endpoint server, ApiEndpoint api, std::span<RequestSpec const> requests,
                            std::chrono::milliseconds timeout) -> BenchResult<std::vector<StreamSample>> {
	core::invariant(!requests.empty() && requests.size() <= max_concurrency);
	auto poller = net::Poller::open();
	if (!poller) { return fail_net(poller.error()); }
	auto reader = WireReader::make();
	if (!reader) { return fail_bench(BenchFault::NoMemory, "failed to allocate JSON wire reader"); }
	auto table = std::make_unique<ConnTable>();
	auto recv_buf = std::make_unique<std::array<char, socket_read_bytes>>();
	auto handles = std::vector<ConnHandle>{};
	handles.reserve(requests.size());

	for (auto const [idx, spec] : std::views::enumerate(requests)) {
		auto sock = net::Socket::connect(server);
		if (!sock) { return fail_net(sock.error()); }
		auto const handle = table->insert(ActiveConn{
		    .lane = core::narrow<std::size_t>(idx), .socket = std::move(*sock), .request = build_http_post(server, api, spec),
		    .http_parser = {}, .sse = {}, .error_body = {}, .acc = {}, .quiet_by = net::Clock::now() + timeout,
		});
		core::invariant(handle.has_value());
		handles.push_back(handle.value());
	}

	auto const wave_sent = net::Clock::now();
	auto samples = std::vector<std::optional<StreamSample>>(requests.size());
	auto completed = std::size_t{0};

	auto const drain_one = [&](ConnHandle handle, net::Deadline now) -> BenchResult<void> {
		if (!table->try_get(handle)) { return {}; }
		for (;;) {
			auto& conn = table->get(handle);
			auto const pushed = push_request_bytes(conn);
			if (!pushed) { return std::unexpected(pushed.error()); }
			auto const recv = conn.socket.receive(*recv_buf);
			auto moved = *pushed;
			auto extent = http::BodyExtent::Open;
			auto piece = std::string{};
			if (auto const xfer = core::alternative<net::Transferred>(recv)) {
				moved = ByteProgress::Moved;
				auto fed = conn.http_parser.feed(std::string_view{recv_buf->data(), xfer->count});
				if (!fed) { return from_http_error(fed.error()); }
				piece = std::move(fed->body);
				extent = fed->extent;
			} else if (std::holds_alternative<net::EndOfStream>(recv)) {
				auto const eof = conn.http_parser.on_eof();
				if (!eof) { return from_http_error(eof.error()); }
				extent = *eof;
			} else if (std::holds_alternative<net::Broken>(recv)) {
				return fail_bench(BenchFault::Disconnected, "connection reset while reading SSE stream");
			}
			if (moved == ByteProgress::Moved) { conn.quiet_by = now + timeout; }

			if (auto const head_opt = conn.http_parser.head()) {
				auto const& head = *head_opt;
				if (head.status != std::to_underlying(http::StatusCode::Ok)) {
					if (conn.error_body.size() + piece.size() > max_whole_body_bytes) {
						return fail_bench(BenchFault::HttpProtocol, "error response body exceeded bound");
					}
					conn.error_body.append(piece);
					if (extent == http::BodyExtent::Complete) {
						return std::unexpected(BenchError{.fault = BenchFault::ServerRefused, .http_status = head.status,
						                                  .message = std::format("HTTP {} from {}: {}", head.status, api_path(api), conn.error_body)});
					}
				} else {
					if (!head.is_sse()) { return fail_bench(BenchFault::HttpProtocol, "expected text/event-stream response from streaming request"); }
					if (!piece.empty()) {
						auto events = conn.sse.feed(piece);
						if (!events) { return from_http_error(events.error()); }
						for (auto const& ev : *events) {
							auto const absorbed = api == ApiEndpoint::ChatCompletions
							                          ? absorb_chat_event(*reader, ev.data, now, conn.acc)
							                          : absorb_responses_event(*reader, ev.data, now, conn.acc);
							if (!absorbed) { return absorbed; }
						}
					}
					if (extent == http::BodyExtent::Complete) {
						if (conn.acc.terminal != StreamAccumulator::Terminal::Closed) {
							return fail_bench(BenchFault::HttpProtocol, "SSE stream ended without terminal event");
						}
						auto const finish_at = conn.acc.finished.value_or(now);
						if (conn.acc.usage.output_tokens == 0 && conn.acc.delta_events > 0) { conn.acc.usage.output_tokens = conn.acc.delta_events; }
						samples[conn.lane] = StreamSample{
						    .lane = conn.lane, .sent = wave_sent, .first_token = conn.acc.first_token.value_or(finish_at),
						    .finished = finish_at, .itl_ms = std::move(conn.acc.itl_ms), .usage = conn.acc.usage,
						    .finish_reason = std::move(conn.acc.finish_reason), .transcript = std::move(conn.acc.transcript),
						};
						table->release(handle);
						++completed;
						return {};
					}
				}
			}
			if (std::holds_alternative<net::WouldBlock>(recv)) {
				auto const interest = conn.sent_bytes < conn.request.size() ? net::Interest::ReadWrite : net::Interest::Read;
				if (auto const w = poller->watch(conn.socket, handle.bits, interest); !w) { return fail_net(w.error()); }
				return {};
			}
		}
	};

	for (auto const handle : handles) {
		if (auto const drained = drain_one(handle, wave_sent); !drained) { return std::unexpected(drained.error()); }
	}
	while (completed < requests.size()) {
		auto nearest = std::optional<net::Deadline>{};
		for (auto const h : table->handles()) {
			auto const d = table->get(h).quiet_by;
			if (!nearest || d < *nearest) { nearest = d; }
		}
		auto const facts = poller->wait_until(nearest);
		if (!facts) { return fail_net(facts.error()); }
		auto const now = net::Clock::now();
		for (auto const& fact : facts->view()) {
			if (auto const ready = core::alternative<net::Ready>(fact)) {
				if (auto const drained = drain_one(ConnHandle{.bits = ready->token}, now); !drained) { return std::unexpected(drained.error()); }
			}
		}
		for (auto const h : table->handles()) {
			if (table->get(h).quiet_by <= now) {
				return fail_bench(BenchFault::Timeout, std::format("stream lane {} timed out after {} ms without activity",
				                                                   table->get(h).lane, timeout.count()));
			}
		}
	}

	auto out = std::vector<StreamSample>{};
	out.reserve(samples.size());
	for (auto& s : samples) { core::invariant(s.has_value()); out.push_back(std::move(s).value()); }
	return out;
}

/** Reads engine counters from `GET /status` if available; returns `nullopt` when absent or unreported. */
[[nodiscard]] auto read_status_counters(net::Endpoint server, std::chrono::milliseconds timeout, StatusProbe probe)
    -> BenchResult<std::optional<EngineCounters>> {
	if (probe == StatusProbe::Disabled) { return std::nullopt; }
	auto const resp = http::send_request(server, http::ClientRequest::get("/status"), timeout);
	if (!resp) { return from_http_error(resp.error()); }
	if (resp->head.status != std::to_underlying(http::StatusCode::Ok)) { return std::nullopt; }
	auto reader = WireReader::make();
	if (!reader) { return fail_bench(BenchFault::NoMemory, "failed allocating JSON reader for /status"); }
	auto obj = read_root_object(*reader, resp->body, "/status");
	auto cnt_opt = obj ? json::object_at(*obj, {"engine", "counters"})
	                   : core::Result<std::optional<WireObject>, json::ReadError>{std::nullopt};
	if (!cnt_opt || !*cnt_opt) { return std::nullopt; }
	auto& cnt = **cnt_opt;
	constexpr auto keys = std::array<std::string_view, 5>{"cycles", "drafted_tokens", "accepted_tokens", "prefill_chunks", "prefill_tokens"};
	auto vals = std::array<std::uint64_t, 5>{};
	for (auto const [i, key] : std::views::enumerate(keys)) {
		auto const v = read_uint64_at(cnt, {key}, key);
		if (!v) { return std::nullopt; }
		vals[core::narrow<std::size_t>(i)] = v->value_or(0);
	}
	return EngineCounters{.cycles = vals[0], .drafted_tokens = vals[1], .accepted_tokens = vals[2],
	                      .prefill_chunks = vals[3], .prefill_tokens = vals[4]};
}

struct MeasuredWave {
	std::vector<StreamSample> samples;
	std::optional<EngineCounters> counter_delta;
};

template<class T, class Sndr>
[[nodiscard]] auto await_bench(Sndr&& sndr, std::string_view stopped_msg) -> BenchResult<T> {
	auto waited = ex::wait<BenchError>(std::forward<Sndr>(sndr));
	if (!waited) { return fail_bench(BenchFault::Disconnected, std::string{stopped_msg}); }
	if (!*waited) { return std::unexpected(waited->error()); }
	return std::get<0>(std::move(**waited));
}

[[nodiscard]] auto run_single_wave_sync(net::Endpoint server, ApiEndpoint api, std::vector<RequestSpec> requests,
                                        std::chrono::milliseconds timeout, StatusProbe probe) -> BenchResult<MeasuredWave> {
	auto pipeline =
	    ex::from_result<std::optional<EngineCounters>, BenchError>([=] { return read_status_counters(server, timeout, probe); }) |
	    ex::let_value([server, api, reqs = std::move(requests), timeout, probe](std::optional<EngineCounters> before) mutable {
		    return ex::from_result<std::vector<StreamSample>, BenchError>(
		               [server, api, post_reqs = std::move(reqs), timeout] { return run_wave(server, api, post_reqs, timeout); }) |
		           ex::let_value([server, timeout, probe, before](std::vector<StreamSample> samples) {
			           return ex::from_result<std::optional<EngineCounters>, BenchError>([=] { return read_status_counters(server, timeout, probe); }) |
			                  ex::then([before, collected = std::move(samples)](std::optional<EngineCounters> after) mutable {
				                  return MeasuredWave{.samples = std::move(collected), .counter_delta = EngineCounters::delta(before, after)};
			                  });
		           });
	    });
	return await_bench<MeasuredWave>(std::move(pipeline), "benchmark sender stopped unexpectedly");
}

template<class MakeReqs>
[[nodiscard]] auto collect_waves(BenchConfig const& cfg, std::size_t count, MakeReqs make_reqs) -> BenchResult<std::vector<MeasuredWave>> {
	auto waves = std::vector<MeasuredWave>{};
	waves.reserve(count);
	for (auto idx = std::size_t{0}; idx < count; ++idx) {
		auto wave = run_single_wave_sync(cfg.server, cfg.api, make_reqs(idx), cfg.timeout, cfg.status_probe);
		if (!wave) { return std::unexpected(wave.error()); }
		waves.push_back(std::move(*wave));
	}
	return waves;
}

[[nodiscard]] auto aggregate_waves(std::string label, std::size_t concurrency, std::size_t target_prompt_tokens,
                                   std::span<MeasuredWave const> waves) -> CaseRecord {
	core::invariant(!waves.empty());
	auto ttfts = std::vector<double>{}, itls = std::vector<double>{}, tpots = std::vector<double>{};
	auto dec_rates = std::vector<double>{}, pre_rates = std::vector<double>{}, tot_rates = std::vector<double>{}, ps_rates = std::vector<double>{};
	auto total_usage = TokenUsage{};
	auto summed = std::optional<EngineCounters>{};

	for (auto const& wave : waves) {
		core::invariant(!wave.samples.empty());
		auto t_sent = wave.samples.front().sent, t_first = wave.samples.front().first_token, t_end = wave.samples.front().finished;
		auto wu = TokenUsage{};
		for (auto const& s : wave.samples) {
			t_sent = std::min(t_sent, s.sent); t_first = std::min(t_first, s.first_token); t_end = std::max(t_end, s.finished);
			auto const ttft_ms = elapsed_ms(s.sent, s.first_token), decode_ms = elapsed_ms(s.first_token, s.finished);
			ttfts.push_back(ttft_ms);
			itls.insert(itls.end(), s.itl_ms.begin(), s.itl_ms.end());
			if (s.usage.output_tokens > 1 && decode_ms > 0.0) {
				tpots.push_back(decode_ms / static_cast<double>(s.usage.output_tokens - 1));
				ps_rates.push_back(static_cast<double>(s.usage.output_tokens) / (decode_ms / 1000.0));
			} else if (s.usage.output_tokens > 0 && ttft_ms > 0.0) { tpots.push_back(ttft_ms); }
			wu += s.usage;
		}
		total_usage += wu;
		auto const rate = [](std::uint64_t n, double sec) { return sec > 0.0 ? static_cast<double>(n) / sec : 0.0; };
		dec_rates.push_back(rate(wu.output_tokens, elapsed_seconds(t_first, t_end)));
		tot_rates.push_back(rate(wu.output_tokens, elapsed_seconds(t_sent, t_end)));
		pre_rates.push_back(rate(wu.prompt_tokens > wu.cached_tokens ? wu.prompt_tokens - wu.cached_tokens : 0, elapsed_seconds(t_sent, t_first)));
		if (wave.counter_delta.has_value()) {
			auto const& d = wave.counter_delta.value();
			if (!summed) { summed = d; } else { summed.value() += d; }
		}
	}

	auto const dec = summarize(dec_rates);
	return CaseRecord{
	    .label = std::move(label), .concurrency = concurrency, .target_prompt_tokens = target_prompt_tokens, .runs = waves.size(),
	    .usage = total_usage.averaged(waves.size()), .ttft_ms = summarize(ttfts), .itl_ms = summarize(itls), .tpot_ms = summarize(tpots),
	    .prefill_tok_s = summarize(pre_rates).mean, .decode_tok_s_aggregate = dec.mean, .decode_tok_s_per_stream = summarize(ps_rates).mean,
	    .decode_tok_s_best = dec.max, .decode_tok_s_spread = dec.max > 0.0 ? (dec.max - dec.min) / dec.max : 0.0,
	    .total_tok_s = summarize(tot_rates).mean,
	    .cache_hit_ratio = total_usage.prompt_tokens > 0
	                           ? static_cast<double>(total_usage.cached_tokens) / static_cast<double>(total_usage.prompt_tokens)
	                           : 0.0,
	    .engine_counters = summed, .repeat_detail = std::nullopt, .outcome = Outcome::Passed,
	};
}

[[nodiscard]] auto run_prefill_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.prompt_tokens.size());
	auto nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	for (auto const len : cfg.prompt_tokens) {
		auto waves = collect_waves(cfg, cfg.runs, [&](std::size_t) {
			return std::vector<RequestSpec>{make_request(
			    cfg, {{.role = "user", .content = build_sized_prompt(len, ++nonce, "Reply with the single word OK.")}}, ConstraintKind::None)};
		});
		if (!waves) { return std::unexpected(waves.error()); }
		auto rec = aggregate_waves(std::format("prefill_{}", len), 1, len, *waves);
		if (rec.usage.prompt_tokens > 0 && rec.usage.cached_tokens == rec.usage.prompt_tokens) { rec.outcome = Outcome::Failed; }
		records.push_back(std::move(rec));
	}
	return records;
}

[[nodiscard]] auto run_prefix_cache_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.turns + 1);
	auto const nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	auto history = std::vector<MessageTurn>{
	    {.role = "system", .content = "You are a senior CUDA/C++26 kernel engineer reviewing a dual-3090 inference codebase. Be concise."},
	    {.role = "user", .content = build_sized_prompt(cfg.context_tokens, nonce,
	                                                   "Turn 0: Summarize the memory layout of the persistent kernel in two sentences.")},
	};
	for (auto turn = std::size_t{0}; turn <= cfg.turns; ++turn) {
		if (turn > 0) {
			history.push_back({.role = "user",
			                   .content = std::format(
			                       "Turn {}: Focusing on layer {}, explain how the NVLink4 sentinel avoids an extra grid barrier in two sentences.",
			                       turn, (turn * 3) % model::layers)});
		}
		auto wave = run_single_wave_sync(cfg.server, cfg.api, {make_request(cfg, history, ConstraintKind::None)}, cfg.timeout, cfg.status_probe);
		if (!wave) { return std::unexpected(wave.error()); }
		auto const reply = wave->samples.front().transcript;
		auto const single = std::array<MeasuredWave, 1>{std::move(*wave)};
		records.push_back(aggregate_waves(turn == 0 ? std::string{"turn_0_cold"} : std::format("turn_{}_warm", turn), 1, cfg.context_tokens, single));
		history.push_back({.role = "assistant", .content = reply.empty() ? std::string{"Acknowledged."} : reply});
	}
	return records;
}

[[nodiscard]] auto run_decode_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.concurrency.size());
	auto const base_prompt = workload_prompt(cfg.workload, cfg.custom_prompt);
	auto const constraint = constraint_of(cfg.workload);
	auto nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	for (auto const conc : cfg.concurrency) {
		auto waves = collect_waves(cfg, cfg.runs, [&](std::size_t run_idx) {
			auto reqs = std::vector<RequestSpec>{};
			reqs.reserve(conc);
			for (auto lane = std::size_t{0}; lane < conc; ++lane) {
				++nonce;
				auto prompt = conc == 1 ? base_prompt
				                        : std::format("[stream {} run {} nonce {:08x}]\n{}", lane, run_idx, nonce & 0xffffffffU, base_prompt);
				reqs.push_back(make_request(cfg, {{.role = "user", .content = std::move(prompt)}}, constraint));
			}
			return reqs;
		});
		if (!waves) { return std::unexpected(waves.error()); }
		records.push_back(aggregate_waves(std::format("{}_c{}", spelling(cfg.workload), conc), conc, 0, *waves));
	}
	return records;
}

[[nodiscard]] auto find_first_mismatch_byte(std::string_view a, std::string_view b) -> std::optional<std::size_t> {
	auto const [ia, ib] = std::ranges::mismatch(a, b);
	return ia == a.end() && ib == b.end() ? std::nullopt : std::optional{core::narrow<std::size_t>(std::distance(a.begin(), ia))};
}

[[nodiscard]] auto run_repeat_check_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.prompt_tokens.size());
	auto const constraint = constraint_of(cfg.workload);
	for (auto const len : cfg.prompt_tokens) {
		// Deterministic prompt derived solely from target_len and seed so every repeat sends identical bytes.
		auto const prompt = build_sized_prompt(len, static_cast<std::uint64_t>(cfg.seed) ^ static_cast<std::uint64_t>(len),
		                                       "List the exact prime numbers between 100 and 150 and explain how each is verified.");
		auto waves = collect_waves(cfg, cfg.repeats, [&](std::size_t) {
			auto req = make_request(cfg, {{.role = "user", .content = prompt}}, constraint);
			req.temperature = 0.0;
			return std::vector<RequestSpec>{std::move(req)};
		});
		if (!waves) { return std::unexpected(waves.error()); }
		auto const& base = waves->front().samples.front();
		auto detail = RepeatDetail{.repeats = cfg.repeats, .outcome = Outcome::Passed, .first_mismatch_run = std::nullopt,
		                           .first_mismatch_byte = std::nullopt, .baseline_output_tokens = base.usage.output_tokens,
		                           .observed_output_tokens = base.usage.output_tokens};
		for (auto rep = std::size_t{1}; rep < waves->size(); ++rep) {
			auto const& s = (*waves)[rep].samples.front();
			if (auto const mm = find_first_mismatch_byte(base.transcript, s.transcript); mm || s.usage.output_tokens != base.usage.output_tokens) {
				detail.outcome = Outcome::Failed; detail.first_mismatch_run = rep;
				detail.first_mismatch_byte = mm.value_or(base.transcript.size()); detail.observed_output_tokens = s.usage.output_tokens;
				break;
			}
		}
		auto rec = aggregate_waves(std::format("repeat_{}", len), 1, len, *waves);
		rec.outcome = detail.outcome;
		rec.repeat_detail = detail;
		records.push_back(std::move(rec));
	}
	return records;
}

/** Executes a validated benchmark configuration through an `engine.exec` sender pipeline, returning the ledger. */
export [[nodiscard]] auto run_benchmark(BenchConfig const& config) -> BenchResult<Ledger> {
	auto pipeline =
	    ex::just(config) | ex::let_value([](BenchConfig cfg) {
		    return ex::from_result<std::vector<CaseRecord>, BenchError>([run_cfg = std::move(cfg)] {
			    switch (run_cfg.mode) {
			    case Mode::Prefill: return run_prefill_mode(run_cfg);
			    case Mode::PrefixCache: return run_prefix_cache_mode(run_cfg);
			    case Mode::Decode: return run_decode_mode(run_cfg);
			    case Mode::RepeatCheck: return run_repeat_check_mode(run_cfg);
			    }
			    std::unreachable();
		    });
	    }) |
	    ex::then([config](std::vector<CaseRecord> records) {
		    auto const any_failed = std::ranges::any_of(records, [](CaseRecord const& r) { return r.outcome == Outcome::Failed; });
		    return Ledger{
		        .timestamp_utc = utc_timestamp_compact(), .server_text = format_endpoint(config.server), .api = config.api,
		        .mode = config.mode, .preset = config.preset, .workload = config.workload, .model = config.model,
		        .effort = config.effort, .temperature = config.mode == Mode::RepeatCheck ? 0.0 : config.temperature,
		        .seed = config.seed, .max_tokens = config.max_tokens,
		        .runs = config.mode == Mode::RepeatCheck ? config.repeats : config.runs, .timeout = config.timeout,
		        .outcome = any_failed ? Outcome::Failed : Outcome::Passed, .records = std::move(records),
		    };
	    });
	return await_bench<Ledger>(std::move(pipeline), "benchmark execution stopped");
}

}
