// SPDX-License-Identifier: AGPL-3.0-only
export module engine.hadal:client;

import std;
import engine.chat;
import engine.tokenizer;
import engine.core;
import engine.handle;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import :stats;

namespace engine::hadal {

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
using Turns = std::vector<MessageTurn>;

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

constexpr std::string_view schedule_tool = "edit_kernel_schedule";
enum class Field : std::uint8_t { Text, Count, Flag, Stages };
constexpr auto field_types = core::EnumMap<Field, 4>{{{
    {"string", Field::Text}, {"integer", Field::Count}, {"boolean", Field::Flag}, {"array", Field::Stages},
}}};
struct PropertyView { std::string_view name; Field field; std::span<std::string_view const> choices; };
constexpr auto tiers = std::to_array<std::string_view>({"tier_a_nvfp4", "tier_b_fp8"});
constexpr auto weights = std::to_array<std::string_view>({"nvfp4", "fp8"});
constexpr auto formats = std::to_array<std::string_view>({"bf16", "fp8_e4m3"});
constexpr auto stage_fields = std::to_array<PropertyView>({
    {.name = "name", .field = Field::Text, .choices = {}}, {.name = "nvlink_sync", .field = Field::Flag, .choices = {}},
});
constexpr auto plan_fields = std::to_array<PropertyView>({
    {.name = "architecture", .field = Field::Text, .choices = {}}, {.name = "precision_tier", .field = Field::Text, .choices = tiers},
    {.name = "cta_count", .field = Field::Count, .choices = {}}, {.name = "stages", .field = Field::Stages, .choices = {}},
});
constexpr auto schedule_fields = std::to_array<PropertyView>({
    {.name = "cta_count", .field = Field::Count, .choices = {}}, {.name = "threads_per_cta", .field = Field::Count, .choices = {}},
    {.name = "weight_tier", .field = Field::Text, .choices = weights}, {.name = "kv_format", .field = Field::Text, .choices = formats},
});

template<json::Sink O>
auto put_schema(json::Members<O>& obj, std::span<PropertyView const> fields) -> void {
	obj.string("type", "object");
	obj.boolean("additionalProperties", false);
	obj.array("required", [fields](json::Elements<O>& out) { for (auto const& f : fields) { out.string(f.name); } });
	obj.object("properties", [fields](json::Members<O>& props) {
		for (auto const& f : fields) {
			props.object(f.name, [&f](json::Members<O>& p) {
				p.string("type", field_types.name(f.field));
				if (!f.choices.empty()) { p.array("enum", [&f](json::Elements<O>& a) { for (auto const v : f.choices) { a.string(v); } }); }
				if (f.field == Field::Stages) { p.object("items", [](json::Members<O>& item) { put_schema(item, stage_fields); }); }
			});
		}
	});
}

// Check the returned bytes independently of the server's constrained decoder.
[[nodiscard]] auto conforms(json::DomValue const& value, std::span<PropertyView const> fields) -> bool {
	auto const obj = core::alternative<json::DomObject>(value.held);
	if (!obj || obj->members.size() != fields.size()) { return false; }
	return std::ranges::all_of(fields, [&](PropertyView f) {
		auto const member = obj->find(f.name);
		if (!member) { return false; }
		switch (f.field) {
		case Field::Text: {
			auto const str = core::alternative<std::string>(member->held);
			return str && (f.choices.empty() || std::ranges::contains(f.choices, *str));
		}
		case Field::Count: {
			auto const number = core::alternative<json::DomNumber>(member->held);
			return number && number->text.find_first_of(".eE") == std::string::npos;
		}
		case Field::Flag: return std::holds_alternative<bool>(member->held);
		case Field::Stages: {
			auto const stages = core::alternative<json::DomArray>(member->held);
			return stages && std::ranges::all_of(*stages, [](auto const& stage) { return conforms(stage, stage_fields); });
		}
		}
		std::unreachable();
	});
}

template<json::Sink O>
auto put_json_schema_format(json::Members<O>& obj) -> void {
	obj.string("name", "kernel_execution_plan"); obj.boolean("strict", true);
	obj.object("schema", [](json::Members<O>& s) { put_schema(s, plan_fields); });
}

template<json::Sink O>
auto put_tool_fn_fields(json::Members<O>& obj) -> void {
	obj.string("name", schedule_tool);
	obj.string("description", "Configure persistent dual-3090 kernel schedule parameters.");
	obj.boolean("strict", true);
	obj.object("parameters", [](json::Members<O>& s) { put_schema(s, schedule_fields); });
}

[[nodiscard]] auto encode_request_body(BenchConfig const& cfg, Turns const& turns) -> std::string {
	return json::encode([&](auto& out) {
		json::write_object(out, [&]<class O>(json::Members<O>& body) {
			auto const api = cfg.api;
			auto const chat = api == ApiEndpoint::ChatCompletions;
			body.string("model", cfg.model);
			body.array(chat ? "messages" : "input", [chat, &turns](json::Elements<O>& items) {
				for (auto const& turn : turns) {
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
			body.real("temperature", cfg.temperature);
			if (chat) {
				body.object("stream_options", [](json::Members<O>& opts) { opts.boolean("include_usage", true); });
				body.integer("seed", cfg.seed);
				body.integer("max_completion_tokens", cfg.max_tokens);
				body.string("reasoning_effort", spelling(cfg.effort, api));
			} else {
				body.boolean("store", false);
				body.integer("max_output_tokens", cfg.max_tokens);
				body.object("reasoning", [api, &cfg](json::Members<O>& r) { r.string("effort", spelling(cfg.effort, api)); });
			}
			if (cfg.workload == WorkloadKind::GrammarJson) {
				auto const put_fmt = [](json::Members<O>& f) { f.string("type", "json_schema"); put_json_schema_format(f); };
				if (chat) {
					body.object("response_format", [](json::Members<O>& rf) {
						rf.string("type", "json_schema"); rf.object("json_schema", [](json::Members<O>& js) { put_json_schema_format(js); });
					});
				} else {
					body.object("text", [&](json::Members<O>& t) { t.object("format", put_fmt); });
				}
			} else if (cfg.workload == WorkloadKind::GrammarTool) {
				auto const put_fn_or_flat = [chat](json::Members<O>& obj, auto const& fill) {
					obj.string("type", "function");
					if (chat) { obj.object("function", fill); } else { fill(obj); }
				};
				body.array("tools", [&](json::Elements<O>& tools) {
					tools.object([&](json::Members<O>& tool) { put_fn_or_flat(tool, [](json::Members<O>& f) { put_tool_fn_fields(f); }); });
				});
				body.object("tool_choice", [&](json::Members<O>& choice) {
					put_fn_or_flat(choice, [](json::Members<O>& f) { f.string("name", schedule_tool); });
				});
			}
		});
	});
}

inline constexpr std::string_view prefix_system = "You are a senior CUDA/C++26 kernel engineer reviewing a dual-3090 inference codebase. Be concise.";

[[nodiscard]] auto decode_prompt(ApiEndpoint api, std::string_view body) -> BenchResult<chat::Conversation> {
	// The two endpoints encode tool definitions and message bodies differently.
	if (api == ApiEndpoint::ChatCompletions) {
		auto decoder = json::ChatRequestDecoder::make();
		if (!decoder) { return fail_bench(BenchFault::NoMemory, "chat request decoder"); }
		auto request = decoder->decode_copy(body);
		if (!request) { return fail_bench(BenchFault::JsonDecode, "invalid benchmark chat request"); }
		return chat::chat_conversation({.messages = request->messages, .tools = request->tools, .effort = request->effort});
	}
	auto decoder = json::RequestDecoder::make();
	if (!decoder) { return fail_bench(BenchFault::NoMemory, "responses request decoder"); }
	auto request = decoder->decode_copy(body);
	if (!request) { return fail_bench(BenchFault::JsonDecode, "invalid benchmark responses request"); }
	return chat::conversation({.instructions = std::nullopt, .items = request->input, .tools = request->tools, .effort = request->effort});
}

struct SizedRequest {
	std::string text;
	std::size_t prompt_tokens;
	std::size_t first_turn;

	// The template can share its system prefix. No token from the user turn may be reused.
	[[nodiscard]] auto cold(TokenUsage const& usage) const -> bool {
		return usage.prompt_tokens == prompt_tokens && usage.cached_tokens <= first_turn;
	}
};

[[nodiscard]] auto sized_request(BenchConfig const& cfg, std::size_t target, std::uint64_t nonce,
                                 std::string_view task) -> BenchResult<SizedRequest> {
	if (target > model::max_positions || cfg.max_tokens > model::max_positions - target) {
		return fail_bench(BenchFault::HttpProtocol, "prompt plus reply exceeds context");
	}
	auto tokenizer = tokenizer::load();
	auto renderer = chat::Renderer::make();
	if (!tokenizer || !renderer) { return fail_bench(BenchFault::NoMemory, "loading prompt renderer"); }
	auto const render = [&](std::string const& text) -> BenchResult<chat::Prompt> {
		auto turns = Turns{};
		if (cfg.mode == Mode::PrefixCache) { turns.push_back({.role = "system", .content = std::string{prefix_system}}); }
		turns.push_back({.role = "user", .content = text});
		auto conversation = decode_prompt(cfg.api, encode_request_body(cfg, turns));
		if (!conversation) { return std::unexpected(conversation.error()); }
		auto prompt = renderer->render(*tokenizer, *conversation);
		if (!prompt) { return fail_bench(BenchFault::JsonDecode, "cannot render benchmark request"); }
		return *std::move(prompt);
	};
	// Qwen splits digits individually. Fixed-width decimal fields keep each prose block the same size.
	auto const block = [](std::size_t i) {
		return std::format("Block {:06}: In a dual-3090 NVLink4 tensor-parallel persistent kernel, layer {:02} routes eight experts "
		                   "across 256 hidden columns with XOR-swizzled shared memory and FP32 accumulation.\n", i, i % model::layers);
	};
	auto text = std::format("Session {:020}\n", nonce);
	auto const suffix = std::format("0\n{}", task);
	auto const base = render(text + suffix);
	if (!base) { return std::unexpected(base.error()); }
	auto const minimum = base->ids.size();
	if (minimum > target) { return fail_bench(BenchFault::HttpProtocol, std::format("request needs at least {} prompt tokens", minimum)); }
	auto const one = render(text + block(0) + suffix);
	if (!one) { return std::unexpected(one.error()); }
	core::invariant(one->ids.size() > minimum);
	auto const width = one->ids.size() - minimum;
	auto const extra = target - minimum;
	for (auto i = 0UZ; i < extra / width; ++i) { text += block(i); }
	text.append(extra % width, '0');
	text += suffix;
	// Check the full, chunked wire request before the timer starts or any traffic is sent.
	auto const actual = render(text);
	if (!actual) { return std::unexpected(actual.error()); }
	auto const length = actual->ids.size();
	if (length != target) { return fail_bench(BenchFault::HttpProtocol, std::format("rendered {} tokens, expected {}", length, target)); }
	return SizedRequest{.text = std::move(text), .prompt_tokens = length, .first_turn = actual->first_turn};
}

export [[nodiscard]] auto sized_prompt(BenchConfig const& cfg, std::size_t target, std::uint64_t nonce,
                                        std::string_view task) -> BenchResult<std::string> {
	return sized_request(cfg, target, nonce, task).transform([](SizedRequest request) { return std::move(request.text); });
}

[[nodiscard]] auto build_http_post(BenchConfig const& cfg, Turns const& turns) -> std::string {
	auto req = http::ClientRequest::post_json(std::string{api_path(cfg.api)}, encode_request_body(cfg, turns));
	req.host = http::format_endpoint(cfg.server);
	return http::format_http_request(req);
}

[[nodiscard]] auto read_root_object(WireReader& reader, std::string_view text, std::string_view ctx) -> BenchResult<WireObject> {
	auto root = reader.read_copy(text);
	auto obj = root ? root->as_object() : std::unexpected(root.error());
	if (!obj) { return fail_bench(BenchFault::JsonDecode, std::format("invalid JSON object in {}", ctx)); }
	return std::move(*obj);
}

[[nodiscard]] auto count_at(WireObject& obj, std::initializer_list<json::Step> path) -> std::optional<std::uint64_t> {
	auto const num = json::integer_at(obj, path);
	if (!num || !*num) { return std::nullopt; }
	auto const count = core::try_narrow<std::uint64_t>(**num);
	return count ? std::optional{*count} : std::nullopt;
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

[[nodiscard]] auto read_usage(WireObject& owner, UsageKeys k) -> BenchResult<TokenUsage> {
	auto usage = json::object_at(owner, {"usage"});
	if (!usage || !*usage) { return fail_bench(BenchFault::JsonDecode, "expected stream usage"); }
	auto& u = **usage;
	auto const prompt = count_at(u, {k.in}), output = count_at(u, {k.out}), total = count_at(u, {"total_tokens"});
	auto const cached = count_at(u, {k.in_det, "cached_tokens"}), reasoning = count_at(u, {k.out_det, "reasoning_tokens"});
	// SSE deltas can split or coalesce tokens, so only the engine's complete accounting can support a measurement.
	if (!prompt || !output || !cached || !reasoning || !total || *prompt == 0 || *output == 0 || *cached > *prompt ||
	    *reasoning > *output || *prompt + *output != *total || *total > model::max_positions) {
		return fail_bench(BenchFault::JsonDecode, "invalid stream token counts");
	}
	return TokenUsage{.prompt_tokens = *prompt, .cached_tokens = *cached, .output_tokens = *output, .reasoning_tokens = *reasoning};
}

struct Finish { net::Deadline at; json::FinishReason reason; };
struct Completed { Finish finish; TokenUsage usage; };
struct AwaitDone { Completed measured; };
struct OutputTimes { net::Deadline first; net::Deadline last; };

struct StreamAccumulator {
	std::optional<OutputTimes> output;
	std::vector<double> inter_chunk_ms;
	std::string reasoning;
	std::string transcript;
	std::optional<std::string> arguments;
	// Chat follows the finish event with usage and [DONE]. Responses delivers the same facts together.
	std::variant<std::monostate, Finish, AwaitDone, Completed> tail;

	[[nodiscard]] auto start_call(std::string_view name) -> bool {
		if (arguments || name != schedule_tool) { return false; }
		arguments.emplace();
		return true;
	}

	auto record_output_tick(net::Deadline now) -> void {
		if (!output) { output = OutputTimes{.first = now, .last = now}; return; }
		inter_chunk_ms.push_back(elapsed_ms(output->last, now));
		output->last = now;
	}
};

[[nodiscard]] auto absorb_chat_event(WireReader& reader, std::string_view data, net::Deadline now, StreamAccumulator& acc)
    -> BenchResult<void> {
	if (auto const pending = core::alternative<AwaitDone>(acc.tail)) {
		if (data != json::chat_stream_done) { return fail_bench(BenchFault::HttpProtocol, "expected [DONE] after usage"); }
		acc.tail = Completed{pending->measured};
		return {};
	}
	if (data == json::chat_stream_done) { return fail_bench(BenchFault::HttpProtocol, "chat stream ended before finish and usage"); }
	auto obj_res = read_root_object(reader, data, "chat.completion.chunk");
	if (!obj_res) { return std::unexpected(obj_res.error()); }
	auto& obj = *obj_res;

	auto const err_kind = json::kind_at(obj, {"error"});
	if (!err_kind) { return fail_bench(BenchFault::JsonDecode, "failed scanning error field in chat SSE"); }
	if (*err_kind == json::Kind::Object) {
		auto msg = json::string_at(obj, {"error", "message"});
		return fail_bench(BenchFault::StreamError, msg && *msg ? std::move(**msg) : std::string{"stream error"});
	}
	if (auto const finish = core::alternative<Finish>(acc.tail)) {
		auto const usage = read_usage(obj, chat_usage_keys);
		if (!usage) { return std::unexpected(usage.error()); }
		acc.tail = AwaitDone{.measured = {.finish = *finish, .usage = *usage}};
		return {};
	}

	auto choice_opt = json::object_at(obj, {"choices", std::size_t{0}});
	if (!choice_opt || !*choice_opt) { return fail_bench(BenchFault::JsonDecode, "expected a chat choice before finish"); }
	auto& choice = **choice_opt;
	auto const fr = read_string_at(choice, {"finish_reason"}, "finish_reason");
	if (!fr) { return std::unexpected(fr.error()); }
	if (*fr) {
		auto const reason = json::finish_reason_names.parse(**fr);
		if (!reason) { return fail_bench(BenchFault::JsonDecode, "unknown finish_reason"); }
		acc.tail = Finish{.at = now, .reason = *reason};
	}

	auto delta_opt = json::object_at(choice, {"delta"});
	if (!delta_opt) { return fail_bench(BenchFault::JsonDecode, "malformed delta in choices[0]"); }
	if (!*delta_opt) { return {}; }
	auto& delta = **delta_opt;
	auto const content = json::string_at(delta, {"content"}), reasoning = json::string_at(delta, {"reasoning_content"});
	if (!content || !reasoning) { return fail_bench(BenchFault::JsonDecode, "malformed chat text"); }
	if (*content && !(*content)->empty()) { acc.transcript += **content; acc.record_output_tick(now); }
	if (*reasoning && !(*reasoning)->empty()) { acc.reasoning += **reasoning; acc.record_output_tick(now); }
	auto calls = json::array_at(delta, {"tool_calls"});
	if (!calls) { return fail_bench(BenchFault::JsonDecode, "malformed tool_calls in delta"); }
	if (*calls) {
		auto& arr = **calls;
		for (;;) {
			auto elem = arr.next();
			if (!elem) { return fail_bench(BenchFault::JsonDecode, "malformed tool_calls element"); }
			if (!*elem) { break; }
			auto item = elem->value().as_object();
			if (!item) { return fail_bench(BenchFault::JsonDecode, "malformed tool call"); }
			auto fn = json::object_at(*item, {"function"});
			if (!fn || !*fn) { return fail_bench(BenchFault::JsonDecode, "missing tool function"); }
			auto const name = json::string_at(**fn, {"name"}), args = json::string_at(**fn, {"arguments"});
			if (!name || !args) { return fail_bench(BenchFault::JsonDecode, "malformed tool function"); }
			if ((*name && !acc.start_call(**name)) || !acc.arguments) { return fail_bench(BenchFault::StreamError, "unexpected tool call"); }
			if (*args && !(*args)->empty()) { *acc.arguments += **args; acc.record_output_tick(now); }
		}
	}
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
	if (ev == "response.output_item.added") {
		auto const kind = json::string_at(obj, {"item", "type"});
		if (!kind || !*kind) { return fail_bench(BenchFault::JsonDecode, "missing output item type"); }
		if (**kind == "function_call") {
			auto const name = json::string_at(obj, {"item", "name"});
			if (!name || !*name || !acc.start_call(**name)) { return fail_bench(BenchFault::StreamError, "unexpected tool call"); }
		}
	}
	if (ev == "response.output_text.delta" || ev == "response.reasoning_text.delta" || ev == "response.function_call_arguments.delta") {
		auto const delta = json::string_at(obj, {"delta"});
		if (!delta || !*delta) { return fail_bench(BenchFault::JsonDecode, "missing output delta"); }
		if ((*delta)->empty()) { return {}; }
		if (ev == "response.output_text.delta") { acc.transcript += **delta; }
		else if (ev == "response.reasoning_text.delta") { acc.reasoning += **delta; }
		else if (acc.arguments) { *acc.arguments += **delta; }
		else { return fail_bench(BenchFault::StreamError, "arguments without a tool call"); }
		acc.record_output_tick(now);
		return {};
	}
	if (ev == "response.completed" || ev == "response.incomplete") {
		auto resp = json::object_at(obj, {"response"});
		if (!resp || !*resp) { return fail_bench(BenchFault::JsonDecode, "terminal Responses event missing 'response' object"); }
		auto const status = json::string_at(**resp, {"status"});
		if (!status || !*status || ev != "response." + **status) {
			return fail_bench(BenchFault::JsonDecode, "terminal event and response status disagree");
		}
		auto const usage = read_usage(**resp, resp_usage_keys);
		if (!usage) { return std::unexpected(usage.error()); }
		auto const reason = ev == "response.completed" ? json::FinishReason::Stop : json::FinishReason::Length;
		acc.tail = Completed{.finish = {.at = now, .reason = reason}, .usage = *usage};
		return {};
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
[[nodiscard]] auto run_wave(BenchConfig const& cfg, std::span<Turns const> requests) -> BenchResult<std::vector<StreamSample>> {
	auto const api = cfg.api;
	auto const timeout = cfg.timeout;
	core::invariant(!requests.empty() && requests.size() <= max_concurrency);
	auto poller = net::Poller::open();
	if (!poller) { return fail_net(poller.error()); }
	auto reader = WireReader::make();
	if (!reader) { return fail_bench(BenchFault::NoMemory, "failed to allocate JSON wire reader"); }
	auto table = std::make_unique<ConnTable>();
	auto recv_buf = std::make_unique<std::array<char, socket_read_bytes>>();
	auto handles = std::vector<ConnHandle>{};
	handles.reserve(requests.size());

	for (auto const [idx, turns] : std::views::enumerate(requests)) {
		auto sock = net::Socket::connect(cfg.server);
		if (!sock) { return fail_net(sock.error()); }
		auto const handle = table->insert(ActiveConn{
		    .lane = core::narrow<std::size_t>(idx), .socket = std::move(*sock), .request = build_http_post(cfg, turns),
		    .http_parser = {}, .sse = {}, .error_body = {}, .acc = {}, .quiet_by = net::Clock::now() + timeout,
		});
		core::invariant(handle.has_value());
		handles.push_back(handle.value());
	}

	auto const wave_sent = net::Clock::now();
	auto samples = std::vector<StreamSample>{};
	samples.reserve(requests.size());

	auto const drain_one = [&](ConnHandle handle) -> BenchResult<void> {
		if (!table->try_get(handle)) { return {}; }
		for (;;) {
			auto& conn = table->get(handle);
			auto const pushed = push_request_bytes(conn);
			if (!pushed) { return std::unexpected(pushed.error()); }
			auto const recv = conn.socket.receive(*recv_buf);
			auto const now = net::Clock::now();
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
							if (std::holds_alternative<Completed>(conn.acc.tail)) {
								return fail_bench(BenchFault::HttpProtocol, "event after terminal SSE event");
							}
							auto const absorbed = api == ApiEndpoint::ChatCompletions
							                          ? absorb_chat_event(*reader, ev.data, now, conn.acc)
							                          : absorb_responses_event(*reader, ev.data, now, conn.acc);
							if (!absorbed) { return absorbed; }
						}
					}
					if (extent == http::BodyExtent::Complete) {
						auto const end = core::alternative<Completed>(conn.acc.tail);
						if (!end || !conn.acc.output) { return fail_bench(BenchFault::HttpProtocol, "expected output and terminal SSE event"); }
						if (end->usage.output_tokens > cfg.max_tokens) {
							return fail_bench(BenchFault::HttpProtocol, "stream exceeded requested token budget");
						}
						if (conn.acc.arguments && !conn.acc.transcript.empty()) {
							return fail_bench(BenchFault::StreamError, "unexpected text alongside tool call");
						}
						samples.push_back({
						    .sent = wave_sent, .first_token = conn.acc.output->first, .finished = end->finish.at,
						    .inter_chunk_ms = std::move(conn.acc.inter_chunk_ms), .usage = end->usage, .finish_reason = end->finish.reason,
						    .reasoning = std::move(conn.acc.reasoning), .transcript = std::move(conn.acc.transcript),
						    .arguments = std::move(conn.acc.arguments),
						});
						table->release(handle);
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
		if (auto const drained = drain_one(handle); !drained) { return std::unexpected(drained.error()); }
	}
	while (samples.size() < requests.size()) {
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
				if (auto const drained = drain_one(ConnHandle{.bits = ready->token}); !drained) { return std::unexpected(drained.error()); }
			}
		}
		for (auto const h : table->handles()) {
			if (table->get(h).quiet_by <= now) {
				return fail_bench(BenchFault::Timeout, std::format("stream lane {} timed out after {} ms without activity",
				                                                   table->get(h).lane, timeout.count()));
			}
		}
	}

	auto const tool = cfg.workload == WorkloadKind::GrammarTool;
	for (auto const& s : samples) {
		if (tool != s.arguments.has_value() || (s.finish_reason == json::FinishReason::ToolCalls) != (tool && api == ApiEndpoint::ChatCompletions)) {
			return fail_bench(BenchFault::StreamError, "unexpected tool output or finish reason");
		}
		if (tool || cfg.workload == WorkloadKind::GrammarJson) {
			auto const doc = json::parse_dom(*reader, s.arguments ? *s.arguments : s.transcript, json::RawNumber{});
			if (s.finish_reason == json::FinishReason::Length || !doc || !conforms(*doc, tool ? schedule_fields : plan_fields)) {
				return fail_bench(BenchFault::StreamError, "output violates requested schema");
			}
		}
	}
	return samples;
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
		auto const v = count_at(cnt, {key});
		if (!v) { return std::nullopt; }
		vals[core::narrow<std::size_t>(i)] = *v;
	}
	return EngineCounters{.cycles = vals[0], .drafted_tokens = vals[1], .accepted_tokens = vals[2],
	                      .prefill_chunks = vals[3], .prefill_tokens = vals[4]};
}

struct MeasuredWave {
	std::vector<StreamSample> samples;
	std::optional<EngineCounters> counter_delta;
};

[[nodiscard]] auto measure_wave(BenchConfig const& cfg, std::span<Turns const> requests) -> BenchResult<MeasuredWave> {
	auto const counters = [&cfg] { return read_status_counters(cfg.server, cfg.timeout, cfg.status_probe); };
	auto const before = counters();
	if (!before) { return std::unexpected(before.error()); }
	auto samples = run_wave(cfg, requests);
	if (!samples) { return std::unexpected(samples.error()); }
	auto const after = counters();
	if (!after) { return std::unexpected(after.error()); }
	return MeasuredWave{.samples = std::move(*samples), .counter_delta = EngineCounters::delta(*before, *after)};
}

template<class MakeReqs>
[[nodiscard]] auto collect_waves(BenchConfig const& cfg, std::size_t count, MakeReqs make_reqs) -> BenchResult<std::vector<MeasuredWave>> {
	auto waves = std::vector<MeasuredWave>{};
	waves.reserve(count);
	for (auto idx = std::size_t{0}; idx < count; ++idx) {
		auto wave = measure_wave(cfg, make_reqs(idx));
		if (!wave) { return std::unexpected(wave.error()); }
		waves.push_back(std::move(*wave));
	}
	return waves;
}

[[nodiscard]] auto aggregate_waves(std::string label, std::size_t concurrency, std::size_t target_prompt_tokens,
                                   std::span<MeasuredWave const> waves) -> CaseRecord {
	core::invariant(!waves.empty());
	auto ttfts = std::vector<double>{}, chunk_intervals = std::vector<double>{}, tpots = std::vector<double>{};
	auto dec_rates = std::vector<double>{}, pre_rates = std::vector<double>{}, tot_rates = std::vector<double>{}, ps_rates = std::vector<double>{};
	auto total_usage = TokenUsage{};
	auto summed = std::optional{EngineCounters{}};

	for (auto const& wave : waves) {
		core::invariant(!wave.samples.empty());
		auto const t_sent = wave.samples.front().sent;
		auto t_first = wave.samples.front().first_token, t_last_first = t_first, t_end = wave.samples.front().finished;
		auto wu = TokenUsage{};
		for (auto const& s : wave.samples) {
			t_first = std::min(t_first, s.first_token); t_last_first = std::max(t_last_first, s.first_token); t_end = std::max(t_end, s.finished);
			auto const ttft_ms = elapsed_ms(s.sent, s.first_token), decode_ms = elapsed_ms(s.first_token, s.finished);
			ttfts.push_back(ttft_ms);
			chunk_intervals.insert(chunk_intervals.end(), s.inter_chunk_ms.begin(), s.inter_chunk_ms.end());
			if (s.usage.output_tokens > 1 && decode_ms > 0.0) {
				tpots.push_back(decode_ms / static_cast<double>(s.usage.output_tokens - 1));
				ps_rates.push_back(static_cast<double>(s.usage.output_tokens - 1) / (decode_ms / 1000.0));
			}
			wu += s.usage;
		}
		total_usage += wu;
		auto const rate = [](std::uint64_t n, double sec) { return sec > 0.0 ? static_cast<double>(n) / sec : 0.0; };
		// The first token of each stream belongs to time-to-first-token, outside its decode interval.
		dec_rates.push_back(rate(wu.output_tokens - wave.samples.size(), elapsed_seconds(t_first, t_end)));
		tot_rates.push_back(rate(wu.output_tokens, elapsed_seconds(t_sent, t_end)));
		pre_rates.push_back(rate(wu.prompt_tokens - wu.cached_tokens, elapsed_seconds(t_sent, t_last_first)));
		// A partial cycle count cannot be paired with the output of every run.
		if (!wave.counter_delta.has_value()) { summed.reset(); }
		else if (summed.has_value()) { summed.value() += wave.counter_delta.value(); }
	}

	auto const dec = summarize(dec_rates);
	return CaseRecord{
	    .label = std::move(label), .concurrency = concurrency, .target_prompt_tokens = target_prompt_tokens, .runs = waves.size(),
	    .total_usage = total_usage, .ttft_ms = summarize(ttfts), .inter_chunk_ms = summarize(chunk_intervals), .tpot_ms = summarize(tpots),
	    .prefill_tok_s = summarize(pre_rates).mean, .decode_tok_s_aggregate = dec.mean, .decode_tok_s_per_stream = summarize(ps_rates).mean,
	    .decode_tok_s_best = dec.max, .decode_tok_s_spread = dec.max > 0.0 ? (dec.max - dec.min) / dec.max : 0.0,
	    .total_tok_s = summarize(tot_rates).mean,
	    .cache_hit_ratio = static_cast<double>(total_usage.cached_tokens) / static_cast<double>(total_usage.prompt_tokens),
	    .engine_counters = summed, .repeat_detail = std::nullopt, .outcome = Outcome::Passed,
	};
}

[[nodiscard]] auto run_prefill_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.prompt_tokens.size());
	auto nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	for (auto const len : cfg.prompt_tokens) {
		auto waves = std::vector<MeasuredWave>{};
		auto outcome = Outcome::Passed;
		for (auto run = 0UZ; run < cfg.runs; ++run) {
			auto request = sized_request(cfg, len, ++nonce, "Reply with the single word OK.");
			if (!request) { return std::unexpected(request.error()); }
			auto wave = measure_wave(cfg, std::array{Turns{{.role = "user", .content = std::move(request->text)}}});
			if (!wave) { return std::unexpected(wave.error()); }
			if (!request->cold(wave->samples.front().usage)) { outcome = Outcome::Failed; }
			waves.push_back(std::move(*wave));
		}
		auto rec = aggregate_waves(std::format("prefill_{}", len), 1, len, waves);
		rec.outcome = outcome;
		records.push_back(std::move(rec));
	}
	return records;
}

[[nodiscard]] auto run_prefix_cache_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.turns + 1);
	auto const nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	auto request = sized_request(cfg, cfg.context_tokens, nonce, "Turn 0: Summarize the memory layout of the persistent kernel in two sentences.");
	if (!request) { return std::unexpected(request.error()); }
	auto requests = std::array{Turns{
	    {.role = "system", .content = std::string{prefix_system}},
	    {.role = "user", .content = std::move(request->text)},
	}};
	auto& history = requests.front();
	for (auto turn = std::size_t{0}; turn <= cfg.turns; ++turn) {
		if (turn > 0) {
			history.push_back({.role = "user",
			                   .content = std::format(
			                       "Turn {}: Focusing on layer {}, explain how the NVLink4 sentinel avoids an extra grid barrier in two sentences.",
			                       turn, (turn * 3) % model::layers)});
		}
		auto wave = measure_wave(cfg, requests);
		if (!wave) { return std::unexpected(wave.error()); }
		auto reply = std::move(wave->samples.front().transcript);
		auto const single = std::array{std::move(*wave)};
		auto rec = aggregate_waves(turn == 0 ? std::string{"turn_0_cold"} : std::format("turn_{}_warm", turn), 1, cfg.context_tokens, single);
		// A warm latency measurement requires the engine to have reused some of this prefix.
		if (turn == 0 ? !request->cold(rec.total_usage) : rec.total_usage.cached_tokens <= request->first_turn) { rec.outcome = Outcome::Failed; }
		records.push_back(std::move(rec));
		history.push_back({.role = "assistant", .content = std::move(reply)});
	}
	return records;
}

[[nodiscard]] auto run_decode_mode(BenchConfig const& cfg) -> BenchResult<std::vector<CaseRecord>> {
	auto records = std::vector<CaseRecord>{};
	records.reserve(cfg.concurrency.size());
	auto const base_prompt = workload_prompt(cfg.workload, cfg.custom_prompt);
	auto nonce = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
	for (auto const conc : cfg.concurrency) {
		auto waves = collect_waves(cfg, cfg.runs, [&](std::size_t run_idx) {
			auto reqs = std::vector<Turns>{};
			reqs.reserve(conc);
			for (auto lane = std::size_t{0}; lane < conc; ++lane) {
				++nonce;
				auto prompt = conc == 1 ? base_prompt
				                        : std::format("[stream {} run {} nonce {:08x}]\n{}", lane, run_idx, nonce & 0xffffffffU, base_prompt);
				reqs.push_back({{.role = "user", .content = std::move(prompt)}});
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
	for (auto const len : cfg.prompt_tokens) {
		auto const nonce = static_cast<std::uint64_t>(cfg.seed) ^ static_cast<std::uint64_t>(len);
		auto const task = cfg.workload == WorkloadKind::Plain ? "List the exact prime numbers between 100 and 150 and explain how each is verified."
		                                                      : workload_prompt(cfg.workload, cfg.custom_prompt);
		auto text = sized_prompt(cfg, len, nonce, task);
		if (!text) { return std::unexpected(text.error()); }
		auto const requests = std::array{Turns{{.role = "user", .content = std::move(*text)}}};
		auto waves = collect_waves(cfg, cfg.repeats, [&](std::size_t) { return std::span{requests}; });
		if (!waves) { return std::unexpected(waves.error()); }
		auto const& base = waves->front().samples.front();
		if (base.usage.prompt_tokens != len) { return fail_bench(BenchFault::HttpProtocol, "unexpected repeat prompt token count"); }
		auto detail = RepeatDetail{.first_mismatch_run = std::nullopt,
		                           .first_mismatch_byte = std::nullopt, .baseline_output_tokens = base.usage.output_tokens,
		                           .observed_output_tokens = base.usage.output_tokens};
		for (auto rep = std::size_t{1}; rep < waves->size(); ++rep) {
			auto const& s = (*waves)[rep].samples.front();
			auto const mm = find_first_mismatch_byte(base.transcript, s.transcript);
			// Cache hits may differ between identical replays, whereas a truncated answer is a different result.
			if (mm || s.reasoning != base.reasoning || s.arguments != base.arguments || s.finish_reason != base.finish_reason ||
			    s.usage.output_tokens != base.usage.output_tokens || s.usage.reasoning_tokens != base.usage.reasoning_tokens ||
			    s.usage.prompt_tokens != base.usage.prompt_tokens) {
				detail.first_mismatch_run = rep;
				detail.first_mismatch_byte = mm;
				detail.observed_output_tokens = s.usage.output_tokens;
				break;
			}
		}
		auto rec = aggregate_waves(std::format("repeat_{}", len), 1, len, *waves);
		rec.outcome = detail.first_mismatch_run ? Outcome::Failed : Outcome::Passed;
		rec.repeat_detail = detail;
		records.push_back(std::move(rec));
	}
	return records;
}

export [[nodiscard]] auto run_benchmark(BenchConfig const& config) -> BenchResult<Ledger> {
	auto records = [&] {
		switch (config.mode) {
		case Mode::Prefill: return run_prefill_mode(config);
		case Mode::PrefixCache: return run_prefix_cache_mode(config);
		case Mode::Decode: return run_decode_mode(config);
		case Mode::RepeatCheck: return run_repeat_check_mode(config);
		}
		std::unreachable();
	}();
	if (!records) { return std::unexpected(records.error()); }
	auto const failed = std::ranges::contains(*records, Outcome::Failed, &CaseRecord::outcome);
	return Ledger{
	    .timestamp_utc = utc_timestamp_compact(), .server_text = format_endpoint(config.server), .api = config.api,
	    .mode = config.mode, .preset = config.preset, .workload = config.workload, .model = config.model,
	    .effort = config.effort, .temperature = config.temperature, .seed = config.seed, .max_tokens = config.max_tokens,
	    .runs = config.mode == Mode::RepeatCheck ? config.repeats : config.runs, .timeout = config.timeout,
	    .outcome = failed ? Outcome::Failed : Outcome::Passed, .records = std::move(*records),
	};
}

}
