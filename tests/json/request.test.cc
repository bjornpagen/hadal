// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.json_model;
import engine.testing;

namespace {

namespace core = engine::core;
namespace json = engine::json;
namespace model = engine::json_model;

using json::Expected;
using json::Kind;
using json::Violation;
using P = json::PathStep;
using Members = json::Members<json::StringSink>;
using Elements = json::Elements<json::StringSink>;
using Scratch = json::Reader<json::request_bounds>;

template<class Decoder>
[[nodiscard]] auto make_decoder() -> std::unique_ptr<Decoder> {
	auto decoder = Decoder::make();
	core::invariant(decoder.has_value());
	return std::make_unique<Decoder>(std::move(*decoder));
}

template<class T>
auto write_opt(Members& w, std::mt19937_64& rng, std::string_view key, std::optional<T> const& val) -> void {
	if (val || model::coin(rng)) {
		w.nullable(key, val);
	}
}

auto write_default_bool(Members& w, std::mt19937_64& rng, std::string_view key, bool actual, bool fallback) -> void {
	if (actual != fallback) {
		w.boolean(key, actual);
	} else if (auto const s = rng() % 3; s == 0) {
		w.boolean(key, fallback);
	} else if (s == 1) {
		w.null(key);
	}
}

[[nodiscard]] auto random_request(std::mt19937_64& rng, Scratch& scratch) -> json::CreateRequest {
	auto meta_idx = std::size_t{0};
	return json::CreateRequest{
	    .model = model::maybe(rng, model::random_text(rng, 8)),
	    .input = model::random_vec(rng, 6, [&] { return model::random_input_item(rng, scratch); }),
	    .instructions = model::maybe(rng, model::random_text(rng, 20)),
	    .tools = model::random_vec(rng, 2, [&] { return model::random_tool(rng, scratch); }),
	    .tool_choice = model::random_choice(rng),
	    .format = model::random_format(rng, scratch),
	    .effort = model::random_effort(rng),
	    .max_output_tokens = model::maybe(rng, static_cast<std::int64_t>(rng() % 300000) - 10),
	    .temperature = model::maybe(rng, model::random_finite(rng)),
	    .top_p = model::maybe(rng, static_cast<double>(rng() % 1000) / 1000.0),
	    .delivery = model::coin(rng) ? json::Delivery::Whole : json::Delivery::Stream,
	    .storage = model::coin(rng) ? json::Storage::Stored : json::Storage::Unstored,
	    .previous_response_id = model::maybe(rng, model::random_id(rng, "resp_")),
	    .metadata = model::random_vec(rng, json::max_metadata_pairs,
	                                  [&] { return json::MetadataPair{.key = std::format("k{}", ++meta_idx), .value = model::random_text(rng, 30)}; }),
	};
}

enum class ContentForm : std::uint8_t { StringOrParts, PartsOnly };
enum class ItemExtras : std::uint8_t { StatusOnly, CallerOnly, StatusAndCaller };

constexpr auto input_parts = std::to_array<std::string_view>({"input_text"});
constexpr auto assistant_parts = std::to_array<std::string_view>({"input_text", "output_text"});
constexpr auto reasoning_parts = std::to_array<std::string_view>({"reasoning_text"});
constexpr auto role_spellings = std::array<std::string_view, 4>{"user", "assistant", "system", "developer"};
constexpr auto effort_spellings = std::array<std::string_view, 4>{"none", "low", "high", "xhigh"};
constexpr auto choice_spellings = std::array<std::string_view, 3>{"none", "auto", "required"};

auto write_content(Members& item, std::string_view member, std::string_view content, std::span<std::string_view const> types,
                   ContentForm form, std::mt19937_64& rng) -> void {
	if (form == ContentForm::StringOrParts && model::coin(rng)) {
		item.string(member, content);
		return;
	}
	item.array(member, [&](Elements& parts) {
		for (auto at = std::size_t{0}; at < content.size();) {
			auto end = std::min<std::size_t>(content.size(), at + 1 + (rng() % 12));
			while (end < content.size() && (std::bit_cast<std::uint8_t>(content[end]) & 0xC0U) == 0x80U) {
				++end;
			}
			auto const type = types[rng() % types.size()];
			parts.object([&](Members& part) {
				auto const slice = content.substr(at, end - at);
				if (model::coin(rng)) {
					part.string("type", type);
					part.string("text", slice);
				} else {
					part.string("text", slice);
					part.string("type", type);
				}
				if (type == "input_text" && model::coin(rng)) {
					part.null("prompt_cache_breakpoint");
				}
				if (type == "output_text" && model::coin(rng)) {
					part.array("annotations", [](Elements&) {});
					part.array("logprobs", [](Elements&) {});
				}
			});
			at = end;
		}
	});
}

auto write_item(Elements& items, json::InputItem const& item, std::mt19937_64& rng) -> void {
	items.object([&](Members& w) {
		auto const extras = [&](ItemExtras kind) {
			if (model::coin(rng)) {
				w.string("id", model::random_id(rng, "item_"));
			}
			if (kind != ItemExtras::CallerOnly && model::coin(rng)) {
				w.string("status", "completed");
			}
			if (kind != ItemExtras::StatusOnly && model::coin(rng)) {
				w.object("caller", [](Members& c) { c.string("type", "direct"); });
			}
		};
		auto const put_call = [&](std::string_view type, std::string_view call_id, std::string_view name, std::string_view key, std::string_view pay,
		                          ItemExtras kind) {
			w.string("type", type); w.string("call_id", call_id); w.string("name", name); w.string(key, pay);
			extras(kind);
			if (kind == ItemExtras::StatusAndCaller && model::coin(rng)) {
				w.null("namespace");
			}
		};
		auto const put_out = [&](std::string_view type, std::string_view call_id, std::string_view out, ItemExtras kind) {
			w.string("type", type); w.string("call_id", call_id);
			write_content(w, "output", out, input_parts, ContentForm::StringOrParts, rng);
			extras(kind);
		};
		core::match(
		    item,
		    [&](json::MessageItem const& m) {
			    if (model::coin(rng)) {
				    w.string("type", "message");
			    }
			    w.string("role", role_spellings[std::to_underlying(m.role)]);
			    write_content(w, "content", m.text, m.role == json::Role::Assistant ? std::span<std::string_view const>{assistant_parts} : std::span<std::string_view const>{input_parts}, ContentForm::StringOrParts, rng);
			    extras(ItemExtras::StatusOnly);
			    if (model::coin(rng)) {
				    w.null("phase");
			    }
		    },
		    [&](json::FunctionCallItem const& c) { put_call("function_call", c.call_id, c.name, "arguments", c.arguments.text(), ItemExtras::StatusAndCaller); },
		    [&](json::FunctionOutputItem const& o) { put_out("function_call_output", o.call_id, o.output, ItemExtras::StatusAndCaller); },
		    [&](json::CustomCallItem const& c) { put_call("custom_tool_call", c.call_id, c.name, "input", c.input, ItemExtras::CallerOnly); },
		    [&](json::CustomOutputItem const& o) { put_out("custom_tool_call_output", o.call_id, o.output, ItemExtras::CallerOnly); },
		    [&](json::ReasoningItem const& r) {
			    w.string("type", "reasoning");
			    if (model::coin(rng)) {
				    w.array("summary", [](Elements&) {});
			    }
			    if (!r.text.empty() || model::coin(rng)) {
				    write_content(w, "content", r.text, reasoning_parts, ContentForm::PartsOnly, rng);
			    }
			    if (model::coin(rng)) {
				    w.null("encrypted_content");
			    }
			    extras(ItemExtras::StatusOnly);
		    });
	});
}

auto write_tool(Elements& tools, json::Tool const& tool, std::mt19937_64& rng) -> void {
	tools.object([&](Members& w) {
		core::match(
		    tool.input,
		    [&](json::FunctionTool const& fn) {
			    w.string("name", tool.name); w.string("type", "function"); w.nullable("parameters", fn.parameters);
			    write_opt(w, rng, "description", tool.description);
			    if (auto const s = rng() % 3; s == 0) {
				    w.null("strict");
			    } else {
				    w.boolean("strict", s == 1);
			    }
			    if (model::coin(rng)) {
				    w.boolean("defer_loading", false);
				    w.array("allowed_callers", [](Elements& callers) { callers.string("direct"); });
				    w.null("output_schema");
			    }
		    },
		    [&](json::CustomTool const& custom) {
			    w.string("type", "custom"); write_opt(w, rng, "description", tool.description); w.string("name", tool.name);
			    if (custom.grammar) {
				    w.object("format", [&](Members& f) {
					    auto const syntax = custom.grammar->syntax == json::GrammarSyntax::Lark        ? "lark"
					                        : custom.grammar->syntax == json::GrammarSyntax::HadalLark ? "hadal-lark"
					                                                                                   : "regex";
					    auto pairs = std::array<std::pair<std::string_view, std::string_view>, 3>{
					        {{"type", "grammar"}, {"syntax", syntax}, {"definition", custom.grammar->definition}}};
					    std::ranges::shuffle(pairs, rng);
					    for (auto const& [k, v] : pairs) {
						    f.string(k, v);
					    }
				    });
			    } else if (auto const s = rng() % 3; s == 0) {
				    w.object("format", [](Members& f) { f.string("type", "text"); });
			    } else if (s == 1) {
				    w.null("format");
			    }
		    });
	});
}

[[nodiscard]] auto encode(json::CreateRequest const& req, std::mt19937_64& rng) -> std::string {
	auto order = std::array<std::size_t, 14>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
	std::ranges::shuffle(order, rng);
	auto bytes = std::string{};
	auto out = json::StringSink{.bytes = bytes};
	json::write_object(out, [&](Members& w) {
		for (auto const slot : order) {
			switch (slot) {
			case 0:
				if (req.input.size() == 1 && core::alternative<json::MessageItem>(req.input.front()) &&
				    std::get<json::MessageItem>(req.input.front()).role == json::Role::User && model::coin(rng)) {
					w.string("input", std::get<json::MessageItem>(req.input.front()).text);
				} else {
					w.array("input", [&](Elements& items) { for (auto const& it : req.input) { write_item(items, it, rng); } });
				}
				break;
			case 1: if (req.model) { w.string("model", *req.model); } break;
			case 2: write_opt(w, rng, "instructions", req.instructions); break;
			case 3: if (!req.tools.empty() || model::coin(rng)) { w.array("tools", [&](Elements& tools) { for (auto const& tl : req.tools) { write_tool(tools, tl, rng); } }); } break;
			case 4:
				core::match(
				    req.tool_choice,
				    [&](json::ToolChoiceMode mode) {
					    if (mode == json::ToolChoiceMode::Auto && model::coin(rng)) { if (model::coin(rng)) { w.null("tool_choice"); } }
					    else { w.string("tool_choice", choice_spellings[std::to_underlying(mode)]); }
				    },
				    [&](json::ForcedFunction const& fn) { w.object("tool_choice", [&](Members& f) { f.string("name", fn.name); f.string("type", "function"); }); },
				    [&](json::ForcedCustom const& c) { w.object("tool_choice", [&](Members& f) { f.string("type", "custom"); f.string("name", c.name); }); });
				break;
			case 5:
				if (auto const mode = core::alternative<json::TextFormatMode>(req.format); mode && *mode == json::TextFormatMode::Text) {
					if (auto const s = rng() % 5; s == 1) { w.null("text"); }
					else if (s > 1) {
						w.object("text", [&](Members& t) {
							if (s == 3) { t.null("format"); }
							else if (s == 4) { t.object("format", [](Members& f) { f.string("type", "text"); }); if (model::coin(rng)) { t.string("verbosity", "medium"); } }
						});
					}
				} else {
					w.object("text", [&](Members& t) {
						if (model::coin(rng)) { t.null("verbosity"); }
						t.object("format", [&](Members& f) {
							if (core::alternative<json::TextFormatMode>(req.format)) { f.string("type", "json_object"); return; }
							auto const& s = std::get<json::JsonSchemaFormat>(req.format);
							f.json("schema", s.schema); f.string("type", "json_schema"); f.string("name", s.name);
							write_opt(f, rng, "description", s.description);
							if (model::coin(rng)) { f.boolean("strict", model::coin(rng)); }
						});
					});
				}
				break;
			case 6:
				if (req.effort == json::Effort::High && rng() % 4 < 3) {
					if (auto const s = rng() % 3; s == 1) { w.null("reasoning"); }
					else if (s == 2) { w.object("reasoning", [](Members& r) { r.null("effort"); }); }
				} else {
					w.object("reasoning", [&](Members& r) {
						if (model::coin(rng)) { r.null("summary"); r.string("context", model::coin(rng) ? "auto" : "all_turns"); r.string("mode", "standard"); }
						r.string("effort", effort_spellings[std::to_underlying(req.effort)]);
					});
				}
				break;
			case 7: write_opt(w, rng, "max_output_tokens", req.max_output_tokens); break;
			case 8: write_opt(w, rng, "temperature", req.temperature); write_opt(w, rng, "top_p", req.top_p); break;
			case 9:
				write_default_bool(w, rng, "stream", req.delivery == json::Delivery::Stream, false);
				if (req.delivery == json::Delivery::Stream && model::coin(rng)) {
					w.object("stream_options", [&](Members& o) { if (model::coin(rng)) { o.boolean("include_obfuscation", false); } });
				}
				break;
			case 10: write_default_bool(w, rng, "store", req.storage == json::Storage::Stored, true); break;
			case 11: write_opt(w, rng, "previous_response_id", req.previous_response_id); break;
			case 12:
				if (!req.metadata.empty() || model::coin(rng)) { w.object("metadata", [&](Members& pairs) { for (auto const& pair : req.metadata) { pairs.string(pair.key, pair.value); } }); }
				else if (model::coin(rng)) { w.null("metadata"); }
				break;
			default:
				if (model::coin(rng)) {
					w.boolean("background", false); w.boolean("parallel_tool_calls", true); w.string("truncation", "disabled");
					w.string("service_tier", model::coin(rng) ? "auto" : "default"); w.array("include", [](Elements&) {}); w.integer("top_logprobs", 0);
					for (auto const key : {"max_tool_calls", "safety_identifier", "user", "prompt_cache_key", "conversation"}) { w.null(key); }
				}
				break;
			}
		}
	});
	return bytes;
}

[[nodiscard]] auto requests_round_trip(std::uint64_t seed, std::size_t count) -> bool {
	auto rng = engine::testing::generator(seed);
	auto decoder = make_decoder<json::RequestDecoder>();
	auto scratch = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const req = random_request(rng, *scratch);
		auto const body = encode(req, rng);
		auto const decoded = decoder->decode_copy(body);
		if (!decoded || *decoded != req) {
			std::println("request did not decode to itself: {}\n{:?}", decoded ? "different" : json::describe(decoded.error()), body);
			return false;
		}
	}
	return true;
}

/** Parses OpenAI dotted/indexed paths (`input[0].content[1].type`) into `PathStep` vectors for concise refusal tables. */
[[nodiscard]] auto parse_path(std::string_view spec) -> std::vector<P> {
	auto out = std::vector<P>{};
	for (auto i = std::size_t{0}; i < spec.size();) {
		if (spec[i] == '.') {
			++i;
		} else if (spec[i] == '[') {
			auto const close = spec.find(']', i + 1);
			auto const digits = spec.substr(i + 1, close - i - 1);
			auto idx = std::size_t{0};
			std::ignore = std::from_chars(digits.data(), std::to_address(digits.end()), idx);
			out.emplace_back(idx);
			i = close + 1;
		} else {
			auto const end = std::min(spec.size(), spec.find_first_of(".[", i));
			out.emplace_back(std::string{spec.substr(i, end - i)});
			i = end;
		}
	}
	return out;
}

struct Refusal { std::string body; json::DecodeError error; };

[[nodiscard]] auto err(json::DecodeFault fault, std::string_view path) -> json::DecodeError {
	return json::DecodeError{.fault = std::move(fault), .path = parse_path(path)};
}
[[nodiscard]] auto with(std::string_view m) -> std::string { return std::format(R"({{"input":"hi",{}}})", m); }
[[nodiscard]] auto item(std::string_view b) -> std::string { return std::format(R"({{"input":[{}]}})", b); }
[[nodiscard]] auto tool(std::string_view b) -> std::string { return std::format(R"({{"input":"hi","tools":[{}]}})", b); }

[[nodiscard]] auto check_refusals(auto& decoder, std::span<Refusal const> refusals) -> bool {
	return std::ranges::all_of(refusals, [&decoder](Refusal const& refusal) {
		auto const decoded = decoder.decode_copy(refusal.body);
		if (decoded || decoded.error() != refusal.error) {
			std::println("{} -> {}", refusal.body, decoded ? std::string{"accepted"} : json::describe(decoded.error()));
			return false;
		}
		return true;
	});
}

[[nodiscard]] auto refusals_name_the_member() -> bool {
	using VCase = std::tuple<std::string_view, Violation, std::string_view>;
	using SCase = std::tuple<std::string_view, Expected, Kind, std::string_view>;
	auto const served_efforts = json::DecodeFault{json::UnsupportedValue{.supported = {"none", "low", "high", "xhigh"}}};
	auto many_pairs = std::string{};
	for (auto i = std::size_t{0}; i <= json::max_metadata_pairs; ++i) {
		many_pairs += std::format(R"({}"k{}":"v")", i == 0 ? "" : ",", i);
	}
	auto const long_key = std::string(json::max_metadata_key_bytes + 1, 'k');
	auto const long_value = std::string(json::max_metadata_value_bytes + 1, 'v');
	auto constexpr root_v = std::array{
	    VCase{R"("frobnicate":1)", Violation::UnknownField, "frobnicate"},         VCase{R"("messages":[])", Violation::UnknownField, "messages"},
	    VCase{R"("seed":1)", Violation::UnknownField, "seed"},                     VCase{R"("user":"u")", Violation::Deprecated, "user"},
	    VCase{R"("prompt_cache_retention":"24h")", Violation::Deprecated, "prompt_cache_retention"},
	    VCase{R"("reasoning":{"generate_summary":"auto"})", Violation::Deprecated, "reasoning.generate_summary"},
	    VCase{R"("reasoning":{"effort":"turbo"})", Violation::UnknownValue, "reasoning.effort"},
	    VCase{R"("reasoning":{"summary":"auto"})", Violation::Unsupported, "reasoning.summary"},
	    VCase{R"("reasoning":{"context":"current_turn"})", Violation::Unsupported, "reasoning.context"},
	    VCase{R"("reasoning":{"budget":5})", Violation::UnknownField, "reasoning.budget"},
	    VCase{R"("background":true)", Violation::Unsupported, "background"},       VCase{R"("conversation":"conv_1")", Violation::Unsupported, "conversation"},
	    VCase{R"("prompt":{"id":"p"})", Violation::Unsupported, "prompt"},         VCase{R"("include":["reasoning.encrypted_content"])", Violation::Unsupported, "include"},
	    VCase{R"("truncation":"auto")", Violation::Unsupported, "truncation"},     VCase{R"("service_tier":"flex")", Violation::Unsupported, "service_tier"},
	    VCase{R"("parallel_tool_calls":false)", Violation::Unsupported, "parallel_tool_calls"}, VCase{R"("max_tool_calls":3)", Violation::Unsupported, "max_tool_calls"},
	    VCase{R"("prompt_cache_key":"k")", Violation::Unsupported, "prompt_cache_key"}, VCase{R"("top_logprobs":2)", Violation::Unsupported, "top_logprobs"},
	    VCase{R"("stream":true,"stream_options":{"include_obfuscation":true})", Violation::Unsupported, "stream_options.include_obfuscation"},
	    VCase{R"("stream":true,"stream_options":{"include_usage":true})", Violation::UnknownField, "stream_options.include_usage"},
	    VCase{R"("tool_choice":"maybe")", Violation::UnknownValue, "tool_choice"}, VCase{R"("tool_choice":{"type":"function"})", Violation::MissingField, "tool_choice.name"},
	    VCase{R"("tool_choice":{"type":"allowed_tools","mode":"auto","tools":[]})", Violation::Unsupported, "tool_choice.type"},
	    VCase{R"("tool_choice":{"type":"web_search_preview"})", Violation::Unsupported, "tool_choice.type"},
	    VCase{R"("tool_choice":{"type":"function","function":{"name":"f"}})", Violation::UnknownField, "tool_choice.function"},
	    VCase{R"("text":{"format":{"type":"xml"}})", Violation::UnknownValue, "text.format.type"},
	    VCase{R"("text":{"format":{"type":"json_schema","name":"n"}})", Violation::MissingField, "text.format.schema"},
	    VCase{R"("text":{"format":{"type":"json_schema","schema":{}}})", Violation::MissingField, "text.format.name"},
	    VCase{R"("text":{"format":{"type":"json_object","name":"n"}})", Violation::UnknownField, "text.format.name"},
	    VCase{R"("text":{"verbosity":"high"})", Violation::Unsupported, "text.verbosity"}, VCase{R"("text":{"style":"terse"})", Violation::UnknownField, "text.style"},
	    VCase{R"("response_format":{"type":"text"})", Violation::UnknownField, "response_format"},
	};
	auto constexpr item_v = std::array{
	    VCase{R"({"type":"web_search_call","id":"w"})", Violation::Unsupported, "input[0].type"},   VCase{R"({"type":"item_reference","id":"r"})", Violation::Unsupported, "input[0].type"},
	    VCase{R"({"type":"wat"})", Violation::UnknownValue, "input[0].type"},                       VCase{R"({"content":"x"})", Violation::MissingField, "input[0].type"},
	    VCase{R"({"type":"message","content":"x"})", Violation::MissingField, "input[0].role"},     VCase{R"({"role":"robot","content":"x"})", Violation::UnknownValue, "input[0].role"},
	    VCase{R"({"role":"user"})", Violation::MissingField, "input[0].content"},                   VCase{R"({"role":"user","content":"x","tool_call_id":"c"})", Violation::UnknownField, "input[0].tool_call_id"},
	    VCase{R"({"role":"user","content":"x","status":"in_progress"})", Violation::Unsupported, "input[0].status"},
	    VCase{R"({"role":"user","content":"x","phase":"final_answer"})", Violation::Unsupported, "input[0].phase"},
	    VCase{R"({"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_image","image_url":"u"}]})", Violation::Unsupported, "input[0].content[1].type"},
	    VCase{R"({"role":"user","content":[{"type":"input_file","file_id":"f"}]})", Violation::Unsupported, "input[0].content[0].type"},
	    VCase{R"({"role":"assistant","content":[{"type":"refusal","refusal":"no"}]})", Violation::Unsupported, "input[0].content[0].type"},
	    VCase{R"({"role":"user","content":[{"type":"output_text","text":"a"}]})", Violation::UnknownValue, "input[0].content[0].type"},
	    VCase{R"({"role":"user","content":[{"type":"sticker"}]})", Violation::UnknownValue, "input[0].content[0].type"},
	    VCase{R"({"role":"user","content":[{"text":"a"}]})", Violation::MissingField, "input[0].content[0].type"},
	    VCase{R"({"role":"user","content":[{"type":"input_text"}]})", Violation::MissingField, "input[0].content[0].text"},
	    VCase{R"({"role":"user","content":[{"type":"input_text","text":"a","cache_control":{}}]})", Violation::UnknownField, "input[0].content[0].cache_control"},
	    VCase{R"({"role":"user","content":[{"type":"input_text","text":"a","prompt_cache_breakpoint":{"mode":"explicit"}}]})", Violation::Unsupported, "input[0].content[0].prompt_cache_breakpoint"},
	    VCase{R"({"role":"assistant","content":[{"type":"output_text","text":"a","annotations":[{"type":"url_citation"}]}]})", Violation::Unsupported, "input[0].content[0].annotations"},
	    VCase{R"({"type":"function_call","call_id":"c","name":"f"})", Violation::MissingField, "input[0].arguments"},
	    VCase{R"({"type":"function_call","name":"f","arguments":"{}"})", Violation::MissingField, "input[0].call_id"},
	    VCase{R"({"type":"function_call","call_id":"c","name":"f","arguments":"{}","caller":{"type":"program","caller_id":"p"}})", Violation::Unsupported, "input[0].caller"},
	    VCase{R"({"type":"function_call","call_id":"c","name":"f","arguments":"{}","namespace":"n"})", Violation::Unsupported, "input[0].namespace"},
	    VCase{R"({"type":"function_call","call_id":"c","name":"f","arguments":"{}","output":"o"})", Violation::UnknownField, "input[0].output"},
	    VCase{R"({"type":"function_call_output","output":"x"})", Violation::MissingField, "input[0].call_id"},
	    VCase{R"({"type":"function_call_output","call_id":"c"})", Violation::MissingField, "input[0].output"},
	    VCase{R"({"type":"function_call_output","call_id":"c","output":"o","name":"f"})", Violation::Unsupported, "input[0].name"},
	    VCase{R"({"type":"function_call_output","call_id":"c","output":[{"type":"input_image","image_url":"u"}]})", Violation::Unsupported, "input[0].output[0].type"},
	    VCase{R"({"type":"custom_tool_call","call_id":"c","name":"t"})", Violation::MissingField, "input[0].input"},
	    VCase{R"({"type":"custom_tool_call","call_id":"c","name":"t","input":"i","status":"completed"})", Violation::UnknownField, "input[0].status"},
	    VCase{R"({"type":"custom_tool_call_output","call_id":"c","output":"o","name":"t"})", Violation::UnknownField, "input[0].name"},
	    VCase{R"({"type":"reasoning","summary":[{"type":"summary_text","text":"s"}]})", Violation::Unsupported, "input[0].summary"},
	    VCase{R"({"type":"reasoning","encrypted_content":"e"})", Violation::Unsupported, "input[0].encrypted_content"},
	    VCase{R"({"type":"reasoning","role":"assistant"})", Violation::UnknownField, "input[0].role"},
	    VCase{R"({"type":"reasoning","content":[{"type":"input_text","text":"x"}]})", Violation::UnknownValue, "input[0].content[0].type"},
	};
	auto constexpr tool_v = std::array{
	    VCase{R"({"type":"web_search"})", Violation::Unsupported, "tools[0].type"},       VCase{R"({"type":"mcp","server_label":"s"})", Violation::Unsupported, "tools[0].type"},
	    VCase{R"({"type":"magic"})", Violation::UnknownValue, "tools[0].type"},           VCase{R"({"name":"f"})", Violation::MissingField, "tools[0].type"},
	    VCase{R"({"type":"function","name":"f","parameters":null})", Violation::MissingField, "tools[0].strict"},
	    VCase{R"({"type":"function","name":"f","strict":true})", Violation::MissingField, "tools[0].parameters"},
	    VCase{R"({"type":"function","parameters":null,"strict":true})", Violation::MissingField, "tools[0].name"},
	    VCase{R"({"type":"function","name":"f","parameters":null,"strict":true,"defer_loading":true})", Violation::Unsupported, "tools[0].defer_loading"},
	    VCase{R"({"type":"function","name":"f","parameters":null,"strict":true,"allowed_callers":["programmatic"]})", Violation::Unsupported, "tools[0].allowed_callers"},
	    VCase{R"({"type":"function","name":"f","parameters":null,"strict":true,"output_schema":{}})", Violation::Unsupported, "tools[0].output_schema"},
	    VCase{R"({"type":"function","name":"f","parameters":null,"strict":true,"function":{}})", Violation::UnknownField, "tools[0].function"},
	    VCase{R"({"type":"function","name":"f","parameters":null,"strict":true,"format":null})", Violation::UnknownField, "tools[0].format"},
	    VCase{R"({"type":"custom","name":"c","parameters":{}})", Violation::UnknownField, "tools[0].parameters"}, VCase{R"({"type":"custom"})", Violation::MissingField, "tools[0].name"},
	    VCase{R"({"type":"custom","name":"c","format":{"type":"grammar","syntax":"ebnf","definition":"x"}})", Violation::UnknownValue, "tools[0].format.syntax"},
	    VCase{R"({"type":"custom","name":"c","format":{"type":"grammar","syntax":"lark"}})", Violation::MissingField, "tools[0].format.definition"},
	    VCase{R"({"type":"custom","name":"c","format":{"type":"grammar","definition":"x"}})", Violation::MissingField, "tools[0].format.syntax"},
	    VCase{R"({"type":"custom","name":"c","format":{"type":"text","definition":"x"}})", Violation::UnknownField, "tools[0].format.definition"},
	    VCase{R"({"type":"custom","name":"c","format":{"type":"grammar","grammar":{"syntax":"lark","definition":"x"}}})", Violation::UnknownField, "tools[0].format.grammar"},
	    VCase{R"({"type":"custom","name":"c","format":{"type":"cfg"}})", Violation::UnknownValue, "tools[0].format.type"},
	};
	auto constexpr shapes = std::array{
	    SCase{R"([])", Expected::Object, Kind::Array, ""},                           SCase{R"({"input":3})", Expected::Input, Kind::Integer, "input"},
	    SCase{R"({"input":"hi","model":null})", Expected::String, Kind::Null, "model"}, SCase{R"({"input":"hi","max_output_tokens":5.5})", Expected::Integer, Kind::Real, "max_output_tokens"},
	    SCase{R"({"input":"hi","temperature":"hot"})", Expected::Number, Kind::String, "temperature"}, SCase{R"({"input":"hi","stream":"yes"})", Expected::Boolean, Kind::String, "stream"},
	    SCase{R"({"input":"hi","metadata":{"k":1}})", Expected::String, Kind::Integer, "metadata.k"}, SCase{R"({"input":"hi","tool_choice":3})", Expected::ToolChoice, Kind::Integer, "tool_choice"},
	    SCase{R"({"input":"hi","text":{"format":{"type":"json_schema","name":"n","schema":[]}}})", Expected::Object, Kind::Array, "text.format.schema"},
	    SCase{R"({"input":[{"role":"user","content":7}]})", Expected::Content, Kind::Integer, "input[0].content"},
	    SCase{R"({"input":[{"type":"function_call","call_id":"c","name":"f","arguments":"[1]"}]})", Expected::Object, Kind::Array, "input[0].arguments"},
	    SCase{R"({"input":[{"type":"function_call","call_id":"c","name":"f","arguments":{}}]})", Expected::String, Kind::Object, "input[0].arguments"},
	    SCase{R"({"input":[{"type":"reasoning","content":"x"}]})", Expected::Array, Kind::String, "input[0].content"},
	    SCase{R"({"input":"hi","tools":[{"type":"function","name":"f","parameters":[],"strict":true}]})", Expected::Object, Kind::Array, "tools[0].parameters"},
	    SCase{R"({"input":"hi","tools":[{"type":"function","name":"f","parameters":null,"strict":"yes"}]})", Expected::Boolean, Kind::String, "tools[0].strict"},
	};
	auto refusals = std::vector<Refusal>{
	    {.body = R"({})", .error = err(Violation::MissingField, "input")},
	    {.body = R"({"input":"x"} x)", .error = err(json::ParseError{.fault = json::ParseFault::TrailingContent}, "")},
	    {.body = R"({"input":[)", .error = err(json::ParseError{.fault = json::ParseFault::Truncated}, "")},
	    {.body = R"({"input":"x","input":"y"})", .error = err(json::ParseError{.fault = json::ParseFault::DuplicateKey}, "")},
	    {.body = item(R"({"type":"function_call","call_id":"c","name":"f","arguments":"{\"a\":"})"), .error = err(json::ParseError{.fault = json::ParseFault::Truncated}, "input[0].arguments")},
	    {.body = item(R"({"type":"function_call","call_id":"c","name":"f","arguments":"{\"a\":1,\"a\":2}"})"), .error = err(json::ParseError{.fault = json::ParseFault::DuplicateKey}, "input[0].arguments")},
	    {.body = with(R"("reasoning":{"effort":"minimal"})"), .error = err(served_efforts, "reasoning.effort")},
	    {.body = with(R"("reasoning":{"effort":"medium"})"), .error = err(served_efforts, "reasoning.effort")},
	    {.body = with(R"("reasoning":{"effort":"max"})"), .error = err(served_efforts, "reasoning.effort")},
	    {.body = with(R"("stream_options":{})"), .error = err(json::Conflict{.other = "stream"}, "stream_options")},
	    {.body = with(std::format(R"("metadata":{{{}}})", many_pairs)), .error = err(json::TooMany{.limit = json::max_metadata_pairs}, "metadata")},
	    {.body = with(std::format(R"("metadata":{{"{}":"v"}})", long_key)), .error = err(json::TooLong{.limit = json::max_metadata_key_bytes}, "metadata." + long_key)},
	    {.body = with(std::format(R"("metadata":{{"k":"{}"}})", long_value)), .error = err(json::TooLong{.limit = json::max_metadata_value_bytes}, "metadata.k")},
	};
	auto const push_v = [&](auto const& table, auto const& wrap) {
		for (auto const& [body, v, path] : table) {
			refusals.push_back(Refusal{.body = wrap(body), .error = err(v, path)});
		}
	};
	push_v(root_v, with);
	push_v(item_v, item);
	push_v(tool_v, tool);
	for (auto const& [body, exp, found, path] : shapes) {
		refusals.push_back(Refusal{.body = std::string{body}, .error = err(json::WrongShape{.expected = exp, .found = found}, path)});
	}
	auto rng = engine::testing::generator(7);
	for (auto i = std::size_t{0}; i < 64; ++i) {
		auto const key = std::format("x_unknown_{}", rng() % 100000);
		refusals.push_back(Refusal{.body = with(std::format(R"("{}":1)", key)), .error = err(Violation::UnknownField, key)});
	}
	auto decoder = make_decoder<json::RequestDecoder>();
	return check_refusals(*decoder, refusals);
}

[[nodiscard]] auto absent_members_take_the_defaults() -> bool {
	auto decoder = make_decoder<json::RequestDecoder>();
	auto const d = decoder->decode_copy(R"({"input":"hello"})");
	return d && d->input == std::vector<json::InputItem>{json::MessageItem{.role = json::Role::User, .text = "hello"}} &&
	       d->tool_choice == json::ToolChoice{json::ToolChoiceMode::Auto} && d->format == json::TextFormat{json::TextFormatMode::Text} &&
	       d->effort == json::Effort::High && d->storage == json::Storage::Stored && d->delivery == json::Delivery::Whole && !d->model &&
	       !d->instructions && d->tools.empty() && d->metadata.empty() && !d->max_output_tokens && !d->temperature && !d->top_p && !d->previous_response_id;
}

[[nodiscard]] auto mutated_requests_handled(std::uint64_t seed, std::size_t count) -> bool {
	auto rng = engine::testing::generator(seed);
	auto decoder = make_decoder<json::RequestDecoder>();
	auto scratch = model::make_reader();
	auto refused = std::size_t{0};
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto body = encode(random_request(rng, *scratch), rng);
		for (auto edits = 1 + (rng() % 3); edits > 0 && !body.empty(); --edits) {
			auto const pos = rng() % body.size();
			auto constexpr bytes = std::string_view{"{}[],:\"\\0tfn \x80"};
			if (model::coin(rng)) {
				body[pos] = bytes[rng() % bytes.size()];
			} else {
				body.erase(pos, 1);
			}
		}
		refused += decoder->decode_copy(body).has_value() ? 0 : 1;
	}
	return refused > 0;
}

[[nodiscard]] auto chat_requests_decode_all_fields() -> bool {
	auto decoder = make_decoder<json::ChatRequestDecoder>();
	auto const body = std::string_view{R"({"model":"Qwen4-35B-A3B","messages":[{"role":"system","content":"be concise"},)"
	                                   R"({"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]},)"
	                                   R"({"role":"assistant","reasoning_content":"hmm","content":null,"tool_calls":[)"
	                                   R"({"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}}]},)"
	                                   R"({"role":"tool","tool_call_id":"call_1","content":"sunny"}],)"
	                                   R"("tools":[{"type":"function","function":{"name":"get_weather","description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true}}],)"
	                                   R"("tool_choice":{"type":"function","function":{"name":"get_weather"}},)"
	                                   R"("response_format":{"type":"json_schema","json_schema":{"name":"ans","description":"structured","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}},"strict":true}},)"
	                                   R"("reasoning_effort":"high","max_completion_tokens":128,"temperature":0.5,"top_p":0.9,"seed":42,"stop":["END","\n\n"],"stream":true,"stream_options":{"include_usage":true},"logprobs":true,"top_logprobs":5})"};
	auto const d = decoder->decode_copy(body);
	auto const off = decoder->decode_copy(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off","max_tokens":16,"stop":"STOP"})");
	if (!d || !off) {
		return false;
	}
	auto const forced = core::alternative<json::ForcedFunction>(d->tool_choice);
	auto const schema = core::alternative<json::JsonSchemaFormat>(d->format);
	auto const asst = d->messages.size() == 4 ? core::alternative<json::ChatAssistantMessage>(d->messages[2]) : std::nullopt;
	auto const lp_ok = [&] {
		struct Case { std::string_view extra; json::Logprobs lp; std::optional<std::int64_t> top; };
		auto constexpr cases = std::array{
		    Case{.extra = R"("logprobs":false,"top_logprobs":null)", .lp = json::Logprobs::Off, .top = std::nullopt},
		    Case{.extra = R"("logprobs":null,"top_logprobs":null)", .lp = json::Logprobs::Off, .top = std::nullopt},
		    Case{.extra = R"("logprobs":true)", .lp = json::Logprobs::On, .top = std::nullopt},
		    Case{.extra = R"("logprobs":true,"top_logprobs":null)", .lp = json::Logprobs::On, .top = std::nullopt},
		    Case{.extra = R"("logprobs":true,"top_logprobs":0)", .lp = json::Logprobs::On, .top = 0},
		    Case{.extra = R"("logprobs":true,"top_logprobs":20)", .lp = json::Logprobs::On, .top = 20},
		    Case{.extra = R"("logprobs":true,"top_logprobs":21)", .lp = json::Logprobs::On, .top = 21},
		    Case{.extra = R"("logprobs":true,"top_logprobs":-1)", .lp = json::Logprobs::On, .top = -1},
		};
		return std::ranges::all_of(cases, [&](Case const& c) {
			auto const got = decoder->decode_copy(std::format(R"({{"messages":[{{"role":"user","content":"hi"}}],{}}})", c.extra));
			return got && got->logprobs == c.lp && got->top_logprobs == c.top;
		});
	}();
	return json::max_top_logprobs == 20 && lp_ok && d->model == "Qwen4-35B-A3B" && d->messages.size() == 4 &&
	       std::get<json::ChatUserMessage>(d->messages[1]).text == "hello world" && asst && asst->reasoning == "hmm" &&
	       asst->content.empty() && asst->tool_calls.size() == 1 && asst->tool_calls[0].name == "get_weather" &&
	       std::get<json::ChatToolMessage>(d->messages[3]).tool_call_id == "call_1" && d->tools.size() == 1 && d->tools[0].name == "get_weather" &&
	       forced && forced->name == "get_weather" && schema && schema->name == "ans" && d->effort == json::Effort::High &&
	       d->max_completion_tokens == 128 && d->limit_field == json::TokenLimitField::MaxCompletionTokens && d->temperature == 0.5 &&
	       d->top_p == 0.9 && d->seed == 42 && d->stop == std::vector<std::string>{"END", "\n\n"} && d->delivery == json::Delivery::Stream &&
	       d->include_usage == json::IncludeUsage::Yes && d->logprobs == json::Logprobs::On && d->top_logprobs == 5 &&
	       off->effort == json::Effort::None && off->max_completion_tokens == 16 &&
	       off->limit_field == json::TokenLimitField::MaxTokens && off->stop == std::vector<std::string>{"STOP"} &&
	       off->delivery == json::Delivery::Whole && off->include_usage == json::IncludeUsage::No &&
	       off->logprobs == json::Logprobs::Off && !off->top_logprobs;
}

[[nodiscard]] auto chat_refusals_name_the_member() -> bool {
	auto decoder = make_decoder<json::ChatRequestDecoder>();
	auto const served = json::DecodeFault{json::UnsupportedValue{.supported = {"off", "none", "low", "high", "xhigh"}}};
	auto const chat = [](std::string_view m) { return std::format(R"({{"messages":[{{"role":"user","content":"hi"}}],{}}})", m); };
	auto const refusals = std::vector<Refusal>{
	    {.body = R"({})", .error = err(Violation::MissingField, "messages")},
	    {.body = chat(R"("frobnicate":1)"), .error = err(Violation::UnknownField, "frobnicate")},
	    {.body = chat(R"("max_tokens":10,"max_completion_tokens":20)"), .error = err(json::Conflict{.other = "max_tokens"}, "max_completion_tokens")},
	    {.body = chat(R"("stream_options":{"include_usage":true})"), .error = err(json::Conflict{.other = "stream"}, "stream_options")},
	    {.body = chat(R"("top_logprobs":5)"), .error = err(json::Conflict{.other = "logprobs"}, "top_logprobs")},
	    {.body = chat(R"("logprobs":false,"top_logprobs":0)"), .error = err(json::Conflict{.other = "logprobs"}, "top_logprobs")},
	    {.body = chat(R"("logprobs":"yes")"), .error = err(json::WrongShape{.expected = Expected::Boolean, .found = Kind::String}, "logprobs")},
	    {.body = chat(R"("logprobs":true,"top_logprobs":1.5)"), .error = err(json::WrongShape{.expected = Expected::Integer, .found = Kind::Real}, "top_logprobs")},
	    {.body = chat(R"("logprobs":true,"top_logprobs":"5")"), .error = err(json::WrongShape{.expected = Expected::Integer, .found = Kind::String}, "top_logprobs")},
	    {.body = chat(R"("logprobs":true,"top_logprobs":true)"), .error = err(json::WrongShape{.expected = Expected::Integer, .found = Kind::Boolean}, "top_logprobs")},
	    {.body = chat(R"("stop":["a","b","c","d","e"])"), .error = err(json::TooMany{.limit = json::max_stop_sequences}, "stop")},
	    {.body = chat(R"("stop":42)"), .error = err(json::WrongShape{.expected = Expected::Stop, .found = Kind::Integer}, "stop")},
	    {.body = chat(R"("reasoning_effort":"minimal")"), .error = err(served, "reasoning_effort")},
	    {.body = chat(R"("reasoning_effort":"medium")"), .error = err(served, "reasoning_effort")},
	    {.body = chat(R"("n":2)"), .error = err(Violation::Unsupported, "n")},
	    {.body = R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})", .error = err(Violation::Unsupported, "messages[0].content[0].type")},
	};
	return check_refusals(*decoder, refusals);
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	return t::run(argc, argv, "json.request",
	              {
	                  t::test("requests_round_trip_seed_1", [](t::Context& ctx) { ctx.expect(requests_round_trip(1, 3000), "generated requests round-trip"); }),
	                  t::test("requests_round_trip_seed_2", [](t::Context& ctx) { ctx.expect(requests_round_trip(2, 3000), "generated requests round-trip"); }),
	                  t::test("refusals_name_the_member", [](t::Context& ctx) { ctx.expect(refusals_name_the_member(), "refusals report fault and member path"); }),
	                  t::test("absent_members_take_defaults", [](t::Context& ctx) { ctx.expect(absent_members_take_the_defaults(), "absent members take sdk defaults"); }),
	                  t::test("mutated_requests_handled_seed_3", [](t::Context& ctx) { ctx.expect(mutated_requests_handled(3, 4000), "mutated requests fail cleanly"); }),
	                  t::test("chat_requests_decode_all_fields", [](t::Context& ctx) { ctx.expect(chat_requests_decode_all_fields(), "chat requests decode all fields"); }),
	                  t::test("chat_refusals_name_the_member", [](t::Context& ctx) { ctx.expect(chat_refusals_name_the_member(), "chat refusals report fault and path"); }),
	              });
}
