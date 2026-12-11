// SPDX-License-Identifier: AGPL-3.0-only
export module engine.chat:reply;

import std;
import engine.core;
import engine.json;
import engine.tokenizer;
import :dumps;
import :cast;
import :conversation;

namespace engine::chat {

export struct ReasoningDelta { std::string text; [[nodiscard]] auto operator==(ReasoningDelta const&) const -> bool = default; };
export struct ContentDelta { std::string text; [[nodiscard]] auto operator==(ContentDelta const&) const -> bool = default; };
export struct ToolCallStart { std::size_t index; std::string name; [[nodiscard]] auto operator==(ToolCallStart const&) const -> bool = default; };
export struct ToolCallDelta { std::size_t index; std::string text; [[nodiscard]] auto operator==(ToolCallDelta const&) const -> bool = default; };
export struct ToolCallEnd { std::size_t index; std::string arguments; [[nodiscard]] auto operator==(ToolCallEnd const&) const -> bool = default; };

export using Event = std::variant<ReasoningDelta, ContentDelta, ToolCallStart, ToolCallDelta, ToolCallEnd>;

export struct [[nodiscard]] ParseError {
	std::variant<json::ReadError, tokenizer::DecodeError> cause;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return std::visit([](auto const& error) { return error.retry(); }, cause);
	}
	[[nodiscard]] auto operator==(ParseError const&) const -> bool = default;
};

struct Signature {
	std::string name;
	std::vector<ParameterCasts> parameters;
};

struct Casting {
	std::vector<Signature> signatures;
	json::Reader<json::fragment_bounds> reader;

	[[nodiscard]] auto casts(std::string_view tool, std::string_view parameter) const -> std::span<Cast const> {
		auto const rev = signatures | std::views::reverse;
		auto const named = std::ranges::find(rev, tool, &Signature::name);
		if (named == std::ranges::end(rev)) {
			return {};
		}
		auto const found = std::ranges::find(named->parameters, parameter, &ParameterCasts::name);
		return found == named->parameters.end() ? std::span<Cast const>{} : std::span<Cast const>{found->casts};
	}
};

enum class Field : std::uint8_t { Reasoning, Content };
enum class Segment : std::uint8_t { Fresh, Started };
enum class ObjectBrace : std::uint8_t { Unopened, Opened };
enum class Feed : std::uint8_t { Open, Ended };
enum class HeaderMatch : std::uint8_t { Complete, Partial, Invalid };

struct InText { Field field; Segment segment; };
struct OpeningCall { std::string before; Segment origin_segment; std::string header; };
struct SeekingParameter {};
struct StreamingString {};
struct BufferingCast { std::string name; std::string value; };
struct SkippingDuplicate {};
struct ClosedBody {};

using CallStream = std::variant<SeekingParameter, StreamingString, BufferingCast, SkippingDuplicate, ClosedBody>;

struct InCall {
	std::size_t index;
	std::string name;
	std::string body;
	std::string tail;
	std::vector<std::string> seen_params;
	ObjectBrace brace;
	CallStream stream;
};

using Region = std::variant<InText, OpeningCall, InCall>;

struct ParsedHeader { HeaderMatch match; std::size_t end; std::string_view name; };

/** Checks `\r?\n<function=(?P<name>.*?)>` at the front of `text` after `Added::tool_call`. */
[[nodiscard]] auto match_function_header(std::string_view text, Feed input) -> ParsedHeader {
	auto const invalid = ParsedHeader{.match = HeaderMatch::Invalid, .end = 0, .name = {}};
	auto const partial = ParsedHeader{.match = input == Feed::Open ? HeaderMatch::Partial : HeaderMatch::Invalid, .end = 0, .name = {}};
	auto const nl = text.starts_with("\r\n") ? std::optional<std::size_t>{2}
	                : text.starts_with('\n') ? std::optional<std::size_t>{1}
	                                         : std::nullopt;
	if (!nl) {
		return text.empty() || text == "\r" ? partial : invalid;
	}
	auto constexpr prefix = std::string_view{"<function="};
	auto const rest = text.substr(*nl);
	if (!rest.starts_with(prefix)) {
		return prefix.starts_with(rest) ? partial : invalid;
	}
	auto const name_at = *nl + prefix.size();
	auto const stop = text.find('>', name_at);
	return stop == std::string_view::npos ? partial
	                                      : ParsedHeader{.match = HeaderMatch::Complete, .end = stop + 1, .name = text.substr(name_at, stop - name_at)};
}

struct Written { std::string_view name; std::string_view text; };
struct ParamHeaderEnd { std::size_t gt; std::size_t value_begin; };
struct CloserHit { std::size_t position; std::size_t consumed; };

[[nodiscard]] auto find_param_header_end(std::string_view text, std::size_t from) -> std::optional<ParamHeaderEnd> {
	for (auto gt = text.find('>', from); gt != std::string_view::npos; gt = text.find('>', gt + 1)) {
		auto const rest = text.substr(gt + 1);
		if (rest.starts_with('\n') || rest.starts_with("\r\n")) {
			return ParamHeaderEnd{.gt = gt, .value_begin = gt + (rest.starts_with('\n') ? 2 : 3)};
		}
	}
	return std::nullopt;
}

/** Finds the first `\r?\n</parameter>` whose line break lies within `[from, ...)`. */
[[nodiscard]] auto find_param_close(std::string_view text, std::size_t from) -> std::optional<CloserHit> {
	auto constexpr close = std::string_view{"</parameter>"};
	for (auto search = from; search < text.size();) {
		auto const tag = text.find(close, search);
		if (tag == std::string_view::npos) {
			return std::nullopt;
		}
		if (tag > from && text[tag - 1] == '\n') {
			auto const pos = tag >= from + 2 && text[tag - 2] == '\r' ? tag - 2 : tag - 1;
			return CloserHit{.position = pos, .consumed = tag + close.size() - pos};
		}
		search = tag + close.size();
	}
	return std::nullopt;
}

/** Extracts `<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>`; repeated keys keep first position, last value. */
[[nodiscard]] auto written_parameters(std::string_view body) -> std::vector<Written> {
	auto constexpr open = std::string_view{"<parameter="};
	auto out = std::vector<Written>{};
	for (auto at = body.find(open); at != std::string_view::npos;) {
		auto const name_begin = at + open.size();
		auto const header = find_param_header_end(body, name_begin);
		auto const closer = header ? find_param_close(body, header->value_begin) : std::nullopt;
		if (!header || !closer) {
			break;
		}
		auto const param = Written{.name = body.substr(name_begin, header->gt - name_begin),
		                           .text = body.substr(header->value_begin, closer->position - header->value_begin)};
		if (auto const same = std::ranges::find(out, param.name, &Written::name); same == out.end()) {
			out.push_back(param);
		} else {
			same->text = param.text;
		}
		at = body.find(open, closer->position + closer->consumed);
	}
	return out;
}

inline constexpr auto seeking_tags = std::to_array<std::string_view>({"<parameter=", "</function>"});
inline constexpr auto param_close_tags = std::to_array<std::string_view>({"\r\n</parameter>", "\n</parameter>"});

/** Earliest index in `text` whose non-empty suffix is a prefix of any tag in `tags`, or `text.size()` if none. */
[[nodiscard]] auto suffix_hold(std::string_view text, std::span<std::string_view const> tags) -> std::size_t {
	auto longest = std::size_t{0};
	for (auto const tag : tags) {
		longest = std::max(longest, tag.size());
	}
	auto const start = text.size() >= longest ? text.size() - (longest - 1) : std::size_t{0};
	for (auto at = start; at < text.size(); ++at) {
		auto const suffix = text.substr(at);
		if (std::ranges::any_of(tags, [suffix](std::string_view tag) { return tag.starts_with(suffix); })) {
			return at;
		}
	}
	return text.size();
}

auto emit_delta(std::vector<Event>& events, std::size_t index, std::string delta) -> void {
	if (!delta.empty()) {
		events.emplace_back(ToolCallDelta{.index = index, .text = std::move(delta)});
	}
}

[[nodiscard]] constexpr auto opening_field(Thinking thinking) -> Field {
	switch (thinking) {
	case Thinking::Enabled: return Field::Reasoning;
	case Thinking::Disabled: return Field::Content;
	}
	std::unreachable();
}

/**
 * Token-ID turn and tool parser: transitions between reasoning, content, and tool-call states strictly on special added
 * token IDs (`think`, `think_end`, `tool_call`, `tool_call_end`, `im_end`, `endoftext`), never by scanning decoded text.
 */
export class Parser {
public:
	[[nodiscard]] static auto make(std::span<json::Tool const> tools, Thinking thinking) -> core::Result<Parser, json::ReadError> {
		auto const region = InText{.field = opening_field(thinking), .segment = Segment::Fresh};
		if (tools.empty()) {
			return Parser{region, std::nullopt};
		}
		return json::Reader<json::fragment_bounds>::make().and_then([&](auto reader) -> core::Result<Parser, json::ReadError> {
			auto signatures = std::vector<Signature>{};
			for (auto const& tool : tools) {
				auto sig = Signature{.name = tool.name, .parameters = {}};
				if (auto const fn = core::alternative<json::FunctionTool>(tool.input); fn && fn->parameters) {
					auto casts = parameter_casts(reader, fn->parameters->text());
					if (!casts) {
						return std::unexpected(casts.error());
					}
					sig.parameters = *std::move(casts);
				}
				signatures.push_back(std::move(sig));
			}
			return Parser{region, Casting{.signatures = std::move(signatures), .reader = std::move(reader)}};
		});
	}

	/** Consumes one generated token id and returns all final events it produced. On error nothing changes. */
	[[nodiscard]] auto push(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token)
	    -> core::Result<std::vector<Event>, tokenizer::DecodeError> {
		core::invariant(stream_ == Feed::Open);
		if (!tokenizer.token(token)) {
			return std::unexpected(tokenizer::DecodeError{.id = token});
		}
		auto events = std::vector<Event>{};
		if (auto const special = tokenizer::added(token); special && handle_special(*special, events)) {
			return events;
		}
		auto const piece = detokenizer_.push(tokenizer, token);
		if (!piece) {
			return std::unexpected(piece.error());
		}
		if (!piece->empty()) {
			feed_text(events, *piece, Feed::Open);
		}
		return events;
	}

	/** Ends the reply: flushes held partial UTF-8 bytes and whitespace, and closes any open tool call. */
	[[nodiscard]] auto finish(tokenizer::Tokenizer const& /*tokenizer*/) -> std::vector<Event> {
		core::invariant(stream_ == Feed::Open);
		stream_ = Feed::Ended;
		auto events = std::vector<Event>{};
		flush_utf8(events);
		if (std::holds_alternative<OpeningCall>(region_)) {
			step_opening(events, Feed::Ended);
		}
		core::match(
		    region_,
		    [&](InText const&) { end_text_segment(events); },
		    [&](InCall const&) { close_call(events); },
		    [](OpeningCall const&) {});
		return events;
	}

private:
	Parser(Region region, std::optional<Casting> casting) : casting_{std::move(casting)}, region_{std::move(region)} {}

	[[nodiscard]] auto handle_special(tokenizer::Added special, std::vector<Event>& events) -> bool {
		auto const is_eos = special == tokenizer::Added::im_end || special == tokenizer::Added::endoftext;
		// Resolve an unconfirmed `<tool_call>` header before acting on a new control token.
		if (std::holds_alternative<OpeningCall>(region_) &&
		    (special == tokenizer::Added::think || special == tokenizer::Added::tool_call || is_eos)) {
			flush_utf8(events);
			step_opening(events, Feed::Ended);
		}
		return core::match(
		    region_,
		    [&](InText const& in) -> bool {
			    if (is_eos || (in.field == Field::Reasoning && special == tokenizer::Added::think_end)) {
				    flush_utf8(events);
				    end_text_segment(events);
				    region_ = InText{.field = Field::Content, .segment = Segment::Fresh};
				    return true;
			    }
			    if (in.field == Field::Content && special == tokenizer::Added::think) {
				    flush_utf8(events);
				    end_text_segment(events);
				    region_ = InText{.field = Field::Reasoning, .segment = Segment::Fresh};
				    return true;
			    }
			    if (special == tokenizer::Added::tool_call) {
				    flush_utf8(events);
				    if (in.field == Field::Reasoning) {
					    end_text_segment(events);
					    region_ = OpeningCall{.before = {}, .origin_segment = Segment::Fresh, .header = {}};
				    } else {
					    auto const seg = in.segment;
					    region_ = OpeningCall{.before = std::exchange(pending_, {}), .origin_segment = seg, .header = {}};
				    }
				    return true;
			    }
			    return false;
		    },
		    [&](InCall const&) -> bool {
			    if (special != tokenizer::Added::tool_call_end && special != tokenizer::Added::tool_call && !is_eos) {
				    return false;
			    }
			    flush_utf8(events);
			    close_call(events);
			    if (special == tokenizer::Added::tool_call) {
				    region_ = OpeningCall{.before = {}, .origin_segment = Segment::Fresh, .header = {}};
			    }
			    return true;
		    },
		    [](OpeningCall const&) -> bool { return false; });
	}

	auto flush_utf8(std::vector<Event>& events) -> void {
		if (auto const tail = detokenizer_.finish(); !tail.empty()) {
			feed_text(events, tail, Feed::Open);
		}
	}

	auto feed_text(std::vector<Event>& events, std::string_view text, Feed input) -> void {
		core::match(
		    region_,
		    [&](OpeningCall& opening) {
			    opening.header.append(text);
			    step_opening(events, input);
		    },
		    [&](InCall& call) {
			    call.body.append(text);
			    call.tail.append(text);
			    stream_call(events);
		    },
		    [&](InText&) {
			    pending_.append(text);
			    pending_.erase(0, deliver_text(events, pending_, input));
		    });
	}

	auto end_text_segment(std::vector<Event>& events) -> void {
		core::invariant(deliver_text(events, pending_, Feed::Ended) == pending_.size());
		pending_.clear();
	}

	[[nodiscard]] auto deliver_text(std::vector<Event>& events, std::string_view text, Feed input) -> std::size_t {
		auto& in = std::get<InText>(region_);
		auto begin = std::size_t{0};
		if (in.segment == Segment::Fresh) {
			while (begin < text.size()) {
				auto const c = front(text.substr(begin));
				if (!c) {
					if (input == Feed::Open) {
						return begin;
					}
					break;
				}
				if (!python_space(c->value)) {
					break;
				}
				begin += c->length;
			}
		}
		auto end = begin;
		for (auto at = begin; at < text.size();) {
			auto const c = front(text.substr(at));
			if (!c) {
				if (input == Feed::Ended) {
					end = text.size();
				}
				break;
			}
			at += c->length;
			if (!python_space(c->value)) {
				end = at;
			}
		}
		if (end > begin) {
			auto delta = std::string{text.substr(begin, end - begin)};
			if (in.field == Field::Reasoning) {
				events.emplace_back(ReasoningDelta{.text = std::move(delta)});
			} else {
				events.emplace_back(ContentDelta{.text = std::move(delta)});
			}
			in.segment = Segment::Started;
		}
		return input == Feed::Open ? end : text.size();
	}

	auto step_opening(std::vector<Event>& events, Feed input) -> void {
		auto& opening = std::get<OpeningCall>(region_);
		auto const parsed = match_function_header(opening.header, input);
		if (parsed.match == HeaderMatch::Partial) {
			return;
		}
		if (parsed.match == HeaderMatch::Complete) {
			auto name = std::string{parsed.name};
			auto const rest = opening.header.substr(parsed.end);
			auto const index = calls_++;
			events.emplace_back(ToolCallStart{.index = index, .name = name});
			region_ = InCall{.index = index, .name = std::move(name), .body = {}, .tail = {}, .seen_params = {},
			                 .brace = ObjectBrace::Unopened, .stream = SeekingParameter{}};
			if (!rest.empty()) {
				auto& call = std::get<InCall>(region_);
				call.body.append(rest);
				call.tail.append(rest);
				stream_call(events);
			}
			return;
		}
		// The bytes after `<tool_call>` did not open `<function=NAME>`: restore as ordinary content.
		auto restored = std::move(opening.before);
		restored.append(tokenizer::entry(tokenizer::Added::tool_call).spelling).append(opening.header);
		auto const seg = opening.origin_segment;
		region_ = InText{.field = Field::Content, .segment = seg};
		pending_ = std::move(restored);
		pending_.erase(0, deliver_text(events, pending_, input));
	}

	auto append_value(std::string& out, std::string_view tool, std::string_view param, std::string_view raw) -> void {
		auto const casts = casting_ ? casting_->casts(tool, param) : std::span<Cast const>{};
		if (casting_ && !casts.empty()) {
			out.append(cast_argument(raw, casts, casting_->reader));
		} else {
			json::put_string(out, raw);
		}
	}

	auto stream_call(std::vector<Event>& events) -> void {
		auto& call = std::get<InCall>(region_);
		auto constexpr open_tag = std::string_view{"<parameter="};
		auto constexpr fn_close = std::string_view{"</function>"};
		auto const open_member = [&](std::string_view key, std::string_view suffix) {
			auto delta = std::string{call.brace == ObjectBrace::Opened ? ", " : "{"};
			json::put_string(delta, key);
			delta.append(suffix);
			call.brace = ObjectBrace::Opened;
			return delta;
		};
		auto const step_param = [&](auto const& on_partial, auto const& on_close) -> bool {
			auto const view = std::string_view{call.tail};
			if (auto const hit = find_param_close(view, 0)) {
				on_close(view.substr(0, hit->position));
				call.tail.erase(0, hit->position + hit->consumed);
				call.stream = SeekingParameter{};
				return true;
			}
			auto const safe = suffix_hold(view, param_close_tags);
			on_partial(view.substr(0, safe));
			call.tail.erase(0, safe);
			return false;
		};

		while (core::match(
		    call.stream,
		    [&](ClosedBody) -> bool {
			    call.tail.clear();
			    return false;
		    },
		    [&](SeekingParameter) -> bool {
			    auto const view = std::string_view{call.tail};
			    auto const param_at = view.find(open_tag);
			    auto const close_at = view.find(fn_close);
			    if (close_at != std::string_view::npos && (param_at == std::string_view::npos || close_at < param_at)) {
				    emit_delta(events, call.index, call.brace == ObjectBrace::Opened ? "}" : "{}");
				    call.brace = ObjectBrace::Opened;
				    call.tail.clear();
				    call.stream = ClosedBody{};
				    return false;
			    }
			    if (param_at == std::string_view::npos) {
				    call.tail.erase(0, suffix_hold(view, seeking_tags));
				    return false;
			    }
			    auto const name_begin = param_at + open_tag.size();
			    auto const header = find_param_header_end(view, name_begin);
			    if (!header) {
				    call.tail.erase(0, param_at);
				    return false;
			    }
			    auto name = std::string{view.substr(name_begin, header->gt - name_begin)};
			    call.tail.erase(0, header->value_begin);
			    if (std::ranges::contains(call.seen_params, name)) {
				    call.stream = SkippingDuplicate{};
				    return true;
			    }
			    call.seen_params.push_back(name);
			    if (auto const casts = casting_ ? casting_->casts(call.name, name) : std::span<Cast const>{}; casting_ && !casts.empty()) {
				    call.stream = BufferingCast{.name = std::move(name), .value = {}};
			    } else {
				    emit_delta(events, call.index, open_member(name, ": \""));
				    call.stream = StreamingString{};
			    }
			    return true;
		    },
		    [&](StreamingString) -> bool {
			    return step_param(
			        [&](std::string_view chunk) {
				        if (!chunk.empty()) {
					        auto delta = std::string{};
					        json::put_string_body(delta, chunk);
					        emit_delta(events, call.index, std::move(delta));
				        }
			        },
			        [&](std::string_view tail) {
				        auto delta = std::string{};
				        json::put_string_body(delta, tail);
				        delta.push_back('"');
				        emit_delta(events, call.index, std::move(delta));
			        });
		    },
		    [&](BufferingCast& buf) -> bool {
			    return step_param(
			        [&](std::string_view chunk) { buf.value.append(chunk); },
			        [&](std::string_view tail) {
				        buf.value.append(tail);
				        auto delta = open_member(buf.name, ": ");
				        append_value(delta, call.name, buf.name, buf.value);
				        emit_delta(events, call.index, std::move(delta));
			        });
		    },
		    [&](SkippingDuplicate) -> bool { return step_param([](std::string_view) {}, [](std::string_view) {}); })) {
		}
	}

	auto close_call(std::vector<Event>& events) -> void {
		auto& call = std::get<InCall>(region_);
		if (std::holds_alternative<StreamingString>(call.stream)) {
			emit_delta(events, call.index, "\"}");
			call.stream = ClosedBody{};
		} else if (!std::holds_alternative<ClosedBody>(call.stream)) {
			emit_delta(events, call.index, call.brace == ObjectBrace::Opened ? "}" : "{}");
			call.stream = ClosedBody{};
		}
		events.emplace_back(ToolCallEnd{.index = call.index, .arguments = arguments(call.name, call.body)});
		region_ = InText{.field = Field::Content, .segment = Segment::Fresh};
	}

	[[nodiscard]] auto arguments(std::string_view name, std::string_view body) -> std::string {
		auto out = std::string{"{"};
		for (auto const [index, param] : std::views::enumerate(written_parameters(body))) {
			out.append(index == 0 ? "" : ", ");
			json::put_string(out, param.name);
			out.append(": ");
			append_value(out, name, param.name, param.text);
		}
		out.push_back('}');
		return out;
	}

	std::optional<Casting> casting_;
	tokenizer::Detokenizer detokenizer_;
	Region region_;
	std::string pending_;
	std::size_t calls_ = 0;
	Feed stream_ = Feed::Open;
};

struct ReadString { std::string value; std::size_t length; };

inline constexpr auto unescapes = std::array<std::pair<char, char>, 7>{{
    {'"', '"'}, {'\\', '\\'}, {'n', '\n'}, {'r', '\r'}, {'t', '\t'}, {'b', '\b'}, {'f', '\f'},
}};

[[nodiscard]] auto read_string(std::string_view text) -> ReadString {
	core::invariant(text.starts_with('"'));
	auto out = ReadString{.value = {}, .length = 1};
	while (true) {
		core::invariant(out.length < text.size());
		auto const byte = text[out.length++];
		if (byte == '"') {
			return out;
		}
		if (byte != '\\') {
			out.value.push_back(byte);
			continue;
		}
		core::invariant(out.length < text.size());
		auto const escape = text[out.length++];
		if (auto const found = std::ranges::find(unescapes, escape, &std::pair<char, char>::first); found != unescapes.end()) {
			out.value.push_back(found->second);
		} else {
			core::invariant(escape == 'u' && out.length + 4 <= text.size() && text.substr(out.length, 2) == "00");
			auto const value = core::parse_hex<std::uint8_t>(text.substr(out.length + 2, 2)).value();
			core::invariant(value < 0x20U);
			out.value.push_back(static_cast<char>(value));
			out.length += 4;
		}
	}
}

/** Extracts `input` from a custom tool call's arguments JSON (which only contains uncast JSON strings). */
export [[nodiscard]] auto custom_input(std::string_view arguments) -> std::optional<std::string> {
	core::invariant(arguments.starts_with('{') && arguments.ends_with('}'));
	auto rest = arguments.substr(1, arguments.size() - 2);
	auto input = std::optional<std::string>{};
	while (!rest.empty()) {
		auto const name = read_string(rest);
		rest.remove_prefix(name.length);
		core::invariant(rest.starts_with(": "));
		rest.remove_prefix(2);
		auto const value = read_string(rest);
		rest.remove_prefix(value.length);
		if (name.value == "input") {
			input = value.value;
		}
		if (!rest.empty()) {
			core::invariant(rest.starts_with(", "));
			rest.remove_prefix(2);
		}
	}
	return input;
}

export struct ParsedCall { std::string name; std::string arguments; [[nodiscard]] auto operator==(ParsedCall const&) const -> bool = default; };

export struct Reply {
	std::string reasoning;
	std::string content;
	std::vector<ParsedCall> calls;

	auto add(Event const& event) -> void {
		core::match(
		    event,
		    [this](ReasoningDelta const& d) { reasoning.append(d.text); },
		    [this](ContentDelta const& d) { content.append(d.text); },
		    [this](ToolCallStart const& s) {
			    core::invariant(s.index == calls.size());
			    calls.push_back(ParsedCall{.name = s.name, .arguments = {}});
		    },
		    [this](ToolCallDelta const& d) {
			    core::invariant(d.index + 1 == calls.size());
			    calls.back().arguments.append(d.text);
		    },
		    [this](ToolCallEnd const& e) {
			    core::invariant(e.index + 1 == calls.size());
			    calls.back().arguments = e.arguments;
		    });
	}

	[[nodiscard]] auto operator==(Reply const&) const -> bool = default;
};

export [[nodiscard]] auto parse(tokenizer::Tokenizer const& tokenizer, std::span<tokenizer::Id const> tokens,
                                std::span<json::Tool const> tools, Thinking thinking) -> core::Result<Reply, ParseError> {
	auto parser = Parser::make(tools, thinking);
	if (!parser) {
		return std::unexpected(ParseError{.cause = parser.error()});
	}
	auto reply = Reply{};
	for (auto const token : tokens) {
		auto events = parser->push(tokenizer, token);
		if (!events) {
			return std::unexpected(ParseError{.cause = events.error()});
		}
		for (auto const& event : *events) {
			reply.add(event);
		}
	}
	for (auto const& event : parser->finish(tokenizer)) {
		reply.add(event);
	}
	return reply;
}

}
