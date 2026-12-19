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

	[[nodiscard]] auto parameter(std::string_view tool, std::string_view name) const -> std::optional<ParameterCasts const&> {
		auto const rev = signatures | std::views::reverse;
		auto const named = std::ranges::find(rev, tool, &Signature::name);
		if (named == std::ranges::end(rev)) { return std::nullopt; }
		auto const found = std::ranges::find(named->parameters, name, &ParameterCasts::name);
		if (found == named->parameters.end()) { return std::nullopt; }
		return *found;
	}
};

enum class Field : std::uint8_t { Reasoning, Content };
enum class Segment : std::uint8_t { Fresh, Started };
enum class ParameterOrder : std::uint8_t { Arbitrary, DeclaredFirst };
enum class Feed : std::uint8_t { Open, Ended };
enum class HeaderMatch : std::uint8_t { Complete, Partial, Invalid };

struct InText { Field field; Segment segment = Segment::Fresh; std::string pending; };
struct OpeningCall { std::string before; std::string header; };
struct SeekingParameter {};
struct StreamingString {};
struct BufferingCast { std::vector<Cast> casts; std::string value; };
struct DeferredParameters {};
enum class InputPhase : std::uint8_t { Header, Body, Closed };
struct RawInput { InputPhase phase = InputPhase::Header; };

using CallStream = std::variant<SeekingParameter, StreamingString, BufferingCast, DeferredParameters, RawInput>;

struct InCall {
	std::size_t index;
	std::string name;
	std::string arguments;
	std::string tail;
	CallStream stream;
};

using Region = std::variant<InText, OpeningCall, InCall>;

struct ParsedHeader { HeaderMatch match; std::size_t end; std::string_view name; };

/** Checks `\r?\n<function=(?P<name>.*?)>` at the front of `text` after `Added::tool_call`. */
[[nodiscard]] auto match_function_header(std::string_view text) -> ParsedHeader {
	auto const invalid = ParsedHeader{.match = HeaderMatch::Invalid, .end = 0, .name = {}};
	auto const partial = ParsedHeader{.match = HeaderMatch::Partial, .end = 0, .name = {}};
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

inline constexpr auto parameter_open = std::string_view{"<parameter="};

/** Extracts `<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>`; repeated keys keep first position, last value. */
[[nodiscard]] auto written_parameters(std::string_view body) -> std::vector<Written> {
	auto out = std::vector<Written>{};
	for (auto at = body.find(parameter_open); at != std::string_view::npos;) {
		auto const name_begin = at + parameter_open.size();
		auto const header = find_param_header_end(body, name_begin);
		if (!header) { break; }
		auto const closer = find_param_close(body, header->value_begin);
		// Only a closed field can replace an earlier value in an unconstrained call.
		if (!closer) { break; }
		auto const param = Written{.name = body.substr(name_begin, header->gt - name_begin),
		                           .text = body.substr(header->value_begin, closer->position - header->value_begin)};
		if (auto const same = std::ranges::find(out, param.name, &Written::name); same == out.end()) {
			out.push_back(param);
		} else {
			same->text = param.text;
		}
		at = body.find(parameter_open, closer->position + closer->consumed);
	}
	return out;
}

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

auto emit_delta(std::vector<Event>& events, InCall const& call, std::size_t begin) -> void {
	if (begin < call.arguments.size()) {
		events.emplace_back(ToolCallDelta{.index = call.index, .text = call.arguments.substr(begin)});
	}
}

auto open_member(std::string& arguments, std::string_view name) -> void {
	arguments.append(arguments.empty() ? "{" : ", ");
	json::put_string(arguments, name);
	arguments.append(": ");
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
		auto const region = InText{.field = opening_field(thinking), .pending = {}};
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

	/** The caller's grammar emits each declared key at most once, before any additional keys. */
	auto stream_declared_parameters() -> void { order_ = ParameterOrder::DeclaredFirst; }

	/** Responses custom tools have one uncast input field. Ordinary chat retains its JSON arguments. */
	auto stream_custom_inputs(std::span<json::Tool const> tools) -> void {
		custom_ = tools | std::views::filter([](json::Tool const& t) { return std::holds_alternative<json::CustomTool>(t.input); }) |
		          std::views::transform(&json::Tool::name) | std::ranges::to<std::vector<std::string>>();
	}

	[[nodiscard]] auto custom(std::string_view name) const -> bool { return std::ranges::contains(custom_, name); }

	/** Consumes one generated token id and returns all final events it produced. On error nothing changes. */
	[[nodiscard]] auto push(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token)
	    -> core::Result<std::vector<Event>, tokenizer::DecodeError> {
		core::invariant(stream_ == Feed::Open);
		auto events = std::vector<Event>{};
		if (auto const special = tokenizer::added(token); special && handle_special(*special, events)) {
			return events;
		}
		auto const piece = detokenizer_.push(tokenizer, token);
		if (!piece) {
			return std::unexpected(piece.error());
		}
		if (!piece->empty()) {
			feed_text(events, *piece);
		}
		return events;
	}

	/** Ends the reply: flushes held partial UTF-8 bytes and whitespace, and closes any open tool call. */
	[[nodiscard]] auto finish(tokenizer::Tokenizer const& /*tokenizer*/) -> std::vector<Event> {
		core::invariant(stream_ == Feed::Open);
		stream_ = Feed::Ended;
		auto events = std::vector<Event>{};
		finish_header(events);
		if (std::holds_alternative<InCall>(region_)) { close_call(events); }
		return events;
	}

private:
	Parser(Region region, std::optional<Casting> casting) : casting_{std::move(casting)}, region_{std::move(region)} {}

	[[nodiscard]] auto handle_special(tokenizer::Added special, std::vector<Event>& events) -> bool {
		auto const is_eos = special == tokenizer::Added::im_end || special == tokenizer::Added::endoftext;
		if (std::holds_alternative<OpeningCall>(region_) &&
		    (special == tokenizer::Added::think || special == tokenizer::Added::tool_call || is_eos)) {
			finish_header(events);
		}
		return core::match(
		    region_,
		    [&](InText& in) -> bool {
			    if (is_eos || (in.field == Field::Reasoning && special == tokenizer::Added::think_end)) {
				    flush_utf8(events);
				    region_ = InText{.field = Field::Content, .pending = {}};
				    return true;
			    }
			    if (in.field == Field::Content && special == tokenizer::Added::think) {
				    flush_utf8(events);
				    region_ = InText{.field = Field::Reasoning, .pending = {}};
				    return true;
			    }
			    if (special == tokenizer::Added::tool_call) {
				    flush_utf8(events);
				    region_ = OpeningCall{.before = in.field == Field::Content ? std::move(in.pending) : std::string{}, .header = {}};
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
				    region_ = OpeningCall{};
			    }
			    return true;
		    },
		    [](OpeningCall const&) -> bool { return false; });
	}

	auto flush_utf8(std::vector<Event>& events) -> void {
		if (auto const tail = detokenizer_.finish(); !tail.empty()) {
			feed_text(events, tail);
		}
	}

	auto finish_header(std::vector<Event>& events) -> void {
		// Draining an incomplete UTF-8 scalar can itself reject the tentative opener.
		flush_utf8(events);
		if (auto const opening = core::alternative<OpeningCall>(region_)) { restore(events, *opening); }
	}

	auto feed_text(std::vector<Event>& events, std::string_view text) -> void {
		core::match(
		    region_,
		    [&](OpeningCall& opening) {
			    opening.header.append(text);
			    step_opening(events, opening);
		    },
		    [&](InCall& call) {
			    stream_call(events, call, text);
		    },
		    [&](InText& in) { deliver_text(events, in, text); });
	}

	// The detokenizer emits complete scalars. Keep trailing space with its segment until another visible byte arrives.
	static auto deliver_text(std::vector<Event>& events, InText& in, std::string_view text) -> void {
		auto begin = 0UZ, end = 0UZ;
		for (auto at = 0UZ; at < text.size();) {
			auto const c = std::get<core::utf8::Scalar>(core::utf8::step(text.substr(at)));
			at += c.length;
			if (!python_space(c.value)) { end = at; }
			else if (end == 0 && in.segment == Segment::Fresh) { begin = at; }
		}
		if (end == 0) {
			if (in.segment == Segment::Started) { in.pending.append(text); }
			return;
		}
		auto delta = std::exchange(in.pending, std::string{text.substr(end)});
		delta.append(text.substr(begin, end - begin));
		if (in.field == Field::Reasoning) {
			events.emplace_back(ReasoningDelta{.text = std::move(delta)});
		} else {
			events.emplace_back(ContentDelta{.text = std::move(delta)});
		}
		in.segment = Segment::Started;
	}

	auto step_opening(std::vector<Event>& events, OpeningCall& opening) -> void {
		auto const parsed = match_function_header(opening.header);
		if (parsed.match == HeaderMatch::Partial) {
			return;
		}
		if (parsed.match == HeaderMatch::Complete) {
			auto name = std::string{parsed.name};
			auto const rest = opening.header.substr(parsed.end);
			auto const index = calls_++;
			events.emplace_back(ToolCallStart{.index = index, .name = name});
			auto stream = custom(name) ? CallStream{RawInput{}} :
			              order_ == ParameterOrder::DeclaredFirst ? CallStream{SeekingParameter{}} : CallStream{DeferredParameters{}};
			auto& call = region_.emplace<InCall>(InCall{
			    .index = index, .name = std::move(name), .arguments = {}, .tail = {},
			    .stream = std::move(stream)});
			stream_call(events, call, rest);
			return;
		}
		restore(events, opening);
	}

	auto restore(std::vector<Event>& events, OpeningCall& opening) -> void {
		// A failed opener makes any preceding whitespace internal, even between two failed openers.
		auto restored = std::move(opening.before);
		restored.append(tokenizer::entry(tokenizer::Added::tool_call).spelling).append(opening.header);
		auto& in = region_.emplace<InText>(InText{.field = Field::Content, .segment = Segment::Started, .pending = {}});
		deliver_text(events, in, restored);
	}

	auto append_value(std::string& out, std::string_view value, std::span<Cast const> casts) -> void {
		if (casts.empty()) { json::put_string(out, value); }
		else { out.append(cast_argument(value, casts, casting_.value().reader)); }
	}

	auto stream_call(std::vector<Event>& events, InCall& call, std::string_view text) -> void {
		call.tail.append(text);
		auto& out = call.arguments;
		auto const begin = out.size();
		while (core::match(
		    call.stream,
		    [&](DeferredParameters) -> bool { return false; },
		    [&](RawInput& input) -> bool {
			    // A single grammar-framed field needs neither JSON quoting nor duplicate-key reconciliation.
			    if (input.phase == InputPhase::Header) {
				    auto const view = std::string_view{call.tail};
				    auto const at = view.find(parameter_open);
				    if (at == std::string_view::npos) { return false; }
				    auto const start = at + parameter_open.size();
				    auto const header = find_param_header_end(view, start);
				    if (!header || view.substr(start, header->gt - start) != "input") { return false; }
				    call.tail.erase(0, header->value_begin);
				    input.phase = InputPhase::Body;
			    }
			    if (input.phase == InputPhase::Body) {
				    auto const view = std::string_view{call.tail};
				    auto const close = find_param_close(view, 0);
				    // A delimiter prefix can still become literal payload in the next token.
				    auto const length = close ? close->position : suffix_hold(view, param_close_tags);
				    out.append(view.substr(0, length));
				    call.tail.erase(0, length);
				    if (close) { input.phase = InputPhase::Closed; }
			    }
			    if (input.phase == InputPhase::Closed) { call.tail.clear(); }
			    return false;
		    },
		    [&](SeekingParameter) -> bool {
			    auto const view = std::string_view{call.tail};
			    auto const at = view.find(parameter_open);
			    if (at == std::string_view::npos) { return false; }
			    auto const start = at + parameter_open.size();
			    auto const header = find_param_header_end(view, start);
			    if (!header) { return false; }
			    auto const name = view.substr(start, header->gt - start);
			    auto const field = casting_ ? casting_->parameter(call.name, name) : std::nullopt;
			    // All following keys are additional. A later value can still replace any of them.
			    if (!field) {
				    call.stream = DeferredParameters{};
				    return false;
			    }
			    open_member(out, name);
			    call.tail.erase(0, header->value_begin);
			    if (field->casts.empty()) {
				    out.push_back('"');
				    call.stream = StreamingString{};
			    } else {
				    call.stream = BufferingCast{.casts = field->casts, .value = {}};
			    }
			    return true;
		    },
		    [&](auto& field) -> bool {
			    auto const view = std::string_view{call.tail};
			    auto const close = find_param_close(view, 0);
			    auto const length = close ? close->position : suffix_hold(view, param_close_tags);
			    if constexpr (requires { field.casts; }) {
				    field.value.append(view.substr(0, length));
				    if (close) { append_value(out, field.value, field.casts); }
			    } else {
				    json::put_string_body(out, view.substr(0, length));
				    if (close) { out.push_back('"'); }
			    }
			    call.tail.erase(0, length + (close ? close->consumed : 0));
			    if (!close) { return false; }
			    call.stream = SeekingParameter{};
			    return true;
		    })) {
		}
		emit_delta(events, call, begin);
	}

	auto close_call(std::vector<Event>& events) -> void {
		auto& call = std::get<InCall>(region_);
		auto& out = call.arguments;
		auto const begin = out.size();
		core::match(
		    call.stream,
		    [&](DeferredParameters) {
			    for (auto const& param : written_parameters(call.tail)) {
				    open_member(out, param.name);
				    auto const field = casting_ ? casting_->parameter(call.name, param.name) : std::nullopt;
				    append_value(out, param.text, field ? std::span<Cast const>{field->casts} : std::span<Cast const>{});
			    }
		    },
		    [&](StreamingString) {
			    json::put_string_body(out, call.tail);
			    out.push_back('"');
		    },
		    [&](BufferingCast& field) { append_value(out, field.value.append(call.tail), field.casts); },
		    [&](RawInput input) {
			    // At a token limit an unfinished delimiter is still part of the visible prefix.
			    if (input.phase == InputPhase::Body) { out.append(call.tail); }
		    },
		    [](SeekingParameter) {});
		if (!std::holds_alternative<RawInput>(call.stream)) { out.append(out.empty() ? "{}" : "}"); }
		emit_delta(events, call, begin);
		events.emplace_back(ToolCallEnd{.index = call.index, .arguments = std::move(out)});
		region_ = InText{.field = Field::Content, .pending = {}};
	}

	ParameterOrder order_ = ParameterOrder::Arbitrary;
	std::optional<Casting> casting_;
	std::vector<std::string> custom_;
	tokenizer::Detokenizer detokenizer_;
	Region region_;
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
			    core::invariant(calls.back().arguments == e.arguments);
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
