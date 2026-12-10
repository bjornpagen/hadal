// SPDX-License-Identifier: AGPL-3.0-only
export module engine.chat:reply;

import std;
import engine.core;
import engine.json;
import engine.tokenizer;
import :text;
import :dumps;
import :cast;
import :conversation;

namespace engine::chat {

/** More of the reasoning. */
export struct ReasoningDelta {
	std::string text;

	[[nodiscard]] auto operator==(ReasoningDelta const&) const -> bool = default;
};

/** More of the content. */
export struct ContentDelta {
	std::string text;

	[[nodiscard]] auto operator==(ContentDelta const&) const -> bool = default;
};

/** A tool call opened: the reply's `index`-th, counting from zero, calling `name`. */
export struct ToolCallStart {
	std::size_t index;
	std::string name;

	[[nodiscard]] auto operator==(ToolCallStart const&) const -> bool = default;
};

/** Incremental JSON argument text emitted live as tokens arrive inside an open tool call. */
export struct ToolCallDelta {
	std::size_t index;
	std::string text;

	[[nodiscard]] auto operator==(ToolCallDelta const&) const -> bool = default;
};

/**
 * The tool call opened as `index` closed, with its authoritative whole `arguments`: a JSON object as Python's
 * `json.dumps` writes the reference's arguments.
 */
export struct ToolCallEnd {
	std::size_t index;
	std::string arguments;

	[[nodiscard]] auto operator==(ToolCallEnd const&) const -> bool = default;
};

/** What the reply parser reports: each piece of text is final when reported, and none is ever taken back. */
export using Event = std::variant<ReasoningDelta, ContentDelta, ToolCallStart, ToolCallDelta, ToolCallEnd>;

export struct [[nodiscard]] ParseError {
	std::variant<json::ReadError, tokenizer::DecodeError> cause;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return std::visit(
		    [](auto const& error) {
			    return error.retry();
		    },
		    cause);
	}

	[[nodiscard]] auto operator==(ParseError const&) const -> bool = default;
};

/** A tool's name and the parameters whose arguments are cast. */
struct Signature {
	std::string name;
	std::vector<ParameterCasts> parameters;
};

/** The argument casts of a reply's tools, with the reader that reads object and array arguments. */
struct Casting {
	std::vector<Signature> signatures;
	json::Reader<json::fragment_bounds> reader;

	/** The casts of a tool's parameter: none for a parameter or tool without any. Of tools of one name, the reference keeps the last. */
	[[nodiscard]] auto casts(std::string_view tool, std::string_view parameter) const -> std::span<Cast const> {
		auto const named = std::ranges::find(signatures | std::views::reverse, tool, &Signature::name);
		if (named == std::ranges::end(signatures | std::views::reverse)) {
			return {};
		}
		auto const found = std::ranges::find(named->parameters, parameter, &ParameterCasts::name);
		return found == named->parameters.end() ? std::span<Cast const>{} : std::span<Cast const>{found->casts};
	}
};

/** Which field a run of text belongs to. */
enum class Field : std::uint8_t {
	Reasoning,
	Content,
};

/** Whether a field's current segment has written text yet; until it has, its leading whitespace is dropped. */
enum class Segment : std::uint8_t {
	Fresh,
	Started,
};

struct InText {
	Field field;
	Segment segment;
};

/** After `Added::tool_call` arrived: buffering decoded text while checking `\s*<function=NAME>`. */
struct OpeningCall {
	/** Trailing whitespace from the preceding content segment, restored if `<function=NAME>` fails. */
	std::string before;
	Segment origin_segment;
	std::string header;
};

/** Whether the single leading newline after `<parameter=NAME>` has been checked yet. */
enum class LeadingNewline : std::uint8_t {
	Pending,
	Consumed,
};

/** Whether one trailing newline is held back in case a parameter-closing tag follows immediately. */
enum class TrailingNewline : std::uint8_t {
	Absent,
	Held,
};

/** Whether the live JSON object for the current tool call has emitted its opening `{`. */
enum class ObjectBrace : std::uint8_t {
	Unopened,
	Opened,
};

struct SeekingParameter {};

struct StreamingString {
	LeadingNewline leading;
	TrailingNewline trailing;
};

struct BufferingCast {
	std::string name;
	LeadingNewline leading;
	std::string value;
};

struct SkippingDuplicate {
	LeadingNewline leading;
};

struct ClosedBody {};

using CallStream = std::variant<SeekingParameter, StreamingString, BufferingCast, SkippingDuplicate, ClosedBody>;

struct InCall {
	std::size_t index;
	std::string name;
	/** Everything between the opening `<function=...>` and the close, for authoritative final arguments. */
	std::string body;
	/** Unprocessed bytes for incremental `ToolCallDelta` emission. */
	std::string tail;
	std::vector<std::string> seen_params;
	ObjectBrace brace;
	CallStream stream;
};

using Region = std::variant<InText, OpeningCall, InCall>;

/** Whether more output may follow. */
enum class Feed : std::uint8_t {
	Open,
	Ended,
};

enum class HeaderMatch : std::uint8_t {
	Complete,
	Partial,
	Invalid,
};

struct ParsedHeader {
	HeaderMatch match;
	std::size_t end;
	std::string_view name;
};

/** Checks `\s*<function=(?P<name>[^>\n]+)>` at the front of `text` (after `Added::tool_call` was seen). */
[[nodiscard]] auto match_function_header(std::string_view text, Feed input) -> ParsedHeader {
	auto const invalid = ParsedHeader{.match = HeaderMatch::Invalid, .end = 0, .name = {}};
	auto const partial = ParsedHeader{.match = input == Feed::Open ? HeaderMatch::Partial : HeaderMatch::Invalid, .end = 0, .name = {}};
	auto at = std::size_t{0};
	while (at < text.size()) {
		auto const c = front(text.substr(at));
		if (!c) {
			if (input == Feed::Open) {
				return partial;
			}
			break;
		}
		if (!regex_space(c->value)) {
			break;
		}
		at += c->length;
	}
	auto constexpr prefix = std::string_view{"<function="};
	auto const rest = text.substr(at);
	if (!rest.starts_with(prefix)) {
		return prefix.starts_with(rest) ? partial : invalid;
	}
	at += prefix.size();
	auto const stop = text.find_first_of(">\n", at);
	if (stop == std::string_view::npos) {
		return partial;
	}
	if (text[stop] == '\n' || stop == at) {
		return invalid;
	}
	return ParsedHeader{.match = HeaderMatch::Complete, .end = stop + 1, .name = text.substr(at, stop - at)};
}

/** One parameter as the model wrote it: its name and its text, both views into the call's body. */
struct Written {
	std::string_view name;
	std::string_view text;
};

/**
 * A call body's parameters as the response template reads them with
 * `<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?(?:</parameter>|(?=<parameter=)|(?=</function>))`: a value runs
 * to the first `</parameter>`, `<parameter=` or `</function>`, less one newline at each end; a parameter with no end
 * is dropped; text between parameters is ignored; a repeated name keeps its first place and takes the last value.
 */
[[nodiscard]] auto written_parameters(std::string_view body) -> std::vector<Written> {
	auto constexpr open = std::string_view{"<parameter="};
	auto constexpr close = std::string_view{"</parameter>"};
	auto out = std::vector<Written>{};
	auto at = body.find(open);
	while (at != std::string_view::npos) {
		auto const name_begin = at + open.size();
		auto const stop = body.find_first_of(">\n", name_begin);
		auto const value_begin = stop == std::string_view::npos ? stop : stop + 1 + (body.substr(stop + 1).starts_with('\n') ? 1 : 0);
		auto const end =
		    value_begin == std::string_view::npos
		        ? value_begin
		        : std::min({body.find(close, value_begin), body.find(open, value_begin), body.find("</function>", value_begin)});
		if (stop == std::string_view::npos || body[stop] != '>' || stop == name_begin || end == std::string_view::npos) {
			at = body.find(open, at + 1);
			continue;
		}
		auto const value_end = end > value_begin && body[end - 1] == '\n' ? end - 1 : end;
		auto const parameter =
		    Written{.name = body.substr(name_begin, stop - name_begin), .text = body.substr(value_begin, value_end - value_begin)};
		auto const same = std::ranges::find(out, parameter.name, &Written::name);
		if (same == out.end()) {
			out.push_back(parameter);
		} else {
			same->text = parameter.text;
		}
		at = body.find(open, body.substr(end).starts_with(close) ? end + close.size() : end);
	}
	return out;
}

inline constexpr auto parameter_closers = std::to_array<std::string_view>({"</parameter>", "<parameter=", "</function>"});
inline constexpr auto seeking_tags = std::to_array<std::string_view>({"<parameter=", "</function>"});

/** Earliest index in `text` whose suffix is a non-empty prefix of any tag in `tags`, or `text.size()` if none. */
template<std::size_t N>
[[nodiscard]] auto prefix_hold(std::string_view text, std::array<std::string_view, N> const& tags) -> std::size_t {
	auto longest = std::size_t{0};
	for (auto const tag : tags) {
		longest = std::max(longest, tag.size());
	}
	auto const start = text.size() > longest ? text.size() - longest : std::size_t{0};
	for (auto at = text.find('<', start); at != std::string_view::npos; at = text.find('<', at + 1)) {
		auto const suffix = text.substr(at);
		if (std::ranges::any_of(tags, [suffix](std::string_view tag) {
			    return tag.starts_with(suffix);
		    })) {
			return at;
		}
	}
	return text.size();
}

struct CloserHit {
	std::size_t position;
	/** Bytes consumed by the tag itself: `</parameter>` is consumed, `<parameter=` and `</function>` stay for `SeekingParameter`. */
	std::size_t consumed;
};

[[nodiscard]] auto find_closer(std::string_view text) -> std::optional<CloserHit> {
	auto constexpr close = std::string_view{"</parameter>"};
	auto const close_at = text.find(close);
	auto const next_at = text.find("<parameter=");
	auto const end_at = text.find("</function>");
	auto const best = std::min({close_at, next_at, end_at});
	if (best == std::string_view::npos) {
		return std::nullopt;
	}
	return CloserHit{.position = best, .consumed = best == close_at ? close.size() : std::size_t{0}};
}

/**
 * Token-ID turn and tool parser: consumes `tokenizer::Id` tokens directly and transitions between reasoning,
 * content, and tool-call states strictly on the special added token IDs (`Added::think`, `Added::think_end`,
 * `Added::tool_call`, `Added::tool_call_end`, `Added::im_end`, `Added::endoftext`). Ordinary BPE tokens spelling
 * out those tags in prose or code never trigger state transitions. Inside a tool call, incremental JSON argument
 * fragments stream as `ToolCallDelta` events as tokens arrive.
 */
export class Parser {
public:
	/**
	 * A parser for a reply: it starts where the generation prompt leaves the model, inside the thinking block or
	 * after it, and casts arguments by the function tools' parameter schemas. A custom tool's `input` is never cast.
	 */
	[[nodiscard]] static auto make(std::span<json::Tool const> tools, Thinking thinking) -> core::Result<Parser, json::ReadError>;

	/** Consumes one generated token id and returns all final events it produced. On error nothing changes. */
	[[nodiscard]] auto push(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token)
	    -> core::Result<std::vector<Event>, tokenizer::DecodeError>;

	/** Ends the reply: flushes held partial UTF-8 bytes and whitespace, and closes any open tool call. */
	[[nodiscard]] auto finish(tokenizer::Tokenizer const& tokenizer) -> std::vector<Event>;

private:
	Parser(Region region, std::optional<Casting> casting) : casting_{std::move(casting)}, region_{std::move(region)} {}

	/** Decodes and appends a non-transition token's UTF-8 bytes into the current region. */
	[[nodiscard]] auto push_ordinary(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token, std::vector<Event>& events)
	    -> core::Result<void, tokenizer::DecodeError>;
	/** Flushes any incomplete UTF-8 sequence held in `detokenizer_` into the current region. */
	auto flush_utf8(std::vector<Event>& events) -> void;
	/** Delivers `text` to the current region (`InText`, `OpeningCall`, or `InCall`). */
	auto feed_text(std::vector<Event>& events, std::string_view text, Feed input) -> void;
	/** Reports the text region's bytes that are final; returns how many bytes of `text` were consumed. */
	[[nodiscard]] auto deliver_text(std::vector<Event>& events, std::string_view text, Feed input) -> std::size_t;
	/** Advances `OpeningCall` after appending bytes to its header; transitions to `InCall` or restores `InText`. */
	auto step_opening(std::vector<Event>& events, Feed input) -> void;
	/** Streams incremental JSON `ToolCallDelta` chunks from `InCall::tail`. */
	auto stream_call(std::vector<Event>& events) -> void;
	auto emit_delta(std::vector<Event>& events, std::size_t index, std::string delta) -> void;
	auto close_call(std::vector<Event>& events) -> void;
	auto end_text_segment(std::vector<Event>& events) -> void;
	[[nodiscard]] auto arguments(std::string_view name, std::string_view body) -> std::string;

	/** Present when the request has tools. */
	std::optional<Casting> casting_;
	tokenizer::Detokenizer detokenizer_;
	Region region_;
	/** Held trailing whitespace in `InText`, kept until non-whitespace confirms it is interior. */
	std::string pending_;
	std::size_t calls_ = 0;
	Feed stream_ = Feed::Open;
};

[[nodiscard]] constexpr auto opening_field(Thinking thinking) -> Field {
	switch (thinking) {
	case Thinking::Enabled:
		return Field::Reasoning;
	case Thinking::Disabled:
		return Field::Content;
	}
	std::unreachable();
}

auto Parser::make(std::span<json::Tool const> tools, Thinking thinking) -> core::Result<Parser, json::ReadError> {
	auto const region = InText{.field = opening_field(thinking), .segment = Segment::Fresh};
	if (tools.empty()) {
		return Parser{region, std::nullopt};
	}
	auto reader = json::Reader<json::fragment_bounds>::make();
	if (!reader) {
		return std::unexpected(reader.error());
	}
	auto signatures = std::vector<Signature>{};
	for (auto const& tool : tools) {
		auto signature = Signature{.name = tool.name, .parameters = {}};
		auto const function = core::alternative<json::FunctionTool>(tool.input);
		if (function && function->parameters) {
			auto casts = parameter_casts(*reader, function->parameters->text());
			if (!casts) {
				return std::unexpected(casts.error());
			}
			signature.parameters = *std::move(casts);
		}
		signatures.push_back(std::move(signature));
	}
	return Parser{region, Casting{.signatures = std::move(signatures), .reader = std::move(*reader)}};
}

auto Parser::push(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token) -> core::Result<std::vector<Event>, tokenizer::DecodeError> {
	core::invariant(stream_ == Feed::Open);
	if (!tokenizer.token(token)) {
		return std::unexpected(tokenizer::DecodeError{.id = token});
	}
	auto events = std::vector<Event>{};
	auto const special = tokenizer::added(token);

	// Resolve an unconfirmed `<tool_call>` header before acting on a new control token.
	if (special && std::holds_alternative<OpeningCall>(region_)) {
		if (*special == tokenizer::Added::think || *special == tokenizer::Added::tool_call || *special == tokenizer::Added::im_end ||
		    *special == tokenizer::Added::endoftext) {
			flush_utf8(events);
			step_opening(events, Feed::Ended);
		}
	}

	if (special) {
		if (auto const text_region = core::alternative<InText>(region_)) {
			if (text_region->field == Field::Reasoning) {
				if (*special == tokenizer::Added::think_end) {
					flush_utf8(events);
					end_text_segment(events);
					region_ = InText{.field = Field::Content, .segment = Segment::Fresh};
					return events;
				}
				if (*special == tokenizer::Added::tool_call) {
					flush_utf8(events);
					end_text_segment(events);
					region_ = OpeningCall{.before = {}, .origin_segment = Segment::Fresh, .header = {}};
					return events;
				}
			} else {
				if (*special == tokenizer::Added::think) {
					flush_utf8(events);
					end_text_segment(events);
					region_ = InText{.field = Field::Reasoning, .segment = Segment::Fresh};
					return events;
				}
				if (*special == tokenizer::Added::tool_call) {
					flush_utf8(events);
					auto const seg = text_region->segment;
					region_ = OpeningCall{.before = std::exchange(pending_, {}), .origin_segment = seg, .header = {}};
					return events;
				}
				if (*special == tokenizer::Added::im_end || *special == tokenizer::Added::endoftext) {
					flush_utf8(events);
					end_text_segment(events);
					region_ = InText{.field = Field::Content, .segment = Segment::Fresh};
					return events;
				}
			}
		} else if (std::holds_alternative<InCall>(region_)) {
			if (*special == tokenizer::Added::tool_call_end) {
				flush_utf8(events);
				close_call(events);
				return events;
			}
			if (*special == tokenizer::Added::tool_call) {
				flush_utf8(events);
				close_call(events);
				region_ = OpeningCall{.before = {}, .origin_segment = Segment::Fresh, .header = {}};
				return events;
			}
		}
	}

	if (auto const pushed = push_ordinary(tokenizer, token, events); !pushed) {
		return std::unexpected(pushed.error());
	}
	return events;
}

auto Parser::finish(tokenizer::Tokenizer const& /*tokenizer*/) -> std::vector<Event> {
	core::invariant(stream_ == Feed::Open);
	stream_ = Feed::Ended;
	auto events = std::vector<Event>{};
	flush_utf8(events);
	if (std::holds_alternative<OpeningCall>(region_)) {
		step_opening(events, Feed::Ended);
	}
	if (std::holds_alternative<InText>(region_)) {
		end_text_segment(events);
	} else if (std::holds_alternative<InCall>(region_)) {
		close_call(events);
	}
	return events;
}

auto Parser::push_ordinary(tokenizer::Tokenizer const& tokenizer, tokenizer::Id token, std::vector<Event>& events)
    -> core::Result<void, tokenizer::DecodeError> {
	auto piece = detokenizer_.push(tokenizer, token);
	if (!piece) {
		return std::unexpected(piece.error());
	}
	if (!piece->empty()) {
		feed_text(events, *piece, Feed::Open);
	}
	return {};
}

auto Parser::flush_utf8(std::vector<Event>& events) -> void {
	if (auto const tail = detokenizer_.finish(); !tail.empty()) {
		feed_text(events, tail, Feed::Open);
	}
}

auto Parser::feed_text(std::vector<Event>& events, std::string_view text, Feed input) -> void {
	if (auto const opening = core::alternative<OpeningCall>(region_)) {
		opening->header.append(text);
		step_opening(events, input);
		return;
	}
	if (auto const call = core::alternative<InCall>(region_)) {
		call->body.append(text);
		call->tail.append(text);
		stream_call(events);
		return;
	}
	pending_.append(text);
	auto const used = deliver_text(events, pending_, input);
	pending_.erase(0, used);
}

auto Parser::end_text_segment(std::vector<Event>& events) -> void {
	auto const used = deliver_text(events, pending_, Feed::Ended);
	core::invariant(used == pending_.size());
	pending_.clear();
}

auto Parser::deliver_text(std::vector<Event>& events, std::string_view text, Feed input) -> std::size_t {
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
	// The end of the last character that is not whitespace; what follows it waits for more text, or is trimmed.
	auto end = begin;
	auto at = begin;
	while (at < text.size()) {
		auto const c = front(text.substr(at));
		if (!c) {
			if (input == Feed::Open) {
				break;
			}
			end = text.size();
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

auto Parser::step_opening(std::vector<Event>& events, Feed input) -> void {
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
		region_ = InCall{
		    .index = index,
		    .name = std::move(name),
		    .body = {},
		    .tail = {},
		    .seen_params = {},
		    .brace = ObjectBrace::Unopened,
		    .stream = SeekingParameter{},
		};
		if (!rest.empty()) {
			auto& call = std::get<InCall>(region_);
			call.body.append(rest);
			call.tail.append(rest);
			stream_call(events);
		}
		return;
	}
	// The token after `<tool_call>` did not open `<function=NAME>`: restore the text as ordinary content.
	auto restored = std::move(opening.before);
	restored.append(tokenizer::entry(tokenizer::Added::tool_call).spelling);
	restored.append(opening.header);
	auto const seg = opening.origin_segment;
	region_ = InText{.field = Field::Content, .segment = seg};
	pending_ = std::move(restored);
	auto const used = deliver_text(events, pending_, input);
	pending_.erase(0, used);
}

auto Parser::emit_delta(std::vector<Event>& events, std::size_t index, std::string delta) -> void {
	if (!delta.empty()) {
		events.emplace_back(ToolCallDelta{.index = index, .text = std::move(delta)});
	}
}

auto Parser::stream_call(std::vector<Event>& events) -> void {
	auto& call = std::get<InCall>(region_);
	auto constexpr open_tag = std::string_view{"<parameter="};
	auto constexpr fn_close = std::string_view{"</function>"};

	for (;;) {
		if (std::holds_alternative<ClosedBody>(call.stream)) {
			call.tail.clear();
			return;
		}
		if (std::holds_alternative<SeekingParameter>(call.stream)) {
			auto const view = std::string_view{call.tail};
			auto const param_at = view.find(open_tag);
			auto const close_at = view.find(fn_close);
			if (close_at != std::string_view::npos && (param_at == std::string_view::npos || close_at < param_at)) {
				emit_delta(events, call.index, call.brace == ObjectBrace::Opened ? "}" : "{}");
				call.brace = ObjectBrace::Opened;
				call.tail.clear();
				call.stream = ClosedBody{};
				return;
			}
			if (param_at != std::string_view::npos) {
				auto const name_begin = param_at + open_tag.size();
				auto const stop = view.find_first_of(">\n", name_begin);
				if (stop == std::string_view::npos) {
					call.tail.erase(0, param_at);
					return;
				}
				if (view[stop] == '\n' || stop == name_begin) {
					call.tail.erase(0, param_at + 1);
					continue;
				}
				auto name = std::string{view.substr(name_begin, stop - name_begin)};
				call.tail.erase(0, stop + 1);
				if (std::ranges::contains(call.seen_params, name)) {
					call.stream = SkippingDuplicate{.leading = LeadingNewline::Pending};
					continue;
				}
				call.seen_params.push_back(name);
				auto const casts = casting_ ? casting_->casts(call.name, name) : std::span<Cast const>{};
				if (casting_ && !casts.empty()) {
					call.stream = BufferingCast{.name = std::move(name), .leading = LeadingNewline::Pending, .value = {}};
				} else {
					auto delta = std::string{call.brace == ObjectBrace::Opened ? ", " : "{"};
					put_string(delta, name);
					delta.append(": \"");
					call.brace = ObjectBrace::Opened;
					emit_delta(events, call.index, std::move(delta));
					call.stream = StreamingString{.leading = LeadingNewline::Pending, .trailing = TrailingNewline::Absent};
				}
				continue;
			}
			auto const keep = prefix_hold(view, seeking_tags);
			call.tail.erase(0, keep);
			return;
		}
		if (auto const streaming = core::alternative<StreamingString>(call.stream)) {
			if (streaming->leading == LeadingNewline::Pending) {
				if (call.tail.empty()) {
					return;
				}
				if (call.tail.front() == '\n') {
					call.tail.erase(0, 1);
				}
				streaming->leading = LeadingNewline::Consumed;
			}
			auto const view = std::string_view{call.tail};
			if (auto const hit = find_closer(view)) {
				auto piece = view.substr(0, hit->position);
				auto delta = std::string{};
				if (!piece.empty() && piece.back() == '\n') {
					if (streaming->trailing == TrailingNewline::Held) {
						delta.append("\\n");
						streaming->trailing = TrailingNewline::Absent;
					}
					piece.remove_suffix(1);
				} else if (piece.empty() && streaming->trailing == TrailingNewline::Held) {
					streaming->trailing = TrailingNewline::Absent;
				} else if (streaming->trailing == TrailingNewline::Held) {
					delta.append("\\n");
					streaming->trailing = TrailingNewline::Absent;
				}
				put_string_body(delta, piece);
				delta.push_back('"');
				emit_delta(events, call.index, std::move(delta));
				call.tail.erase(0, hit->position + hit->consumed);
				call.stream = SeekingParameter{};
				continue;
			}
			auto const safe_end = prefix_hold(view, parameter_closers);
			auto safe = view.substr(0, safe_end);
			if (!safe.empty()) {
				auto delta = std::string{};
				if (streaming->trailing == TrailingNewline::Held) {
					delta.append("\\n");
					streaming->trailing = TrailingNewline::Absent;
				}
				if (safe.back() == '\n') {
					safe.remove_suffix(1);
					streaming->trailing = TrailingNewline::Held;
				}
				put_string_body(delta, safe);
				emit_delta(events, call.index, std::move(delta));
				call.tail.erase(0, safe_end);
			}
			return;
		}
		if (auto const buffering = core::alternative<BufferingCast>(call.stream)) {
			if (buffering->leading == LeadingNewline::Pending) {
				if (call.tail.empty()) {
					return;
				}
				if (call.tail.front() == '\n') {
					call.tail.erase(0, 1);
				}
				buffering->leading = LeadingNewline::Consumed;
			}
			auto const view = std::string_view{call.tail};
			if (auto const hit = find_closer(view)) {
				buffering->value.append(view.substr(0, hit->position));
				if (!buffering->value.empty() && buffering->value.back() == '\n') {
					buffering->value.pop_back();
				}
				auto const casts = casting_ ? casting_->casts(call.name, buffering->name) : std::span<Cast const>{};
				auto delta = std::string{call.brace == ObjectBrace::Opened ? ", " : "{"};
				put_string(delta, buffering->name);
				delta.append(": ");
				if (casting_ && !casts.empty()) {
					delta.append(cast_argument(buffering->value, casts, casting_->reader));
				} else {
					put_string(delta, buffering->value);
				}
				call.brace = ObjectBrace::Opened;
				emit_delta(events, call.index, std::move(delta));
				call.tail.erase(0, hit->position + hit->consumed);
				call.stream = SeekingParameter{};
				continue;
			}
			auto const safe_end = prefix_hold(view, parameter_closers);
			buffering->value.append(view.substr(0, safe_end));
			call.tail.erase(0, safe_end);
			return;
		}
		auto& skipping = std::get<SkippingDuplicate>(call.stream);
		if (skipping.leading == LeadingNewline::Pending) {
			if (call.tail.empty()) {
				return;
			}
			if (call.tail.front() == '\n') {
				call.tail.erase(0, 1);
			}
			skipping.leading = LeadingNewline::Consumed;
		}
		auto const view = std::string_view{call.tail};
		if (auto const hit = find_closer(view)) {
			call.tail.erase(0, hit->position + hit->consumed);
			call.stream = SeekingParameter{};
			continue;
		}
		auto const safe_end = prefix_hold(view, parameter_closers);
		call.tail.erase(0, safe_end);
		return;
	}
}

auto Parser::close_call(std::vector<Event>& events) -> void {
	auto& call = std::get<InCall>(region_);
	if (std::holds_alternative<SeekingParameter>(call.stream)) {
		emit_delta(events, call.index, call.brace == ObjectBrace::Opened ? "}" : "{}");
		call.stream = ClosedBody{};
	}
	events.emplace_back(ToolCallEnd{.index = call.index, .arguments = arguments(call.name, call.body)});
	region_ = InText{.field = Field::Content, .segment = Segment::Fresh};
}

auto Parser::arguments(std::string_view name, std::string_view body) -> std::string {
	auto out = std::string{"{"};
	for (auto const [index, parameter] : std::views::enumerate(written_parameters(body))) {
		out.append(index == 0 ? "" : ", ");
		put_string(out, parameter.name);
		out.append(": ");
		auto const casts = casting_ ? casting_->casts(name, parameter.name) : std::span<Cast const>{};
		if (casting_ && !casts.empty()) {
			out.append(cast_argument(parameter.text, casts, casting_->reader));
		} else {
			put_string(out, parameter.text);
		}
	}
	out.push_back('}');
	return out;
}

/** The string `put_string` wrote at the front of `text`, read back, and the bytes it took. */
struct ReadString {
	std::string value;
	std::size_t length;
};

[[nodiscard]] auto read_string(std::string_view text) -> ReadString {
	core::invariant(text.starts_with('"'));
	auto out = ReadString{.value = {}, .length = 1};
	while (true) {
		core::invariant(out.length < text.size());
		auto const byte = text[out.length];
		if (byte == '"') {
			out.length += 1;
			return out;
		}
		if (byte != '\\') {
			out.value.push_back(byte);
			out.length += 1;
			continue;
		}
		core::invariant(out.length + 1 < text.size());
		auto const escape = text[out.length + 1];
		out.length += 2;
		switch (escape) {
		case '"':
		case '\\':
			out.value.push_back(escape);
			break;
		case 'n':
			out.value.push_back('\n');
			break;
		case 'r':
			out.value.push_back('\r');
			break;
		case 't':
			out.value.push_back('\t');
			break;
		case 'b':
			out.value.push_back('\b');
			break;
		case 'f':
			out.value.push_back('\f');
			break;
		default: {
			// `put_string` writes every other control as `\u00xx`, lowercase.
			core::invariant(escape == 'u' && out.length + 4 <= text.size() && text.substr(out.length, 2) == "00");
			auto code = 0U;
			auto const digits = text.substr(out.length + 2, 2);
			auto const read = std::from_chars(digits.data(), std::to_address(digits.end()), code, 16);
			core::invariant(read.ptr == std::to_address(digits.end()) && code < 0x20U);
			out.value.push_back(static_cast<char>(code));
			out.length += 4;
		}
		}
	}
}

/**
 * A custom tool call's input, read back from the arguments the parser reports for it: a custom tool's one parameter,
 * `input`, is never cast, so its arguments are an object of strings as `json.dumps` writes them, which this reads
 * exactly. Nothing when the model wrote no `input` parameter. Arguments of any other shape are a caller's bug.
 */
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

/** A call in a whole reply: its name and its arguments' JSON. */
export struct ParsedCall {
	std::string name;
	std::string arguments;

	[[nodiscard]] auto operator==(ParsedCall const&) const -> bool = default;
};

/** A whole reply: the events of a parse, gathered. */
export struct Reply {
	std::string reasoning;
	std::string content;
	std::vector<ParsedCall> calls;

	auto add(Event const& event) -> void {
		if (std::holds_alternative<ReasoningDelta>(event)) {
			reasoning.append(std::get<ReasoningDelta>(event).text);
		} else if (std::holds_alternative<ContentDelta>(event)) {
			content.append(std::get<ContentDelta>(event).text);
		} else if (std::holds_alternative<ToolCallStart>(event)) {
			auto const& start = std::get<ToolCallStart>(event);
			core::invariant(start.index == calls.size());
			calls.push_back(ParsedCall{.name = start.name, .arguments = {}});
		} else if (std::holds_alternative<ToolCallDelta>(event)) {
			auto const& delta = std::get<ToolCallDelta>(event);
			core::invariant(delta.index + 1 == calls.size());
			calls.back().arguments.append(delta.text);
		} else {
			auto const& end = std::get<ToolCallEnd>(event);
			core::invariant(end.index + 1 == calls.size());
			calls.back().arguments = end.arguments;
		}
	}

	[[nodiscard]] auto operator==(Reply const&) const -> bool = default;
};

/** Parses a whole reply from its generated token ids at once. */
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
