// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:assembly;

import std;
import engine.core;
import engine.grammar;
import engine.json;
import engine.sched;
import engine.sha256;
import :boundary;

/** Incrementally builds a Responses object and the stream steps that announce each item and delta. */
namespace engine::openai {

export struct Added { std::uint32_t index; };
export struct PartOpened { std::uint32_t index; };
export struct Delta { std::uint32_t index; std::string text; };
export struct TextClosed { std::uint32_t index; };
export struct PartClosed { std::uint32_t index; };
export struct Done { std::uint32_t index; };

export using Step = std::variant<Added, PartOpened, Delta, TextClosed, PartClosed, Done>;
export enum class Text : std::uint8_t { Reasoning, Answer };

/** Reconciles incremental streamed call text against the authoritative closing text, returning any trailing delta to emit. */
[[nodiscard]] auto reconcile_call_text(std::string& current, std::string&& final_text, std::size_t& text_bytes)
    -> std::optional<std::string> {
	if (current.empty()) {
		text_bytes += final_text.size();
		current = final_text;
		return final_text.empty() ? std::nullopt : std::optional{std::move(final_text)};
	}
	if (final_text.size() > current.size() && std::string_view{final_text}.starts_with(current)) {
		auto rest = final_text.substr(current.size());
		text_bytes += rest.size();
		current = std::move(final_text);
		return rest;
	}
	if (current != final_text) { current = std::move(final_text); }
	return std::nullopt;
}

template<class Item>
[[nodiscard]] auto grown_text(Item& item) -> auto& {
	if constexpr (requires { item.arguments; }) { return item.arguments; }
	else if constexpr (requires { item.input; }) { return item.input; }
	else { return item.text; }
}

auto settle_item(json::OutputItem& item, json::ItemStatus status) -> void {
	std::visit([status](auto& held) {
		if constexpr (requires { held.status; }) { held.status = status; }
	}, item);
}

/** One Responses object under construction. */
export class Assembly {
public:
	explicit Assembly(json::Response response) : response_{std::move(response)} {}

	template<Sources S>
	[[nodiscard]] auto take(Output const& output, S& sources) -> std::vector<Step> {
		return core::match(
		    output,
		    [&](Reasoning const& r) { return text(Text::Reasoning, r.text, sources); },
		    [&](Content const& c) { return text(Text::Answer, c.text, sources); },
		    [&](CallBegin const& b) { return begin(b, sources); },
		    [&](CallDelta const& d) { return call_delta(d); },
		    [&](CallEnd const& e) { return end(e); },
		    [&](Finished const& f) { return finish(f, sources.unix_seconds()); },
		    [](auto const&) -> std::vector<Step> { core::invariant(false); std::unreachable(); });
	}

	template<Sources S>
	[[nodiscard]] auto text(Text kind, std::string piece, S& sources) -> std::vector<Step> {
		auto steps = std::vector<Step>{};
		text_bytes_ += piece.size();
		if (!open_ || open_->kind != kind) {
			close(steps, json::ItemStatus::Completed);
			auto const index = next_index();
			if (kind == Text::Reasoning) {
				response_.output.emplace_back(json::ReasoningOutput{.id = fresh_id(sources, "rs"), .text = {}, .status = json::ItemStatus::InProgress});
			} else {
				response_.output.emplace_back(json::MessageOutput{.id = fresh_id(sources, "msg"), .text = {}, .status = json::ItemStatus::InProgress});
			}
			open_ = Open{.index = index, .kind = kind};
			steps.emplace_back(Added{.index = index});
			steps.emplace_back(PartOpened{.index = index});
		}
		std::visit([&piece](auto& held) { grown_text(held).append(piece); }, response_.output.back());
		steps.emplace_back(Delta{.index = open_->index, .text = std::move(piece)});
		return steps;
	}

	template<Sources S>
	[[nodiscard]] auto begin(CallBegin const& call, S& sources) -> std::vector<Step> {
		core::invariant(!calling_ && call.index == calls_);
		auto steps = std::vector<Step>{};
		close(steps, json::ItemStatus::Completed);
		auto const index = next_index();
		auto id = fresh_id(sources, call.callee == Callee::Function ? "fc" : "ctc");
		auto call_id = fresh_id(sources, "call");
		text_bytes_ += call.name.size();
		if (call.callee == Callee::Function) {
			response_.output.emplace_back(json::FunctionCallOutput{
			    .id = std::move(id), .call_id = std::move(call_id), .name = call.name, .arguments = {}, .status = json::ItemStatus::InProgress});
		} else {
			response_.output.emplace_back(json::CustomCallOutput{.id = std::move(id), .call_id = std::move(call_id), .name = call.name, .input = {}});
		}
		calling_ = index;
		calls_ += 1;
		steps.emplace_back(Added{.index = index});
		return steps;
	}

	[[nodiscard]] auto call_delta(CallDelta delta) -> std::vector<Step> {
		core::invariant(calling_.has_value() && delta.index + 1 == calls_);
		auto const index = calling_.value();
		// `hadal-lark` calls exclusively emit a complete self-contained base64 HDT1 binary tape when closed.
		if (hadal_lark_definition(index).has_value()) { return {}; }
		text_bytes_ += delta.text.size();
		std::visit([&delta](auto& held) { grown_text(held).append(delta.text); }, response_.output[index]);
		return {Delta{.index = index, .text = std::move(delta.text)}};
	}

	[[nodiscard]] auto end(CallEnd call) -> std::vector<Step> {
		core::invariant(calling_.has_value() && call.index + 1 == calls_);
		auto const index = calling_.value();
		calling_.reset();
		if (auto const definition = hadal_lark_definition(index)) {
			call.text = call.closing == Closing::Closed ? encode_hadal_lark_tape(*definition, call.text).value_or(std::string{}) : std::string{};
		}
		auto& item = response_.output[index];
		auto steps = std::vector<Step>{};
		if (auto emitted = std::visit([&](auto& held) { return reconcile_call_text(grown_text(held), std::move(call.text), text_bytes_); }, item)) {
			steps.emplace_back(Delta{.index = index, .text = *std::move(emitted)});
		}
		settle_item(item, call.closing == Closing::Closed ? json::ItemStatus::Completed : json::ItemStatus::Incomplete);
		steps.emplace_back(TextClosed{.index = index});
		steps.emplace_back(Done{.index = index});
		return steps;
	}

	[[nodiscard]] auto finish(Finished const& finished, std::int64_t now) -> std::vector<Step> {
		core::invariant(!calling_);
		auto const stopped = std::holds_alternative<sched::Stopped>(finished.ending);
		auto steps = std::vector<Step>{};
		close(steps, stopped ? json::ItemStatus::Completed : json::ItemStatus::Incomplete);
		response_.status = stopped ? json::ResponseStatus::Completed : json::ResponseStatus::Incomplete;
		response_.completed_at = now;
		response_.usage = finished.usage;
		return steps;
	}

	[[nodiscard]] auto response() const -> json::Response const& { return response_; }
	[[nodiscard]] auto item(std::uint32_t index) const -> json::OutputItem const& { return response_.output.at(index); }
	[[nodiscard]] auto text_bytes() const -> std::size_t { return text_bytes_; }

	[[nodiscard]] auto facts(std::uint32_t index) const -> std::pair<json::Stream, std::string_view> {
		return core::match(
		    item(index),
		    [](json::ReasoningOutput const& r) -> std::pair<json::Stream, std::string_view> { return {json::Stream::ReasoningText, r.id}; },
		    [](json::MessageOutput const& m) -> std::pair<json::Stream, std::string_view> { return {json::Stream::OutputText, m.id}; },
		    [](json::FunctionCallOutput const& f) -> std::pair<json::Stream, std::string_view> { return {json::Stream::Arguments, f.id}; },
		    [](json::CustomCallOutput const& c) -> std::pair<json::Stream, std::string_view> { return {json::Stream::CustomInput, c.id}; });
	}

	[[nodiscard]] auto text_of(std::uint32_t index) const -> std::string_view {
		return std::visit([](auto const& held) -> std::string_view { return grown_text(held); }, item(index));
	}

private:
	struct Open { std::uint32_t index; Text kind; };

	[[nodiscard]] auto next_index() const -> std::uint32_t { return core::narrow<std::uint32_t>(response_.output.size()); }

	[[nodiscard]] auto hadal_lark_definition(std::uint32_t index) const -> std::optional<std::string_view> {
		auto const call = core::alternative<json::CustomCallOutput>(response_.output[index]);
		if (!call) { return std::nullopt; }
		auto const tool = std::ranges::find(response_.tools, call->name, &json::Tool::name);
		if (tool == response_.tools.end()) { return std::nullopt; }
		auto const custom = core::alternative<json::CustomTool>(tool->input);
		if (!custom || !custom->grammar || custom->grammar->syntax != json::GrammarSyntax::HadalLark) { return std::nullopt; }
		return custom->grammar->definition;
	}

	[[nodiscard]] static auto encode_hadal_lark_tape(std::string_view definition, std::string_view input) -> std::optional<std::string> {
		auto const compiled = grammar::compile_lark(definition);
		if (!compiled) { return std::nullopt; }
		auto const digest = sha256::digest(definition);
		auto sha_bytes = std::array<std::uint8_t, 32>{};
		std::ranges::transform(digest.bytes, sha_bytes.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
		auto const tape = grammar::extract_derivation_tape(*compiled, input, sha_bytes);
		return tape ? std::optional{grammar::base64_encode(*tape)} : std::nullopt;
	}

	auto close(std::vector<Step>& steps, json::ItemStatus status) -> void {
		if (!open_) { return; }
		auto const index = open_->index;
		settle_item(response_.output[index], status);
		steps.emplace_back(TextClosed{.index = index});
		steps.emplace_back(PartClosed{.index = index});
		steps.emplace_back(Done{.index = index});
		open_.reset();
	}

	json::Response response_;
	std::optional<Open> open_;
	std::optional<std::uint32_t> calling_;
	std::uint32_t calls_ = 0;
	std::size_t text_bytes_ = 0;
};

}
