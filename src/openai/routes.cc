// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:routes;

import std;
import engine.core;
import engine.http;
import engine.json;
import engine.sha256;
import :boundary;
import :error;

/** Engine-free routes: readiness/health, model listing, `/status` snapshot encoding, and stored-response query checks. */
namespace engine::openai {

export struct Loading { [[nodiscard]] constexpr auto operator==(Loading const&) const -> bool = default; };
export using Readiness = std::variant<Loading, EngineFailed, Ready>;

export [[nodiscard]] auto unready(Readiness const& readiness) -> std::optional<ApiError> {
	return core::match(
	    readiness,
	    [](Loading const&) -> std::optional<ApiError> {
		    return ApiError{.code = Code::EngineLoading, .message = "the engine is still loading; retry shortly", .param = std::nullopt};
	    },
	    [](EngineFailed const& f) -> std::optional<ApiError> {
		    return ApiError{.code = Code::EngineFailed, .message = std::format("the engine failed: {}", f.reason), .param = std::nullopt};
	    },
	    [](Ready const&) -> std::optional<ApiError> { return std::nullopt; });
}

export [[nodiscard]] auto health_response(Readiness const& readiness) -> http::Response {
	auto const status = std::holds_alternative<Ready>(readiness) ? http::StatusCode::Ok : http::StatusCode::ServiceUnavailable;
	auto body = json::encode([&readiness](auto& out) {
		json::write_object(out, [&readiness](auto& m) {
			core::match(
			    readiness,
			    [&](Ready const&) { m.string("status", "ok"); },
			    [&](Loading const&) { m.string("status", "loading"); m.string("reason", "the engine is still loading"); },
			    [&](EngineFailed const& f) { m.string("status", "failed"); m.string("reason", f.reason); });
		});
	});
	return http::Response{.status = status, .content_type = http::ContentType::Json, .body = std::move(body)};
}

export [[nodiscard]] auto models_body(std::int64_t created) -> std::string {
	return json::encode([created](auto& out) {
		json::write_object(out, [created]<class O>(json::Members<O>& list) {
			list.string("object", "list");
			list.array("data", [created](json::Elements<O>& models) {
				models.object([created](json::Members<O>& e) {
					e.string("id", model_id);
					e.string("object", "model");
					e.integer("created", created);
					e.string("owned_by", "hadal");
				});
			});
		});
	});
}

export [[nodiscard]] auto status_body(std::optional<Snapshot> const& snapshot) -> std::string {
	return json::encode([&snapshot](auto& out) {
		json::write_object(out, [&snapshot]<class O>(json::Members<O>& members) {
			if (!snapshot) {
				members.null("engine");
				return;
			}
			members.object("engine", [&snapshot](json::Members<O>& engine) {
				engine.array("slots", [&snapshot](json::Elements<O>& slots) {
					for (auto const& slot : snapshot->slots) {
						slots.object([&slot](json::Members<O>& w) {
							core::match(
							    slot,
							    [&](Vacant const&) { w.string("phase", "vacant"); },
							    [&](Prefilling<std::string> const& s) {
								    w.string("phase", "prefill"); w.string("request", s.tag);
								    w.integer("prompt_tokens", s.prompt_tokens); w.integer("cached_tokens", s.cached_tokens);
								    w.integer("prefilled_tokens", s.prefilled_tokens);
							    },
							    [&](Decoding<std::string> const& s) {
								    w.string("phase", "decode"); w.string("request", s.tag);
								    w.integer("prompt_tokens", s.prompt_tokens); w.integer("cached_tokens", s.cached_tokens);
								    w.integer("generated_tokens", s.generated_tokens);
							    });
						});
					}
				});
				engine.integer("queued", snapshot->queued);
				engine.string("sources_sha256", std::format("{}", snapshot->sources));
				auto const wall_time = [&](std::string_view name, PhaseTimes const& times) {
					engine.object(name, [&](json::Members<O>& w) {
						w.integer("prepare", times.prepare.count()); w.integer("submit", times.submit.count());
						w.integer("finish", times.finish.count()); w.integer("replay", times.replay.count());
					});
				};
				wall_time("decode_ns", snapshot->decode_wall);
				wall_time("prefill_ns", snapshot->prefill_wall);
				if (auto const& p = snapshot->profile) {
					engine.object("profile", [&](json::Members<O>& w) {
						w.integer("admissions", p->admissions);
						w.integer("queue_ns", p->queue.count()); w.integer("assembly_ns", p->assembly.count());
						w.integer("snapshot_copies", p->snapshot_copies); w.integer("kv_drains", p->kv_drains);
						w.integer("kv_submit_ns", p->kv_submit.count()); w.integer("kv_wait_ns", p->kv_wait.count());
						w.integer("decode_check_ns", p->decode_check.count()); w.integer("prefill_check_ns", p->prefill_check.count());
						auto const streams = [&](std::string_view name, auto const& times) {
							w.array(name, [&](json::Elements<O>& ranks) { for (auto const time : times) { ranks.integer(time.count()); } });
						};
						streams("decode_stream_ns", p->decode_stream);
						streams("prefill_stream_ns", p->prefill_stream);
					});
				}
				engine.object("kv_pool", [&snapshot](json::Members<O>& p) {
					p.integer("blocks", snapshot->pool.blocks);
					p.integer("used_blocks", snapshot->pool.used_blocks);
					p.integer("cached_blocks", snapshot->pool.cached_blocks);
				});
				auto const& h = snapshot->host;
				engine.object("host_cache", [&h](json::Members<O>& w) {
					w.integer("blocks", h.blocks); w.integer("used_blocks", h.used_blocks);
					w.integer("snapshots", h.snapshots); w.integer("capacity", h.capacity);
					w.integer("evictions", h.evictions);
					w.integer("parks", h.parked.count); w.integer("parked_bytes", h.parked.bytes);
					w.integer("restores", h.restored.count); w.integer("restored_bytes", h.restored.bytes);
				});
				auto const& c = snapshot->counters;
				engine.object("counters", [&c, &snapshot](json::Members<O>& w) {
					w.integer("cycles", c.cycles); w.integer("drafted_tokens", c.drafted_tokens);
					w.integer("accepted_tokens", c.accepted_tokens); w.integer("prefill_chunks", c.prefill_chunks);
					w.integer("prefill_tokens", c.prefill_tokens); w.integer("preemptions", c.preemptions);
					w.integer("snapshots_refused", c.snapshots_refused); w.integer("replayed_tokens", c.replayed_tokens);
					// Scheduler acceptances count drafts. Only decode occupancy belongs in their denominator.
					auto const& d = snapshot->decode_wall;
					auto const seconds = std::chrono::duration<double>{d.prepare + d.submit + d.finish + d.replay}.count();
					auto const rate = [&](std::string_view key, double divisor) {
						if (divisor > 0) { w.real(key, static_cast<double>(c.accepted_tokens) / divisor); }
						else { w.null(key); }
					};
					rate("accepted_drafts_per_cycle", static_cast<double>(c.cycles));
					rate("accepted_drafts_per_decode_second", seconds);
				});
			});
		});
	});
}

[[nodiscard]] auto query_fault(Code code, std::string_view name, std::string message) -> std::unexpected<ApiError> {
	return std::unexpected(ApiError{.code = code, .message = std::move(message), .param = std::string{name}});
}

export [[nodiscard]] auto check_retrieve(http::Query const& query) -> core::Result<void, ApiError> {
	for (auto const& [name, value] : query.parameters) {
		if (name == "include" || name == "include[]" || name == "starting_after") {
			return query_fault(Code::UnsupportedParameter, name, std::format("'{}' is not supported", name));
		}
		if (name == "stream" || name == "include_obfuscation") {
			if (value == "false") { continue; }
			if (value == "true") {
				return query_fault(Code::UnsupportedParameter, name, std::format("'{}' is not supported with the value true", name));
			}
			return query_fault(Code::InvalidValue, name, std::format("'{}' must be true or false", name));
		}
		return query_fault(Code::UnknownParameter, name, std::format("'{}' is not a parameter of this route", name));
	}
	return {};
}

export enum class Order : std::uint8_t { Ascending, Descending };
export struct Paging {
	std::optional<std::string> after;
	std::size_t limit;
	Order order;
	[[nodiscard]] auto operator==(Paging const&) const -> bool = default;
};

// @limitKind published: OpenAI Responses `InputItemListParams.limit` default (20) and ceiling (100), openai-python v3.59.0.
inline constexpr std::size_t default_page = 20;
inline constexpr std::size_t max_page = 100;

export [[nodiscard]] auto paging_of(http::Query const& query) -> core::Result<Paging, ApiError> {
	auto paging = Paging{.after = std::nullopt, .limit = default_page, .order = Order::Descending};
	auto seen = std::vector<std::string_view>{};
	for (auto const& [name, value] : query.parameters) {
		if (std::ranges::contains(seen, std::string_view{name})) {
			return query_fault(Code::InvalidValue, name, std::format("'{}' is given more than once", name));
		}
		if (name == "after") {
			paging.after = value;
		} else if (name == "limit") {
			auto limit = std::size_t{0};
			auto const read = std::from_chars(value.data(), std::to_address(value.end()), limit);
			if (std::make_error_code(read.ec) || read.ptr != std::to_address(value.end()) || limit < 1 || limit > max_page) {
				return query_fault(Code::InvalidValue, name, std::format("'limit' must be an integer from 1 to {}", max_page));
			}
			paging.limit = limit;
		} else if (name == "order") {
			if (value != "asc" && value != "desc") {
				return query_fault(Code::InvalidValue, name, "'order' must be asc or desc");
			}
			paging.order = value == "asc" ? Order::Ascending : Order::Descending;
		} else if (name == "include" || name == "include[]") {
			return query_fault(Code::UnsupportedParameter, name, std::format("'{}' is not supported", name));
		} else {
			return query_fault(Code::UnknownParameter, name, std::format("'{}' is not a parameter of this route", name));
		}
		seen.push_back(name);
	}
	return paging;
}

export [[nodiscard]] auto page_of(std::span<json::StoredInput const> items, Paging const& paging) -> core::Result<std::string, ApiError> {
	auto ordered = std::vector<json::StoredInput>{items.begin(), items.end()};
	if (paging.order == Order::Descending) { std::ranges::reverse(ordered); }
	auto start = std::size_t{0};
	if (paging.after) {
		auto const found = std::ranges::find(ordered, *paging.after, &json::StoredInput::id);
		if (found == ordered.end()) {
			return query_fault(Code::InvalidValue, "after", std::format("'after' names no input item of this response: '{}'", *paging.after));
		}
		start = core::narrow<std::size_t>(found - ordered.begin()) + 1;
	}
	auto const page = std::span{ordered}.subspan(start, std::min(paging.limit, ordered.size() - start));
	return json::encode_input_items(page, start + page.size() < ordered.size());
}

}
