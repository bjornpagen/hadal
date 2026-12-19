// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai_harness;

import std;
import engine.core;
import engine.http_test_client;
import engine.json;
import engine.json_model;
import engine.net;
import engine.openai;

/** Test-side loopback harness, HTTP request builders, SSE frame decoder, and `json_model::Model` reader. */
namespace engine::openai_harness {

namespace net = engine::net;
namespace json = engine::json;
namespace openai = engine::openai;
namespace client = engine::http_test_client;
using namespace std::chrono_literals;

export using engine::json_model::Model;
export using engine::json_model::Step;

export inline constexpr std::int64_t now = 1'700'000'000;

export struct FixedSources {
	std::uint64_t state;
	[[nodiscard]] auto unix_seconds() const -> std::int64_t { return now; }
	[[nodiscard]] auto draw() -> std::uint64_t { state += 0x9e37'79b9'7f4a'7c15ULL; return core::splitmix64(state); }
};
static_assert(openai::Sources<FixedSources>);

export struct Timeouts { std::chrono::milliseconds read; std::chrono::milliseconds write; };
export inline constexpr auto quick = Timeouts{.read = 5000ms, .write = 5000ms};

export template<class Service>
struct Harness {
	openai::Server server;
	Service service;

	auto turn() -> void { std::ignore = server.turn(service, net::Clock::now() + 1ms); }
	auto idle(std::chrono::milliseconds span) -> void { for (auto const d = net::Clock::now() + span; net::Clock::now() < d;) { turn(); } }

	template<class Done> [[nodiscard]] auto wait(Done done, std::chrono::milliseconds budget) -> bool {
		for (auto const d = net::Clock::now() + budget; !done();) {
			if (net::Clock::now() >= d) { return false; }
			turn();
		}
		return true;
	}

	template<class Done> [[nodiscard]] auto pump(client::Client& peer, Done done, std::chrono::milliseconds budget) -> bool {
		return wait([&] { peer.pull(); return done(); }, budget);
	}

	[[nodiscard]] auto push(client::Client& peer, std::string_view bytes) -> bool {
		auto sent = std::size_t{0};
		for (auto const d = net::Clock::now() + 5000ms; sent < bytes.size() && net::Clock::now() < d;) {
			sent += peer.push(bytes.substr(sent));
			turn();
		}
		return sent == bytes.size();
	}

	[[nodiscard]] auto ask(client::Client& peer, std::string_view request) -> std::optional<client::Parsed> {
		auto const before = client::parse_responses(peer.received).complete.size();
		// Asynchronous admission can span many reactor turns. Observe the server's own deadline for a terminal response.
		if (!push(peer, request) || !pump(peer, [&] { return client::parse_responses(peer.received).complete.size() > before; }, openai::read_timeout)) {
			return std::nullopt;
		}
		return client::parse_responses(peer.received).complete[before];
	}
};

export template<class Service, class Make>
[[nodiscard]] auto harness(Timeouts timeouts, Make make, FixedSources sources) -> std::unique_ptr<Harness<Service>> {
	auto server = openai::Server::open({.endpoint = {.address = net::loopback, .port = 0},
	                                    .read_timeout = timeouts.read, .write_timeout = timeouts.write, .id_seed = 11});
	if (!server) { std::println("server open failed: errno {}", server.error().code); return nullptr; }
	auto service = Service::open(make(server->poster()), sources, server->poster());
	return service ? std::make_unique<Harness<Service>>(Harness<Service>{.server = std::move(*server), .service = std::move(*service)}) : nullptr;
}

[[nodiscard]] auto id_field(std::string_view id) -> std::string { return id.empty() ? std::string{} : std::format("X-Request-Id: {}\r\n", id); }

export [[nodiscard]] auto get(std::string_view path, std::string_view id) -> std::string { return std::format("GET {} HTTP/1.1\r\nHost: test\r\n{}\r\n", path, id_field(id)); }
export [[nodiscard]] auto remove(std::string_view path, std::string_view id) -> std::string { return std::format("DELETE {} HTTP/1.1\r\nHost: test\r\n{}\r\n", path, id_field(id)); }
export [[nodiscard]] auto post(std::string_view path, std::string_view body, std::string_view id) -> std::string {
	return std::format("POST {} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}\r\n{}", path, body.size(), id_field(id), body);
}
export [[nodiscard]] auto create(std::string_view body, std::string_view id) -> std::string { return post("/v1/responses", body, id); }
export [[nodiscard]] auto create_chat(std::string_view body, std::string_view id) -> std::string { return post("/v1/chat/completions", body, id); }

export [[nodiscard]] auto echoes(client::Parsed const& response, std::string_view id) -> bool {
	auto const field = response.fields.find("x-request-id");
	return field != response.fields.end() && field->second == id;
}

export struct SseFrame { std::optional<std::string> event; std::string data; };

export [[nodiscard]] auto decode_sse_frames(std::string_view stream) -> std::vector<SseFrame> {
	auto frames = std::vector<SseFrame>{};
	auto event = std::optional<std::string>{};
	auto data = std::string{};
	while (!stream.empty()) {
		auto const end = stream.find_first_of("\r\n");
		if (end == std::string_view::npos) { break; }
		auto const line = stream.substr(0, end);
		stream.remove_prefix(end + (stream.substr(end).starts_with("\r\n") ? 2 : 1));
		if (line.empty()) {
			if (!data.empty()) {
				data.pop_back();
				frames.push_back({.event = std::exchange(event, std::nullopt), .data = std::exchange(data, {})});
			} else {
				event.reset();
			}
			continue;
		}
		auto const colon = line.find(':');
		auto const field = line.substr(0, colon);
		auto value = colon == std::string_view::npos ? std::string_view{} : line.substr(colon + 1);
		if (value.starts_with(' ')) { value.remove_prefix(1); }
		if (field == "event") { event = std::string{value}; }
		else if (field == "data") { data += value; data += '\n'; }
	}
	return frames;
}

/** Reusable `engine.json_model` reader for OpenAI wire assertions. */
export class JsonReader {
public:
	[[nodiscard]] static auto make() -> std::optional<JsonReader> {
		auto reader = json::Reader<json::request_bounds>::make();
		return reader ? std::optional{JsonReader{*std::move(reader)}} : std::nullopt;
	}
	[[nodiscard]] auto parse(std::string_view document) -> std::optional<Model> {
		auto parsed = json_model::read_model(reader_, document);
		return parsed ? std::optional{*std::move(parsed)} : std::nullopt;
	}

private:
	explicit JsonReader(json::Reader<json::request_bounds> reader) : reader_{std::move(reader)} {}
	json::Reader<json::request_bounds> reader_;
};

export [[nodiscard]] auto array_size(Model const& model, std::initializer_list<Step> path) -> std::optional<std::size_t> {
	auto const arr = model.array_at(path);
	return arr ? std::optional{arr->size()} : std::nullopt;
}

}
