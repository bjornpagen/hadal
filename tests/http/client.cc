// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http_test_client;

import std;
import engine.core;
import engine.net;

/** Independent HTTP/1.1 + WHATWG SSE + form-urlencoded oracle for server and OpenAI tests. */
namespace engine::http_test_client {

export struct Parsed { int status; std::map<std::string, std::string> fields; std::string body; };
export struct Responses { std::vector<Parsed> complete; std::size_t interim; std::size_t rest; bool malformed; };
export struct Parameter { std::string name; std::string value; };
export enum class Peer : std::uint8_t { Open, Closed };

[[nodiscard]] auto lower(std::string_view text) -> std::string {
	return text | std::views::transform(core::ascii_lower) | std::ranges::to<std::string>();
}

[[nodiscard]] auto digits(std::string_view text, std::size_t base) -> std::optional<std::size_t> {
	if (text.empty()) { return std::nullopt; }
	auto value = std::size_t{0};
	for (auto const c : text) {
		auto const d = core::hex_digit(c);
		if (!d || *d >= base || value > (std::numeric_limits<std::size_t>::max() - *d) / base) { return std::nullopt; }
		value = (value * base) + *d;
	}
	return value;
}

struct Incomplete {};
struct Broken {};
struct Body { std::string data; std::size_t span; };
using Framed = std::variant<Incomplete, Broken, Body>;

[[nodiscard]] auto dechunk(std::string_view bytes) -> Framed {
	auto data = std::string{};
	for (auto offset = std::size_t{0};;) {
		auto const line_end = bytes.find("\r\n", offset);
		if (line_end == std::string_view::npos) { return Incomplete{}; }
		auto const size = digits(bytes.substr(offset, line_end - offset), 16);
		if (!size) { return Broken{}; }
		auto const start = line_end + 2;
		if (bytes.size() < start + *size + 2) { return Incomplete{}; }
		if (bytes.substr(start + *size, 2) != "\r\n") { return Broken{}; }
		data += bytes.substr(start, *size);
		offset = start + *size + 2;
		if (*size == 0) { return Body{.data = std::move(data), .span = offset}; }
	}
}

[[nodiscard]] auto sized(std::string_view bytes, std::string_view length) -> Framed {
	auto const size = digits(length, 10);
	if (!size) { return Broken{}; }
	return bytes.size() < *size ? Framed{Incomplete{}} : Framed{Body{.data = std::string{bytes.substr(0, *size)}, .span = *size}};
}

export [[nodiscard]] auto parse_responses(std::string_view bytes) -> Responses {
	auto out = Responses{.complete = {}, .interim = 0, .rest = bytes.size(), .malformed = false};
	for (auto offset = std::size_t{0};;) {
		auto const head_end = bytes.find("\r\n\r\n", offset);
		if (head_end == std::string_view::npos) { return out; }
		auto lines = std::views::split(bytes.substr(offset, head_end - offset), std::string_view{"\r\n"});
		auto line = lines.begin();
		auto const status_line = std::string_view{*line};
		auto const status = digits(status_line.substr(std::min<std::size_t>(9, status_line.size()), 3), 10);
		if (!status_line.starts_with("HTTP/1.1 ") || !status) { out.malformed = true; return out; }
		auto parsed = Parsed{.status = static_cast<int>(*status), .fields = {}, .body = ""};
		for (++line; line != lines.end(); ++line) {
			auto const text = std::string_view{*line};
			auto const colon = text.find(':');
			if (colon == std::string_view::npos) { out.malformed = true; return out; }
			auto value = text.substr(colon + 1);
			while (value.starts_with(' ')) { value.remove_prefix(1); }
			parsed.fields[lower(text.substr(0, colon))] = std::string{value};
		}
		if (parsed.status == 100) {
			++out.interim;
			offset = head_end + 4;
			out.rest = bytes.size() - offset;
			continue;
		}
		auto const rest = bytes.substr(head_end + 4);
		auto const length = parsed.fields.find("content-length");
		auto framed = length != parsed.fields.end()                 ? sized(rest, length->second)
		              : parsed.fields.contains("transfer-encoding") ? dechunk(rest)
		                                                            : Framed{Broken{}};
		if (std::holds_alternative<Broken>(framed)) { out.malformed = true; return out; }
		if (std::holds_alternative<Incomplete>(framed)) { return out; }
		auto& body = std::get<Body>(framed);
		parsed.body = std::move(body.data);
		offset = head_end + 4 + body.span;
		out.complete.push_back(std::move(parsed));
		out.rest = bytes.size() - offset;
	}
}

export [[nodiscard]] auto decode_events(std::string_view stream) -> std::vector<std::string> {
	auto events = std::vector<std::string>{};
	auto data = std::string{};
	while (!stream.empty()) {
		auto const end = stream.find_first_of("\r\n");
		if (end == std::string_view::npos) { break; }
		auto const line = stream.substr(0, end);
		stream.remove_prefix(end + (stream.substr(end).starts_with("\r\n") ? 2 : 1));
		if (line.empty()) {
			if (!data.empty()) { data.pop_back(); events.push_back(std::exchange(data, {})); }
			continue;
		}
		auto const colon = line.find(':');
		if (line.substr(0, colon) == "data") {
			auto value = colon == std::string_view::npos ? std::string_view{} : line.substr(colon + 1);
			if (value.starts_with(' ')) { value.remove_prefix(1); }
			data += value;
			data += '\n';
		}
	}
	return events;
}

export [[nodiscard]] auto normalized(std::string_view data) -> std::string {
	auto out = std::string{};
	out.reserve(data.size());
	for (auto i = std::size_t{0}; i < data.size(); ++i) {
		if (data[i] == '\r') {
			out += '\n';
			if (i + 1 < data.size() && data[i + 1] == '\n') { ++i; }
		} else {
			out += data[i];
		}
	}
	return out;
}

[[nodiscard]] constexpr auto is_unreserved(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || core::ascii_digit(c) || std::string_view{"-._~*"}.contains(c);
}

export [[nodiscard]] auto form_encoded(std::string_view bytes, std::mt19937_64& rng) -> std::string {
	constexpr std::string_view hex = "0123456789ABCDEF0123456789abcdef";
	auto out = std::string{};
	for (auto const c : bytes) {
		auto const choice = rng() % 2;
		if (is_unreserved(c) && choice == 0) {
			out += c;
		} else if (c == ' ' && choice == 0) {
			out += '+';
		} else {
			auto const b = std::bit_cast<std::uint8_t>(c);
			out += '%';
			out += hex[((rng() % 2) * 16) + (unsigned{b} >> 4U)];
			out += hex[((rng() % 2) * 16) + (unsigned{b} & 0xfU)];
		}
	}
	return out;
}

export [[nodiscard]] auto query_string(std::span<Parameter const> parameters, std::mt19937_64& rng) -> std::string {
	auto out = std::string{};
	for (auto const& p : parameters) {
		out += out.empty() ? "" : "&";
		out += form_encoded(p.name, rng);
		if (!p.value.empty() || rng() % 2 == 0) { out += '=' + form_encoded(p.value, rng); }
	}
	return out;
}

export struct Client {
	net::Socket socket;
	std::string received;
	Peer peer;

	auto pull() -> void {
		auto buffer = std::array<char, 65536>{};
		while (peer == Peer::Open) {
			auto const got = socket.receive(buffer);
			if (auto const moved = core::alternative<net::Transferred>(got)) {
				received.append(std::string_view{buffer}.substr(0, moved->count));
			} else if (std::holds_alternative<net::WouldBlock>(got)) {
				return;
			} else {
				peer = Peer::Closed;
			}
		}
	}

	[[nodiscard]] auto push(std::string_view bytes) -> std::size_t {
		auto sent = std::size_t{0};
		while (sent < bytes.size()) {
			auto const moved = core::alternative<net::Transferred>(socket.send(bytes.substr(sent)));
			if (!moved) { break; }
			sent += moved->count;
		}
		return sent;
	}
};

export [[nodiscard]] auto connect(std::uint16_t port) -> std::optional<Client> {
	auto socket = net::Socket::connect(net::Endpoint{.address = net::loopback, .port = port});
	return socket ? std::optional{Client{.socket = std::move(*socket), .received = "", .peer = Peer::Open}} : std::nullopt;
}

}
