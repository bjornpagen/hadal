// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:write;

import std;
import engine.core;
import engine.simdjson;
import :core;

namespace engine::json {

/** Where a writer's bytes go. */
export template<class O>
concept Sink = requires(O& out, std::string_view text) { out.put(text); };

/** Counting sink for the measure pass of bounded appends. */
export class Measure {
public:
	auto put(std::string_view text) -> void { bytes_ += text.size(); }
	[[nodiscard]] auto bytes() const -> std::size_t { return bytes_; }

private:
	std::size_t bytes_ = 0;
};

/** Adapts an owning `std::string` into a `Sink` without copying. */
export struct StringSink {
	std::string& bytes;
	auto put(std::string_view text) -> void { bytes.append(text); }
};

inline constexpr auto short_escapes = std::array<std::pair<char, std::string_view>, 7>{{
    {'"', "\\\""}, {'\\', "\\\\"}, {'\b', "\\b"}, {'\f', "\\f"}, {'\n', "\\n"}, {'\r', "\\r"}, {'\t', "\\t"},
}};

[[nodiscard]] constexpr auto needs_escape(char byte) -> bool {
	return byte == '"' || byte == '\\' || std::bit_cast<std::uint8_t>(byte) < 0x20U;
}

/** Writes the JSON-escaped interior bytes of `text` (without surrounding quotes), preserving valid UTF-8. */
export template<Sink O>
auto put_string_body(O& out, std::string_view text) -> void {
	core::invariant(simdjson::valid_utf8(text));
	for (auto at = std::size_t{0}; at < text.size();) {
		auto const begin = at;
		while (at < text.size() && !needs_escape(text[at])) {
			++at;
		}
		if (at > begin) {
			out.put(text.substr(begin, at - begin));
		}
		if (at == text.size()) {
			break;
		}
		if (auto const found = std::ranges::find(short_escapes, text[at], &std::pair<char, std::string_view>::first);
		    found != short_escapes.end()) {
			out.put(found->second);
		} else {
			auto constexpr hex = std::string_view{"0123456789abcdef"};
			auto const value = std::uint32_t{std::bit_cast<std::uint8_t>(text[at])};
			auto const code = std::array{'\\', 'u', '0', '0', hex[value >> 4U], hex[value & 0xFU]};
			out.put(std::string_view{code.data(), code.size()});
		}
		++at;
	}
}

export inline auto put_string_body(std::string& out, std::string_view text) -> void {
	auto sink = StringSink{.bytes = out};
	put_string_body(sink, text);
}

/** Writes `text` as a quoted JSON string. */
export template<Sink O>
auto put_string(O& out, std::string_view text) -> void {
	out.put("\"");
	put_string_body(out, text);
	out.put("\"");
}

export inline auto put_string(std::string& out, std::string_view text) -> void {
	auto sink = StringSink{.bytes = out};
	put_string(sink, text);
}

/** Integer types printed as JSON numbers; `bool` is a JSON literal, not a number. */
export template<class I>
concept Integer = std::integral<I> && !std::same_as<I, bool>;

template<Sink O, class N>
auto put_number(O& out, N value) -> void {
	if constexpr (std::floating_point<N>) {
		core::invariant(std::isfinite(value));
	}
	auto digits = std::array<char, 32>{};
	auto const written = std::to_chars(digits.data(), std::to_address(digits.end()), value);
	core::invariant(!std::make_error_code(written.ec));
	auto const text = std::string_view{digits.data(), written.ptr};
	out.put(text);
	if constexpr (std::floating_point<N>) {
		if (text.find_first_of(".e") == std::string_view::npos) {
			out.put(".0");
		}
	}
}

export template<Sink O> class Members;
export template<Sink O> class Elements;

export template<Sink O, std::invocable<Members<O>&> F>
auto write_object(O& out, F const& fill) -> void {
	out.put("{");
	auto members = Members<O>{out};
	fill(members);
	out.put("}");
}

export template<Sink O, std::invocable<Elements<O>&> F>
auto write_array(O& out, F const& fill) -> void {
	out.put("[");
	auto elements = Elements<O>{out};
	fill(elements);
	out.put("]");
}

/** Shared scalar value core used by `Members<O>` and `Elements<O>`. */
template<Sink O> auto put_value(O& out, std::string_view value) -> void { put_string(out, value); }
template<Sink O, Integer I> auto put_value(O& out, I value) -> void { put_number(out, value); }
template<Sink O> auto put_value(O& out, double value) -> void { put_number(out, value); }
template<Sink O, std::same_as<bool> Flag> auto put_value(O& out, Flag value) -> void { out.put(value ? "true" : "false"); }
template<Sink O> auto put_value(O& out, std::nullptr_t) -> void { out.put("null"); }
template<Sink O> auto put_value(O& out, JsonText const& value) -> void { out.put(value.text()); }

/** Writes the members of one JSON object in call order; nested containers close automatically. */
export template<Sink O>
class Members {
public:
	explicit Members(O& out) : out_{out} {}

	auto string(std::string_view name, std::string_view value) -> void { emit(name, value); }
	template<Integer I> auto integer(std::string_view name, I value) -> void { emit(name, value); }
	auto real(std::string_view name, double value) -> void { emit(name, value); }
	auto boolean(std::string_view name, bool value) -> void { emit(name, value); }
	auto null(std::string_view name) -> void { emit(name, nullptr); }
	auto json(std::string_view name, JsonText const& value) -> void { emit(name, value); }

	/** Writes `name: *value` when present, or `name: null` when absent. */
	template<class T>
	auto nullable(std::string_view name, std::optional<T> const& value) -> void {
		if (!value) {
			emit(name, nullptr);
		} else if constexpr (std::convertible_to<T const&, std::string_view>) {
			emit(name, std::string_view{*value});
		} else {
			emit(name, *value);
		}
	}

	template<std::invocable<Members<O>&> F> auto object(std::string_view name, F const& fill) -> void { key(name); write_object(out_, fill); }
	template<std::invocable<Elements<O>&> F> auto array(std::string_view name, F const& fill) -> void { key(name); write_array(out_, fill); }

private:
	template<class V> auto emit(std::string_view name, V const& value) -> void { key(name); put_value(out_, value); }
	auto key(std::string_view name) -> void {
		if (written_++ > 0) {
			out_.put(",");
		}
		put_string(out_, name);
		out_.put(":");
	}

	O& out_;
	std::size_t written_ = 0;
};

/** Writes the elements of one JSON array in call order; nested containers close automatically. */
export template<Sink O>
class Elements {
public:
	explicit Elements(O& out) : out_{out} {}

	auto string(std::string_view value) -> void { emit(value); }
	template<Integer I> auto integer(I value) -> void { emit(value); }
	auto real(double value) -> void { emit(value); }
	auto boolean(bool value) -> void { emit(value); }
	auto null() -> void { emit(nullptr); }
	auto json(JsonText const& value) -> void { emit(value); }
	template<std::invocable<Members<O>&> F> auto object(F const& fill) -> void { next(); write_object(out_, fill); }
	template<std::invocable<Elements<O>&> F> auto array(F const& fill) -> void { next(); write_array(out_, fill); }

private:
	template<class V> auto emit(V const& value) -> void { next(); put_value(out_, value); }
	auto next() -> void {
		if (written_++ > 0) {
			out_.put(",");
		}
	}

	O& out_;
	std::size_t written_ = 0;
};

/** An append did not fit: it needed `needed` bytes where `available` remained. Nothing was written. */
export struct [[nodiscard]] Overflow {
	std::size_t needed;
	std::size_t available;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(Overflow const&) const -> bool = default;
};

/** Fixed-capacity byte buffer: appends fit whole or fail without mutating the buffer. */
export class Buffer {
public:
	explicit Buffer(std::size_t capacity) : capacity_{capacity} { bytes_.reserve(capacity); }

	[[nodiscard]] auto text() const -> std::string_view { return bytes_; }
	[[nodiscard]] auto available() const -> std::size_t { return capacity_ - bytes_.size(); }
	auto clear() -> void { bytes_.clear(); }
	auto put(std::string_view text) -> void {
		core::invariant(text.size() <= available());
		bytes_.append(text);
	}

	template<class W>
	    requires std::invocable<W const&, Measure&> && std::invocable<W const&, Buffer&>
	[[nodiscard]] auto append(W const& write) -> core::Result<void, Overflow> {
		auto measure = Measure{};
		write(measure);
		if (measure.bytes() > available()) {
			return std::unexpected(Overflow{.needed = measure.bytes(), .available = available()});
		}
		auto const before = bytes_.size();
		write(*this);
		core::invariant(bytes_.size() - before == measure.bytes());
		return {};
	}

	[[nodiscard]] auto take() && -> std::string { return std::move(bytes_); }

private:
	std::string bytes_;
	std::size_t capacity_;
};

/** A deterministic writer runs once to measure and once to fill the exact reservation. */
export template<class W>
    requires std::invocable<W const&, Measure&> && std::invocable<W const&, Buffer&>
[[nodiscard]] auto encode(W const& write) -> std::string {
	auto measure = Measure{};
	write(measure);
	auto buffer = Buffer{measure.bytes()};
	write(buffer);
	core::invariant(buffer.available() == 0);
	return std::move(buffer).take();
}

template<class Fill>
[[nodiscard]] auto append_object(Buffer& buffer, Fill const& fill) -> core::Result<void, Overflow> {
	return buffer.append([&fill](auto& out) { write_object(out, fill); });
}
export template<class Fill>
[[nodiscard]] auto encode_object(Fill const& fill) -> std::string {
	return encode([&fill](auto& out) { write_object(out, fill); });
}
template<class Fill>
[[nodiscard]] auto measure_object(Fill const& fill) -> std::size_t {
	auto measured = Measure{};
	write_object(measured, fill);
	return measured.bytes();
}

}
