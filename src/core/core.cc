// SPDX-License-Identifier: AGPL-3.0-only
export module engine.core;

export import :utf8;

import std;
import engine.fail;

namespace engine::core {

/**
 * The decision every caller of a fallible operation makes: could the same operation, retried later with nothing
 * changed by the caller, plausibly succeed? Contention, peer disconnects and resource pressure are transient;
 * protocol violations, misuse, corruption and configuration errors are permanent. When unsure, permanent.
 */
export enum class Retry : std::uint8_t {
	Permanent,
	Transient,
};

/** An error type a caller can decide on: it classifies retryability. */
export template<class E>
concept Classified = std::regular<E> && requires(E const& error) {
	{ error.retry() } -> std::same_as<Retry>;
};

/** Recoverable failure. Only a classified error can be the failure of a result. */
export template<class T, Classified E>
using Result = std::expected<T, E>;

/** Impossible programmer state: reports the violated site and aborts, in every build. */
export using fail::invariant;

/** The value does not fit the target integer type. */
export struct [[nodiscard]] OutOfRange {
	[[nodiscard]] constexpr auto retry() const -> Retry {
		return Retry::Permanent;
	}

	[[nodiscard]] constexpr auto operator==(OutOfRange const&) const -> bool = default;
};

/** Converts an integer whose range the program guarantees; a value that does not fit is an invariant violation. */
export template<std::integral To, std::integral From>
[[nodiscard]] constexpr auto narrow(From value) -> To {
	invariant(std::in_range<To>(value));
	return static_cast<To>(value);
}

/** Converts an integer that came from outside the program; a value that does not fit is the caller's decision. */
export template<std::integral To, std::integral From>
[[nodiscard]] constexpr auto try_narrow(From value) -> Result<To, OutOfRange> {
	if (!std::in_range<To>(value)) {
		return std::unexpected(OutOfRange{});
	}
	return static_cast<To>(value);
}

/** The variant's `T` alternative as a borrow, or nullopt when it holds another: `std::get_if` without a pointer. */
export template<class T, class... Alternatives>
[[nodiscard]] constexpr auto alternative(std::variant<Alternatives...>& value) -> std::optional<T&> {
	if (!std::holds_alternative<T>(value)) {
		return std::nullopt;
	}
	return std::get<T>(value);
}

export template<class T, class... Alternatives>
[[nodiscard]] constexpr auto alternative(std::variant<Alternatives...> const& value) -> std::optional<T const&> {
	if (!std::holds_alternative<T>(value)) {
		return std::nullopt;
	}
	return std::get<T>(value);
}

/**
 * Inheritance-free variant matcher: dispatches the active alternative of `variant` to the first matching arm in `arms`,
 * allowing typed arms followed by a generic fallback without multiple inheritance or overload ambiguity.
 */
template<class... Arms>
struct ArmDispatcher {
	std::tuple<Arms...> arms;

	template<std::size_t Index, class Self, class Arg>
	static constexpr auto dispatch(Self&& self, Arg&& arg) -> decltype(auto) {
		if constexpr (std::invocable<decltype(std::get<Index>(std::forward<Self>(self).arms)), Arg>) {
			return std::invoke(std::get<Index>(std::forward<Self>(self).arms), std::forward<Arg>(arg));
		} else {
			static_assert(Index + 1 < sizeof...(Arms), "match arms do not handle every variant alternative");
			return dispatch<Index + 1>(std::forward<Self>(self), std::forward<Arg>(arg));
		}
	}

	template<class Arg>
	constexpr auto operator()(Arg&& arg) -> decltype(auto) {
		return dispatch<0>(*this, std::forward<Arg>(arg));
	}

	template<class Arg>
	constexpr auto operator()(Arg&& arg) const -> decltype(auto) {
		return dispatch<0>(*this, std::forward<Arg>(arg));
	}
};

export template<class Variant, class... Arms>
constexpr auto match(Variant&& variant, Arms&&... arms) -> decltype(auto) {
	return std::visit(ArmDispatcher<std::decay_t<Arms>...>{.arms = {std::forward<Arms>(arms)...}}, std::forward<Variant>(variant));
}

// Both supported hosts share the wire byte order. A bool cannot represent every possible input byte.
static_assert(std::endian::native == std::endian::little);
template<class T>
concept WireScalar = (std::integral<T> || std::floating_point<T>) && !std::same_as<std::remove_cv_t<T>, bool> &&
                     (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);

template<WireScalar T>
using WireBytes = std::array<std::byte, sizeof(T)>;

/** Reads one little-endian scalar from a possibly unaligned offset. */
export template<WireScalar T>
[[nodiscard]] constexpr auto read_le(std::span<std::byte const> bytes, std::size_t offset) -> T {
	invariant(offset <= bytes.size() && bytes.size() - offset >= sizeof(T));
	auto raw = WireBytes<T>{};
	std::ranges::copy(bytes.subspan(offset, sizeof(T)), raw.begin());
	return std::bit_cast<T>(raw);
}

/** Writes one little-endian scalar at a possibly unaligned offset. */
export template<WireScalar T>
constexpr auto write_le(std::span<std::byte> bytes, std::size_t offset, T value) -> void {
	invariant(offset <= bytes.size() && bytes.size() - offset >= sizeof(T));
	std::ranges::copy(std::bit_cast<WireBytes<T>>(value), bytes.subspan(offset).begin());
}

/** Appends one little-endian scalar to the output. */
export template<WireScalar T>
auto append_le(std::vector<std::byte>& out, T value) -> void {
	out.append_range(std::bit_cast<WireBytes<T>>(value));
}

/** Decodes a contiguous sequence of little-endian scalars. */
export template<WireScalar T>
[[nodiscard]] auto decode_le_vec(std::span<std::byte const> bytes) -> std::vector<T> {
	invariant(bytes.size() % sizeof(T) == 0);
	auto out = std::vector<T>(bytes.size() / sizeof(T));
	std::ranges::copy(bytes, std::as_writable_bytes(std::span{out}).begin());
	return out;
}

/** Deterministic SplitMix64 mixer. */
export [[nodiscard]] constexpr auto splitmix64(std::uint64_t state) -> std::uint64_t {
	auto mixed = state;
	mixed = (mixed ^ (mixed >> 30U)) * 0xbf58'476d'1ce4'e5b9ULL;
	mixed = (mixed ^ (mixed >> 27U)) * 0x94d0'49bb'1331'11ebULL;
	return mixed ^ (mixed >> 31U);
}

/** ASCII byte helpers (locale-independent, branchless unsigned range arithmetic). */
export [[nodiscard]] constexpr auto ascii_lower(char ch) -> char {
	auto const raw = std::uint32_t{std::bit_cast<std::uint8_t>(ch)};
	auto const upper = static_cast<std::uint32_t>((raw - std::uint32_t{'A'}) < 26U);
	return std::bit_cast<char>(static_cast<std::uint8_t>(raw | (upper << 5U)));
}

export [[nodiscard]] constexpr auto ascii_digit(char ch) -> bool {
	return (std::uint32_t{std::bit_cast<std::uint8_t>(ch)} - std::uint32_t{'0'}) < 10U;
}

export [[nodiscard]] constexpr auto ascii_space(char ch) -> bool {
	return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

export [[nodiscard]] constexpr auto trim_ascii(std::string_view text) -> std::string_view {
	while (!text.empty() && ascii_space(text.front())) {
		text.remove_prefix(1);
	}
	while (!text.empty() && ascii_space(text.back())) {
		text.remove_suffix(1);
	}
	return text;
}

export [[nodiscard]] constexpr auto equal_ascii_fold(std::string_view left, std::string_view right) -> bool {
	if (left.size() != right.size()) {
		return false;
	}
	for (auto idx = std::size_t{0}; idx < left.size(); ++idx) {
		if (ascii_lower(left[idx]) != ascii_lower(right[idx])) {
			return false;
		}
	}
	return true;
}

/** Hexadecimal nibble value of `ch`, or nullopt if not in `[0-9a-fA-F]`. */
export [[nodiscard]] constexpr auto hex_digit(char ch) -> std::optional<std::uint8_t> {
	auto const raw = std::uint32_t{std::bit_cast<std::uint8_t>(ch)};
	if (auto const digit = raw - std::uint32_t{'0'}; digit < 10U) {
		return static_cast<std::uint8_t>(digit);
	}
	if (auto const alpha = (raw | 0x20U) - std::uint32_t{'a'}; alpha < 6U) {
		return static_cast<std::uint8_t>(alpha + 10U);
	}
	return std::nullopt;
}

/** Parses non-empty unsigned hexadecimal `text` into `U`, refusing empty input, non-hex chars, or overflow. */
export template<std::unsigned_integral U>
[[nodiscard]] constexpr auto parse_hex(std::string_view text) -> std::optional<U> {
	if (text.empty()) {
		return std::nullopt;
	}
	constexpr auto max_nibbles = sizeof(U) * 2;
	if (text.size() > max_nibbles) {
		return std::nullopt;
	}
	auto value = U{0};
	for (auto const ch : text) {
		auto const digit = hex_digit(ch);
		if (!digit) {
			return std::nullopt;
		}
		value = static_cast<U>((value << 4U) | U{*digit});
	}
	return value;
}

/** Decodes a raw integer in `[0, Max]` into enum `E` whose dense enumerators start at 0. */
export template<class E, E Max, std::unsigned_integral Raw>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr auto decode_enum(Raw raw) -> std::optional<E> {
	auto const limit = static_cast<std::uint64_t>(std::to_underlying(Max));
	if (std::uint64_t{raw} > limit) {
		return std::nullopt;
	}
	return static_cast<E>(raw);
}

/** Bidirectional `constexpr` mapping between finite enum `E` and canonical wire/CLI names (one source of truth). */
export template<class E, std::size_t Count>
    requires std::is_enum_v<E>
struct EnumMap {
	std::array<std::pair<std::string_view, E>, Count> entries;

	[[nodiscard]] constexpr auto valid_unique() const -> bool {
		for (auto i = std::size_t{0}; i < Count; ++i) {
			for (auto j = i + 1; j < Count; ++j) {
				if (entries[i].first == entries[j].first || entries[i].second == entries[j].second) {
					return false;
				}
			}
		}
		return true;
	}

	[[nodiscard]] constexpr auto parse(std::string_view text) const -> std::optional<E> {
		for (auto const& [label, value] : entries) {
			if (label == text) {
				return value;
			}
		}
		return std::nullopt;
	}

	[[nodiscard]] constexpr auto name(E value) const -> std::string_view {
		for (auto const& [label, entry] : entries) {
			if (entry == value) {
				return label;
			}
		}
		invariant(false);
		std::unreachable();
	}
};

/** Compact open-addressed linear-probing hash map (`K` regular, `Hash` callable returning `std::size_t`). */
export template<std::regular K, std::movable V, class Hash>
    requires requires(Hash const& h, K const& k) {
	    { h(k) } -> std::convertible_to<std::size_t>;
    }
class FlatMap {
	struct Entry {
		K key;
		V value;
	};

public:
	FlatMap()
	    requires std::default_initializable<Hash>
	= default;
	explicit FlatMap(Hash hash) : hash_{std::move(hash)} {}

	[[nodiscard]] auto size() const noexcept -> std::size_t {
		return size_;
	}

	[[nodiscard]] auto empty() const noexcept -> bool {
		return size_ == 0;
	}

	auto reserve(std::size_t count) -> void {
		if (count <= max_load(slots_.size())) {
			return;
		}
		// The largest representable table also bounds bit_ceil and the one possible doubling.
		invariant(count <= max_load(std::bit_floor(slots_.max_size())));
		auto const base = std::max(std::size_t{8}, std::bit_ceil(count));
		auto old = std::vector<std::optional<Entry>>(count > max_load(base) ? base * 2 : base);
		std::swap(old, slots_);
		for (auto& slot : old) {
			if (slot) {
				slots_[probe(slot->key)] = std::move(slot);
			}
		}
	}

	auto clear() -> void {
		for (auto& slot : slots_) {
			slot.reset();
		}
		size_ = 0;
	}

	template<class Self>
	    requires std::is_lvalue_reference_v<Self&&>
	[[nodiscard]] auto find(this Self&& self, K const& key)
	    -> std::optional<std::conditional_t<std::is_const_v<std::remove_reference_t<Self>>, V const&, V&>> {
		if (!self.slots_.empty()) {
			auto const idx = self.probe(key);
			if (auto& slot = std::forward<Self>(self).slots_[idx]; slot) {
				return slot->value;
			}
		}
		return std::nullopt;
	}

	/** Inserts (key, value) if absent and returns the stored value and insertion result. */
	[[nodiscard]] auto try_emplace(K key, V value) -> std::pair<std::reference_wrapper<V>, bool> {
		return emplace_if_absent(std::move(key), value);
	}

	/** Inserts or overwrites the value while preserving the stored key. */
	auto insert_or_assign(K key, V value) -> void {
		auto const [stored, inserted] = emplace_if_absent(std::move(key), value);
		if (!inserted) {
			stored.get() = std::move(value);
		}
	}

private:
	// Truncate 70% without ever multiplying a full-size capacity by seven.
	[[nodiscard]] static constexpr auto max_load(std::size_t capacity) -> std::size_t {
		return (capacity / 10) * 7 + ((capacity % 10) * 7) / 10;
	}

	[[nodiscard]] auto probe(K const& key) const -> std::size_t {
		auto const mask = slots_.size() - 1;
		auto idx = static_cast<std::size_t>(hash_(key)) & mask;
		while (true) {
			if (auto const& slot = slots_[idx]; !slot || slot->key == key) {
				return idx;
			}
			idx = (idx + 1) & mask;
		}
	}

	// A hit must leave the incoming value available to the assigning caller.
	[[nodiscard]] auto emplace_if_absent(K&& key, V& value) -> std::pair<std::reference_wrapper<V>, bool> {
		reserve(size_ + 1);
		auto& slot = slots_[probe(key)];
		if (slot) {
			return {std::ref(slot->value), false};
		}
		++size_;
		return {std::ref(slot.emplace(std::move(key), std::move(value)).value), true};
	}

	Hash hash_;
	std::vector<std::optional<Entry>> slots_;
	std::size_t size_ = 0;
};

}
