// SPDX-License-Identifier: AGPL-3.0-only
export module engine.store;

import std;
import engine.core;
import engine.json;
import engine.model;
import engine.tokenizer;

/**
 * Stored responses: what `previous_response_id`, `GET` and `DELETE /v1/responses/{id}` and the input items list read.
 * One owner (the api's service, on the server's thread) holds the store; it is bounded in entries and bytes and
 * evicts the least recently used.
 */
namespace engine::store {

/** A response's id: 128 bits from the server's randomness, spelled `resp_` and 32 lowercase hex digits. */
export struct ResponseId {
	static constexpr std::string_view prefix = "resp_";
	static constexpr std::size_t hex_digits = (sizeof(std::uint64_t) + sizeof(std::uint64_t)) * 2;
	/**
	 * Exact wire length of a server-issued response id (`resp_` + 32 lowercase hex digits = 37 bytes).
	 * @limitKind derived
	 * @owner src/store/store.cc
	 * @unit bytes
	 * @scope wire length of `ResponseId::text()`
	 * @derivation `prefix.size() + (sizeof(high) + sizeof(low)) * 2` (`5 + 32 = 37`)
	 * @from src/store/store.cc engine::store::ResponseId
	 */
	static constexpr std::size_t text_bytes = prefix.size() + hex_digits;

	std::uint64_t high;
	std::uint64_t low;

	/** The id a client names, or nothing when the text is no id this server could have issued. */
	[[nodiscard]] static auto parse(std::string_view text) -> std::optional<ResponseId> {
		if (text.size() != text_bytes || !text.starts_with(prefix)) {
			return std::nullopt;
		}
		auto const digits = text.substr(prefix.size());
		// Server-issued ids use lowercase hex only; `core::parse_hex` also accepts uppercase.
		auto const high = core::parse_hex<std::uint64_t>(digits.substr(0, 16));
		auto const low = core::parse_hex<std::uint64_t>(digits.substr(16, 16));
		if (!high || !low || std::ranges::any_of(digits, [](char ch) { return ch >= 'A' && ch <= 'F'; })) {
			return std::nullopt;
		}
		return ResponseId{.high = *high, .low = *low};
	}

	[[nodiscard]] auto text() const -> std::string {
		return std::format("resp_{:016x}{:016x}", high, low);
	}

	[[nodiscard]] constexpr auto operator<=>(ResponseId const&) const = default;
};

static_assert(ResponseId::text_bytes == 37, "resp_ + 32 lowercase hex digits");

/** A stored response: the response as it was answered, its input items, and the exact token sequence it leaves. */
export struct Stored {
	json::Response response;
	std::vector<json::StoredInput> input;
	/** The prompt as it ran, then every generated token: what a continuation submits before its new input. */
	std::vector<tokenizer::Id> sequence;

	[[nodiscard]] auto operator==(Stored const&) const -> bool = default;
};

/** A store's bounds: the most responses it holds at once, and the bytes they may take in all, by `footprint`. */
export struct Bounds {
	std::size_t responses;
	std::size_t bytes;
};

/**
 * Maximum token-sequence byte footprint for one full 1M-context stored response (`4 MiB`).
 * @limitKind derived
 * @owner src/store/store.cc
 * @unit bytes
 * @scope `Stored::sequence` storage for one 1M-context response
 * @derivation `model::max_positions * sizeof(tokenizer::Id)` (`1,048,576 * 4 = 4,194,304`)
 * @from device/model.h engine::model::max_positions
 */
inline constexpr std::size_t max_sequence_bytes = model::max_positions * sizeof(tokenizer::Id);

/**
 * Maximum number of stored responses kept simultaneously in host RAM.
 * @limitKind provisional
 * @owner src/store/store.cc
 * @unit stored responses
 * @scope server-wide LRU response history table
 * @guards Hash-table bucket reservation and LRU list node overhead when storing many small responses.
 * @measure Steady-state active conversation count and `previous_response_id` retention depth on the serving host.
 * @origin pre-existing server store entry cap
 * @recorded 2026-12-09
 */
inline constexpr std::size_t server_store_max_responses = 4096;

/**
 * Maximum total host-RAM footprint of stored responses (`2 GiB`). One worst-case 1M-context stored response holds
 * at most `max_sequence_bytes` (`4 MiB`) plus one request (`64 MiB`) and one response body (`64 MiB`) ≈ `132 MiB`,
 * so `2 GiB` retains at least 15 maximal 1M-context responses while staying below available non-pinned host RAM.
 * @limitKind provisional
 * @owner src/store/store.cc
 * @unit bytes
 * @scope server-wide LRU stored response memory budget
 * @guards Host RAM outside pinned 1 GiB hugepage PLE and embedding tables so response retention never starves serving.
 * @measure Available unpinned host RAM and peak stored-response working set on the production dual-3090 server box.
 * @origin pre-existing server store byte budget re-verified for 1M context
 * @recorded 2026-12-09
 */
inline constexpr std::size_t server_store_max_bytes = std::size_t{2} << 30U;

/** The server's store bounds. */
export inline constexpr Bounds server_bounds{.responses = server_store_max_responses, .bytes = server_store_max_bytes};

static_assert(server_bounds.bytes >= max_sequence_bytes + (2 * json::request_bounds.document_bytes),
              "store byte bound accommodates full 1M-context stored responses");

/** What a stored response takes against a store's byte bound: its struct sizes, its tokens, and every dynamic string. */
export [[nodiscard]] auto footprint(Stored const& stored) -> std::size_t {
	auto const opt_size = [](std::optional<std::string> const& text) { return text ? text->size() : std::size_t{0}; };
	auto bytes = sizeof(Stored) + sizeof(ResponseId) + (stored.sequence.size() * sizeof(tokenizer::Id));
	for (auto const& input : stored.input) {
		bytes += sizeof(json::StoredInput) + input.id.size() +
		         core::match(
		             input.item, [](json::MessageItem const& item) { return item.text.size(); },
		             [](json::FunctionCallItem const& item) { return item.call_id.size() + item.name.size() + item.arguments.text().size(); },
		             [](json::FunctionOutputItem const& item) { return item.call_id.size() + item.output.size(); },
		             [](json::CustomCallItem const& item) { return item.call_id.size() + item.name.size() + item.input.size(); },
		             [](json::CustomOutputItem const& item) { return item.call_id.size() + item.output.size(); },
		             [](json::ReasoningItem const& item) { return item.text.size(); });
	}
	for (auto const& output : stored.response.output) {
		bytes += sizeof(json::OutputItem) +
		         core::match(
		             output, [](json::ReasoningOutput const& item) { return item.id.size() + item.text.size(); },
		             [](json::MessageOutput const& item) { return item.id.size() + item.text.size(); },
		             [](json::FunctionCallOutput const& item) {
			             return item.id.size() + item.call_id.size() + item.name.size() + item.arguments.size();
		             },
		             [](json::CustomCallOutput const& item) {
			             return item.id.size() + item.call_id.size() + item.name.size() + item.input.size();
		             });
	}
	auto const& response = stored.response;
	bytes += response.id.size() + response.model.size() + opt_size(response.instructions) + opt_size(response.previous_response_id);
	for (auto const& pair : response.metadata) {
		bytes += sizeof(json::MetadataPair) + pair.key.size() + pair.value.size();
	}
	for (auto const& tool : response.tools) {
		bytes += sizeof(json::Tool) + tool.name.size() + opt_size(tool.description) +
		         core::match(
		             tool.input, [](json::FunctionTool const& fn) { return fn.parameters ? fn.parameters->text().size() : std::size_t{0}; },
		             [](json::CustomTool const& custom) { return custom.grammar ? custom.grammar->definition.size() : std::size_t{0}; });
	}
	return bytes;
}

export enum class Removal : std::uint8_t {
	Removed,
	/** No such response is stored: it never was, it was deleted, or it was evicted. */
	Absent,
};

struct Hash {
	[[nodiscard]] auto operator()(ResponseId const& id) const -> std::size_t {
		return std::hash<std::uint64_t>{}(id.high ^ (id.low * 0x9e37'79b9'7f4a'7c15ULL));
	}
};

/**
 * The stored responses, least recently used first. Reading a response for a continuation, a retrieval or a listing
 * makes it the most recently used, so a parent many requests branch from stays while they run; a branch copies the
 * parent's sequence when it is submitted and needs nothing of the parent afterwards.
 */
export template<Bounds L>
class BasicStore {
public:
	static_assert(L.responses > 0 && L.bytes > 0);

	BasicStore() {
		entries_.reserve(L.responses);
	}

	/** Stores a response under a fresh id, evicting the least recently used until it fits. */
	auto insert(ResponseId id, Stored&& stored) -> void {
		auto const size = footprint(stored);
		// A response is bounded by the context and the largest response body, far below the store's bound.
		core::invariant(size <= L.bytes && !entries_.contains(id));
		while (entries_.size() == L.responses || bytes_ + size > L.bytes) {
			core::invariant(!order_.empty());
			std::ignore = remove(order_.front());
		}
		order_.push_back(id);
		bytes_ += size;
		entries_.emplace(id, Entry{.stored = std::move(stored), .at = std::prev(order_.end()), .bytes = size});
	}

	/** The stored response, now the most recently used; nothing when it is not stored. */
	[[nodiscard]] auto find(ResponseId id) -> std::optional<Stored const&> {
		auto const found = entries_.find(id);
		if (found == entries_.end()) {
			return std::nullopt;
		}
		order_.splice(order_.end(), order_, found->second.at);
		return found->second.stored;
	}

	[[nodiscard]] auto remove(ResponseId id) -> Removal {
		auto const found = entries_.find(id);
		if (found == entries_.end()) {
			return Removal::Absent;
		}
		bytes_ -= found->second.bytes;
		order_.erase(found->second.at);
		entries_.erase(found);
		return Removal::Removed;
	}

	[[nodiscard]] auto size() const -> std::size_t {
		return entries_.size();
	}

	[[nodiscard]] auto bytes() const -> std::size_t {
		return bytes_;
	}

private:
	struct Entry {
		Stored stored;
		std::list<ResponseId>::iterator at;
		std::size_t bytes;
	};

	std::list<ResponseId> order_;
	std::unordered_map<ResponseId, Entry, Hash> entries_;
	std::size_t bytes_ = 0;
};

export using Store = BasicStore<server_bounds>;

}
