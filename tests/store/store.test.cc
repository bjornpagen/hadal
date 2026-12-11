// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.store;
import engine.testing;

namespace {

namespace json = engine::json;
namespace store = engine::store;
namespace t = engine::testing;

/** Small bounds, so that both run out within a test: a few entries, a few of the largest generated responses. */
constexpr auto bounds = store::Bounds{.responses = 8, .bytes = 40'000};

using Store = store::BasicStore<bounds>;

[[nodiscard]] auto stored(std::mt19937_64& rng, std::uint64_t tag) -> store::Stored {
	auto const tokens = std::uniform_int_distribution<std::size_t>{0, 3000}(rng);
	auto sequence = std::vector<std::uint32_t>(tokens);
	std::ranges::generate(sequence, [&rng] { return static_cast<std::uint32_t>(rng() % 248'077); });
	auto text = std::string(std::uniform_int_distribution<std::size_t>{0, 2000}(rng), 'x');
	return store::Stored{
	    .response =
	        json::Response{
	            .id = std::format("resp_{:032x}", tag),
	            .created_at = 1,
	            .completed_at = 2,
	            .status = json::ResponseStatus::Completed,
	            .instructions = std::nullopt,
	            .metadata = {},
	            .model = "m",
	            .output = {json::MessageOutput{.id = "msg_1", .text = std::move(text), .status = json::ItemStatus::Completed}},
	            .tools = {},
	            .tool_choice = json::ToolChoiceMode::Auto,
	            .temperature = 1.0,
	            .top_p = 1.0,
	            .format = json::TextFormatMode::Text,
	            .effort = json::Effort::XHigh,
	            .max_output_tokens = std::nullopt,
	            .previous_response_id = std::nullopt,
	            .storage = json::Storage::Stored,
	            .usage = json::Usage{.input_tokens = 1, .cached_tokens = 0, .output_tokens = 1, .reasoning_tokens = 0},
	        },
	    .input = {json::StoredInput{.id = "msg_0", .item = json::MessageItem{.role = json::Role::User, .text = "q"}}},
	    .sequence = std::move(sequence),
	};
}

/** The oracle: a plain list in recency order, oldest first, evicting from the front exactly as the bounds say. */
struct Model {
	std::vector<std::pair<store::ResponseId, store::Stored>> entries;

	[[nodiscard]] auto bytes() const -> std::size_t {
		auto total = std::size_t{0};
		for (auto const& entry : entries) {
			total += store::footprint(entry.second);
		}
		return total;
	}

	auto insert(store::ResponseId id, store::Stored value) -> void {
		auto const size = store::footprint(value);
		while (entries.size() == bounds.responses || bytes() + size > bounds.bytes) {
			entries.erase(entries.begin());
		}
		entries.emplace_back(id, std::move(value));
	}

	[[nodiscard]] auto find(store::ResponseId id) -> std::optional<store::Stored> {
		auto const found = std::ranges::find(entries, id, &std::pair<store::ResponseId, store::Stored>::first);
		if (found == entries.end()) {
			return std::nullopt;
		}
		auto entry = std::move(*found);
		entries.erase(found);
		entries.push_back(std::move(entry));
		return entries.back().second;
	}

	[[nodiscard]] auto remove(store::ResponseId id) -> store::Removal {
		auto const found = std::ranges::find(entries, id, &std::pair<store::ResponseId, store::Stored>::first);
		if (found == entries.end()) {
			return store::Removal::Absent;
		}
		entries.erase(found);
		return store::Removal::Removed;
	}
};

/** Random inserts, reads and deletes: the store agrees with the oracle at every step, and stays within its bounds. */
auto agrees_with_the_model(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto held = Store{};
	auto model = Model{};
	auto issued = std::vector<store::ResponseId>{};
	for (auto step = 0; step < 4000; ++step) {
		auto const roll = rng() % 10;
		if (roll < 4 || issued.empty()) {
			auto const id = store::ResponseId{.high = rng(), .low = static_cast<std::uint64_t>(step)};
			auto value = stored(rng, id.low);
			model.insert(id, value);
			held.insert(id, std::move(value));
			issued.push_back(id);
		} else {
			auto const id = issued[rng() % issued.size()];
			if (roll < 8) {
				auto const expected = model.find(id);
				auto const found = held.find(id);
				if (!ctx.expect_eq(found.has_value(), expected.has_value())) {
					return;
				}
				if (found && expected && *found != *expected) {
					ctx.fail(std::format("step {}: find disagrees with oracle", step));
					return;
				}
			} else if (!ctx.expect_eq(held.remove(id), model.remove(id))) {
				return;
			}
		}
		if (!ctx.expect_eq(held.size(), model.entries.size()) || !ctx.expect_eq(held.bytes(), model.bytes()) ||
		    !ctx.expect_le(held.size(), bounds.responses) || !ctx.expect_le(held.bytes(), bounds.bytes)) {
			return;
		}
	}
}

/** A parent read by every one of its branches stays while other responses come and go. */
auto a_parent_read_by_its_branches_stays(t::Context& ctx) -> void {
	auto rng = t::generator(7);
	auto held = Store{};
	auto const parent = store::ResponseId{.high = 1, .low = 1};
	held.insert(parent, stored(rng, 1));
	for (auto branch = std::uint64_t{2}; branch < 200; ++branch) {
		if (!ctx.expect(held.find(parent).has_value(), "parent stays resident across branches")) {
			return;
		}
		held.insert(store::ResponseId{.high = 2, .low = branch}, stored(rng, branch));
	}
	ctx.expect(held.find(parent).has_value(), "parent remains resident after 200 branches");
}

/** Ids round-trip through their spelling, and nothing else parses as one. */
auto ids_round_trip(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto round = 0; round < 10'000; ++round) {
		auto const id = store::ResponseId{.high = rng(), .low = rng()};
		auto const text = id.text();
		if (!ctx.expect_eq(text.size(), store::ResponseId::text_bytes) ||
		    !ctx.expect(store::ResponseId::parse(text) == id, "ResponseId round-trips")) {
			return;
		}
	}
	auto const refused = std::array<std::string_view, 7>{
	    "", "resp_", "resp_0123456789abcdef0123456789abcde", "resp_0123456789abcdef0123456789abcdef0",
	    "resp_0123456789ABCDEF0123456789abcdef", "rsp_0123456789abcdef0123456789abcdef0", "resp_0123456789abcdef0123456789abcdeg",
	};
	for (auto const text : refused) {
		ctx.expect(!store::ResponseId::parse(text).has_value(), "malformed ResponseId refused");
	}
}

/** Footprint counts every dynamic string across all input, output, metadata, and tool alternatives. */
auto footprint_counts_all_variants(t::Context& ctx) -> void {
	constexpr auto json_bounds = json::Bounds{.document_bytes = 256, .depth = 8, .string_bytes = 64, .members = 16, .number_chars = 16};
	auto reader = json::Reader<json_bounds>::make();
	if (!reader) {
		ctx.fail("fixture json reader creates");
		return;
	}
	auto args = json::JsonText::from(*reader, R"({"k":1})");
	auto params = json::JsonText::from(*reader, R"({"type":"object"})");
	if (!args || !params) {
		ctx.fail("fixture json parses");
		return;
	}
	auto const item = store::Stored{
	    .response =
	        json::Response{
	            .id = "resp_0123456789abcdef0123456789abcdef",
	            .created_at = 1,
	            .completed_at = 2,
	            .status = json::ResponseStatus::Completed,
	            .instructions = std::string{"inst"},
	            .metadata = {json::MetadataPair{.key = "mk", .value = "mvv"}},
	            .model = "mod",
	            .output =
	                {
	                    json::ReasoningOutput{.id = "r1", .text = "think", .status = json::ItemStatus::Completed},
	                    json::MessageOutput{.id = "m1", .text = "hello", .status = json::ItemStatus::Completed},
	                    json::FunctionCallOutput{
	                        .id = "f1", .call_id = "c1", .name = "fn", .arguments = "{}", .status = json::ItemStatus::Completed},
	                    json::CustomCallOutput{.id = "x1", .call_id = "c2", .name = "cu", .input = "raw"},
	                },
	            .tools =
	                {
	                    json::Tool{
	                        .name = "ft", .description = std::string{"desc"}, .input = json::FunctionTool{.parameters = std::move(*params)}},
	                    json::Tool{.name = "ct",
	                               .description = std::nullopt,
	                               .input = json::CustomTool{
	                                   .grammar = json::Grammar{.syntax = json::GrammarSyntax::Regex, .definition = "[a-z]+"}}},
	                },
	            .tool_choice = json::ToolChoiceMode::Auto,
	            .temperature = 1.0,
	            .top_p = 1.0,
	            .format = json::TextFormatMode::Text,
	            .effort = json::Effort::XHigh,
	            .max_output_tokens = std::nullopt,
	            .previous_response_id = std::string{"prev"},
	            .storage = json::Storage::Stored,
	            .usage = json::Usage{.input_tokens = 1, .cached_tokens = 0, .output_tokens = 1, .reasoning_tokens = 0},
	        },
	    .input =
	        {
	            json::StoredInput{.id = "i1", .item = json::MessageItem{.role = json::Role::User, .text = "hi"}},
	            json::StoredInput{.id = "i2", .item = json::FunctionCallItem{.call_id = "fc", .name = "f", .arguments = std::move(*args)}},
	            json::StoredInput{.id = "i3", .item = json::FunctionOutputItem{.call_id = "fc", .output = "ok"}},
	            json::StoredInput{.id = "i4", .item = json::CustomCallItem{.call_id = "cc", .name = "c", .input = "in"}},
	            json::StoredInput{.id = "i5", .item = json::CustomOutputItem{.call_id = "cc", .output = "out"}},
	            json::StoredInput{.id = "i6", .item = json::ReasoningItem{.text = "why"}},
	        },
	    .sequence = {1U, 2U, 3U},
	};
	auto const expected = sizeof(store::Stored) + sizeof(store::ResponseId) + (std::size_t{3} * sizeof(std::uint32_t)) +
	                      (std::size_t{6} * sizeof(json::StoredInput)) + std::size_t{12} +
	                      (2 + (2 + 1 + 7) + (2 + 2) + (2 + 1 + 2) + (2 + 3) + 3) + (std::size_t{4} * sizeof(json::OutputItem)) +
	                      ((2 + 5) + (2 + 5) + (2 + 2 + 2 + 2) + (2 + 2 + 2 + 3)) + 37 + 3 + 4 + 4 + sizeof(json::MetadataPair) + 2 + 3 +
	                      (std::size_t{2} * sizeof(json::Tool)) + (2 + 4 + 17) + (2 + 6);
	ctx.expect_eq(store::footprint(item), expected);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "store",
	              {
	                  t::test("agrees_with_model_seed_1", [](t::Context& ctx) { agrees_with_the_model(ctx, 1); }),
	                  t::test("agrees_with_model_seed_2", [](t::Context& ctx) { agrees_with_the_model(ctx, 2); }),
	                  t::test("parent_read_by_branches_stays", a_parent_read_by_its_branches_stays),
	                  t::test("ids_round_trip_seed_1", [](t::Context& ctx) { ids_round_trip(ctx, 1); }),
	                  t::test("footprint_counts_all_variants", footprint_counts_all_variants),
	              });
}
