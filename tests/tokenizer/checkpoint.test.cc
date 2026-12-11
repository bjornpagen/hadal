// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.file;
import engine.json;
import engine.json_model;
import engine.testing;
import engine.tokenizer;
import engine.tokenizer_image;

namespace {

namespace core = engine::core;
namespace jm = engine::json_model;
namespace tok = engine::tokenizer;
using tok::Id;

inline constexpr engine::json::Bounds checkpoint_bounds{
    .document_bytes = std::size_t{32} << 20U,
    .depth = 32,
    .string_bytes = std::size_t{1} << 20U,
    .members = std::size_t{1} << 20U,
    .number_chars = 32,
};

/** Byte-level alphabet: maps each GPT-2/Qwen byte-level Unicode codepoint back to its raw byte. */
[[nodiscard]] auto byte_of_character() -> std::array<std::optional<std::uint8_t>, 512> {
	auto out = std::array<std::optional<std::uint8_t>, 512>{};
	auto shifted = std::uint32_t{0};
	for (auto byte = 0U; byte < 256U; ++byte) {
		auto const kept = (byte >= 0x21U && byte <= 0x7eU) || (byte >= 0xa1U && byte <= 0xacU) || (byte >= 0xaeU && byte <= 0xffU);
		out.at(kept ? byte : 256U + shifted++) = core::narrow<std::uint8_t>(byte);
	}
	return out;
}

[[nodiscard]] auto token_bytes(std::string_view entry, std::array<std::optional<std::uint8_t>, 512> const& alphabet)
    -> std::optional<std::string> {
	auto const points = core::utf8::scalars(entry);
	if (!points) {
		return std::nullopt;
	}
	auto out = std::string{};
	out.reserve(points->size());
	for (auto const point : *points) {
		auto const byte = point < alphabet.size() ? alphabet.at(point) : std::nullopt;
		if (!byte) {
			return std::nullopt;
		}
		out.push_back(std::bit_cast<char>(*byte));
	}
	return out;
}

struct Checkpoint {
	jm::Model json;
	std::map<std::string, Id, std::less<>> vocabulary;
};

[[nodiscard]] auto no_baked_truncation_or_padding(jm::Model const& json) -> bool {
	return json.is_null_at({"truncation"}) && json.is_null_at({"padding"});
}

// Verifies the checkpoint pipeline matches the exact hand-written stages implemented by `engine.tokenizer`.
[[nodiscard]] auto pipeline_is_the_one_implemented(jm::Model const& json) -> bool {
	auto const byte_level = [](std::optional<jm::Model const&> stage) {
		return stage && stage->string_at("type") == "ByteLevel" && stage->bool_at("add_prefix_space") == false &&
		       stage->bool_at("trim_offsets") == false && stage->bool_at("use_regex") == false;
	};
	auto const stages = json.array_at({"pre_tokenizer", "pretokenizers"});
	auto const model = json.at("model");
	if (!stages || stages->size() != 2 || !model) {
		return false;
	}
	auto const& split = stages->at(0);
	return json.is_null_at({"normalizer"}) && json.string_at({"pre_tokenizer", "type"}) == "Sequence" &&
	       split.string_at("type") == "Split" && split.string_at({"pattern", "Regex"}) == tok::pattern &&
	       split.string_at("behavior") == "Isolated" && split.bool_at("invert") == false &&
	       byte_level(stages->at(1)) && byte_level(json.at("post_processor")) && byte_level(json.at("decoder")) &&
	       model->string_at("type") == "BPE" && model->is_null_at({"dropout"}) && model->is_null_at({"unk_token"}) &&
	       model->string_at("continuing_subword_prefix") == "" && model->string_at("end_of_word_suffix") == "" &&
	       model->bool_at("fuse_unk") == false && model->bool_at("byte_fallback") == false &&
	       model->bool_at("ignore_merges") == true;
}

[[nodiscard]] auto vocabulary_matches(Checkpoint const& checkpoint, tok::Tokenizer const& tokenizer) -> bool {
	auto const alphabet = byte_of_character();
	auto holds = checkpoint.vocabulary.size() == tok::bpe_vocabulary;
	auto seen = std::vector<bool>(tok::bpe_vocabulary);
	for (auto const& [entry, id] : checkpoint.vocabulary) {
		holds = holds && id < tok::bpe_vocabulary && token_bytes(entry, alphabet) == tokenizer.token(id);
		if (id < tok::bpe_vocabulary) {
			seen[id] = true;
		}
	}
	return holds && std::ranges::all_of(seen, std::identity{});
}

[[nodiscard]] auto merges_match(Checkpoint const& checkpoint) -> bool {
	auto const merges = checkpoint.json.array_at({"model", "merges"});
	if (!merges || merges->size() != tok::merge_count) {
		return false;
	}
	auto const image = engine::tokenizer_image::bytes();
	auto const token_bytes_size = core::read_le<std::uint32_t>(image, std::size_t{8} + (std::size_t{2} * 4));
	auto const section = std::size_t{8} + (std::size_t{5} * 4) + (std::size_t{tok::bpe_vocabulary} * 4) + ((std::size_t{token_bytes_size} + 3) / 4 * 4);
	auto const lookup = [&](std::string_view entry) -> std::optional<Id> {
		auto const found = checkpoint.vocabulary.find(entry);
		return found == checkpoint.vocabulary.end() ? std::nullopt : std::optional{found->second};
	};
	auto holds = true;
	for (auto const [rank, merge] : std::views::enumerate(*merges)) {
		auto left = std::string{};
		auto right = std::string{};
		if (auto const spelled = core::alternative<std::string>(merge.value)) {
			auto const space = spelled->find(' ');
			left = spelled->substr(0, space);
			right = space == std::string::npos ? std::string{} : spelled->substr(space + 1);
		} else if (auto const pair = core::alternative<jm::Elements>(merge.value); pair && pair->size() == 2) {
			left = std::string{pair->at(0).string_at({}).value_or("")};
			right = std::string{pair->at(1).string_at({}).value_or("")};
		}
		auto const at_rank = section + (core::narrow<std::size_t>(rank) * 12);
		holds = holds && lookup(left) == core::read_le<std::uint32_t>(image, at_rank) &&
		        lookup(right) == core::read_le<std::uint32_t>(image, at_rank + 4) &&
		        lookup(left + right) == core::read_le<std::uint32_t>(image, at_rank + 8);
	}
	return holds;
}

[[nodiscard]] auto added_tokens_match(jm::Model const& json) -> bool {
	auto const entries = json.array_at("added_tokens");
	if (!entries) {
		return false;
	}
	// Qwen4 tokenizer.json declares 33 added tokens (248044..248076); slot 248077 is reserved for DFlash2 `<|MASK|>`.
	auto holds = entries->size() + 1 == tok::added_tokens.size() && tok::added_tokens.back().token == tok::Added::mask;
	for (auto index = std::size_t{0}; holds && index < entries->size(); ++index) {
		auto const& entry = entries->at(index);
		auto const& expected = tok::added_tokens.at(index);
		holds = entry.int_at("id") == std::int64_t{tok::id(expected.token)} && entry.string_at("content") == expected.spelling &&
		        entry.bool_at("special") == (expected.role == tok::Role::Special) && entry.bool_at("single_word") == false &&
		        entry.bool_at("lstrip") == false && entry.bool_at("rstrip") == false && entry.bool_at("normalized") == false;
	}
	return holds;
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto const arguments = t::init(argc, argv);
	if (arguments.size() != 1) {
		std::println("FAIL: usage: <checkpoint directory>");
		return 1;
	}
	auto const root = std::filesystem::path{arguments[0]};
	auto const compat_path = root / "tokenizer-compat" / "tokenizer.json";
	auto const tok_path = std::filesystem::exists(compat_path) ? compat_path : root / "tokenizer.json";
	auto const mapping = engine::file::Mapping::open(tok_path);
	auto const tokenizer = tok::load();
	auto reader = engine::json::Reader<checkpoint_bounds>::make();
	if (!mapping || !tokenizer || !reader) {
		std::println("FAIL: tokenizer.json maps, reader initializes, and built-in image loads");
		return 1;
	}
	auto const bytes = mapping->bytes();
	auto source = std::string{};
	source.reserve(bytes.size());
	for (auto const byte : bytes) {
		source.push_back(std::bit_cast<char>(byte));
	}
	auto parsed = jm::read_model(*reader, source);
	if (!parsed || !std::holds_alternative<jm::Members>(parsed->value)) {
		std::println("FAIL: tokenizer.json is a json object");
		return 1;
	}
	auto checkpoint = Checkpoint{.json = std::move(*parsed), .vocabulary = {}};
	if (auto const entries = checkpoint.json.object_at({"model", "vocab"})) {
		for (auto const& [key, val] : *entries) {
			auto const id = val.int_at({}).value_or(std::int64_t{tok::vocabulary});
			checkpoint.vocabulary.emplace(key, core::narrow<Id>(id));
		}
	}
	auto suite = t::Suite{"tokenizer.checkpoint"};
	suite.add("no_baked_truncation_or_padding", [&](t::Context& ctx) {
		ctx.expect(no_baked_truncation_or_padding(checkpoint.json), "no baked truncation or padding");
	});
	suite.add("pipeline_is_implemented", [&](t::Context& ctx) {
		ctx.expect(pipeline_is_the_one_implemented(checkpoint.json), "pipeline matches hand-written stages");
	});
	suite.add("vocabulary_matches", [&](t::Context& ctx) {
		ctx.expect(vocabulary_matches(checkpoint, *tokenizer), "vocabulary matches image");
	});
	suite.add("merges_match", [&](t::Context& ctx) {
		ctx.expect(merges_match(checkpoint), "merges match image by rank");
	});
	suite.add("added_tokens_match", [&](t::Context& ctx) {
		ctx.expect(added_tokens_match(checkpoint.json), "added tokens match compiled table");
	});
	return suite.run(argc, argv);
}
