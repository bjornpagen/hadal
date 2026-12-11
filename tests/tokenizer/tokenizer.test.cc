// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.testing;
import engine.tokenizer;
import engine.tokenizer_image;
import engine_test_tokenizer.fixtures;

namespace {

namespace core = engine::core;
namespace tok = engine::tokenizer;
using tok::Added;
using tok::Id;
using tok::Piece;
using tok::Spelling;
using tok::Text;
using tok::Tokenizer;

[[nodiscard]] auto encode(Tokenizer const& tokenizer, std::string_view text, Spelling spelling) -> std::optional<std::vector<Id>> {
	auto const pieces = std::array{Piece{Text{.utf8 = text, .spelling = spelling}}};
	auto result = tokenizer.encode(pieces);
	return result ? std::optional{std::move(*result)} : std::nullopt;
}

[[nodiscard]] auto decode(Tokenizer const& tokenizer, std::span<Id const> ids) -> std::optional<std::string> {
	auto result = tokenizer.decode(ids);
	return result ? std::optional{std::move(*result)} : std::nullopt;
}

/** Independent UTF-8 encoder written directly from the bit definition as a second oracle. */
[[nodiscard]] auto utf8_of(char32_t point) -> std::string {
	auto const v = std::uint32_t{point};
	auto out = std::string{};
	auto const put = [&out](std::uint32_t b) { out.push_back(std::bit_cast<char>(core::narrow<std::uint8_t>(b))); };
	if (v < 0x80U) {
		put(v);
		return out;
	}
	auto const shift = v < 0x800U ? 6U : (v < 0x10000U ? 12U : 18U);
	put((v < 0x800U ? 0xc0U : (v < 0x10000U ? 0xe0U : 0xf0U)) | (v >> shift));
	for (auto s = shift; s > 0; s -= 6U) {
		put(0x80U | ((v >> (s - 6U)) & 0x3fU));
	}
	return out;
}

[[nodiscard]] auto is_utf8(Tokenizer const& tokenizer, std::string_view text) -> bool {
	return encode(tokenizer, text, Spelling::Characters).has_value();
}

[[nodiscard]] auto show(std::string_view text) -> std::string {
	auto out = std::string{};
	for (auto const letter : text.substr(0, 100)) {
		auto const byte = std::bit_cast<std::uint8_t>(letter);
		out += byte >= 0x20 && byte < 0x7f ? std::string(1, letter) : std::format("\\x{:02x}", byte);
	}
	return out;
}

[[nodiscard]] auto encodes_every_fixture_exactly(Tokenizer const& tokenizer, std::span<engine_test_tokenizer::EncodeCase const> cases) -> bool {
	auto failures = std::size_t{0};
	for (auto const& sample : cases) {
		if (encode(tokenizer, sample.text, sample.spelling) != sample.ids && ++failures <= 5) {
			std::println("  encode mismatch ({}): \"{}\"", sample.spelling == Spelling::Token ? "token" : "characters", show(sample.text));
		}
	}
	return !cases.empty() && failures == 0;
}

[[nodiscard]] auto decodes_every_fixture_exactly(Tokenizer const& tokenizer, std::span<engine_test_tokenizer::DecodeCase const> cases) -> bool {
	auto failures = std::size_t{0};
	for (auto const& sample : cases) {
		if (decode(tokenizer, sample.ids) != sample.text && ++failures <= 5) {
			std::println("  decode mismatch: want \"{}\"", show(sample.text));
		}
	}
	return !cases.empty() && failures == 0;
}

[[nodiscard]] auto streams_every_fixture(Tokenizer const& tokenizer, std::span<engine_test_tokenizer::DecodeCase const> cases) -> bool {
	auto holds = !cases.empty();
	for (auto const& sample : cases) {
		auto stream = tok::Detokenizer{};
		auto text = std::string{};
		for (auto const id : sample.ids) {
			auto const piece = stream.push(tokenizer, id);
			holds = holds && piece && is_utf8(tokenizer, *piece);
			text += piece.value_or("");
		}
		text += stream.finish();
		holds = holds && text == sample.text;
	}
	return holds;
}

constexpr auto alphabet = std::array<std::string_view, 42>{
    "a",  "Z",  "'",   "s",      "S",  "ſ",          "re",  "LL", " ",  "  ",      "\t",         "\n",    "\r\n", "\r",
    " ",  "　", " ", "\u0085", "1",  "٣",          "½",   "!",  "((", "́",        "̖",           "é",     "é",    "Å",
    "ᄀ", "ᅡ",  "ᆨ",   "가",     "中", "\U0001f600", "‍", "א",  "ุ",   "<think>", "<|im_end|>", "<|im_", "\ufffd", "Ᲊ",
};

[[nodiscard]] auto random_text(std::mt19937_64& random) -> std::string {
	auto out = std::string{};
	for (auto n = random() % 24; n > 0; --n) {
		out.append(alphabet.at(random() % alphabet.size()));
	}
	return out;
}

[[nodiscard]] auto round_trips(Tokenizer const& tokenizer, std::uint64_t seed) -> bool {
	auto random = engine::testing::generator(seed);
	auto holds = true;
	for (auto trial = 0; trial < 3000; ++trial) {
		auto const text = random_text(random);
		for (auto const spelling : {Spelling::Token, Spelling::Characters}) {
			auto const ids = encode(tokenizer, text, spelling);
			auto const back = ids ? decode(tokenizer, *ids) : std::nullopt;
			holds = holds && ids && back && encode(tokenizer, *back, spelling) == ids;
		}
	}
	return holds;
}

[[nodiscard]] auto fixtures_round_trip(Tokenizer const& tokenizer, std::span<engine_test_tokenizer::EncodeCase const> cases) -> bool {
	return !cases.empty() && std::ranges::all_of(cases, [&](auto const& sample) {
		       auto const back = decode(tokenizer, sample.ids);
		       return back && encode(tokenizer, *back, sample.spelling) == sample.ids;
	       });
}

[[nodiscard]] auto spelling_decides_added_tokens(Tokenizer const& tokenizer) -> bool {
	return std::ranges::all_of(tok::added_tokens, [&](tok::AddedToken const& added) {
		auto const text = std::format("a{}b", added.spelling);
		auto const as_token = encode(tokenizer, text, Spelling::Token);
		auto const as_chars = encode(tokenizer, text, Spelling::Characters);
		return as_token && std::ranges::count(*as_token, tok::id(added.token)) == 1 && as_chars &&
		       std::ranges::none_of(*as_chars, [](Id id) { return id >= tok::bpe_vocabulary; });
	});
}

[[nodiscard]] auto pieces_compose_like_one_text(Tokenizer const& tokenizer, std::uint64_t seed) -> bool {
	auto random = engine::testing::generator(seed);
	auto holds = true;
	for (auto trial = 0; trial < 1000; ++trial) {
		auto const first = random_text(random);
		auto const second = random_text(random);
		auto const content = first + second;
		auto const pieces = std::array{
		    Piece{Added::im_start},
		    Piece{Text{.utf8 = "user\n", .spelling = Spelling::Characters}},
		    Piece{Text{.utf8 = first, .spelling = Spelling::Characters}},
		    Piece{Text{.utf8 = second, .spelling = Spelling::Characters}},
		    Piece{Added::im_end},
		};
		auto const placed = tokenizer.encode(pieces);
		auto const inner = encode(tokenizer, std::format("user\n{}", content), Spelling::Characters);
		if (!placed || !inner) {
			return false;
		}
		auto expected = std::vector<Id>{tok::id(Added::im_start)};
		expected.insert(expected.end(), inner->begin(), inner->end());
		expected.push_back(tok::id(Added::im_end));
		auto const rendered = encode(tokenizer, std::format("<|im_start|>user\n{}<|im_end|>", content), Spelling::Token);
		holds = holds && *placed == expected && (content.contains('<') || rendered == expected);
	}
	return holds;
}

[[nodiscard]] auto every_scalar_value_round_trips(Tokenizer const& tokenizer) -> bool {
	auto holds = true;
	for (auto point = char32_t{0}; point < 0x110000; ++point) {
		if (point >= 0xd800 && point < 0xe000) {
			continue;
		}
		auto const ids = encode(tokenizer, utf8_of(point), Spelling::Characters);
		auto const back = ids ? decode(tokenizer, *ids) : std::nullopt;
		holds = holds && ids && back && encode(tokenizer, *back, Spelling::Characters) == ids;
	}
	return holds;
}

[[nodiscard]] auto as_text(std::initializer_list<std::uint8_t> bytes) -> std::string {
	auto out = std::string{};
	for (auto const byte : bytes) {
		out.push_back(std::bit_cast<char>(byte));
	}
	return out;
}

[[nodiscard]] auto every_two_byte_string_is_judged(Tokenizer const& tokenizer) -> bool {
	auto valid = std::set<std::string>{};
	for (auto point = char32_t{0x80}; point < 0x800; ++point) {
		valid.insert(utf8_of(point));
	}
	auto holds = true;
	for (auto first = 0U; first < 256U; ++first) {
		for (auto second = 0U; second < 256U; ++second) {
			auto const text = as_text({core::narrow<std::uint8_t>(first), core::narrow<std::uint8_t>(second)});
			auto const expected = (first < 0x80 && second < 0x80) || valid.contains(text);
			holds = holds && is_utf8(tokenizer, text) == expected;
		}
	}
	return holds;
}

[[nodiscard]] auto byte_tokens(Tokenizer const& tokenizer) -> std::array<Id, 256> {
	auto out = std::array<Id, 256>{};
	for (auto id = Id{0}; id < tok::bpe_vocabulary; ++id) {
		if (auto const bytes = tokenizer.token(id); bytes && bytes->size() == 1) {
			out.at(std::bit_cast<std::uint8_t>(bytes->front())) = id;
		}
	}
	return out;
}

constexpr auto edge_bytes = std::array<std::uint8_t, 18>{0x00, 0x41, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf,
                                                         0xc0, 0xc2, 0xdf, 0xe0, 0xed, 0xef, 0xf0, 0xf4, 0xf5};

[[nodiscard]] auto invalid_utf8_is_refused_and_repaired(Tokenizer const& tokenizer, std::uint64_t seed) -> bool {
	auto random = engine::testing::generator(seed);
	auto const singles = byte_tokens(tokenizer);
	auto holds = true;
	for (auto trial = 0; trial < 20000; ++trial) {
		auto bytes = std::string{};
		auto ids = std::vector<Id>{};
		for (auto n = random() % 9; n > 0; --n) {
			auto const byte = random() % 2 == 0 ? edge_bytes.at(random() % edge_bytes.size()) : core::narrow<std::uint8_t>(random() % 256);
			bytes.push_back(std::bit_cast<char>(byte));
			ids.push_back(singles.at(byte));
		}
		auto stream = tok::Detokenizer{};
		auto repaired = std::string{};
		for (auto const id : ids) {
			auto const piece = stream.push(tokenizer, id);
			holds = holds && piece && is_utf8(tokenizer, *piece);
			repaired += piece.value_or("");
		}
		repaired += stream.finish();
		holds = holds && repaired == decode(tokenizer, ids) && is_utf8(tokenizer, bytes) == (repaired == bytes);
	}
	return holds;
}

[[nodiscard]] auto refusal_names_the_piece_and_offset(Tokenizer const& tokenizer) -> bool {
	auto const broken = std::string{"ok<think>x"} + as_text({0xe2, 0x28});
	auto const pieces =
	    std::array{Piece{Text{.utf8 = "fine", .spelling = Spelling::Token}}, Piece{Text{.utf8 = broken, .spelling = Spelling::Token}}};
	auto const result = tokenizer.encode(pieces);
	return !result && result.error() == tok::EncodeError{.piece = 1, .offset = 10} && result.error().retry() == core::Retry::Permanent;
}

[[nodiscard]] auto ids_past_the_vocabulary_are_refused(Tokenizer const& tokenizer) -> bool {
	return std::ranges::all_of(std::array{tok::vocabulary, tok::vocabulary + 1, Id{248319}, std::numeric_limits<Id>::max()}, [&](Id id) {
		auto stream = tok::Detokenizer{};
		auto const ids = std::array{Id{0}, id};
		return !tokenizer.token(id) && tokenizer.decode(ids).error() == tok::DecodeError{.id = id} &&
		       stream.push(tokenizer, id).error() == tok::DecodeError{.id = id};
	});
}

[[nodiscard]] auto qwen4_special_tokens_match_spec(Tokenizer const& tokenizer) -> bool {
	auto const mask_id = tok::id(Added::mask);
	auto const mask_entry = tok::entry(Added::mask);
	auto const as_token = encode(tokenizer, "a<|MASK|>b", Spelling::Token);
	auto const as_chars = encode(tokenizer, "<|MASK|>", Spelling::Characters);
	auto stream = tok::Detokenizer{};
	auto const streamed = stream.push(tokenizer, mask_id);
	return tok::id(Added::endoftext) == 248044 && tok::id(Added::im_start) == 248045 && tok::id(Added::im_end) == 248046 &&
	       tok::id(Added::tool_call) == 248058 && tok::id(Added::tool_call_end) == 248059 && tok::id(Added::think) == 248068 &&
	       tok::id(Added::think_end) == 248069 && mask_id == 248077 && mask_entry.spelling == "<|MASK|>" &&
	       mask_entry.role == tok::Role::Special && tok::added(mask_id) == Added::mask && tokenizer.token(mask_id) == "<|MASK|>" &&
	       as_token && std::ranges::count(*as_token, mask_id) == 1 && as_chars &&
	       std::ranges::none_of(*as_chars, [](Id id) { return id >= tok::bpe_vocabulary; }) &&
	       decode(tokenizer, std::array{mask_id}) == "<|MASK|>" && streamed == "<|MASK|>" && stream.finish().empty();
}

[[nodiscard]] auto added_tokens_are_named_by_id() -> bool {
	auto holds = true;
	for (auto id = Id{0}; id < tok::vocabulary + 4; ++id) {
		auto const named = tok::added(id);
		holds = holds && named.has_value() == (id >= tok::bpe_vocabulary && id < tok::vocabulary) && (!named || tok::id(*named) == id);
	}
	auto spellings = std::set<std::string_view>{};
	for (auto const& added : tok::added_tokens) {
		spellings.insert(added.spelling);
	}
	return holds && spellings.size() == tok::added_tokens.size();
}

[[nodiscard]] auto long_runs_encode_and_round_trip(Tokenizer const& tokenizer) -> bool {
	constexpr auto runs = std::array{
	    std::pair{std::string_view{"a"}, 400000},     std::pair{std::string_view{" "}, 400000},
	    std::pair{std::string_view{"\n"}, 200000},    std::pair{std::string_view{"7"}, 200000},
	    std::pair{std::string_view{"!"}, 400000},     std::pair{std::string_view{"ab "}, 100000},
	    std::pair{std::string_view{"́"}, 100000},      std::pair{std::string_view{"é"}, 100000},
	    std::pair{std::string_view{"\U0001f600"}, 100000},
	};
	return std::ranges::all_of(runs, [&](auto const& entry) {
		auto text = std::string{};
		text.reserve(entry.first.size() * core::narrow<std::size_t>(entry.second));
		for (auto i = 0; i < entry.second; ++i) {
			text.append(entry.first);
		}
		auto const ids = encode(tokenizer, text, Spelling::Characters);
		auto const back = ids ? decode(tokenizer, *ids) : std::nullopt;
		return ids && back && encode(tokenizer, *back, Spelling::Characters) == ids;
	});
}

[[nodiscard]] auto no_nfc_normalization(Tokenizer const& tokenizer) -> bool {
	auto const nfd = encode(tokenizer, "e\xcc\x81", Spelling::Characters);
	auto const nfc = encode(tokenizer, "\xc3\xa9", Spelling::Characters);
	return nfd && nfc && *nfd != *nfc && decode(tokenizer, *nfd) == std::string{"e\xcc\x81"};
}

[[nodiscard]] auto boundary_splits_segments(Tokenizer const& tokenizer) -> bool {
	auto const separated = std::array{
	    Piece{Text{.utf8 = "hel", .spelling = Spelling::Characters}},
	    Piece{tok::Boundary{}},
	    Piece{Text{.utf8 = "lo", .spelling = Spelling::Characters}},
	};
	auto const first = encode(tokenizer, "hel", Spelling::Characters);
	auto const second = encode(tokenizer, "lo", Spelling::Characters);
	auto const merged = encode(tokenizer, "hello", Spelling::Characters);
	auto const actual = tokenizer.encode(separated);
	if (!first || !second || !merged || !actual) {
		return false;
	}
	auto expected = *first;
	expected.insert(expected.end(), second->begin(), second->end());
	return *actual == expected && *actual != *merged;
}

[[nodiscard]] auto ignore_merges_direct_vocab_lookup(Tokenizer const& tokenizer) -> bool {
	auto const club = encode(tokenizer, "\xe4\xbf\xb1\xe4\xb9\x90\xe9\x83\xa8", Spelling::Characters);
	return club && *club == std::vector<Id>{Id{104328}};
}

/** Each kind of image corruption is refused with its own permanent defect. */
[[nodiscard]] auto damaged_images_are_refused(std::span<std::byte const> image) -> bool {
	constexpr auto header = std::size_t{8} + (std::size_t{5} * 4);
	auto const word = [](std::size_t field) { return 8 + (field * 4); };
	auto const token_bytes = core::read_le<std::uint32_t>(image, word(2));
	auto const merges_at = header + (std::size_t{tok::bpe_vocabulary} * 4) + ((std::size_t{token_bytes} + 3) / 4 * 4);
	auto const classes_at = merges_at + (tok::merge_count * 12);
	auto const refuses = [image](tok::Defect defect, auto const& mutate) {
		auto bytes = std::vector<std::byte>{image.begin(), image.end()};
		mutate(bytes);
		auto const result = Tokenizer::parse(bytes);
		return !result && result.error() == tok::LoadError{.defect = defect} && result.error().retry() == core::Retry::Permanent;
	};
	struct Patch {
		tok::Defect defect;
		std::size_t offset;
		std::uint32_t value;
	};
	auto const patches = std::array{
	    Patch{.defect = tok::Defect::Version, .offset = word(0), .value = 1},
	    Patch{.defect = tok::Defect::Shape, .offset = word(1), .value = tok::bpe_vocabulary - 1},
	    Patch{.defect = tok::Defect::Shape, .offset = word(3), .value = tok::merge_count + 1},
	    Patch{.defect = tok::Defect::Bound, .offset = word(4), .value = 1U << 30U},
	    Patch{.defect = tok::Defect::Bound, .offset = word(2), .value = 0xffffffffU},
	    Patch{.defect = tok::Defect::Token, .offset = header + 4, .value = core::read_le<std::uint32_t>(image, header)},
	    Patch{.defect = tok::Defect::Merge, .offset = merges_at + 8, .value = core::read_le<std::uint32_t>(image, merges_at + 8) + 1},
	    Patch{.defect = tok::Defect::Merge, .offset = merges_at, .value = tok::vocabulary},
	    Patch{.defect = tok::Defect::Runs, .offset = classes_at, .value = 1U << 3U},
	    Patch{.defect = tok::Defect::Runs, .offset = classes_at + 4, .value = core::read_le<std::uint32_t>(image, classes_at + 8)},
	};
	auto const patches_ok = std::ranges::all_of(patches, [&](Patch const& p) {
		return refuses(p.defect, [p](auto& bytes) { core::write_le<std::uint32_t>(bytes, p.offset, p.value); });
	});
	return patches_ok &&
	       refuses(tok::Defect::Size, [](auto& b) { b.resize(20); }) &&
	       refuses(tok::Defect::Size, [](auto& b) { b.pop_back(); }) &&
	       refuses(tok::Defect::Size, [](auto& b) { b.push_back(std::byte{0}); }) &&
	       refuses(tok::Defect::Magic, [](auto& b) { b[0] = std::byte{'G'}; }) &&
	       refuses(tok::Defect::Merge, [merges_at](auto& b) {
		       for (auto off = std::size_t{0}; off < 12; off += 4) {
			       core::write_le<std::uint32_t>(b, merges_at + 12 + off, core::read_le<std::uint32_t>(b, merges_at + off));
		       }
	       });
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto loaded = std::optional<Tokenizer>{};
	auto suite = t::Suite{"tokenizer"};
	auto const add_tok = [&](std::string_view name, std::string_view msg, auto fn) {
		suite.add(name, [&, msg, fn](t::Context& ctx) {
			if (!loaded) {
				auto res = tok::load();
				if (!ctx.expect(res.has_value(), "built-in tokenizer image loads")) {
					return;
				}
				loaded.emplace(std::move(*res));
			}
			ctx.expect(fn(*loaded), msg);
		});
	};
	add_tok("encodes_every_fixture_exactly", "all encode fixtures match reference ids",
	        [](Tokenizer const& tok) { return encodes_every_fixture_exactly(tok, engine_test_tokenizer::encode_cases()); });
	add_tok("decodes_every_fixture_exactly", "all decode fixtures match reference text",
	        [](Tokenizer const& tok) { return decodes_every_fixture_exactly(tok, engine_test_tokenizer::decode_cases()); });
	add_tok("streams_every_fixture", "streamed UTF-8 pieces concatenate to reference text",
	        [](Tokenizer const& tok) { return streams_every_fixture(tok, engine_test_tokenizer::decode_cases()); });
	add_tok("fixtures_round_trip", "decoding and re-encoding fixtures preserves ids",
	        [](Tokenizer const& tok) { return fixtures_round_trip(tok, engine_test_tokenizer::encode_cases()); });
	add_tok("round_trips_seed_1", "encode/decode/encode stable seed 1", [](Tokenizer const& tok) { return round_trips(tok, 1); });
	add_tok("round_trips_seed_2", "encode/decode/encode stable seed 2", [](Tokenizer const& tok) { return round_trips(tok, 2); });
	add_tok("spelling_decides_added_tokens", "spelling controls added-token matching", spelling_decides_added_tokens);
	add_tok("pieces_compose_like_one_text_seed_3", "pieces compose like one rendered text",
	        [](Tokenizer const& tok) { return pieces_compose_like_one_text(tok, 3); });
	add_tok("every_scalar_value_round_trips", "all Unicode scalar values round-trip", every_scalar_value_round_trips);
	add_tok("every_two_byte_string_judged", "all 65536 two-byte sequences judged", every_two_byte_string_is_judged);
	add_tok("invalid_utf8_refused_and_repaired_seed_4", "invalid UTF-8 refused and repaired",
	        [](Tokenizer const& tok) { return invalid_utf8_is_refused_and_repaired(tok, 4); });
	add_tok("refusal_names_piece_and_offset", "refusal reports piece and byte offset", refusal_names_the_piece_and_offset);
	add_tok("ids_past_vocabulary_refused", "out-of-vocab ids refused", ids_past_the_vocabulary_are_refused);
	suite.add("added_tokens_named_by_id",
	          [](t::Context& ctx) { ctx.expect(added_tokens_are_named_by_id(), "added tokens named uniquely by id"); });
	add_tok("qwen4_special_tokens_match_spec", "Qwen4 special tokens and <|MASK|> match spec", qwen4_special_tokens_match_spec);
	add_tok("no_nfc_normalization", "Qwen4 preserves NFD bytes without NFC normalization", no_nfc_normalization);
	add_tok("boundary_splits_segments", "Boundary isolates Qwen4 EncodeSegment token runs", boundary_splits_segments);
	add_tok("ignore_merges_direct_vocab_lookup", "Qwen4 resolves whole-word vocab entries directly", ignore_merges_direct_vocab_lookup);
	add_tok("long_runs_encode_and_round_trip", "long runs stay linear and round-trip", long_runs_encode_and_round_trip);
	suite.add("damaged_images_refused", [](t::Context& ctx) {
		ctx.expect(damaged_images_are_refused(engine::tokenizer_image::bytes()), "each image defect refused by kind");
	});
	return suite.run(argc, argv);
}
