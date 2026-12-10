// SPDX-License-Identifier: AGPL-3.0-only
//
// The model's sampled vocabulary is the tokenizer's: `tokenizer.checkpoint` pins the tokenizer's ids to the
// checkpoint's tokenizer.json, so together the two tests pin the padding rows to the ids no tokenizer can produce.
import std;
import engine.model;
import engine.testing;
import engine.tokenizer;

auto main(int argc, char** argv) -> int {
	namespace model = engine::model;
	namespace t = engine::testing;
	return t::run(argc, argv, "model.sampled_vocabulary",
	              {
	                  t::test("matches_tokenizer_and_leaves_padding_rows", [](t::Context& ctx) {
		                  ctx.expect_eq(model::sampled_vocabulary, engine::tokenizer::vocabulary);
		                  ctx.expect_lt(model::sampled_vocabulary, model::vocab);
	                  }),
	              });
}
