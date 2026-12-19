# SPDX-License-Identifier: AGPL-3.0-only
add_library(engine_grammar_support)
target_sources(engine_grammar_support PUBLIC FILE_SET CXX_MODULES FILES support.cc)
target_link_libraries(engine_grammar_support PUBLIC engine_language_profile engine_core engine_grammar engine_json engine_json_model engine_sha256 engine_testing engine_tokenizer)

engine_test(grammar.regex SOURCES regex.test.cc LINK engine_regex)
engine_test(grammar.typecomb SOURCES typecomb.test.cc LINK engine_core engine_grammar engine_grammar_support)
engine_test(grammar.lark SOURCES lark.test.cc LINK engine_core engine_grammar engine_grammar_support)
engine_test(grammar.schema SOURCES schema.test.cc LINK engine_core engine_grammar engine_grammar_support)
engine_test(grammar.mask SOURCES mask.test.cc LINK engine_core engine_grammar engine_grammar_support engine_regex)
engine_test(grammar.output SOURCES output.test.cc LINK engine_core engine_chat engine_grammar engine_grammar_support engine_json engine_model engine_tokenizer)

# Headless NDJSON grammar oracle for differential testing of accepted inputs and legal next bytes.
add_executable(engine_oracle_grammar oracle.cc)
target_link_libraries(engine_oracle_grammar PRIVATE engine_language_profile engine_core engine_grammar engine_json engine_sha256)

engine_test(grammar.oracle SOURCES oracle.test.cc LINK engine_grammar_support engine_json engine_process)
add_dependencies(engine_test_grammar.oracle engine_oracle_grammar)

# A benchmark, not a test: built with the tests and run by hand in `release`, so it never runs by default.
add_executable(engine_bench_grammar bench.cc)
target_link_libraries(engine_bench_grammar PRIVATE engine_language_profile engine_core engine_grammar engine_grammar_support engine_tokenizer)
