# SPDX-License-Identifier: AGPL-3.0-only
engine_test(model SOURCES model.test.cc LINK engine_model)
engine_test(model.sampled_vocabulary SOURCES sampled_vocabulary.test.cc LINK engine_model engine_tokenizer)
