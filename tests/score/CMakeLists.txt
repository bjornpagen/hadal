# SPDX-License-Identifier: AGPL-3.0-only
engine_test(score SOURCES score.test.cc LINK engine_score engine_qwen4_mega)
engine_test(score.stage SOURCES stage.test.cc LINK engine_engine)
