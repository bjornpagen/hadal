# SPDX-License-Identifier: AGPL-3.0-only
engine_test(bake SOURCES bake.test.cc LINK engine_bake engine_core engine_model engine_prims engine_safetensors engine_sha256)
