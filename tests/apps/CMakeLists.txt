# SPDX-License-Identifier: AGPL-3.0-only
engine_test(apps
	SOURCES apps.test.cc
	LINK
		engine_bake_app
		engine_tune_app
		engine_bake
		engine_cli
		engine_core
		engine_driver
		engine_driver_double
		engine_file
		engine_file_write
		engine_hugepage
		engine_json
		engine_kv
		engine_model
		engine_sha256
)
