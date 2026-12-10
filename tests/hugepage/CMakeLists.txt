# SPDX-License-Identifier: AGPL-3.0-only
engine_test(hugepage SOURCES hugepage.test.cc LINK engine_hugepage)
engine_test(hugepage.vmm SOURCES vmm.test.cc LINK engine_driver engine_driver_double engine_hugepage engine_core)
