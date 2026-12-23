# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared paths and split catalog for the Ricardo Stage 3 hosted-split binding lane."""

from __future__ import annotations

from collections.abc import Mapping

RICARDO_SOURCE = "Ricardo Stage 3"
PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL = f"{PREFIX}/seed_tasks.filtered.mode.parquet"
SCAN_DIR = f"{PREFIX}/ricardo_bindings"
SCAN_REPORT = f"{SCAN_DIR}/scan_report.json"
SCAN_TASKS = f"{SCAN_DIR}/scan_tasks.parquet"
KEPT_ROWS = f"{SCAN_DIR}/kept_rows.parquet"
BIND_DIR = f"{SCAN_DIR}/bindings"
BINDING_REPORT = f"{SCAN_DIR}/binding_report.json"
BINDING_ROWS = f"{SCAN_DIR}/binding_rows.parquet"

CORPUS_TERMINAL_BENCH_2_0 = "Harbor:terminal-bench-2.0"
CORPUS_TERMINAL_BENCH_2_1 = "Harbor:terminal-bench-2.1"
CORPUS_TERMINAL_BENCH_SCIENCE = "Harbor:terminal-bench-science"
CORPUS_DEEP_SWE = "Harbor:deep-swe-litecontainer"
CORPUS_SWEBENCH_PRO = "Harbor:swebench-pro"
CORPUS_SWEBENCH_SCIENCE = "Harbor:swebench-science-pi-xhigh"
MATCH_FIELDS = (
    "BOUND",
    "BOUND_CORPUS",
    "TASK_SPEC_ID",
    "TASK_SPEC_IMAGE",
    "TASK_SPEC_IMAGE_DIGEST",
    "TASK_SPEC_GRADER",
    "MATCH_KIND",
    "MATCH_SCORE",
)

SPLIT_TARGETS: Mapping[str, str] = {
    "terminal_bench": "Terminal-Bench 2.x",
    "deepswe": "DeepSWE",
    "swebench_pro": "SWE-bench Pro",
    "swebench_science": "SWE-bench Science",
    "tb_science_lite": "Terminal-Bench Science (lite)",
    "paperbench": "PaperBench (Code-Dev)",
    "gdpval": "GDPval",
}
SPLIT_CORPORA: Mapping[str, tuple[str, ...]] = {
    "terminal_bench": (CORPUS_TERMINAL_BENCH_2_0, CORPUS_TERMINAL_BENCH_2_1),
    "deepswe": (CORPUS_DEEP_SWE,),
    "swebench_pro": (CORPUS_SWEBENCH_PRO,),
    "swebench_science": (CORPUS_SWEBENCH_SCIENCE,),
    "tb_science_lite": (CORPUS_TERMINAL_BENCH_SCIENCE,),
    "paperbench": (),
    "gdpval": (),
}
TARGET_SPLITS = frozenset(SPLIT_TARGETS)
NO_CORPUS = frozenset(split for split, corpora in SPLIT_CORPORA.items() if not corpora)
