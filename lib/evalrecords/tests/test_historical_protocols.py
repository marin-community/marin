# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Historical records read as the curated benchmarks and settings that replaced them."""

import pytest
from evalrecords.historical_protocols import compatible_selection, harbor_benchmark
from evalrecords.records import HarborRef, ResolvedEvaluationSelection


@pytest.mark.parametrize(
    "dataset, benchmark",
    [
        ("hf://DCAgent2/terminal_bench_2", "terminal-bench-2.0"),
        # Early Harbor records omitted the hf:// prefix.
        ("DCAgent2/terminal_bench_2", "terminal-bench-2.0"),
        ("openthoughts-tblite", "ot-tblite"),
        ("hf://DCAgent/dev_set_v2", "ot-tblite"),
        ("swebenchpro", "swebenchpro"),
    ],
)
def test_harbor_dataset_reads_as_its_curated_benchmark(dataset, benchmark):
    assert harbor_benchmark(HarborRef(dataset=dataset, version="1", agent="terminus-2", env="daytona")) == benchmark


def test_a_historical_score_stays_out_of_an_explicit_trial_count_column():
    historical = ResolvedEvaluationSelection(benchmark="gpqa-diamond", protocol="evalchemy", prompt_format="chat")
    default = ResolvedEvaluationSelection(benchmark="gpqa-diamond", protocol="evalchemy", prompt_format="chat")
    one_trial = default.model_copy(update={"trials": 1})

    assert compatible_selection(historical, default)
    assert not compatible_selection(historical, one_trial)
