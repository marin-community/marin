# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The one-trial protocol variants sample each item once and otherwise match their published protocols."""

import pytest

from experiments.evaluation.benchmark import ONE_TRIAL_PROTOCOL
from experiments.evaluation.catalog import evaluation_benchmarks


@pytest.mark.parametrize("name", ["gpqa-diamond", "pdbthink", "imo-answerbench", "imo-proofbench"])
def test_one_trial_variant_differs_from_the_default_protocol_only_in_its_trial_count(name):
    benchmark = evaluation_benchmarks()[name]
    [published] = benchmark.resolve()
    [one_trial] = benchmark.resolve(ONE_TRIAL_PROTOCOL)

    assert published.config.protocol.trials.count > 1
    assert one_trial.config.protocol.trials.count == 1
    assert one_trial.config.protocol.trials.seed == published.config.protocol.trials.seed
    assert one_trial.config.protocol.model_copy(update={"trials": published.config.protocol.trials}) == (
        published.config.protocol
    )
    assert one_trial.config.recipe == published.config.recipe
    assert one_trial.info == published.info
