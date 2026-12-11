# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Benchmarks with a one-trial variant select it by trial count and otherwise keep their published protocol."""

import pytest
from evalrecords.records import EvaluationSelection, PromptFormat

from experiments.evaluation.curated import corpus_steps, resolve_selection, selection_dataset
from experiments.post_training.task_curation.campaign import CampaignRuntime


@pytest.mark.parametrize("name", ["gpqa-diamond", "pdbthink", "imo-answerbench", "imo-proofbench"])
def test_one_trial_variant_differs_from_the_default_protocol_only_in_its_trial_count(name):
    published = selection_dataset(EvaluationSelection(benchmark=name), PromptFormat.CHAT)
    one_trial = selection_dataset(EvaluationSelection(benchmark=name, trials=1), PromptFormat.CHAT)

    assert published.protocol.trials.count > 1
    assert one_trial.protocol.trials.count == 1
    assert one_trial.protocol_name == published.protocol_name
    assert one_trial.protocol.model_copy(update={"trials": published.protocol.trials}) == published.protocol
    assert one_trial.recipe == published.recipe


def test_a_resolved_one_trial_selection_builds_its_own_corpus():
    runtime = CampaignRuntime()
    default = resolve_selection(EvaluationSelection(benchmark="gpqa-diamond"), PromptFormat.CHAT)
    one_trial = resolve_selection(EvaluationSelection(benchmark="gpqa-diamond", trials=1), PromptFormat.CHAT)

    [default_corpus] = corpus_steps(default, runtime)
    [one_trial_corpus] = corpus_steps(one_trial, runtime)

    assert one_trial_corpus.name != default_corpus.name


def test_an_explicit_default_trial_count_resolves_as_the_default():
    default = resolve_selection(EvaluationSelection(benchmark="gpqa-diamond"), PromptFormat.CHAT)
    count = selection_dataset(EvaluationSelection(benchmark="gpqa-diamond"), PromptFormat.CHAT).protocol.trials.count

    assert resolve_selection(EvaluationSelection(benchmark="gpqa-diamond", trials=count), PromptFormat.CHAT) == default


def test_an_undeclared_trial_count_fails_at_resolution():
    with pytest.raises(ValueError):
        selection_dataset(EvaluationSelection(benchmark="gpqa-diamond", trials=2), PromptFormat.CHAT)
