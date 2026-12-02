# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from click.testing import CliRunner
from evalrecords.rollout_attempts import RUN_OBJECT
from finestore.reader import ReadView
from finestore.store import DataStore
from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    Metric,
    MetricKind,
    Metrics,
    Sampling,
    SummaryKind,
    TrialAggregation,
    TrialPolicy,
)

from experiments.evaluation.migrations.cli import cli as migrations_cli

PASS_AT_2 = EvaluationProtocol(
    benchmark="puzzles",
    version="1",
    operation="chat_generation",
    sampling=Sampling(temperature=None, top_p=None, top_k=None, max_tokens=None, stop=(), chat_template_kwargs={}),
    trials=TrialPolicy(count=2, seed=None),
    metrics=(
        Metric(
            name="pass_at_2",
            kind=MetricKind.BINARY,
            higher_is_better=True,
            trial_aggregation=TrialAggregation.PASS_AT_K,
            of="accuracy",
            k=2,
        ),
        Metrics.ACCURACY,
    ),
    primary_metric="pass_at_2",
    summary=SummaryKind.WEIGHTED_MEAN,
)


def test_name_pass_at_k_rewrites_an_any_trial_of_run_descriptor_into_a_valid_protocol(tmp_path):
    results = str(tmp_path / "results")
    stored = PASS_AT_2.model_dump(mode="json")
    stored["metrics"][0] = {"name": "pass_at_2", "kind": "binary", "higher_is_better": True, "any_trial_of": "accuracy"}
    with DataStore.open(results) as store, store.transaction() as transaction:
        transaction.write_object(RUN_OBJECT, json.dumps({"datasets": [{"protocol": stored}]}).encode())

    def name_pass_at_k() -> str:
        result = CliRunner().invoke(
            migrations_cli, ["name-pass-at-k", results, "--prefix", str(tmp_path / "evals"), "--workers", "1"]
        )
        assert result.exit_code == 0, result.output
        return result.output

    assert "rewritten" in name_pass_at_k()
    run = json.loads(ReadView(results).read_blob(RUN_OBJECT))
    assert EvaluationProtocol.model_validate(run["datasets"][0]["protocol"]) == PASS_AT_2
    assert "already_current" in name_pass_at_k()
