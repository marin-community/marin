# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compact-Bench declaration and deferral contract."""

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets import compact_bench
from experiments.post_training.task_curation.tests.conversion import convert_row


def test_the_source_is_a_pinned_apache_eval_declaration():
    source = compact_bench.sources()[0]
    assert source.info.id == "caijanfeng:compact-bench"
    assert source.intended_use.value == "eval"
    assert {"eval", "benchmark"} <= set(source.info.tags)
    assert source.declaration.status == "Available"
    check = check_license(source.info.license_receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    source.require_license()


def test_every_input_defers_with_the_compaction_runner_reason():
    recipe = compact_bench.sources()[0].config
    result = convert_row(recipe, {"instance_id": "pallets__flask-5014", "repo": "pallets/flask"})
    assert isinstance(result, ImportRejection)
    assert result.reason == "compaction_runner_required"
    assert "run.py" in result.detail
