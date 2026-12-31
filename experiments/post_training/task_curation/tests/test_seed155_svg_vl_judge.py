# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The crawlshark vision-language judge pin: license, rubric digest and the staged contract."""

import re

from finestore.rl.licenses import LicenseVerdict, license_verdict
from verifyit.judge_contract import validate_judge_spec
from verifyit.spec import JudgeSpec, parse_spec, render_spec, spec_to_table

from experiments.post_training.task_curation.datasets import seed155_svg_vl_judge as svg_vl_judge

PROMPT = "Draw a single camel facing left in a desert, no text."


def test_the_judge_license_passes_the_marin_allowlist():
    assert license_verdict((svg_vl_judge.JUDGE_LICENSE,)) is LicenseVerdict.ALLOWED


def test_the_rubric_digest_pins_the_text_the_judge_sends():
    """Editing the rubric without re-pinning the digest fails here."""
    assert svg_vl_judge.rubric_digest() == svg_vl_judge.RUBRIC_SHA256
    assert re.fullmatch(r"[0-9a-f]{64}", svg_vl_judge.RUBRIC_SHA256)


def test_the_weights_revision_is_an_immutable_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", svg_vl_judge.JUDGE_REVISION)
    assert svg_vl_judge.JUDGE_WEIGHTS.startswith(svg_vl_judge.JUDGE_MODEL.split("/")[0] + "/")


def test_the_judge_pin_records_the_alias_the_request_binds():
    """The serverless alias is not revision-bound, so the pin must not claim the catalog revision."""
    assert svg_vl_judge.judge_pin() == f"{svg_vl_judge.JUDGE_MODEL}#{svg_vl_judge.RUBRIC_SHA256}"
    assert svg_vl_judge.JUDGE_REVISION in svg_vl_judge.judge_catalog_weights()


def test_the_contract_validates_and_survives_the_staged_toml_round_trip():
    spec = svg_vl_judge.judge_spec(PROMPT)

    validate_judge_spec(spec)
    staged = parse_spec(render_spec(spec))

    assert isinstance(staged, JudgeSpec)
    assert spec_to_table(staged) == spec_to_table(spec)
    assert staged.model == svg_vl_judge.JUDGE_MODEL
    assert staged.question == PROMPT
    assert staged.label_scores == {"PASS": 1.0, "FAIL": 0.0}
