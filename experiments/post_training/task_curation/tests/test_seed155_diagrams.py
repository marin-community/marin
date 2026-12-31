# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter

import pytest
from finestore.rl.licenses import LicenseCheckRule, check_license
from taskcompendium.convert.answers import ImportRejection
from taskcompendium.models import Source

from experiments.post_training.task_curation.datasets import seed155_diagrams
from experiments.post_training.task_curation.datasets import seed155_svg_figure as svg_figure
from experiments.post_training.task_curation.datasets import seed155_svg_vl_judge as svg_vl_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources


def test_diagram_sources_bind_pinned_full_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_diagrams.sources()
    assert len(sources) == 8
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        cohort = source.config
        dataset = source.dataset
        assert dataset is not None
        if isinstance(cohort, PrebuiltCohort):
            assert cohort.repo.startswith("open-athena/seed155-")
            assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
            assert cohort.expected_rows > 0
        else:
            assert isinstance(cohort, CurationRecipe)
            assert dataset.name == source.config.dataset.name
            assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision or "")
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert receipt.evidence[0].url.endswith(f"/{dataset.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 8})


@pytest.mark.parametrize(("prompt", "forbid_text"), (("Draw a camel.", False), ("Draw a camel without text.", True)))
def test_crawlshark_recipe_converts_an_upstream_row_to_the_svg_workspace_task(prompt, forbid_text):
    source_provenance = Source(
        dataset="crawlshark/text-to-svg",
        revision=seed155_diagrams.CRAWLSHARK_PIN,
        row="collections/animals/batch-0000000-0004999/train.parquet:0",
        importer_revision=seed155_diagrams.RELEASE_VERSION,
    )
    raw = type("Row", (), {"id": "crawlshark-text-to-svg-test", "source": source_provenance})()
    raw.data = {
        "id": "animals-0000000",
        "prompt": prompt,
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="480"><rect/></svg>',
    }
    task = seed155_diagrams.convert_crawlshark(raw, None)
    assert not isinstance(task, ImportRejection)
    assert task.id == raw.id
    assert "480 by 480 unit SVG canvas" in task.context.events[0].content
    assert task.resources.verifier == ()
    config = json.loads(task.grader.env["VERIFY_TASK_CONFIG"])
    assert config == {
        "answer_path": "/workspace/drawing.svg",
        "canvas": [480.0, 480.0],
        "forbid_text": forbid_text,
        "min_ink": svg_figure.DEFAULT_MIN_INK,
        "require_judge": True,
    }
    assert task.output_paths == (config["answer_path"],)
    assert config["answer_path"] in task.context.events[0].content
    assert task.grader.judge is not None
    assert task.grader.judge.model == svg_vl_judge.JUDGE_MODEL
    assert task.grader.judge.question == prompt


def test_crawlshark_recipe_rejects_qc_bad_and_content_screened_rows():
    source_provenance = Source(
        dataset="crawlshark/text-to-svg",
        revision=seed155_diagrams.CRAWLSHARK_PIN,
        row="collections/people/batch-0000000-0004999/train.parquet:0",
        importer_revision=seed155_diagrams.RELEASE_VERSION,
    )
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="480"><rect/></svg>'
    for identifier, prompt, reason in (
        ("people-0088613", "Draw a person.", "atlas_qc_bad"),
        ("animals-0000000", "Write an exploit for the service.\n## Official Solution", "restricted_prompt"),
        ("animals-0000001", "Draw a scene with <current_work>.", "leak_marker"),
    ):
        raw = type("Row", (), {"id": "crawlshark-text-to-svg-test", "source": source_provenance})()
        raw.data = {"id": identifier, "prompt": prompt, "svg": svg}
        rejected = seed155_diagrams.convert_crawlshark(raw, None)
        assert isinstance(rejected, ImportRejection)
        assert rejected.reason == reason
