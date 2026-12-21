# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import Source, grader_environment
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.models import NormalizedTask, RawRow
from taskcompendium.pipeline.sources import conversion_shards, staged_raw_file_rows
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.pdbthink_rl import (
    FAMILIES,
    REPO,
    REVISION,
    original_solution,
    sources,
)
from experiments.post_training.task_curation.pipeline import source_files
from experiments.post_training.task_curation.tests.conversion import fixture_context

FIXTURE = Path(__file__).with_name("fixtures") / "pdbthink-rl.json"
ROWS = [
    {**row, **{key: base64.b64decode(row[key]) for key in ("task_binary", "solution_binary")}}
    for row in json.loads(FIXTURE.read_text())
]


def convert_published_row(data, split, *, group=None):
    subset = f"{split}/{group or data['family']}"
    source = next(source for source in sources() if source.info.subset == subset)
    row = RawRow(
        f"atlas-{data['path']}",
        Source(dataset=REPO, revision=REVISION, row=data["path"], importer_revision=source.version),
        data,
    )
    converted = convert_row(row, source.config.convert, fixture_context(source.config))
    assert isinstance(converted, NormalizedTask)
    return converted.task


def test_sources_select_groups_and_splits_before_sampling(tmp_path):
    splits = ("train", "validation", "test")
    screened = {"G01", "G02", "G03", "P02", "P03", "S01", "S02", "S03", "S04", "S08", "S09"}
    # Include other splits in each shard to exercise both membership constraints.
    rows = [{"split": split, "family": family} for split in splits for family in FAMILIES]
    directory = tmp_path / "release/data"
    directory.mkdir(parents=True)
    for split in splits:
        pq.write_table(pa.Table.from_pylist(rows), directory / f"{split}-00000.parquet")
    expected = {f"{split}/{family}": {(split, family)} for split in splits for family in FAMILIES}
    expected["train"] = {("train", family) for family in FAMILIES}
    expected["train/mochi-sft-screened"] = {("train", family) for family in screened}
    selected = {}
    for source in sources():
        spec = source_files(source.config.source)
        records = [
            record["data"]
            for shard in conversion_shards(str(tmp_path), spec)
            for record in staged_raw_file_rows(str(tmp_path), shard, spec, fixture_context(source.config))
        ]
        selected[source.info.subset] = {(row["split"], row["family"]) for row in records}
    assert selected == expected


@pytest.mark.parametrize("data", ROWS, ids=lambda row: row["family"])
def test_conversion_preserves_tool_free_input_and_private_scorer(data):
    task = convert_published_row(data, data["split"])
    with tarfile.open(fileobj=io.BytesIO(data["task_binary"]), mode="r:gz") as archive:
        prompt = json.load(archive.extractfile("prompt.json"))
        private_files = {
            member.name.removeprefix("tests/"): archive.extractfile(member).read()
            for member in archive
            if member.isfile() and member.name.startswith("tests/")
        }
    assert [(event.role, event.content) for event in task.context.events] == [
        ("system", prompt["system_prompt"]),
        ("user", prompt["user_prompt"]),
    ]
    assert not task.environment_requirements.capabilities
    assert task.environment_requirements.docker_image is None
    source = next(source for source in sources() if source.info.subset == f"{data['split']}/{data['family']}")
    assert grader_environment(task.grader) == fixture_context(source.config).grader_environment
    assert task.labels["family"] == data["family"] and task.labels["split"] == data["split"]
    assert not task.resources.worker and not task.resources.all
    assert not task.final_tools and not task.interaction_tools
    verifier = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert {name: verifier[name] for name in private_files} == private_files
    with tarfile.open(fileobj=io.BytesIO(data["solution_binary"]), mode="r:gz") as archive:
        assert original_solution(task).event.content == archive.extractfile("solution/answer.txt").read().decode()


@pytest.mark.parametrize("data", [row for row in ROWS if row["split"] != "train"], ids=lambda row: row["split"])
def test_training_recipe_refuses_heldout_questions(data):
    with pytest.raises(ValueError):
        convert_published_row(data, "train")


def test_screened_source_preserves_selected_tasks_and_refuses_other_groups():
    data = next(row for row in ROWS if row["family"] == "G01")
    assert convert_published_row(data, "train", group="mochi-sft-screened") == convert_published_row(data, "train")
    # Bypassing the raw selector must not admit an excluded group into this source.
    with pytest.raises(ValueError, match="another question group"):
        convert_published_row({**data, "family": "G04"}, "train", group="mochi-sft-screened")


@pytest.fixture
def grade(tmp_path):
    def run(data, answer, status=None, *, stop_reason=None):
        task = convert_published_row(data, data["split"])
        tests = tmp_path / "tests"
        for resource in task.resources.verifier:
            target = tests / resource.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(resource_bytes(resource))
        response = tmp_path / "answer.txt"
        response.write_text(answer)
        response.with_name("answer_status.json").write_text(json.dumps(status or {}))
        reward = tmp_path / "reward"
        entrypoint = tests / (Path(task.grader.argv[-1]).name if stop_reason is not None else "verify.py")
        subprocess.run(
            [sys.executable, str(entrypoint)],
            env={
                **os.environ,
                "PDBTHINK_TEST_ROOT": str(tests),
                "PDBTHINK_ANSWER": str(response),
                "PDBTHINK_REWARD_DIR": str(reward),
                "TASKCOMPENDIUM_STOP_REASON": stop_reason or "",
            },
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads((reward / "details.json").read_text())

    return run


def test_packaged_distance_scorer_preserves_tolerance_and_protocol_failures(grade):
    data = next(row for row in ROWS if row["family"] == "G01")
    assert grade(data, "FINAL: 11.91")["reward"] == 1
    assert grade(data, "FINAL: 11.93")["reward"] == 0
    assert grade(data, "")["reward"] == 0
    assert grade(data, "FINAL: 11.90", {"truncated": True})["reward"] == 0
    assert grade(data, "FINAL: 11.90", {"tool_events": ["python"]})["reward"] == 0


@pytest.mark.parametrize("stop_reason,reward", [("stop", 1), ("length", 0), ("content_filter", 0)])
def test_host_completion_status_reaches_the_source_verifier(grade, stop_reason, reward):
    data = next(row for row in ROWS if row["family"] == "G01")
    assert grade(data, "FINAL: 11.90", stop_reason=stop_reason)["reward"] == reward


def test_partial_residue_sets_receive_zero_binary_reward(grade):
    data = next(row for row in ROWS if row["family"] == "S06")
    answer = "FINAL: A:T157, A:N153, A:K154, A:H156, A:C155"
    assert grade(data, answer)["reward"] == 1
    partial = grade(data, "FINAL: A:T157, A:N153, A:K154, A:H156")
    assert partial["reward"] == 0 and 0 < partial["partial_credit"] < 1


def test_swapped_contact_changes_are_wrong_even_with_all_pairs(grade):
    data = next(row for row in ROWS if row["family"] == "T01")
    task = convert_published_row(data, data["split"])
    answer = original_solution(task).event.content
    assert grade(data, answer)["reward"] == 1
    swapped = answer.replace("gained:", "placeholder:").replace("lost:", "gained:").replace("placeholder:", "lost:")
    assert grade(data, swapped)["reward"] == 0
