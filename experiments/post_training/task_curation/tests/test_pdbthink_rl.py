# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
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
from rolloutengine.harness.exact_chat import EXACT_CHAT_HARNESS, ExactChatHarness
from rolloutengine.models import TraceMode
from rolloutengine.test_support import ReplayModel, engine, rollout_limits, rollout_spec
from taskcompendium.models import NoGrader, TaskSpec, grader_environment
from taskcompendium.pipeline.sources import conversion_shards, decode_staged_row, staged_raw_file_rows
from taskcompendium.pipeline.transforms import normalize_row
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.pdbthink_rl import (
    FAMILIES,
    original_solution,
    sources,
)
from experiments.post_training.task_curation.pipeline import source_files, source_recipe
from experiments.post_training.task_curation.tests.conversion import fixture_context, tasktrove_row

FIXTURE = Path(__file__).with_name("fixtures") / "pdbthink-rl"


def fixture_rows():
    common = {
        str(p.relative_to(FIXTURE / "common")): p.read_bytes() for p in (FIXTURE / "common").rglob("*") if p.is_file()
    }
    rows = []
    for row in json.loads((FIXTURE / "rows.json").read_text()):
        directory = FIXTURE / row["family"]
        files = {
            **common,
            **{str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()},
        }
        prompt = {key: files.pop(f"{key}.txt").decode() for key in ("system_prompt", "user_prompt")}
        # The published system message omits the text file's final newline.
        prompt["system_prompt"] = prompt["system_prompt"].removesuffix("\n")
        files["prompt.json"] = json.dumps(prompt).encode()
        files["instruction.md"] = (prompt["system_prompt"] + "\n\n" + prompt["user_prompt"]).encode()
        task = tasktrove_row({k: v for k, v in files.items() if not k.startswith("solution/")}, path=row["path"])
        solution = tasktrove_row({k: v for k, v in files.items() if k.startswith("solution/")})
        rows.append(
            {
                **row,
                **task,
                "task_sha256": hashlib.sha256(task["task_binary"]).hexdigest(),
                "solution_binary": solution["task_binary"],
            }
        )
    return rows


ROWS = fixture_rows()


def convert_published_row(data, split, *, group=None):
    subset = f"{split}/{group or data['family']}"
    source = next(source for source in sources() if source.info.subset == subset)
    context = fixture_context(source.config)
    recipe = source_recipe(source.config, {}, context.grader_environment)
    record = decode_staged_row({"locator": "fixture.parquet:0", "data": data}, recipe.source, context)
    admitted = normalize_row(record, recipe)
    # Admission persists the entire decoded row, including its hashes and private answer.
    persisted = json.loads(json.dumps(admitted))
    return TaskSpec.model_validate(persisted["audit"]["normalized"])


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
        expected_type = "RLVR" if source.info.subset.split("/")[0] == "train" else "eval"
        assert source.declaration.type == expected_type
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
    assert not task.resources.worker and not task.resources.all and not task.resources.oracle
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
    screened = convert_published_row(data, "train", group="mochi-sft-screened")
    individual = convert_published_row(data, "train")
    assert screened.model_dump(exclude={"id", "source"}) == individual.model_dump(exclude={"id", "source"})
    # Bypassing the raw selector must not admit an excluded group into this source.
    with pytest.raises(ValueError, match="another question group"):
        convert_published_row({**data, "family": "G04"}, "train", group="mochi-sft-screened")


async def test_exact_chat_sends_only_the_original_conversation():
    data = next(row for row in ROWS if row["family"] == "G01")
    task = convert_published_row(data, "train")
    harness = ExactChatHarness()
    harness.check(task, rollout_limits())
    model = ReplayModel([{"role": "assistant", "content": original_solution(task).event.content}])
    # Native grading is exercised below; this rollout checks the solver-facing boundary.
    ungraded = task.model_copy(update={"grader": NoGrader(reason="Inspect the model input")})
    await engine(model, harnesses={EXACT_CHAT_HARNESS: harness}).run_task(
        rollout_spec(ungraded, harness=EXACT_CHAT_HARNESS, trace=TraceMode.MESSAGES)
    )
    assert len(model.requests) == 1
    assert model.requests[0].messages == tuple(
        {"role": event.role, "content": event.content} for event in task.context.events
    )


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
