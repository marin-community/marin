# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from finestore.rl.source_identity import canonical_source_id
from finestore.rl.strata import DifficultyBands, MembershipState, SelectionParent, TaskStrata, read_selection_manifest
from fray.local_backend import LocalClient
from marin.datakit.decon import ITEM_SCHEMA
from marin.execution.artifact import RECORD_FILENAME, FingerprintMismatchError
from marin.execution.lazy import ArtifactStep, run
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_evidence
from taskcompendium.evaluation.corpus import evaluation_cases
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256, stored_task_digest
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    grader_environment,
)
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.models import IntendedUse
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import JudgeSpec
from zephyr.context import ZephyrContext

from experiments.datakit.decontam.items import ITEMS_RELATIVE
from experiments.evaluation.benchmarks.code import sources as code_sources
from experiments.evaluation.benchmarks.reasoning import sources as reasoning_sources
from experiments.post_training.rl_compose import sampled_tasks_step
from experiments.post_training.snowball_rl import SNOWBALL
from experiments.post_training.task_curation import decontamination as decontamination_module
from experiments.post_training.task_curation import selection as selection_module
from experiments.post_training.task_curation.campaign import error_chain
from experiments.post_training.task_curation.datasets.nemo_tool_calls import sources as tool_call_sources
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import BLENDS
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from experiments.post_training.task_curation.decontamination import (
    DECONTAMINATION_PREFIX,
    DECONTAMINATION_VERSION,
    selection_step,
)
from experiments.post_training.task_curation.driver import _write_corpus, main
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape
from experiments.post_training.task_curation.pipeline import source_recipe
from experiments.post_training.task_curation.selection import (
    FAMILY_CATEGORIES,
    FULL_VALIDATION_FILENAME,
    HELDOUT_BLEND,
    HELDOUT_FAMILIES,
    LOCAL_GRADERS,
    PASS_RATE_ATTEMPTS,
    STRUCTURAL_FAMILY,
    SUMMARY_FILENAME,
    TASK_MANIFEST_FILENAME,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    Decontamination,
    EvalLiteRecipe,
    GraderKind,
    HeldoutSource,
    PanelFormat,
    ReleasedSource,
    SelectionRecipe,
    eval_lite_step,
    task_selection_step,
    validation_task,
)
from experiments.post_training.task_curation.swe_verified_release import convert_release
from experiments.post_training.task_curation.task_health import ATTEMPT_SCHEMA, SKIP_PREFIX, publish_skip_list
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_sets import TASK_SETS_DIRECTORY, TaskSetLock, content_sha256, read_lock
from experiments.post_training.task_sets import lock as lock_command
from experiments.post_training.task_sets.lock import lock_problems, lock_task_set

FAMILIES = (*HELDOUT_FAMILIES.values(), STRUCTURAL_FAMILY)
ZERO_SHA256 = "0" * 64


@pytest.fixture(autouse=True)
def local_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)


def source_task(identifier: str, *, dataset: str = "fixture", image: bool = False) -> TaskSpec:
    return TaskSpec(
        id=identifier,
        source=Source(dataset=dataset, revision="release", row=identifier, importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=f"Solve {identifier}."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("python", "/tests/grade.py"),
            env={"MODE": "fixture"},
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    **({"docker_image": "python@sha256:" + "a" * 64} if image else {"packages_lock": "numpy==2.3.5\n"}),
                )
            ),
        ),
        resources=ResourceGroups(verifier=(inline_resource("private.txt", identifier.encode()),)),
    )


def heldout_rows() -> list[dict]:
    rows = []
    for family in FAMILIES:
        for index in range(21):
            identifier = f"heldout-{family}-{index}"
            task: dict[str, Any] = {**source_task(identifier).model_dump(mode="json"), "schema_version": "0.27"}
            if family == STRUCTURAL_FAMILY:
                task["source"]["dataset"] = "structure-closure"
                task["grader"] = {"kind": "session"}
                config = inline_resource(
                    "config.json",
                    json.dumps({"extras": {"prefix": '{"a":[1', "expected": '{"a":[1,2]}', "format": "json"}}).encode(),
                )
                task["resources"]["verifier"].append(config.model_dump(mode="json"))
            else:
                # The pinned heldout specs keep the 0.30 grader shape.
                del task["grader"]["placement"]
                task["grader"]["environment"] = {
                    "command_semantics": "linux_process",
                    "packages_lock": "numpy==2.3.5\n",
                }
                dataset = next(dataset for dataset, expected in HELDOUT_FAMILIES.items() if expected == family)
                task["tags"] = ["agentic"] if index == 0 else []
                contract = {"dataset": dataset, "pass_rate_passed": 5, "pass_rate_total": 8, "pass_rate": 0.625}
                task["resources"]["verifier"].append(
                    inline_resource("config.json", json.dumps({"contract": contract}).encode()).model_dump(mode="json")
                )
            rows.append(
                {
                    "lowered_task_spec": json.dumps(
                        {
                            "task": task,
                            "runtime": {"task_machine": None, "verifier_machine": None},
                            "session": {
                                "task_session": "structure_closure" if family == STRUCTURAL_FAMILY else "shellbox",
                                "max_turns": 1,
                            },
                        }
                    ),
                }
            )
    return rows


def recipe(tmp_path: Path) -> SelectionRecipe:
    rows = heldout_rows()
    heldout = tmp_path / "heldout.parquet"
    pq.write_table(pa.Table.from_pylist(rows), heldout)
    return SelectionRecipe(
        name="fixture",
        version="2026.10.23.1",
        sources={"fixture:first": "calendar", "fixture:second": "calendar"},
        family_limits={"calendar": 2},
        heldout=({"uri": str(heldout), "version": "2026.10.15.1", "rows": len(rows), "format": "historical"},),
        validation_per_family=20,
        seed=20261023,
    )


def schema_030_json(task: TaskSpec) -> str:
    document = {**task.model_dump(mode="json"), "schema_version": "0.30"}
    placement = document["grader"].pop("placement", None)
    if placement is not None:
        document["grader"].update({key: placement[key] for key in ("environment", "collect", "artifacts")})
    return json.dumps(document)


def released_agentic_json(task: TaskSpec) -> str:
    document = json.loads(schema_030_json(task))
    if "agentic" not in document["tags"]:
        document["tags"].append("agentic")
    return json.dumps(document)


def admitted_source(
    root: Path,
    tasks: list[TaskSpec],
    intended_use: str = "train",
    mode: str = "full",
    *,
    task_json: Callable[[TaskSpec], str] = TaskSpec.model_dump_json,
) -> ArtifactStep:
    (root / "final").mkdir(parents=True)
    (root / "normalize").mkdir()
    (root / "manifest.json").write_text(json.dumps({"intended_use": intended_use, "mode": mode}))
    pq.write_table(
        pa.Table.from_pylist([{"task_json": task_json(task)} for task in tasks]),
        root / "final/part-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"task_json": source_task("unadmitted").model_dump_json()}]),
        root / "normalize/part-00000.parquet",
    )
    return ArtifactStep.adopt(f"curated/{root.name}", "2026.10.23.1", str(root))


def read_tasks(path: Path) -> list[TaskSpec]:
    return [TaskSpec.model_validate_json(row["task_spec"]) for row in pq.read_table(path).to_pylist()]


def test_a_selection_recipe_resolves_historical_source_ids(tmp_path: Path):
    """Historical recipe keys resolve through the alias table at the selection boundary."""
    settings = recipe(tmp_path).model_copy(
        update={"sources": {"MarinSkyRL:eurus2_code": "calendar", "fixture:second": "calendar"}}
    )
    curated = {
        "PRIME-RL:eurus2_code": admitted_source(
            tmp_path / "first", [source_task(f"first-{index}") for index in range(2)]
        ),
        "fixture:second": admitted_source(tmp_path / "second", [source_task("second-only")]),
    }
    output = run(task_selection_step(curated, settings))[0]
    tasks = read_tasks(Path(output.path) / TRAIN_FILENAME)
    assert {task.id for task in tasks} <= {"first-0", "first-1", "second-only"}


@pytest.mark.parametrize("mode", ["sample", "full"])
def test_selection_filters_full_heldout_and_duplicates_before_sampling(tmp_path, mode):
    settings = recipe(tmp_path)
    leaked = [
        validation_task(row, {}).model_copy(update={"id": f"changed-id-{index}", "answer_format": Boxed()})
        for index, row in enumerate(heldout_rows()[:21])
    ]
    leaked.append(
        leaked[0].model_copy(
            update={
                "id": "changed-wrapper",
                "context": chat(
                    ("system", "Another wrapper"), ("user", "  " + leaked[0].context.events[-1].content + "\n")
                ),
            }
        )
    )
    training = {
        identifier: source_task(identifier).model_copy(update={"tags": ("agentic",)})
        for identifier in ("training-a", "training-b", "training-c")
    }
    training["training-b"] = training["training-b"].model_copy(update={"labels": {"topic": "math", "difficulty": "low"}})
    original = training["training-a"]
    duplicate = original.model_copy(update={"id": "alias"})
    first = admitted_source(tmp_path / "first", [original, training["training-b"], *leaked], mode=mode)
    second = admitted_source(tmp_path / "second", [duplicate, training["training-c"]], mode=mode)
    curated = {"fixture:first": first, "fixture:second": second}
    selection_step = task_selection_step(curated, settings)
    artifact = run(selection_step)[0]
    output = Path(artifact.path)
    tasks = read_tasks(output / TRAIN_FILENAME)
    assert len(tasks) == 2
    assert {task.id for task in tasks} == {"training-b", "training-c"}
    for task in tasks:
        assert task == training[task.id]
    panel = read_selection_manifest(str(output))
    assert panel is not None
    carried = pq.read_table(output / TRAIN_FILENAME).to_pylist()
    assert {row["family"] for row in carried} == {"calendar"}
    assert {row["aai_category"] for row in carried} == {FAMILY_CATEGORIES["calendar"]}
    assert all(row["agentic"] is True for row in carried)
    for row, task in zip(carried, tasks, strict=True):
        assert row["source"] == ("fixture:second" if task.id == "training-c" else "fixture:first")
        assert (row["topic"], row["difficulty"]) == (("math", "low") if task.labels else ("untagged", "untagged"))
    assert all(
        TaskStrata.model_validate({key: row[key] for key in TaskStrata.model_fields})
        == panel.identity(json.loads(row["task_spec"])["id"]).strata
        for row in carried
    )

    derived = Path(run(sampled_tasks_step(selection_step, "train", 1, 1, namespace="fixture"))[0].path)
    sampled = read_tasks(derived / TRAIN_FILENAME)
    assert len(sampled) == 1 and sampled[0] in tasks
    subset = read_selection_manifest(str(derived))
    assert subset is not None
    assert set(subset.tasks) == {sampled[0].id}
    assert subset.identity(sampled[0].id) == panel.identity(sampled[0].id)

    full = read_tasks(output / FULL_VALIDATION_FILENAME)
    for row in pq.read_table(output / FULL_VALIDATION_FILENAME).to_pylist():
        task = json.loads(row["task_spec"])
        assert row["agentic"] == ("agentic" in task["tags"]) == panel.identity(task["id"]).strata.agentic
    sample = read_tasks(output / VALIDATION_FILENAME)
    families = {f"heldout-{family}-{index}": family for family in FAMILIES for index in range(21)}
    assert [task.id for task in full] == list(families)
    assert Counter(families[task.id] for task in sample) == dict.fromkeys(FAMILIES, 20)
    structural = next(task for task in full if families[task.id] == STRUCTURAL_FAMILY)
    assert structural.context.events[-1] == TextMessage(role="assistant", content='{"a":[1')
    assert structural.grader.mode == "structure_closure"
    assert panel.identity(structural.id).strata.source == "OpenAthena:structure-closure/validation"
    assert (
        panel.identity("heldout-calendar-0").strata.source
        == "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_calendar_v2"
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["source_counts"] == {
        "fixture:first": {
            "input": 24,
            "heldout_overlap": 22,
            "excluded": 0,
            "decontaminated": 0,
            "duplicate": 0,
            "eligible": 2,
            "selected": sum(task.id != "training-c" for task in tasks),
            "skipped": 0,
        },
        "fixture:second": {
            "input": 2,
            "heldout_overlap": 0,
            "excluded": 0,
            "decontaminated": 0,
            "duplicate": 1,
            "eligible": 1,
            "selected": sum(task.id == "training-c" for task in tasks),
            "skipped": 0,
        },
    }
    # A new artifact version and reversed dependency insertion preserve both seeded selections.
    repeated = run(
        task_selection_step(dict(reversed(curated.items())), settings.model_copy(update={"version": "2026.10.23.2"}))
    )[0]
    assert tasks == read_tasks(Path(repeated.path) / TRAIN_FILENAME)
    assert sample == read_tasks(Path(repeated.path) / VALIDATION_FILENAME)


def test_selection_imports_image_graders_from_admitted_components(tmp_path):
    rows = heldout_rows()
    environments = {
        family: EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=f"numpy==2.3.{index}\n"
        )
        for index, family in enumerate(HELDOUT_FAMILIES.values())
    }
    settings = recipe(tmp_path).model_copy(
        update={
            "sources": {
                **{BLENDS[HELDOUT_BLEND][dataset].id: family for dataset, family in HELDOUT_FAMILIES.items()},
                "fixture:image": "agents",
            },
            "family_limits": {family: 1 for family in (*HELDOUT_FAMILIES.values(), "agents")},
            "admitted_graders": LOCAL_GRADERS | {GraderKind.IMAGE},
        }
    )
    curated = {}
    for component, family in settings.sources.items():
        task = source_task(f"training-{family}", image=family == "agents")
        if family != "agents":
            placement = GraderMachine(environment=environments[family])
            task = task.model_copy(update={"grader": task.grader.model_copy(update={"placement": placement})})
        curated[component] = admitted_source(tmp_path / family, [task])
    originals = {}
    for row in rows:
        document = json.loads(row["lowered_task_spec"])
        task = document["task"]
        if task["source"]["dataset"] != "structure-closure":
            image_environment = grader_environment(source_task("image", image=True).grader)
            assert image_environment is not None
            task["grader"]["environment"] = image_environment.model_dump(mode="json")
            task["grader"]["argv"][0] = "python3"
            task["grader"]["env"] = {"MODE": "historical"}
            task["grader"]["timeout"] = 330
        originals[task["id"]] = task
        row["lowered_task_spec"] = json.dumps(document)
    pq.write_table(pa.Table.from_pylist(rows), settings.heldout[0].uri)
    output = Path(run(task_selection_step(curated, settings))[0].path)
    full = read_tasks(output / FULL_VALIDATION_FILENAME)
    manifest = pq.read_table(output / TASK_MANIFEST_FILENAME).to_pylist()
    assert {row["task_id"] for row in manifest} == {task.id for task in (*full, *read_tasks(output / TRAIN_FILENAME))}
    by_id = {task.id: task for task in full}
    for row in manifest:
        if row["task_id"] not in by_id:
            continue
        task = by_id[row["task_id"]]
        original = originals[task.id]
        family = next(family for family in FAMILIES if task.id.startswith(f"heldout-{family}-"))
        assert {
            key: row[key]
            for key in ("task_id", "family", "aai_category", "agentic", "grader_kind", "measured_difficulty")
        } == {
            "task_id": task.id,
            "family": family,
            "aai_category": FAMILY_CATEGORIES[family],
            "agentic": "agentic" in original["tags"],
            "grader_kind": "in_process" if family == STRUCTURAL_FAMILY else "package",
            "measured_difficulty": None if family == STRUCTURAL_FAMILY else 0.375,
        }
        if family == STRUCTURAL_FAMILY:
            continue
        assert grader_environment(task.grader) == environments[family]
        assert task.resources.model_dump(mode="json") == original["resources"]
        assert task.grader.model_dump(mode="json", exclude={"placement"}) == {
            key: value for key, value in original["grader"].items() if key not in ("environment", "collect", "artifacts")
        }
    summary = json.loads((output / "summary.json").read_text())
    assert summary["grader_kind_counts"] == {
        "train": {"package": 4, "image": 1, "remote_judge": 0, "in_process": 0, "harness": 0},
        "validation": {"package": 80, "image": 0, "remote_judge": 0, "in_process": 20, "harness": 0},
        "full_validation": {"package": 84, "image": 0, "remote_judge": 0, "in_process": 21, "harness": 0},
    }


def released_training(
    path: Path, *tasks: TaskSpec, task_json: Callable[[TaskSpec], str] = TaskSpec.model_dump_json
) -> ReleasedSource:
    source = task_file(path, list(tasks), task_json)
    return ReleasedSource(
        **source.model_dump(),
        source_id="Fixture:agentic-release",
        family="agentic",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        agentic=True,
        license="Apache-2.0",
    )


def harness_task(tags=("harbor",)) -> TaskSpec:
    return source_task("agent-task", dataset="long-loop-smartie-swesmith").model_copy(
        update={"grader": NoGrader(reason="The harness grades the completed trial"), "tags": tags}
    )


def released_recipe(release: ReleasedSource, **options) -> SelectionRecipe:
    return SelectionRecipe(
        name="mixed",
        version="2026.11.19.1",
        sources={},
        family_limits={"agentic": 1},
        heldout=(),
        validation_per_family=1,
        seed=20261023,
        released=(release,),
    ).model_copy(update=options)


def lowered_release(path: Path, *tasks: TaskSpec) -> ReleasedSource:
    """Write a release in the lowered envelope form: one row per lowered_task_spec envelope."""
    rows = [
        {LOWERED_TASK_SPEC_COLUMN: json.dumps(LoweredSpec(task, MachineShape(), MachineShape()).envelope())}
        for task in tasks
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    return ReleasedSource(
        source_id="Fixture:lowered-release",
        uri=str(path),
        version="2026.11.04",
        rows=len(tasks),
        format=PanelFormat.LOWERED,
        family="agentic",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        agentic=True,
        license="Apache-2.0",
    )


@pytest.mark.parametrize(
    ("setup_suffix", "existing_commands", "error"),
    [
        pytest.param("", (), None, id="published"),
        pytest.param(None, (), "no declared Harbor bootstrap command", id="missing-bootstrap"),
        pytest.param("", ("echo configured",), "already declares setup_commands", id="existing-setup"),
        pytest.param('user="root"\n', (), "unsupported Harbor setup keys: user", id="unknown-key"),
    ],
)
def test_sealed_swe_conversion_preserves_rows_and_records_hashes(tmp_path, setup_suffix, existing_commands, error):
    commands = ("python fixture_setup.py", "python other_setup.py")
    tasks = []
    for index, command in enumerate(commands):
        config = '[environment]\ndocker_image="fixture/image:latest"\n'
        if index == 0 or setup_suffix is not None:
            config += f'[environment.setup]\ncommand="{command}"\ntimeout_sec=1800\n'
            if index == 1:
                config += setup_suffix
        resources = ResourceGroups(verifier=(inline_resource("task.toml", config.encode()),))
        requirements = EnvironmentRequirements(setup_commands=existing_commands if index == 1 else ())
        tasks.append(
            source_task(f"agent-{index}").model_copy(
                update={"resources": resources, "environment_requirements": requirements}
            )
        )
    original = tmp_path / "sealed.parquet"
    serialized = [task.model_dump_json() for task in tasks]
    table = pa.table({"task_spec": serialized, "family": ["agentic", "agentic"]})
    pq.write_table(table, original)
    source_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    output = tmp_path / "derived"

    def convert():
        return convert_release(StoragePath(str(original)), source_sha, 2, StoragePath(str(output)), "test-commit")

    if error is not None:
        with pytest.raises(ValueError, match=f"agent-1 .*{error}"):
            convert()
        assert not output.exists()
        return

    manifest = convert()
    parquet = output / "agentic-train.parquet"
    result = pq.read_table(parquet)
    assert result.schema == table.schema and result["family"] == table["family"]
    for task, command, before, after, receipt in zip(
        tasks, commands, serialized, result["task_spec"].to_pylist(), manifest["tasks"], strict=True
    ):
        expected = json.loads(before)
        expected["environment_requirements"]["setup_commands"] = [command]
        assert json.loads(after) == expected
        assert receipt == {
            "task_id": task.id,
            "input_sha256": hashlib.sha256(before.encode()).hexdigest(),
            "output_sha256": hashlib.sha256(after.encode()).hexdigest(),
        }
    assert manifest["input_uri"] == str(original) and manifest["input_sha256"] == source_sha
    assert manifest["code_commit"] == "test-commit" and manifest["rows"] == 2
    assert manifest["output_sha256"] == hashlib.sha256(parquet.read_bytes()).hexdigest()
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert convert() == manifest


def test_selection_mixes_released_and_curated_tasks(tmp_path, monkeypatch):
    repeated = source_task("evaluation-overlap")
    one_turn_task = source_task("one-turn")
    alias = one_turn_task.model_copy(update={"id": "cross-source-alias"})
    repaired = harness_task()
    old_task = repaired.model_copy(
        update={"environment_requirements": EnvironmentRequirements(setup_commands=("false",))}
    )
    skipped = source_task("skip-exact-task")
    tasks = (repaired, repeated, alias, skipped)
    release = released_training(tmp_path / "release.parquet", *tasks, task_json=schema_030_json)
    skip_list = task_file(tmp_path / "skip.parquet", [old_task, skipped], task_json=released_agentic_json)
    skipped_admitted = source_task("skip-admitted-task")
    admitted_skip = task_file(tmp_path / "admitted-skip.parquet", [skipped_admitted], task_json=schema_030_json)
    heldout = source_task("validation", dataset="structure-closure")
    one_turn = "fixture:first"
    settings = released_recipe(
        release,
        sources={one_turn: "nonagentic"},
        family_limits={"nonagentic": 2, "agentic": 2},
        source_limits={one_turn: 2, release.source_id: 2},
        heldout=(task_file(tmp_path / "heldout.parquet", [heldout]),),
        exclusions=(
            task_file(tmp_path / "evallite.parquet", [repeated]),
            skip_list.model_copy(update={"format": PanelFormat.TASK_DIGEST}),
            admitted_skip.model_copy(update={"format": PanelFormat.TASK_DIGEST}),
        ),
        admitted_graders=LOCAL_GRADERS | {GraderKind.HARNESS},
    )
    curated = {
        one_turn: admitted_source(tmp_path / "curated", [one_turn_task, skipped_admitted], task_json=schema_030_json)
    }
    step = task_selection_step(curated, settings)
    changed = settings.model_copy(update={"released": (release.model_copy(update={"sha256": ZERO_SHA256}),)})
    assert step.fingerprint() != task_selection_step(curated, changed).fingerprint()

    replacement = task_file(
        tmp_path / "replacement.parquet", [repeated, alias, skipped, source_task("replaced")], task_json=schema_030_json
    )
    open_path = StoragePath.open
    release_read = False

    def open_release(path, mode="rb", **kwargs):
        nonlocal release_read
        if str(path) == release.uri and mode == "rb":
            if release_read:
                path = StoragePath(replacement.uri)
            release_read = True
        return open_path(path, mode, **kwargs)

    monkeypatch.setattr(StoragePath, "open", open_release)
    root = Path(run(step)[0].path)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["source_counts"][one_turn]["skipped"] == 1
    assert set(summary["skipped_task_ids"]) == {skipped.id, skipped_admitted.id}
    assert summary["harness_graded_datasets"] == ["long-loop-smartie-swesmith"]
    assert summary["grader_kind_counts"]["train"]["harness"] == 1
    assert summary["source_counts"][release.source_id] == {
        "input": 4,
        "selected": 1,
        "eligible": 2,
        "heldout_overlap": 0,
        "excluded": 1,
        "skipped": 1,
        "decontaminated": 0,
        "duplicate": 1,
    }
    rows = pq.read_table(root / TRAIN_FILENAME).to_pylist()
    released_row = next(row[TASK_SPEC_COLUMN] for row in rows if row["agentic"])
    released_document = json.loads(released_row)
    original_document = json.loads(schema_030_json(repaired))
    assert released_document.pop("tags") == ["harbor", "agentic"]
    original_document.pop("tags")
    assert released_document == original_document
    labels = {}
    for row in rows:
        task = TaskSpec.model_validate_json(row["task_spec"])
        labels[task.id] = (row["family"], row["aai_category"], row["agentic"], row["difficulty"], task.tags)
    assert labels == {
        "agent-task": ("agentic", "coding", True, "unrated", ("harbor", "agentic")),
        "one-turn": ("nonagentic", "untagged", False, "untagged", ()),
    }


EVAL_PROBLEM = (
    r"Let $x$ satisfy $\dfrac{x}{3} + 17 = 42$. Find the value of $2x - 5$ and explain each step of your "
    "reasoning so that a careful reader can check the arithmetic."
)
PANEL_PROBLEM = (
    "Three friends share forty two marbles so that the second friend has twice as many as the first "
    "and the third friend has three more than the second, how many marbles does the first friend have?"
)
GENERATOR_INSTRUCTIONS = (
    "Read the puzzle carefully, reason about each constraint in turn, and write only the final answer "
    "inside a box at the very end of your response without any extra commentary."
)


def worded_task(identifier: str, *paragraphs: str) -> TaskSpec:
    return source_task(identifier).model_copy(update={"context": chat(("user", "\n\n".join(paragraphs)))})


def eval_item_table(root: Path) -> ArtifactStep:
    """A Datakit item table with one math item and one item that quotes the generator instructions."""
    (root / "items").mkdir(parents=True)
    empty = {"suite": "fixture", "answer": "", "prompt": "", "passage": "", "choices_mode": "none", "reason": ""}
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "bench:1", "eval": "bench", "question": EVAL_PROBLEM, "choices": [], **empty},
                {
                    "id": "bench:2",
                    "eval": "bench",
                    "question": f"Puzzle: {GENERATOR_INSTRUCTIONS}",
                    "choices": [],
                    **empty,
                },
            ],
            schema=ITEM_SCHEMA,
        ),
        root / "items/part-0.parquet",
    )
    return ArtifactStep.adopt("fixture/eval-items", "2026.11.24", str(root))


def test_selection_drops_tasks_that_pose_evaluation_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(decontamination_module, "eval_items_step", lambda: eval_item_table(tmp_path / "eval-items"))
    generated = [
        worded_task(f"generated-{index}", f"Puzzle {index}: arrange {index + 3} colored tiles.", GENERATOR_INSTRUCTIONS)
        for index in range(8)
    ]
    tasks = [
        # Other LaTeX delimiters, a format instruction and an operator spacing the exact keys would miss.
        worded_task(
            "restated",
            r"Problem: Let x satisfy \[\frac{x}{3}+17=42\]. " + EVAL_PROBLEM.split(". ", 1)[1],
            "Put the final answer in \\boxed{}.",
        ),
        worded_task("renumbered", EVAL_PROBLEM.replace("17", "19").replace("42", "50")),
        # A reworded panel statement escapes the exact panel keys.
        worded_task("panel-copy", f"Answer this: {PANEL_PROBLEM}"),
        worded_task(
            "clean", "Name a prime number between twenty and thirty and explain how you checked that it has no divisors."
        ),
        *generated,
    ]
    heldout = worded_task("panel-task", PANEL_PROBLEM).model_copy(
        update={"source": Source(dataset="structure-closure", revision="release", row="1", importer_revision="1")}
    )
    # A task_spec drop list in exclusions (like big-mochi-drops*) removes its exact task, not similar clean tasks.
    dropped_training = worded_task(
        "dropped-sibling",
        "Problem: Name a prime number between twenty and thirty and explain how you checked that it has no divisors.",
    )
    plain = SelectionRecipe(
        name="decontaminated",
        version="2026.12.10.1",
        sources={"fixture:first": "math"},
        family_limits={"math": 9},
        heldout=(task_file(tmp_path / "heldout.parquet", [heldout]),),
        exclusions=(task_file(tmp_path / "drops.parquet", [dropped_training]),),
        validation_per_family=1,
        seed=20261210,
    )
    settings = plain.model_copy(update={"decontamination": Decontamination()})
    curated = {"fixture:first": admitted_source(tmp_path / "curated", tasks)}
    step = selection_step(curated, settings)
    assert "decontamination" not in selection_step(curated, plain).fingerprint_payload()
    assert step.fingerprint() != selection_step(curated, plain).fingerprint()

    root = Path(run(step)[0].path)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["source_counts"]["fixture:first"] == {
        "input": 12,
        "heldout_overlap": 0,
        "excluded": 0,
        "decontaminated": 3,
        "duplicate": 0,
        "eligible": 9,
        "selected": 9,
        "skipped": 0,
    }
    assert {task.id for task in read_tasks(root / TRAIN_FILENAME)} == {"clean", *(task.id for task in generated)}
    decontaminated = tmp_path / "artifacts" / DECONTAMINATION_PREFIX / "decontaminated" / settings.version
    flagged = pq.read_table(decontaminated / "flagged.parquet").to_pylist()
    assert sorted((row["source_id"], tuple(row["matched_evals"]), tuple(row["matched_items"])) for row in flagged) == [
        ("fixture:first", ("bench",), ("bench:1",)),
        ("fixture:first", ("bench",), ("bench:1",)),
        ("fixture:first", ("heldout-0",), ("heldout-0:panel-task",)),
    ]


@pytest.mark.parametrize("with_spare", [True, False])
def test_selection_skip_preserves_sample_and_deduplication(tmp_path, with_spare):
    first, second, kept, later = (source_task(name) for name in ("first", "second", "kept", "later"))
    spare = [source_task("spare-3")] if with_spare else []
    copy = first.model_copy(update={"id": "copy"})
    heldout = source_task("validation", dataset="structure-closure")
    recipe = SelectionRecipe(
        name="skip-fixture",
        version="2026.12.08.1",
        sources={"first": "coding", "later": "coding"},
        source_limits={"first": 3, "later": 1},
        family_limits={"coding": 4},
        heldout=(task_file(tmp_path / "heldout.parquet", [heldout]),),
        validation_per_family=1,
        seed=0,
    )
    inputs = {
        "first": admitted_source(tmp_path / "first", [first, second, kept, *spare]),
        "later": admitted_source(tmp_path / "later", [copy, later]),
    }
    exclusion = task_file(tmp_path / "skip.parquet", [second]).model_copy(update={"format": PanelFormat.TASK_DIGEST})
    baseline = Path(run(task_selection_step(inputs, recipe))[0].path)
    sampled = {task.id for task in read_tasks(baseline / TRAIN_FILENAME)}
    assert {first.id, second.id, later.id} <= sampled

    changed = recipe.model_copy(
        update={
            "version": "2026.12.08.2",
            "skip": {first.id: "Setup fails"},
            "exclusions": (exclusion,) if with_spare else (),
        }
    )
    skipped_ids = {first.id, second.id} if with_spare else {first.id}
    output = Path(run(task_selection_step(inputs, changed))[0].path)
    assert {task.id for task in read_tasks(output / TRAIN_FILENAME)} == sampled - skipped_ids
    for filename in (VALIDATION_FILENAME, FULL_VALIDATION_FILENAME):
        assert pq.read_table(output / filename).equals(pq.read_table(baseline / filename))
    summary = json.loads((output / "summary.json").read_text())
    assert summary["training_rows"] == len(sampled - skipped_ids)
    assert summary["training_family_counts"] == {"coding": len(sampled - skipped_ids)}
    assert summary["source_counts"]["first"]["skipped"] == len(skipped_ids)
    assert summary["source_counts"]["later"]["duplicate"] == 1
    assert set(summary["skipped_task_ids"]) == skipped_ids


@pytest.fixture
def lock_fixture(tmp_path):
    directory = tmp_path / "definitions"
    directory.mkdir()
    definition = directory / "fixture.json"
    definition.write_text(
        json.dumps(
            {
                "kind": "selection",
                "sources": {"first": "coding", "second": "math"},
                "family_limits": {"coding": 1, "math": 1},
                "heldout": [],
                "validation_per_family": 1,
                "seed": 0,
            }
        )
    )
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_tasks = [source_task("first-a"), source_task("first-b")]
    admitted_source(first, first_tasks)
    admitted_source(second, [source_task("second-a")])
    corpus = tmp_path / "corpus.json"
    _write_corpus({"first": str(first), "second": str(second)}, [], str(tmp_path / "report.json"), "admitted")
    return directory, definition, corpus, first_tasks


def test_eval_items_resolve_under_the_prefix_the_build_runs_with(monkeypatch):
    monkeypatch.delenv("MARIN_PREFIX", raising=False)
    step = decontamination_module.eval_items_step()
    assert step.path("s3://bucket/marin") == f"s3://bucket/marin/{ITEMS_RELATIVE}"


def test_lock_records_decontamination_and_rebuilds_when_it_changes(tmp_path, lock_fixture, monkeypatch):
    items = eval_item_table(tmp_path / "eval-items")
    monkeypatch.setattr(decontamination_module, "eval_items_step", lambda: items)
    directory, definition, corpus, _ = lock_fixture
    definition.write_text(json.dumps({**json.loads(definition.read_text()), "decontamination": {}}))
    options = {"directory": directory, "artifact_root": str(tmp_path / "artifacts"), "day": date(2026, 12, 12)}
    lock = lock_task_set("fixture", (str(corpus),), **options)
    assert lock.decontamination == DECONTAMINATION_VERSION
    monkeypatch.setattr(lock_command, "DECONTAMINATION_VERSION", "other-items+shingles-v2")
    # Adopting the previously built version must keep the stored build's version, not stamp the new constant.
    adopted = lock_task_set("fixture", (), adopt=lock.version, **options)
    assert adopted.decontamination == DECONTAMINATION_VERSION
    rebuilt = lock_task_set("fixture", (), **options)
    assert (rebuilt.decontamination, rebuilt.version != lock.version) == ("other-items+shingles-v2", True)


def test_lock_reuses_build_and_preserves_old_version(tmp_path, lock_fixture):
    directory, definition, corpus, _ = lock_fixture
    artifact_root = tmp_path / "artifacts"
    options = {"directory": directory, "artifact_root": str(artifact_root), "day": date(2026, 12, 8)}
    original = lock_task_set("fixture", (str(corpus),), **options)
    root = artifact_root / selection_module.SELECTION_PREFIX / "fixture"
    original_train = (root / original.version / TRAIN_FILENAME).read_bytes()
    assert original.content_sha256 == content_sha256(StoragePath(str(root / original.version)))
    assert lock_task_set("fixture", (), **{**options, "day": date(2026, 12, 9)}) == original
    assert sorted(path.name for path in root.iterdir()) == [original.version]

    updated = json.loads(definition.read_text())
    updated["family_limits"]["coding"] = 2
    definition.write_text(json.dumps(updated))
    assert any("Run `lock fixture`" in problem for problem in lock_problems(directory))
    changed = lock_task_set("fixture", (), **options)
    assert changed.version != original.version
    assert len(read_tasks(root / changed.version / TRAIN_FILENAME)) == 3
    assert (root / original.version / TRAIN_FILENAME).read_bytes() == original_train
    assert lock_problems(directory) == []

    target = tmp_path / "first-updated"
    admitted_source(target, [source_task("updated"), source_task("other-updated")])
    _write_corpus({"first": str(target)}, [], str(tmp_path / "report.json"), "admitted")
    updated = lock_task_set("fixture", (str(corpus),), **options)
    assert updated.version != changed.version
    assert updated.sources["second"] == changed.sources["second"]
    assert updated.sources["first"].root == str(target)
    training = root / updated.version / TRAIN_FILENAME
    assert {task.id for task in read_tasks(training)} == {"updated", "other-updated", "second-a"}
    definition.write_text(json.dumps({**json.loads(definition.read_text()), "skip": {"second-a": "fixture failure"}}))
    skipped = lock_task_set("fixture", (), **options)
    assert skipped.content_sha256 != updated.content_sha256
    manifest = root / skipped.version / TASK_MANIFEST_FILENAME
    rows = pq.read_table(manifest).to_pylist()
    pq.write_table(pa.Table.from_pylist([{**rows[0], "state": "retired"}, *rows[1:]]), manifest)
    assert content_sha256(StoragePath(str(manifest.parent))) != skipped.content_sha256


def publish_failed_fixture_task(tmp_path, artifacts, baseline):
    baseline_train = artifacts / selection_module.SELECTION_PREFIX / "fixture" / baseline.version / TRAIN_FILENAME
    raw = next(
        raw for raw in pq.read_table(baseline_train)[TASK_SPEC_COLUMN].to_pylist() if json.loads(raw)["id"] == "second-a"
    )
    attempts = tmp_path / "attempts.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "run": "fixture-run",
                    "attempt_id": str(index),
                    "selection": f"fixture@{baseline.version}",
                    "task_id": "second-a",
                    "task_digest": stored_task_digest(raw),
                    "phase": "task_setup",
                    "outcome": Outcome.INFRA_ERROR,
                    "setup_completed": False,
                    "setup_exit_code": 1,
                }
                for index in range(2)
            ],
            schema=ATTEMPT_SCHEMA,
        ),
        attempts,
    )
    return publish_skip_list(f"fixture@{baseline.version}", [StoragePath(str(attempts))], str(artifacts), "fixture")


def write_lock_evaluation(directory: Path, definition: Path, artifacts: Path, task: TaskSpec) -> Path:
    version = "2026.12.08.1"
    panel = artifacts / selection_module.SELECTION_PREFIX / "eval-lite" / version
    panel.mkdir(parents=True)
    (directory / "eval-lite.lock.json").write_text(TaskSetLock(kind="eval_lite", version=version).model_dump_json())
    task_file(panel / FULL_VALIDATION_FILENAME, [task])
    (panel / "summary.json").write_text('{"full_validation_rows": 1}')
    details = json.loads(definition.read_text())
    details["held_out_sets"] = ["eval-lite"]
    definition.write_text(json.dumps(details))
    return panel


def test_lock_pins_evaluation_and_applies_published_skip_list(tmp_path, lock_fixture):
    directory, definition, corpus, first_tasks = lock_fixture
    artifacts = tmp_path / "artifacts"
    selection_root = artifacts / selection_module.SELECTION_PREFIX
    evaluation = write_lock_evaluation(directory, definition, artifacts, first_tasks[0])
    options = {"directory": directory, "artifact_root": str(artifacts), "day": date(2026, 12, 8)}
    baseline = lock_task_set("fixture", (str(corpus),), **options)
    baseline_train = selection_root / "fixture" / baseline.version / TRAIN_FILENAME
    baseline_bytes = baseline_train.read_bytes()
    skip = publish_failed_fixture_task(tmp_path, artifacts, baseline)
    lock = lock_task_set("fixture", (), **options)
    assert lock.version != baseline.version
    assert {task.id for task in read_tasks(baseline_train)} == {first_tasks[1].id, "second-a"}
    assert baseline_train.read_bytes() == baseline_bytes
    assert lock.skip_lists == (skip.name,)
    summary_path = evaluation / "summary.json"
    moved_summary = summary_path.rename(evaluation / "displaced-summary.json")
    assert lock_task_set("fixture", (), **options) == lock
    moved_summary.rename(summary_path)
    root = selection_root / "fixture" / lock.version
    assert {task.id for task in read_tasks(root / TRAIN_FILENAME)} == {first_tasks[1].id}
    summary = json.loads((root / "summary.json").read_text())
    assert summary["training_family_counts"] == {"coding": 1, "math": 0}
    pinned = summary["recipe"]["exclusions"][0]
    assert pinned["uri"] == str(evaluation / FULL_VALIDATION_FILENAME)
    assert pinned["version"] == "2026.12.08.1"
    (directory / "eval-lite.lock.json").write_text('{"kind": "eval_lite", "version": "2026.12.08.2"}')
    assert any("different version of eval-lite" in problem for problem in lock_problems(directory))
    updated_eval = evaluation.with_name("2026.12.08.2")
    updated_eval.mkdir()
    task_file(updated_eval / FULL_VALIDATION_FILENAME, [first_tasks[1]])
    (updated_eval / "summary.json").write_text('{"full_validation_rows": 1}')
    successor = lock_task_set("fixture", (), **options)
    assert successor.version != lock.version
    training = selection_root / "fixture" / successor.version / TRAIN_FILENAME
    assert {task.id for task in read_tasks(training)} == {first_tasks[0].id}


def test_lock_adopts_existing_selection_and_reports_recipe_differences(tmp_path, lock_fixture, monkeypatch):
    directory, definition, corpus, first_tasks = lock_fixture
    artifact_root = tmp_path / "artifacts"
    evaluation = write_lock_evaluation(directory, definition, artifact_root, first_tasks[0])
    original = json.loads(definition.read_text())
    options = {"directory": directory, "artifact_root": str(artifact_root), "day": date(2026, 12, 8)}
    baseline = lock_task_set("fixture", (str(corpus),), **options)
    skip = publish_failed_fixture_task(tmp_path, artifact_root, baseline)
    lock = lock_task_set("fixture", (), **options)
    lock_file = directory / "fixture.lock.json"
    lock_file.unlink()
    monkeypatch.setattr(lock_command, "TASK_SETS_DIRECTORY", directory)
    monkeypatch.setattr(lock_command, "CANONICAL_ARTIFACT_ROOT", str(artifact_root))
    monkeypatch.setattr(lock_command, "configure_coreweave_s3", lambda: None)

    root = artifact_root / selection_module.SELECTION_PREFIX / "fixture"
    training = root / lock.version / TRAIN_FILENAME
    before = training.read_bytes()
    runner = CliRunner()
    command = ["fixture", "--adopt", lock.version]
    adopted = runner.invoke(lock_command.main, command)
    assert adopted.exit_code == 0, (adopted.output, adopted.exception)
    adopted_lock = read_lock("fixture", directory=directory)
    assert adopted_lock.version == lock.version
    assert adopted_lock.held_out == {"eval-lite": evaluation.name}
    assert adopted_lock.skip_lists == (skip.name,)
    assert adopted_lock.rows == {"train": 1, "skipped": 1}
    assert lock_task_set("fixture", (), **{**options, "day": date(2026, 12, 9)}) == adopted_lock
    assert sorted(path.name for path in root.iterdir()) == sorted((baseline.version, lock.version))
    assert adopted_lock.sources.keys() == {"first", "second"}
    for name, pin in adopted_lock.sources.items():
        source = tmp_path / name
        assert pin.root == str(source)
        assert pin.source_key == canonical_sha256(json.loads((source / "manifest.json").read_text()))
    assert training.read_bytes() == before

    saved = lock_file.read_bytes()
    updated = {**original, "family_limits": {**original["family_limits"], "coding": 2}}
    definition.write_text(json.dumps(updated))
    mismatched = runner.invoke(lock_command.main, command)
    assert mismatched.exit_code == 1
    assert "family_limits" in str(mismatched.exception) and "stored" in str(mismatched.exception)
    assert lock_file.read_bytes() == saved

    definition.write_text(json.dumps(original))
    summary_path = root / lock.version / "summary.json"
    original_summary = summary_path.read_bytes()
    summary = json.loads(original_summary)
    other_root = tmp_path / "other-root" / selection_module.SELECTION_PREFIX
    summary["recipe"]["exclusions"][0]["uri"] = str(
        other_root / "eval-lite" / evaluation.name / FULL_VALIDATION_FILENAME
    )
    summary_path.write_text(json.dumps(summary))
    wrong_root = runner.invoke(lock_command.main, command)
    assert wrong_root.exit_code == 1 and "lacks exclusions for" in str(wrong_root.exception)
    assert lock_file.read_bytes() == saved
    summary_path.write_bytes(original_summary)

    other_version = "2026.12.08.42"
    blocked = runner.invoke(lock_command.main, ["fixture", "--adopt", other_version])
    assert "cannot replace a different locked version" in str(blocked.exception)
    lock_file.unlink()
    clone = root / other_version
    shutil.copytree(root / lock.version, clone)
    wrong_version = runner.invoke(lock_command.main, ["fixture", "--adopt", other_version])
    assert f"Stored recipe does not describe fixture@{other_version}" in str(wrong_version.exception)
    assert not lock_file.exists()

    training.unlink()
    missing_file = runner.invoke(lock_command.main, command)
    assert isinstance(missing_file.exception, FileNotFoundError)
    assert TRAIN_FILENAME in str(missing_file.exception)
    assert not lock_file.exists()
    derived = runner.invoke(lock_command.main, ["fixture-pi-native", "--adopt", lock.version])
    assert "Invalid task set name: fixture-pi-native" in str(derived.exception)


def test_lock_adopts_a_selection_published_before_releases_were_keyed_by_id(tmp_path):
    release = released_training(tmp_path / "release.parquet", source_task("released"))
    settings = released_recipe(release, source_limits={release.source_id: 1})
    directory = tmp_path / "definitions"
    directory.mkdir()
    definition = directory / f"{settings.name}.json"
    document = settings.model_dump(mode="json", exclude={"name", "version"})
    definition.write_text(json.dumps({**document, "kind": "selection"}))
    options = {"directory": directory, "artifact_root": str(tmp_path / "artifacts"), "day": date(2026, 12, 8)}
    published = lock_task_set(settings.name, (), **options)
    summary_path = tmp_path / "artifacts" / selection_module.SELECTION_PREFIX / settings.name / published.version
    summary = json.loads((summary_path / SUMMARY_FILENAME).read_text())
    for row in summary["recipe"]["released"]:
        del row["source_id"]
    summary["recipe"]["source_limits"] = {release.uri: 1}
    (summary_path / SUMMARY_FILENAME).write_text(json.dumps(summary))
    (directory / f"{settings.name}.lock.json").unlink()
    assert lock_task_set(settings.name, (), adopt=published.version, **options) == published


def test_lock_refuses_existing_output_with_different_build(tmp_path, lock_fixture):
    directory, _, corpus, _ = lock_fixture
    artifacts = tmp_path / "artifacts"
    options = {"directory": directory, "artifact_root": str(artifacts), "day": date(2026, 12, 8)}
    lock = lock_task_set("fixture", (str(corpus),), **options)
    (directory / "fixture.lock.json").unlink()
    record = artifacts / selection_module.SELECTION_PREFIX / "fixture" / lock.version / RECORD_FILENAME
    document = json.loads(record.read_text())
    document["fingerprint"] = "00000000"
    record.write_text(json.dumps(document))
    with pytest.raises(FingerprintMismatchError, match="pinned to expected_fingerprint"):
        lock_task_set("fixture", (str(corpus),), **options)
    assert not (directory / "fixture.lock.json").exists()


def test_lock_problems_checks_missing_and_invalid_locks(lock_fixture):
    assert lock_problems(TASK_SETS_DIRECTORY) == []
    directory, definition, _, _ = lock_fixture
    assert lock_problems(directory) == ["fixture: fixture has no lock in experiments/post_training/task_sets"]
    lock = directory / "fixture.lock.json"
    lock.write_text('{"kind": "selection", "version": "2026.12.08.1"}')
    assert lock_problems(directory) == ["fixture: fixture definition differs from its lock. Run `lock fixture`."]
    definition.write_text('{"kind": "selection"}')
    digest = canonical_sha256({"kind": "selection"})
    locked = TaskSetLock(kind="harbor_cohort", version="2026.12.08.1", definition_sha256=digest)
    lock.write_text(locked.model_dump_json())
    assert lock_problems(directory) == ["fixture lock has kind harbor_cohort"]
    lock.write_text(locked.model_copy(update={"kind": "selection"}).model_dump_json())
    problems = lock_problems(directory)
    assert "fixture lock has no content hash. Run `lock fixture --adopt 2026.12.08.1`." in problems
    assert any("family_limits" in problem for problem in problems)
    definition.unlink()
    assert lock_problems(directory) == ["fixture: fixture definition differs from its lock. Run `lock fixture`."]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing_pin", "source first has no pin"),
        ("changed_pin", "source first changed since it was pinned"),
        ("held_out", "eval-lite has no lock"),
        ("training", "held-out set snowball-2k has kind selection"),
        ("unknown_skip", "skip names ids that no source holds: ['absent-task']"),
        ("duplicate", "source first is in two corpora"),
        ("manifest", "skip list 2026.12.08.1 has no manifest.json"),
        ("population", "requires an admitted corpus"),
        ("eval_population", "requires a converted corpus"),
    ],
)
def test_lock_cli_refuses_invalid_inputs(tmp_path, lock_fixture, monkeypatch, fault, message):
    directory, definition, corpus, _ = lock_fixture
    if fault == "eval_population":
        settings = eval_lite_recipe(tmp_path)
        corpus.write_text(json.dumps({**json.loads(corpus.read_text()), "population": "admitted"}))
        with pytest.raises(PanelRefused, match=message):
            publish_eval_lite(settings, tmp_path)
        return
    monkeypatch.setattr(lock_command, "TASK_SETS_DIRECTORY", directory)
    monkeypatch.setattr(lock_command, "CANONICAL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setattr(lock_command, "configure_coreweave_s3", lambda: None)
    args = ["fixture", "--corpus", str(corpus)]
    if fault == "missing_pin":
        args = ["fixture"]
    elif fault == "changed_pin":
        (tmp_path / "first" / "manifest.json").write_text("{}")
    elif fault == "held_out":
        definition.write_text(json.dumps({**json.loads(definition.read_text()), "held_out_sets": ["eval-lite"]}))
    elif fault == "training":
        lock_name = "snowball-2k.lock.json"
        (directory / lock_name).write_text('{"kind": "selection", "version": "2026.12.09"}')
        definition.write_text(json.dumps({**json.loads(definition.read_text()), "held_out_sets": ["snowball-2k"]}))
    elif fault == "unknown_skip":
        definition.write_text(json.dumps({**json.loads(definition.read_text()), "skip": {"absent-task": "broken"}}))
    elif fault == "duplicate":
        args.extend(["--corpus", str(corpus)])
    elif fault == "manifest":
        (tmp_path / SKIP_PREFIX / "fixture" / "2026.12.08.1").mkdir(parents=True)
    else:
        corpus.write_text(json.dumps({**json.loads(corpus.read_text()), "population": "converted"}))
    result = CliRunner().invoke(lock_command.main, args)
    assert isinstance(result.exception, ValueError)
    assert message in str(result.exception)
    assert not (directory / "fixture.lock.json").exists()
    assert not list((tmp_path / selection_module.SELECTION_PREFIX / "fixture").glob("*/*.parquet"))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("digest", "SHA-256 mismatch"),
        ("count", "row count changed"),
        ("schema", "Unsupported TaskSpec schema"),
        ("tag", "contradicts the source"),
        ("harness", "does not admit harness graders"),
        ("harness-without-tag", "harness grader requires the harbor tag"),
    ],
)
def test_selection_refuses_invalid_released_tasks(tmp_path, fault, message):
    task = source_task("agent-task")
    if fault == "schema":
        task = task.model_copy(update={"schema_version": "0.27"})
    if fault == "tag":
        task = task.model_copy(update={"tags": ("agentic",)})
    if fault in ("harness", "harness-without-tag"):
        task = harness_task(("harbor",) if fault == "harness" else ())
    release = released_training(tmp_path / "release.parquet", task)
    update = {"digest": {"sha256": ZERO_SHA256}, "count": {"rows": 2}, "tag": {"agentic": False}}
    release = release.model_copy(update=update.get(fault, {}))
    settings = released_recipe(
        release,
        admitted_graders=LOCAL_GRADERS | {GraderKind.HARNESS} if fault == "harness-without-tag" else LOCAL_GRADERS,
    )
    step = task_selection_step({}, settings)
    with pytest.raises(RuntimeError) as error:
        run(step)
    assert message in error_chain(error.value)
    assert not (Path(step.path()) / TRAIN_FILENAME).exists()


def test_selection_reads_lowered_releases(tmp_path):
    tasks = tuple(source_task(f"lowered-{index}") for index in range(3))
    release = lowered_release(tmp_path / "lowered.parquet", *tasks)
    step = task_selection_step({}, released_recipe(release, family_limits={"agentic": 1}))
    root = Path(run(step)[0].path)
    selected = read_tasks(root / TRAIN_FILENAME)
    assert len(selected) == 1
    assert selected[0].id.startswith("lowered-")
    assert "agentic" in selected[0].tags


@pytest.mark.parametrize(
    ("environment", "kind"),
    [
        ({"packages_lock": "numpy==2.3.5\n"}, "package"),
        ({"docker_image": "python@sha256:" + "a" * 64}, "image"),
        ({"command_semantics": CommandSemantics.SHELL_SIMULATOR}, "package"),
    ],
)
def test_agent_machine_grader_takes_its_kind_from_the_task_environment(tmp_path, environment, kind):
    task = source_task("agent-machine").model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                **{"command_semantics": CommandSemantics.LINUX_PROCESS, **environment}
            ),
            "grader": ScriptGrader(
                argv=("python", "/tests/grade.py"), env={"MODE": "fixture"}, placement=AgentMachine()
            ),
        }
    )
    release = lowered_release(tmp_path / "lowered.parquet", task)
    settings = released_recipe(release, family_limits={"agentic": 1})
    if kind == "image":
        with pytest.raises(RuntimeError) as error:
            run(task_selection_step({}, settings))
        assert "does not admit image graders" in error_chain(error.value)
        settings = settings.model_copy(
            update={"admitted_graders": LOCAL_GRADERS | {GraderKind.IMAGE}, "version": "2026.11.19.2"}
        )
    output = Path(run(task_selection_step({}, settings))[0].path)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["grader_kind_counts"]["train"][kind] == 1


@pytest.mark.parametrize(
    "environment",
    [EnvironmentRequirements(), EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS)],
)
def test_agent_machine_grader_rejects_a_task_environment_without_a_machine_source(tmp_path, environment):
    task = source_task("agent-machine").model_copy(
        update={
            "environment_requirements": environment,
            "grader": ScriptGrader(argv=("python", "/tests/grade.py"), placement=AgentMachine()),
        }
    )
    release = lowered_release(tmp_path / "lowered.parquet", task)
    with pytest.raises(RuntimeError) as error:
        run(task_selection_step({}, released_recipe(release, family_limits={"agentic": 1})))
    assert "Task has no runnable grader" in error_chain(error.value)


def test_selection_all_eligible_retains_pool_after_alias_exclusions_and_cross_family_dedup(tmp_path):
    excluded = source_task("excluded")
    shared = source_task("shared")
    settings = recipe(tmp_path).model_copy(
        update={
            "sources": {"fixture:first": "calibforge", "fixture:second": "terminal_pivot"},
            "family_limits": {"calibforge": None, "terminal_pivot": None},
            "heldout": (),
            "exclusions": (task_file(tmp_path / "excluded.parquet", [excluded]),),
        }
    )
    curated = {
        "fixture:first": admitted_source(
            tmp_path / "first",
            [source_task("a"), shared, excluded, excluded.model_copy(update={"id": "excluded-alias"})],
        ),
        "fixture:second": admitted_source(
            tmp_path / "second", [source_task("b"), shared.model_copy(update={"id": "shared-alias"})]
        ),
    }
    output = Path(run(task_selection_step(curated, settings))[0].path)
    assert {task.id for task in read_tasks(output / TRAIN_FILENAME)} == {"a", "b", "shared"}
    summary = json.loads((output / SUMMARY_FILENAME).read_text())
    assert summary["training_rows"] == 3
    assert summary["training_family_counts"] == {"calibforge": 2, "terminal_pivot": 1}
    assert summary["source_counts"]["fixture:first"]["excluded"] == 2
    assert summary["source_counts"]["fixture:second"]["duplicate"] == 1


def test_grader_admission_preserves_published_selection_fingerprints():
    def historical_fields(name, version):
        definition = json.loads((TASK_SETS_DIRECTORY / f"{name}.json").read_text())
        del definition["kind"]
        definition.pop("held_out_sets", None)
        return dict(definition, name=name, version=version)

    evaluation_root = "s3://marin-us-east-02a/marin/rl-data/task-selection/eval-lite"
    training = SelectionRecipe.model_validate(historical_fields("snowball-100k", "2026.11.19.1"))
    evaluation = EvalLiteRecipe.model_validate(
        dict(
            historical_fields("eval-lite", "2026.11.17.1"),
            parent=SelectionParent(name="eval-lite", version="2026.11.11.1", root=f"{evaluation_root}/2026.11.11.1"),
        )
    )

    def curated(sources):
        return {
            canonical_source_id(name): ArtifactStep.adopt(
                f"inputs/source-{index}", "2026.11.19.1", f"/fixtures/corpus/source-{index}"
            )
            for index, name in enumerate(sorted(set(sources)))
        }

    training_sources = curated(training.sources)
    assert "released" not in training.model_dump(mode="json")
    # The recipe's historical source keys resolve through the alias table before the step
    # fingerprints them, so the pinned shape is the canonicalized recipe's.
    assert task_selection_step(training_sources, training).fingerprint() == "8df74822"
    explicit = training.model_copy(update={"admitted_graders": LOCAL_GRADERS | {GraderKind.IMAGE}})
    assert task_selection_step(training_sources, explicit).fingerprint() != "7fb51836"
    evaluation_sources = curated(part.source_id for part in evaluation.sources)
    assert eval_lite_step(evaluation_sources, evaluation).fingerprint() == "4fd3f893"


@pytest.mark.parametrize("shared_id", ["shared-unsampled", "shared-alias"])
def test_source_quotas_can_select_an_earlier_sources_unsampled_duplicate(tmp_path, shared_id):
    settings = recipe(tmp_path).model_copy(
        update={"family_limits": {"calendar": 3}, "source_limits": {"fixture:first": 1, "fixture:second": 2}}
    )
    selected = source_task("first-selected")
    shared = source_task("shared-unsampled")
    second = source_task("second-only")
    curated = {
        "fixture:first": admitted_source(tmp_path / "first", [selected, shared]),
        "fixture:second": admitted_source(
            tmp_path / "second",
            [
                selected.model_copy(update={"id": "selected-alias"}),
                shared.model_copy(update={"id": shared_id}),
                second,
                second.model_copy(update={"id": "second-copy"}),
            ],
        ),
    }
    output = run(task_selection_step(curated, settings))[0]
    tasks = read_tasks(Path(output.path) / TRAIN_FILENAME)
    assert {task.id for task in tasks} == {"first-selected", shared_id, "second-only"}


def test_source_shortfall_cannot_be_filled_from_another_source(tmp_path):
    settings = recipe(tmp_path).model_copy(
        update={"family_limits": {"calendar": 3}, "source_limits": {"fixture:first": 1, "fixture:second": 2}}
    )
    curated = {
        "fixture:first": admitted_source(tmp_path / "first", [source_task(f"first-{i}") for i in range(5)]),
        "fixture:second": admitted_source(tmp_path / "second", [source_task("second-only")]),
    }
    selection = task_selection_step(curated, settings)
    with pytest.raises(RuntimeError):
        run(selection)
    assert not (Path(selection.path()) / TRAIN_FILENAME).exists()


@pytest.mark.parametrize(
    "failure,cause",
    [
        ("evaluation-source", "not a training population"),
        ("development-image", "Development panel requires local graders"),
        ("training-image", "Training selection does not admit image graders"),
        ("training-judge", "Training selection does not admit remote_judge graders"),
    ],
)
def test_selection_does_not_publish_for_invalid_source_or_grader(tmp_path, failure, cause):
    settings = recipe(tmp_path).model_copy(update={"sources": {"fixture:first": "calendar"}})
    training = [source_task("training-a"), source_task("training-b")]
    if failure.startswith("development-"):
        heldout = [validation_task(row, {}) for row in heldout_rows()]
        heldout[0] = heldout[0].model_copy(update={"grader": source_task("image", image=True).grader})
        settings = settings.model_copy(update={"heldout": (task_file(tmp_path / "development.parquet", heldout),)})
    elif failure.startswith("training-"):
        grader = (
            source_task("image", image=True).grader
            if failure == "training-image"
            else verifyit_package(JudgeSpec(references=("target",))).grader
        )
        training[0] = training[0].model_copy(update={"grader": grader})
    source = admitted_source(tmp_path / "source", training, "eval" if failure == "evaluation-source" else "train")
    step = task_selection_step({"fixture:first": source}, settings)
    with pytest.raises(RuntimeError) as error:
        run(step)
    assert cause in error_chain(error.value)
    output = Path(step.path(str(tmp_path / "artifacts")))
    assert not (output / TRAIN_FILENAME).exists()
    assert not (output / "summary.json").exists()


def test_full_campaign_corpus_can_lock_and_reselect(tmp_path, monkeypatch):
    declared = next(source for source in skyrl_math.sources() if source.name == "math500")
    assert declared.config is not None
    source = replace(
        declared, config=replace(declared.config, rubric=None, controls=None, intended_use=IntendedUse.TRAIN)
    )
    monkeypatch.setattr("experiments.post_training.task_curation.driver.runnable_sources", lambda: {source.name: source})
    staged = tmp_path / "input"
    staged.mkdir()
    input_file = staged / "test.jsonl"
    input_file.write_text('{"problem": "Two plus two?", "answer": "4"}\n{"problem": "Two plus three?", "answer": "5"}\n')
    excluded = source_task("independent-exclusion").model_copy(
        update={"context": chat(("system", "Historical wrapper"), ("user", "  Two plus\n two? "))}
    )
    settings = recipe(tmp_path).model_copy(
        update={
            "sources": {source.info.id: "math"},
            "family_limits": {"math": 1},
            "exclusions": (task_file(tmp_path / "exclude.parquet", [excluded]),),
        }
    )
    definitions = tmp_path / "definitions"
    definitions.mkdir()
    selection_file = definitions / f"{settings.name}.json"
    selection_file.write_text(
        json.dumps({"kind": "selection", **settings.model_dump(mode="json", exclude={"name", "version"})})
    )
    cache = tmp_path / "cache"
    options = [
        "--mode",
        "full",
        "--skip-assessment",
        "--cache-dir",
        str(cache),
        "--source",
        source.name,
        "--input-root",
        str(staged),
        "--max-workers",
        "1",
        "--normalized-shards",
        "1",
    ]
    runner = CliRunner()
    planned = runner.invoke(main, options)
    assert planned.exit_code == 0, planned.output
    assert not (cache / selection_module.SELECTION_PREFIX).exists()
    executed = runner.invoke(main, [*options, "--run"])
    assert executed.exit_code == 0, executed.output
    corpus = str(cache / "campaigns/corpus.json")
    options = {"directory": definitions, "artifact_root": str(cache)}
    lock = lock_task_set(settings.name, (corpus,), day=date(2026, 12, 8), **options)
    output = cache / selection_module.SELECTION_PREFIX / settings.name / lock.version
    tasks = read_tasks(output / TRAIN_FILENAME)
    assert len(tasks) == 1
    assert tasks[0].context.events[-1].content == "Two plus three?"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["source_counts"][source.info.id]["excluded"] == 1
    heldout_ids = {json.loads(row["lowered_task_spec"])["task"]["id"] for row in heldout_rows()}
    assert {task.id for task in read_tasks(output / FULL_VALIDATION_FILENAME)} == heldout_ids
    input_file.unlink()
    successor = lock_task_set(settings.name, (), day=date(2026, 12, 9), **options)
    assert successor == lock

    preset = SNOWBALL.by_name["train-long-agentic"]
    selection_root = cache / selection_module.SELECTION_PREFIX
    default_root = selection_root.joinpath(*preset.tasks.split("@"))
    default_root.mkdir(parents=True)
    (default_root / "summary.json").write_text(json.dumps({"recipe": {"heldout": summary["recipe"]["heldout"]}}))
    assert preset.held_out_tasks is not None
    release_root = selection_root.joinpath(*preset.held_out_tasks.split("@"))
    release_root.mkdir(parents=True)
    panel = task_file(release_root / FULL_VALIDATION_FILENAME, [excluded])
    (release_root / "summary.json").write_text(json.dumps({"full_validation_rows": panel.rows}))
    old_exclusion = settings.exclusions[0].model_copy(
        update={"uri": str(release_root.parent / "2026.11.17.1" / FULL_VALIDATION_FILENAME), "version": "2026.11.17.1"}
    )
    for allow_overlap in (False, True):
        name = "overlap" if allow_overlap else "held-out"
        candidate = settings.model_copy(
            update={
                "heldout": (),
                "exclusions": (old_exclusion,),
                "family_limits": {"math": 2 if allow_overlap else 1},
            }
        )
        (definitions / f"{name}.json").write_text(
            json.dumps({"kind": "selection", **candidate.model_dump(mode="json", exclude={"name", "version"})})
        )
        monkeypatch.setattr(lock_command, "TASK_SETS_DIRECTORY", definitions)
        monkeypatch.setattr(lock_command, "CANONICAL_ARTIFACT_ROOT", str(cache))
        lock_args = [name, "--corpus", corpus, "--for-preset", "snowball/train-long-agentic"]
        if allow_overlap:
            lock_args.append("--allow-train-on-test")
        rebuilt = runner.invoke(lock_command.main, lock_args)
        assert rebuilt.exit_code == 0, rebuilt.output
        preset_lock = read_lock(name, definitions)
        output = selection_root / name / preset_lock.version
        assert preset_lock.development_holdout == preset.tasks
        prompts = {task.context.events[-1].content for task in read_tasks(output / TRAIN_FILENAME)}
        assert prompts == ({"Two plus two?", "Two plus three?"} if allow_overlap else {"Two plus three?"})
        built_recipe = json.loads((output / "summary.json").read_text())["recipe"]
        assert built_recipe["heldout"] == summary["recipe"]["heldout"]
        if allow_overlap:
            assert preset_lock.allowed_eval_overlap == built_recipe["allowed_eval_overlap"] == preset.held_out_tasks
            assert built_recipe["exclusions"] == []
        else:
            assert "allowed_eval_overlap" not in built_recipe
            assert preset_lock.held_out == {release_root.parent.name: release_root.name}
            assert [(row["uri"], row["version"]) for row in built_recipe["exclusions"]] == [
                (panel.uri, release_root.name)
            ]


NEMO_FIXTURE = Path(__file__).parents[4] / "lib/taskcompendium/tests/fixtures/nemo/predicted-action.json"
TOOL_CALLS = "agents/normalize/part-00000.parquet"


class PanelRefused(Exception):
    pass


def chat(*turns: tuple[str, str]) -> ConversationInput:
    return ConversationInput(events=tuple(TextMessage(role=role, content=content) for role, content in turns))


def task_file(
    path: Path, tasks: list[TaskSpec], task_json: Callable[[TaskSpec], str] = TaskSpec.model_dump_json
) -> HeldoutSource:
    pq.write_table(pa.Table.from_pylist([{TASK_SPEC_COLUMN: task_json(task)} for task in tasks]), path)
    return HeldoutSource(uri=str(path), version="2026.11.04", rows=len(tasks), format="task_spec")


def nemo_row(request: str) -> dict:
    data = json.loads(NEMO_FIXTURE.read_text())
    data["responses_create_params"]["input"][-1]["content"] = request
    return data


def write_corpus(tmp_path: Path) -> None:
    roots = {"Evalchemy:questions": tmp_path / "general", "NeMo:predicted-action": tmp_path / "agents"}
    sources = [
        {
            "source_id": source,
            "root": str(root),
            "source_key": canonical_sha256(json.loads((root / "manifest.json").read_text())),
        }
        for source, root in roots.items()
    ]
    (tmp_path / "corpus.json").write_text(json.dumps({"population": "converted", "inventory": [], "sources": sources}))


def tool_calls(tmp_path: Path) -> list[TaskSpec]:
    rows = pq.read_table(tmp_path / TOOL_CALLS).to_pylist()
    return [TaskSpec.model_validate_json(row["task_json"]) for row in rows if row["task_json"] is not None]


def edit_tool_call(tmp_path: Path, edit: Callable[[TaskSpec], TaskSpec]) -> None:
    """Replace agent-1, which every fixture panel selects."""
    rows = pq.read_table(tmp_path / TOOL_CALLS).to_pylist()
    rows[1] = {"task_json": edit(TaskSpec.model_validate_json(rows[1]["task_json"])).model_dump_json()}
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / TOOL_CALLS)


def eval_lite_recipe(tmp_path: Path, benchmark: str = "mmlu") -> EvalLiteRecipe:
    """Six Evalchemy questions and NeMo agent rows, with two training files and a development panel."""
    mmlu = benchmark == "mmlu"
    name = "evalchemy-mmlu-pro" if mmlu else "evalchemy-mbppplus"
    dataset = next(
        source.config
        for source in (*reasoning_sources(), *code_sources())
        if source.name == name and source.config is not None
    )
    question = {
        "options": ["1", "2"],
        "answer": "B",
        "category": "math",
        "cot_content": "A: Let's think step by step. The answer is (B).",
    }
    questions = [
        (
            {**question, "question": f"Panel question {i}"}
            if mmlu
            else {
                "prompt": f"Write function number_{i} that returns {i}.",
                "test_list": [f"assert number_{i}() == {i}"],
                "test": f"assert number_{i}() == {i}\nassert isinstance(number_{i}(), int)",
                "code": f"def number_{i}():\n    # EXAMPLE_SENTINEL_{i}\n    return {i}",
            }
        )
        for i in range(6)
    ]
    files = {tmp_path / "questions" / dataset.recipe.files[0]: questions}
    if mmlu:
        examples = [{**question, "question": f"EXAMPLE_SENTINEL_{i}"} for i in range(6)]
        files[tmp_path / "examples" / dataset.recipe.inputs["fewshot"].files[0]] = examples
    for path, records in files.items():
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(records), path)
    corpus, client = tmp_path / "general", LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(
                source_recipe(
                    dataset.recipe,
                    {"fewshot": str(tmp_path / "examples")} if mmlu else {},
                    EnvironmentRequirements(
                        command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="tomli-w==1.2.0\n"
                    ),
                ),
                dataset.protocol,
                dataset.item_builder,
                context,
                str(tmp_path / "questions"),
                str(corpus),
            )
    finally:
        client.shutdown()
    agents = tmp_path / "agents"
    (agents / "normalize").mkdir(parents=True)
    (agents / "manifest.json").write_text(json.dumps({"intended_use": "eval"}))
    tool_call = tool_call_sources()[0].config
    tasks = [
        converted_task(tool_call, nemo_row(f"Native tool request {i}")).model_copy(update={"id": f"agent-{i}"})
        for i in range(4)
    ]
    tasks.append(tasks[2].model_copy(update={"id": "agent-2-copy"}))
    cases = list(evaluation_cases(str(corpus)))
    if mmlu:
        task, alias = cases[1].task, {"id": "cross-part-alias", "context": cases[1].item.operation.variants[0].context}
        tasks.append(task.model_copy(update={**alias, "tags": (*task.tags, "tool-call-proxy")}))
    rows = [*({"task_json": task.model_dump_json()} for task in tasks), {"task_json": None}]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / TOOL_CALLS)
    write_corpus(tmp_path)
    excluded = {
        "training": {"id": cases[0].task.id, "context": chat(("system", "Complete the training action."))},
        "training-second": {
            "context": chat(("system", "Historical request wrapper"), ("user", "  Native\n tool  request\t0  "))
        },
        "development": {"context": chat(("system", "Complete the development action."))},
    }
    exclusions = {
        key: task_file(tmp_path / f"{key}.parquet", [source_task(key).model_copy(update=update)])
        for key, update in excluded.items()
    }
    family = "general" if mmlu else "competitive_coding"
    return EvalLiteRecipe(
        name="eval-lite",
        version="2026.11.04",
        seed=20261104,
        sources=(
            {
                "source_id": "Evalchemy:questions",
                "rows": 6,
                "format": "evaluation",
                "family": family,
                "aaii_category": "general" if mmlu else "coding",
                "license": "fixture-general",
                "count": 5,
            },
            {
                "source_id": "NeMo:predicted-action",
                "rows": len(tasks),
                "format": "normalized",
                "family": "agents",
                "aaii_category": "agents",
                "license": "fixture-agents",
                "count": 3,
            },
        ),
        fast_counts={family: 3, "agents": 1},
        training=(exclusions["training"], exclusions["training-second"]),
        development=exclusions["development"],
    )


def publish_eval_lite(settings: EvalLiteRecipe, tmp_path: Path) -> Path:
    """Build the checked-in recipe shape and return the published panel."""
    directory = tmp_path / "definitions"
    directory.mkdir(exist_ok=True)
    definition = directory / f"{settings.name}.json"
    document = settings.model_dump(mode="json", exclude={"name", "version", "parent"})
    definition.write_text(json.dumps({**document, "kind": "eval_lite"}))
    artifact_root = tmp_path / "artifacts"
    output = artifact_root / selection_module.SELECTION_PREFIX / settings.name
    before = {path.parent for path in output.glob(f"*/{FULL_VALIDATION_FILENAME}")}
    try:
        lock = lock_task_set(
            settings.name,
            (str(tmp_path / "corpus.json"),) if settings.sources else (),
            directory=directory,
            artifact_root=str(artifact_root),
            day=date.fromisoformat(settings.version[:10].replace(".", "-")),
        )
    except (ValueError, RuntimeError) as error:
        assert {path.parent for path in output.glob(f"*/{FULL_VALIDATION_FILENAME}")} == before
        raise PanelRefused(error_chain(error)) from error
    return output / lock.version


def test_eval_lite_lock_reuses_inputs_and_adopts_only_parent_panels(tmp_path):
    settings = eval_lite_recipe(tmp_path)
    publish_eval_lite(settings, tmp_path)
    artifact_root, directory = tmp_path / "artifacts", tmp_path / "definitions"
    initial = read_lock(settings.name, directory=directory)
    options = {"directory": directory, "artifact_root": str(artifact_root), "day": date(2026, 11, 5)}
    assert lock_task_set(settings.name, (), **options) == initial
    with pytest.raises(ValueError, match="Rebuild it with --corpus"):
        lock_task_set(settings.name, (), adopt=initial.version, **options)

    panel = publish_eval_lite(settings.model_copy(update={"sources": ()}), tmp_path)
    parent_only = read_lock(settings.name, directory=directory)
    assert parent_only.rows == {
        "full_validation": pq.ParquetFile(panel / FULL_VALIDATION_FILENAME).metadata.num_rows,
        "validation": pq.ParquetFile(panel / VALIDATION_FILENAME).metadata.num_rows,
    }
    path = panel / VALIDATION_FILENAME
    validation = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError, match=r"validation\.parquet"):
        lock_task_set(settings.name, (), adopt=parent_only.version, **options)
    path.write_bytes(validation)

    (directory / f"{settings.name}.lock.json").unlink()
    adopted = lock_task_set(settings.name, (), adopt=parent_only.version, **options)
    assert adopted == parent_only
    assert lock_task_set(settings.name, (), **options) == adopted


def measured_eval_lite_recipe(
    settings: EvalLiteRecipe, tmp_path: Path, tasks: list[TaskSpec], **last: Any
) -> EvalLiteRecipe:
    """Eight-answer rates for ``tasks``, with ``last`` overriding the final row, written in reverse order."""
    rows = [
        {
            "task_id": task.id,
            "task_digest": canonical_sha256(task.model_dump(mode="json")),
            "model_revision": "fixture-model",
            "attempted": PASS_RATE_ATTEMPTS,
            "samples": PASS_RATE_ATTEMPTS,
            "passed": index + 1,
            "mean_score": (index + 1) / PASS_RATE_ATTEMPTS,
        }
        for index, task in enumerate(tasks)
    ]
    rows[-1].update(last)
    path = tmp_path / "pass-rates.parquet"
    pq.write_table(pa.Table.from_pylist(rows[::-1]), path)
    return EvalLiteRecipe.model_validate(
        {
            **settings.model_dump(),
            "version": "2026.11.04.1",
            "pass_rates": {
                "uri": str(path),
                "version": "2026.11.04",
                "rows": len(rows),
                "model_revision": "fixture-model",
            },
        }
    )


@pytest.mark.parametrize("benchmark", ["mmlu", "mbpp"])
def test_eval_lite_publication_preserves_untouched_strata_and_joins_initializer_evidence(tmp_path, benchmark):
    settings = eval_lite_recipe(tmp_path, benchmark)
    questions = settings.sources[0]
    originals = {case.task.id: case.task for case in evaluation_cases(str(tmp_path / "general"))}
    provisional = publish_eval_lite(settings, tmp_path)
    full, fast = read_tasks(provisional / FULL_VALIDATION_FILENAME), read_tasks(provisional / VALIDATION_FILENAME)
    agents = {task.id: task for task in tool_calls(tmp_path)}
    for task in full:
        if task.id in agents:
            assert task == agents[task.id]
            continue
        original = originals[task.id]
        assert task.model_dump(exclude={"context"}) == original.model_dump(exclude={"context"})
        assert len(task.context.events) == 1 and task.context.events[0].role == "user"
        prompt = task.context.events[0].content
        assert "EXAMPLE_SENTINEL" not in prompt
        if benchmark == "mmlu":
            target = original.context.events[-1].content.rsplit("Question:\n", 1)[1]
            assert "Question:\n" + target in prompt
        else:
            evidence = source_evidence(original)
            assert evidence["prompt"] in prompt
            assert all(public_test in prompt for public_test in evidence["test_list"])
            assert "isinstance" not in prompt
    panel = read_selection_manifest(str(provisional))
    assert panel is not None
    annotations = panel.tasks
    assert list(annotations) == [task.id for task in full]
    for filename in (FULL_VALIDATION_FILENAME, VALIDATION_FILENAME):
        for row in pq.read_table(provisional / filename).to_pylist():
            assert row["agentic"] == (json.loads(row["task_spec"])["id"] in agents)
    for task in full:
        row = annotations[task.id]
        agent = task.id in agents
        assert (row.family, row.aai_category, row.grader_kind, row.source, row.raw_source, row.license) == (
            "agents" if agent else questions.family,
            "agents" if agent else questions.aaii_category,
            "in_process" if agent else "package",
            "Nemotron:predicted-action" if agent else questions.source_id,
            task.source.model_dump_json(),
            "fixture-agents" if agent else "fixture-general",
        )
        assert row.agentic == agent and row.topic == row.difficulty == "untagged"
    families = {task_id: row.family for task_id, row in annotations.items()}
    assert Counter(families[task.id] for task in fast) == {questions.family: 3, "agents": 1}
    counts = json.loads((provisional / "summary.json").read_text())["source_counts"]
    assert counts["Evalchemy:questions"]["overlap"] == counts["Nemotron:predicted-action"]["overlap"] == 1
    assert counts["Nemotron:predicted-action"].get("duplicate", 0) == 1 + (benchmark == "mmlu")
    assert {next(iter(originals)), "agent-0", "agent-2-copy"}.isdisjoint(families)
    saturated = fast[-1]
    measured_tasks = [task for task in full if task.id != saturated.id] + [saturated]
    measured = measured_eval_lite_recipe(settings, tmp_path, measured_tasks)
    final = publish_eval_lite(measured.model_copy(update={"sources": ()}), tmp_path)
    assert read_tasks(final / FULL_VALIDATION_FILENAME) == full
    final_panel = read_selection_manifest(str(final))
    assert final_panel is not None
    for index, task in enumerate(measured_tasks):
        row = final_panel.tasks[task.id]
        assert row.measured_difficulty == 1 - (index + 1) / PASS_RATE_ATTEMPTS
        assert [
            (ref.task_digest, ref.model_revision, ref.attempted, ref.scored, ref.passed, ref.mean_score)
            for ref in row.references
        ] == [(canonical_sha256(task.model_dump(mode="json")), "fixture-model", 8, 8, index + 1, (index + 1) / 8)]
    assert final_panel.tasks[saturated.id].state == MembershipState.RETIRED
    assert saturated.id not in {task.id for task in read_tasks(final / VALIDATION_FILENAME)}
    parent_table = pq.read_table(final / FULL_VALIDATION_FILENAME)
    parent_rows = parent_table.to_pylist()
    parent_rows[0]["task_spec"] = json.dumps(json.loads(parent_rows[0]["task_spec"]), indent=2, sort_keys=True)
    pq.write_table(pa.Table.from_pylist(parent_rows, schema=parent_table.schema), final / FULL_VALIDATION_FILENAME)
    template = next(task for task in full if task.id in originals)
    additions, source_parts, inputs = [], [], {}
    for group, mean in (("a", 0.0), ("b", 1.0), ("c", 0.5)):
        tasks = [
            template.model_copy(
                update={
                    "id": f"addition-{group}-{i}",
                    "context": chat(("user", f"An additional untouched {group} question {i}.")),
                    "source": template.source.model_copy(update={"dataset": f"fixture:{group}", "row": str(i)}),
                }
            )
            for i in range(2)
        ]
        additions.extend((task, mean) for task in tasks)
        if group == "a":
            tasks.append(template.model_copy(update={"id": "parent-alias"}))
        source_id = f"fixture:{group}"
        source = task_file(tmp_path / f"addition-{group}.parquet", tasks)
        inputs[source_id] = ArtifactStep.adopt(f"fixture/addition-{group}", source.version, source.uri)
        source_parts.append(
            questions.model_copy(
                update={
                    "source_id": source_id,
                    "format": PanelFormat.TASK_SPEC,
                    "rows": len(tasks),
                    "count": 2,
                    "topic": f"topic-{group}",
                }
            )
        )
    reference_path = tmp_path / "second-reference.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "task_id": task.id,
                    "task_digest": canonical_sha256(task.model_dump(mode="json")),
                    "model_revision": "second-model",
                    "attempted": 8,
                    "samples": 8,
                    "passed": int(mean * 8),
                    "mean_score": mean,
                }
                for task, mean in additions
            ]
        ),
        reference_path,
    )
    successor = measured.model_copy(
        update={
            "version": "2026.11.04.2",
            "seed": 3,
            "parent": SelectionParent(root=str(final), name=measured.name, version=final.name),
            "pass_rates": measured.pass_rates.model_copy(
                update={"uri": str(reference_path), "rows": 6, "model_revision": "second-model"}
            ),
            "difficulty_bands": DifficultyBands(hard_below=0.1, easy_above=1.0),
            "sources": tuple(source_parts),
        }
    )
    successor_output = Path(run(eval_lite_step(inputs, successor))[0].path)
    successor_panel = read_selection_manifest(str(successor_output))
    assert successor_panel is not None and successor_panel.definition.parent == successor.parent

    def retained_tasks(path):
        return {
            json.loads(value)["id"]: value
            for value in pq.read_table(path / FULL_VALIDATION_FILENAME)["task_spec"].to_pylist()
        }

    parent_tasks, successor_tasks = retained_tasks(final), retained_tasks(successor_output)
    assert successor_tasks.keys() == parent_tasks.keys() | {task.id for task, _ in additions}
    assert all(successor_tasks[task_id] == value for task_id, value in parent_tasks.items())
    assert successor_panel.tasks[saturated.id].state == MembershipState.RETIRED
    assert all(successor_panel.tasks[task_id].references == row.references for task_id, row in final_panel.tasks.items())
    assert all(successor_panel.tasks[task.id].state != MembershipState.RETIRED for task, _ in additions)
    active = [row for row in successor_panel.tasks.values() if row.state == MembershipState.ACTIVE]
    assert Counter(row.family for row in active) == settings.fast_counts
    cells = Counter((row.source, row.topic, row.difficulty) for row in active if row.family == questions.family)
    parent_source = questions.source_id
    assert cells == {
        (parent_source, "untagged", "learnable"): 1,
        ("fixture:a", "topic-a", "hard"): 1,
        ("fixture:c", "topic-c", "learnable"): 1,
    }
    successor_summary = json.loads((successor_output / "summary.json").read_text())
    assert successor_summary["source_counts"]["fixture:a"]["duplicate"] == 1

    def other_user(task: TaskSpec) -> TaskSpec:
        calls = json.loads(json.dumps(task.grader.parameters["expected_calls"]))
        calls[0]["arguments"]["user_id"] = "DIFFERENT_USER"
        parameters = {**task.grader.parameters, "expected_calls": calls}
        return task.model_copy(update={"grader": task.grader.model_copy(update={"parameters": parameters})})

    edit_tool_call(tmp_path, other_user)
    (tmp_path / "definitions" / f"{measured.name}.lock.json").unlink()
    with pytest.raises(PanelRefused, match="Pass-rate evidence measures different task content"):
        publish_eval_lite(measured.model_copy(update={"version": "2026.11.04.3"}), tmp_path)


LOCAL_GRADER, AGENT_SHORTFALL = "EvalLite requires a local grader", "EvalLite part shortfall: Nemotron:predicted-action"
PROXY = ("eval", "tool-call-proxy")
TASK_EDITS: dict[str, Callable[[TaskSpec], TaskSpec]] = {
    "judge": (
        lambda task: source_task("judge").model_copy(
            update={"grader": verifyit_package(JudgeSpec(references=("target",))).grader, "tags": PROXY}
        )
    ),
    "docker-build": lambda task: task.model_copy(
        update={
            "tags": PROXY,
            "grader": (
                source_task("docker-build").grader.model_copy(
                    update={
                        "placement": GraderMachine(
                            environment=EnvironmentRequirements(
                                command_semantics=CommandSemantics.LINUX_PROCESS,
                                docker_build=DockerBuildContext(
                                    files=(inline_resource("Dockerfile", b"FROM python:3.12"),)
                                ),
                            )
                        )
                    }
                )
            ),
        }
    ),
    "eval-tag": lambda task: task.model_copy(update={"tags": tuple(tag for tag in task.tags if tag != "eval")}),
}


@pytest.mark.parametrize(
    "failure,cause",
    [
        ("judge", LOCAL_GRADER),
        ("docker-build", LOCAL_GRADER),
        ("development-id", AGENT_SHORTFALL),
        ("train-manifest", "Panel source is not reserved for evaluation"),
        ("eval-tag", "EvalLite source must reserve its tasks for evaluation"),
        ("missing-rate", "Pass-rate evidence must cover every selected panel task"),
    ],
)
def test_eval_lite_publication_refuses_bad_sources_overlaps_shortfalls_and_rate_evidence(tmp_path, failure, cause):
    settings = eval_lite_recipe(tmp_path)
    if failure.endswith("rate"):
        tasks = read_tasks(publish_eval_lite(settings, tmp_path) / FULL_VALIDATION_FILENAME)
        settings = measured_eval_lite_recipe(settings, tmp_path, tasks, task_id="unknown")
        (tmp_path / "definitions" / f"{settings.name}.lock.json").unlink()
    elif failure == "train-manifest":
        (tmp_path / "agents/manifest.json").write_text(json.dumps({"intended_use": "train"}))
        write_corpus(tmp_path)
    elif failure in TASK_EDITS:
        edit_tool_call(tmp_path, TASK_EDITS[failure])
    elif failure == "development-id":
        excluded = read_tasks(Path(settings.development.uri))[0]
        edit_tool_call(tmp_path, lambda task: task.model_copy(update={"id": excluded.id}))
    with pytest.raises(PanelRefused, match=cause):
        publish_eval_lite(settings, tmp_path)
