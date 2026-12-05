# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import urlencode

import marin.rl.skyrl as adapter
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from click.testing import CliRunner
from finestore.reader import ReadView
from finestore.rl.rl_progress import AttemptSummary
from finestore.rl.rollouts import (
    RolloutAttempt,
    RolloutFailure,
    RolloutGrade,
    RolloutLog,
    RolloutOutcome,
    RolloutRecord,
    RolloutTokenUsage,
    read_rollout_attempts,
)
from finestore.rl.run_records import (
    METRIC_METADATA_KEYS,
    METRICS_TABLE,
    AttemptRecord,
    LaunchReceipt,
    MetricRow,
    RunIndexIdentity,
    read_attempt,
    read_attempts,
    register_run_tables,
    run_records_root,
    update_attempt,
    write_attempt,
)
from finestore.rl.strata import (
    MembershipState,
    SelectionDefinition,
    SelectionManifest,
    SelectionTaskRow,
    TaskEvaluationIdentity,
    read_selection_manifest,
)
from finestore.schema import arrow_schema
from finestore.store import DataStore
from fsspec.config import conf
from iris.client.client import IrisClient
from iris.cluster.client.job_info import set_job_info
from iris.cluster.types import JobName
from iris.rpc import controller_pb2
from marin.execution.artifact import RECORD_FILENAME, ArtifactRecord, result_type_name
from marin.execution.lazy import StepContext
from marin.rl.skyrl import SkyRLRun
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import Provenance
from rltypes.grading import GraderSource, GradeVerdict, Outcome
from rltypes.task_errors import ErrorCategory, RetryDisposition
from taskcompendium.convert.answers import answer_task
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import Source
from taskcompendium.pipeline.models import RawRow
from verifyit.spec import ExactSpec

from experiments.post_training import rl as runner
from experiments.post_training import rl_command as command
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_index, rl_publication
from experiments.post_training import rl_presets as presets
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.rl_command import EXIT_CODES
from experiments.post_training.rl_measurements import RUN_INPUTS_FILENAME, run_inputs
from experiments.post_training.skyrl_test_support import (
    read_skyrl_metrics,
    selection_summary,
    write_training_families,
)
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TASK_MANIFEST_FILENAME,
    VALIDATION_FILENAME,
)

SELECTION_IDENTITY = "fixture-selection@2026.11.10"
RL_TEST_MARKS = [pytest.mark.usefixtures("source_provenance"), pytest.mark.timeout(180)]
NATIVE_RECORD = json.loads(Path(__file__).with_name("native_record.json").read_text())


def printed_status(output):
    # CliRunner merges stderr into result.output; status is on result.stdout. A plan prints its
    # lowered steps after the status, so the YAML ends where the first StepSpec begins.
    output = output.partition("\nStepSpec(")[0]
    marker = output.rfind("\npreset:")
    return yaml.safe_load(output[marker + 1 if marker >= 0 else 0 :].split("\n# ", 1)[0])


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def native_compositions():
    """Cache real native compositions of equivalent fixture documents."""
    compose_configs = gate.compose_configs
    cached = {}

    def compose(paths, *, validate_driver=False):
        documents = [Path(path).read_text() for path in paths]
        attempts = [yaml.safe_load(document)["run"]["attempt_id"] for document in documents]
        token = "<fixture-attempt>"
        key = (
            validate_driver,
            tuple(document.replace(attempt, token) for document, attempt in zip(documents, attempts, strict=True)),
        )
        if key not in cached:
            configs = compose_configs(paths, validate_driver=validate_driver)
            cached[key] = [
                json.dumps(config).replace(attempt, token) for config, attempt in zip(configs, attempts, strict=True)
            ]
        return [
            json.loads(config.replace(token, attempt)) for config, attempt in zip(cached[key], attempts, strict=True)
        ]

    return compose


def cache_native_compositions(monkeypatch, native_compositions):
    """Enable the native fixture cache for a test's gate calls."""

    monkeypatch.setattr(gate, "compose_configs", native_compositions)


def fake_s3(monkeypatch, *paths: str) -> None:
    allowed = set(paths)
    monkeypatch.setattr("s3fs.S3FileSystem.exists", lambda _, path, **kw: str(path).removeprefix("s3://") in allowed)


def fake_s3_checkpoint(monkeypatch, uri: str, root: Path) -> None:
    # Cached s3fs instances can carry sync wrappers created before the patch.
    monkeypatch.setitem(conf, "s3", {**conf.get("s3", {}), "skip_instance_cache": True})
    prefix = uri.removeprefix("s3://")

    def local(path):
        name = str(path).removeprefix("s3://")
        if name == prefix or name.startswith(prefix + "/"):
            return root / name.removeprefix(prefix).lstrip("/")
        return None

    def files(_self, path, **_kwargs):
        pattern = local(path)
        return (
            []
            if pattern is None
            else [f"{prefix}/{entry.relative_to(root)}" for entry in root.glob(str(pattern.relative_to(root)))]
        )

    monkeypatch.setattr("s3fs.S3FileSystem.glob", files)
    monkeypatch.setattr(
        "s3fs.S3FileSystem.exists", lambda _, path, **kw: (path := local(path)) is not None and path.exists()
    )
    monkeypatch.setattr(
        "s3fs.S3FileSystem.modified", lambda _, path: datetime.fromtimestamp(local(path).stat().st_mtime, UTC)
    )


def write_artifact_record(root: Path, name: str, version: str, kind: type, **fields) -> None:
    record = ArtifactRecord(name=name, version=version, result_type=result_type_name(kind), **fields)
    write_json(root / RECORD_FILENAME, record.model_dump(mode="json"))


def write_published_artifact(root: Path, name: str, version: str, kind: type, *, source: str, config=None) -> None:
    write_artifact_record(root / name / version, name, version, kind, config=config, source=source)


def write_skyrl_run_record(root: Path, name: str, version: str, *, fingerprint: str, **fields) -> None:
    values = dict(
        path=str(root),
        hf_model_uri=None,
        global_step=0,
        tokenizer_uri="tests/tokenizer",
        tokenizer_revision="test-revision",
        checkpoint_root=str(root / "checkpoints"),
        draft_checkpoint_root=None,
        terminal_manifest_uri=str(root / "terminal.json"),
        iris_job_id="/tests/native-run",
    )
    run = SkyRLRun(**(values | fields))
    write_artifact_record(root, name, version, SkyRLRun, fingerprint=fingerprint, result=run.result_payload())


def fake_iris(monkeypatch, name):
    client = MagicMock(spec=IrisClient)
    job = JobName.from_wire(f"/test-user/{name}")
    client.submit.return_value.job_id = job
    monkeypatch.setattr("marin.rl.cli.open_iris_client", lambda **kw: nullcontext(client))
    monkeypatch.setattr(runner, "open_iris_client", lambda **kw: nullcontext(client))
    return client, job


def fake_publication(monkeypatch, capture, origin):
    def publish(record, service_url=None):
        capture(record)
        return (service_url or origin) + "/#" + urlencode({"run": record.run_id, "attempt": record.attempt_id})

    monkeypatch.setattr("experiments.post_training.rl_publication.publish_result", publish)


def write_receipt(root: Path, receipt: dict) -> None:
    write_json(root / "terminal.json", receipt)
    write_json(root / "resolved-launch.yaml", {"config": receipt["config"]})
    config = receipt["config"]
    export_root = config["artifacts"]["export_root"]
    attempt_id = config["run"]["attempt_id"]
    facts = (
        {
            "started_at": receipt["result"]["started_at"],
            "vllm_version": "fixture-vllm",
            "metrics_started_at": receipt["result"]["started_at"],
            "evaluation_storage_version": 1,
        }
        if read_attempt(export_root, attempt_id) is None
        else {}
    )
    native = LaunchReceipt.model_validate(receipt)
    with DataStore.open(run_records_root(export_root)) as store:
        update_attempt(
            store,
            AttemptRecord(
                run_id=config["run"]["id"], attempt_id=attempt_id, config=native.config, result=native.result, **facts
            ),
        )


def metric_rows(metrics: dict[int, dict]) -> Iterator[dict]:
    return (
        MetricRow(attempt_id=values["attempt_id"], step=step, name=name, value=value).model_dump()
        for step, values in metrics.items()
        for name, value in values.items()
        if name not in METRIC_METADATA_KEYS
    )


def write_eval_rollouts(export_root: str, attempts: Sequence[RolloutAttempt]) -> None:
    if not attempts:
        return
    log = RolloutLog(run_records_root(export_root))
    try:
        log.write([RolloutRecord(attempt, ()) for attempt in attempts], {})
    finally:
        log.close()


def read_eval_rollouts(
    export_root: str, *, attempt_id: str, evaluation: str | None = None, step: int | None = None
) -> list[RolloutAttempt]:
    view = ReadView(run_records_root(export_root))
    return list(
        read_rollout_attempts(view, attempt_id=attempt_id, phase="eval", evaluation=evaluation, evaluation_step=step)
    )


def _rewrite_records(
    root: Path, *, metrics: list[dict] | None = None, rollouts: Sequence[RolloutAttempt] | None = None
) -> None:
    export_root = str(root / "exports")
    records = read_attempts(export_root)
    view = ReadView(run_records_root(export_root))
    metrics = list(view.iter_rows(METRICS_TABLE, columns=list(MetricRow.model_fields))) if metrics is None else metrics
    rollouts = list(read_rollout_attempts(view)) if rollouts is None else rollouts
    shutil.rmtree(run_records_root(export_root), ignore_errors=True)
    with DataStore.open(run_records_root(export_root)) as store:
        tables = register_run_tables(store)
        for record in records.values():
            update_attempt(store, record)
        tables[METRICS_TABLE].extend(metrics)
    write_eval_rollouts(export_root, rollouts)


def write_metrics(root: Path, metrics: dict[int, dict]) -> None:
    _rewrite_records(root, metrics=list(metric_rows(metrics)))


def replace_evaluations(root: Path, rows: list[RolloutAttempt]) -> None:
    _rewrite_records(root, rollouts=rows)


def copy_evaluations(root: Path, old_attempt: str, new_attempt: str) -> None:
    export_root = str(root / "exports")
    rows = read_eval_rollouts(export_root, attempt_id=old_attempt)
    write_eval_rollouts(export_root, [row.model_copy(update={"attempt_id": new_attempt}) for row in rows])


@contextmanager
def edit_receipt(root: Path) -> Iterator[dict]:
    receipt = json.loads((root / "terminal.json").read_text())
    yield receipt
    write_receipt(root, receipt)


def controls(write, name, *, speed=None, score=None, **kwargs):
    def record(index):
        options = {
            "speed": 100 + index if speed is None else speed,
            "score": 0.48 + index * 0.01 if score is None else score,
        }
        return write(
            name, f"controls/{name}/r{index}", control=True, attempt_id=f"control-r{index}", **(options | kwargs)
        )

    return [record(index) for index in range(gate.CONTROL_COUNT)]


def cohort_from_fixtures(root: Path) -> gate.ControlCohort:
    """Select the same indexed cohort as the gate CLI for a recorded candidate."""
    attempt = read_attempt(
        str(root / "exports"), json.loads((root / "terminal.json").read_text())["config"]["run"]["attempt_id"]
    )
    assert attempt is not None and attempt.index is not None
    return gate.select_controls(attempt.index)


def preset_table(monkeypatch):
    def select(preset):
        table = replace(
            snowball_model.SNOWBALL,
            presets=tuple(preset if row.name == preset.name else row for row in snowball_model.SNOWBALL.presets),
        )
        monkeypatch.setattr(snowball_model, "SNOWBALL", table)
        return table

    return select


def append_metrics(root: Path, metrics: dict[int, dict]) -> None:
    with DataStore.open(run_records_root(str(root / "exports"))) as store:
        register_run_tables(store)[METRICS_TABLE].extend(metric_rows(metrics))


def selection(tmp_path, monkeypatch):
    monkeypatch.setattr(command, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(recipe, "SELECTION_ROOT", str(tmp_path / recipe.SELECTION_PREFIX))
    monkeypatch.setattr(recipe, "artifact_prefix", lambda cluster: str(tmp_path))
    training = {preset.tasks for preset in snowball_model.SNOWBALL.by_name.values()}
    task_sets = {preset.held_out_tasks for preset in snowball_model.SNOWBALL.presets if preset.held_out_tasks}
    summary = selection_summary(910)
    for binding in training:
        write_json(Path(recipe.selection_artifact(binding).path()) / "summary.json", summary)
    candidate = recipe.selection_artifact(SELECTION_IDENTITY)
    candidate_summary = deepcopy(summary)
    counts = {"agentic": 256, "nonagentic": 256}
    candidate_summary["training_family_counts"] = counts
    candidate_summary["recipe"]["exclusions"] = [
        {"uri": str(Path(task_set.path()) / FULL_VALIDATION_FILENAME), "version": task_set.version}
        for binding in sorted(task_sets)
        for task_set in (recipe.selection_artifact(binding),)
    ]
    write_json(Path(candidate.path()) / "summary.json", candidate_summary)
    write_training_families(StoragePath(candidate.path()), counts)
    for binding in task_sets:
        write_json(
            Path(recipe.selection_artifact(binding).path()) / "summary.json",
            selection_summary(20),
        )
    return candidate


def source_provenance(monkeypatch):
    monkeypatch.setattr(
        Provenance, "capture", lambda *args, **kwargs: Provenance("tree-one", "commit-one", False, "branch", "test")
    )


def answer(task, score, *, tokens=1, error=None, low=0, high=1, status="graded"):
    row = deepcopy(NATIVE_RECORD["answer"])
    row.update(task_id=task, response_token_ids=[1] * tokens, exception_type=error)
    row["verification"].update(status=status, score=score, score_min=low, score_max=high)
    return row


_FIXTURE_STATUS = {"verified": Outcome.GRADED, "error": Outcome.INFRA_ERROR}


def evaluation_rollouts(
    rows: Sequence[dict],
    *,
    attempt_id: str,
    step: int,
    evaluation: str,
    selection: SelectionManifest | None,
) -> list[RolloutAttempt]:
    reps: Counter[str] = Counter()
    attempts: list[RolloutAttempt] = []
    for ordinal, row in enumerate(rows):
        task_id = row["task_id"]
        rep = reps[task_id]
        reps[task_id] += 1
        verification = row.get("verification")
        if verification:
            raw_status = verification.get("status")
            status = (
                _FIXTURE_STATUS[raw_status]
                if raw_status in _FIXTURE_STATUS
                else Outcome(raw_status) if isinstance(raw_status, str) else Outcome.UNAVAILABLE
            )
            raw_score = verification.get("score")
            low, high = verification.get("score_min"), verification.get("score_max")
            normalized = (
                (raw_score - low) / (high - low)
                if raw_score is not None and low is not None and high is not None and high > low
                else raw_score
            )
            passed = None if normalized is None else (normalized == 1)
            verdict = (
                GradeVerdict.NOT_REPORTED if passed is None else (GradeVerdict.PASS if passed else GradeVerdict.FAIL)
            )
            grades = [
                RolloutGrade(
                    source=GraderSource.TASK_GRADING,
                    status=status,
                    score=raw_score,
                    verdict=verdict,
                    score_min=low,
                    score_max=high,
                )
            ]
            outcome = RolloutOutcome(status=status, reward=row.get("score", raw_score))
        else:
            grades = []
            passed = None
            outcome = RolloutOutcome(status=Outcome.UNAVAILABLE, reward=None)
        exception_type = row.get("exception_type")
        failure = (
            RolloutFailure(
                exception_type=exception_type,
                category=ErrorCategory.UNKNOWN,
                retry_disposition=RetryDisposition.UNKNOWN,
            )
            if exception_type
            else None
        )
        attempts.append(
            RolloutAttempt(
                attempt_id=attempt_id,
                rollout_id=f"{evaluation}:{step}:{task_id}:{rep}",
                phase="eval",
                evaluation=evaluation,
                evaluation_step=step,
                group_id=task_id,
                repetition_index=rep,
                retry_index=0,
                task_id=task_id,
                native_uid=str(ordinal),
                data_source="fixture",
                task_identity=selection.identity(task_id) if selection else TaskEvaluationIdentity(),
                harness="exact_chat",
                usage=RolloutTokenUsage(prompt_tokens=1, completion_tokens=len(row["response_token_ids"])),
                grades=grades,
                outcome=outcome,
                passed=passed,
                failure=failure,
                error_treatment=row.get("error_treatment"),
            )
        )
    return attempts


def recorded_runs(selection, tmp_path, monkeypatch, request):
    indexed_controls: dict[tuple[str, str], AttemptSummary] = {}
    base_versions: dict[str, str] = {}
    monkeypatch.setattr(rl_index, "list_attempts", lambda _url=None: list(indexed_controls.values()))
    set_job_info(None)
    request.addfinalizer(lambda: set_job_info(None))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    task = answer_task(
        RawRow("fixture", Source(dataset="fixture", revision="1", row="fixture", importer_revision="1"), {}),
        prompt="Return cat.",
        spec=ExactSpec(("cat",)),
    )

    panel_size = getattr(request, "param", None)
    for binding in {preset.held_out_tasks for preset in snowball_model.SNOWBALL.presets if preset.held_out_tasks}:
        task_set = Path(recipe.selection_artifact(binding).path())
        tasks = [task.model_copy(update={"id": f"task-{i}"}) for i in range(panel_size or 100)]
        rows = [
            SelectionTaskRow(
                task_id=value.id,
                task_digest=canonical_sha256(value.model_dump(mode="json")),
                family="small" if i == 0 else "large",
                aai_category="format" if i == 0 else "coding",
                source="fixture",
                agentic=False,
                state=MembershipState.ACTIVE,
            )
            for i, value in enumerate(tasks)
        ]
        validation = pa.table({"task_spec": [value.model_dump_json() for value in tasks]})
        pq.write_table(validation, task_set / VALIDATION_FILENAME)
        if panel_size is not None:
            pq.write_table(validation, task_set / FULL_VALIDATION_FILENAME)
        pq.write_table(
            pa.Table.from_pylist([row.model_dump(mode="json") for row in rows], schema=arrow_schema(SelectionTaskRow)),
            task_set / TASK_MANIFEST_FILENAME,
        )
        summary = json.loads((task_set / "summary.json").read_text())
        if panel_size is not None:
            summary.update(validation_rows=validation.num_rows, full_validation_rows=validation.num_rows)
        summary["selection_strata"] = SelectionDefinition(
            name=recipe.selection_artifact(binding).name,
            version=recipe.selection_artifact(binding).version,
            sampling="fixture",
            task_files=("validation.parquet",),
        ).model_dump(mode="json")
        write_json(task_set / "summary.json", summary)

    @contextmanager
    def endpoint(**kwargs):
        yield SimpleNamespace(url="http://iris.test", credentials=None)

    @contextmanager
    def rpc(*args):
        yield SimpleNamespace(list_jobs=lambda request: controller_pb2.Controller.ListJobsResponse())

    monkeypatch.setattr(adapter, "connect_controller", endpoint)
    monkeypatch.setattr(adapter, "rpc_client", rpc)

    templates = {}

    def composed(preset, inputs, model):
        key = (model, repr(preset), inputs.model_dump_json())
        if key not in templates:
            source_prefix = tmp_path / "composed" / str(len(templates))
            spec = recipe.run_spec(
                preset,
                name="fixture",
                tasks=recipe.selection_artifact(inputs.tasks) if inputs.tasks else None,
                init=recipe.model_from_reference(inputs.init) if inputs.init else None,
                settings=inputs.settings,
                model_name=model,
            )
            step = recipe.run_step(preset, spec)
            source_root = Path(step.path(str(source_prefix)))
            source_root.mkdir(parents=True)
            document = source_root / "launch.yaml"
            context = StepContext.for_run(
                str(source_root),
                recipe.artifact_prefix(preset.recipe.layout.cluster),
                runtime_args=step.runtime_args,
                deps=step.deps,
            )
            document.write_text(step.build_config(context).launch_config_yaml)
            config = gate.compose_configs([str(document)])[0]
            templates[key] = (source_root, config)
        return templates[key]

    def write(
        preset_name: str,
        name,
        *,
        speed=100.0,
        score=0.5,
        initial_score=0.3,
        metrics=None,
        inputs=None,
        fingerprint="",
        missing_steps=(),
        attempt_id="recorded-attempt",
        control=False,
        cohort_run_id=None,
        completed_at="2026-11-06T19:40:00+00:00",
        table=None,
    ):
        table = table or snowball_model.SNOWBALL
        preset = table.by_name[preset_name]
        root = tmp_path / name / recipe.RUN_ARTIFACT_VERSION
        root.mkdir(parents=True, exist_ok=True)
        inputs = inputs or run_inputs(preset.name, preset=preset)
        source_root, config = composed(preset, inputs, table.model)
        old_id, old_attempt = config["run"]["id"], config["run"]["attempt_id"]
        attempt = attempt_id
        run_id = f"{name}-{recipe.RUN_ARTIFACT_VERSION}"

        def relocate(value):
            if isinstance(value, dict):
                return {key: relocate(child) for key, child in value.items()}
            if isinstance(value, list):
                return [relocate(child) for child in value]
            if isinstance(value, str):
                return value.replace(str(source_root), str(root)).replace(old_id, run_id).replace(old_attempt, attempt)
            return value

        native = {"config": relocate(config), "result": deepcopy(NATIVE_RECORD["receipt"]["result"])}
        launch, result = native["config"], native["result"]
        max_steps = launch["skyrl"]["trainer"]["max_steps"]
        generating = isinstance(preset.recipe.layout.workload, presets.Generation)
        result.update(
            iris_job_id="/tests/native-run",
            started_at="2026-11-06T18:40:00+00:00",
            finished_at=completed_at,
        )
        result["provenance"].update(
            base_commit="commit-one",
            dirty=False,
            command_line=["unrelated-command", "--preset", "train-long"],
        )
        write_receipt(root, native)
        version = gate.config_version(config)
        if control:
            base_versions[preset_name] = version
        identity = RunIndexIdentity(
            run_id=cohort_run_id or run_id,
            model=table.model,
            preset=preset_name,
            preset_version=version,
            base_preset_version=base_versions.get(preset_name, version),
            base_commit="commit-one",
            is_control=control,
            user="tests",
            branch="main" if control else "candidate",
            source_revision="commit-one",
            dirty=False,
        )
        write_attempt(str(root / "exports"), AttemptRecord(run_id=run_id, attempt_id=attempt, index=identity))
        write_json(root / RUN_INPUTS_FILENAME, inputs.model_dump(mode="json"))
        write_skyrl_run_record(
            root,
            name,
            recipe.RUN_ARTIFACT_VERSION,
            fingerprint=fingerprint,
            global_step=0 if generating else max_steps,
            run_id=run_id,
            attempt_id=attempt,
        )
        (root / ".executor_status").write_text("SUCCESS")
        stored_metrics = {}
        for step in (0,) if generating else range(1, max_steps + 1):
            row = deepcopy(NATIVE_RECORD["metrics"])
            row = {key: value for key, value in row.items() if not key.startswith("timing/step_wall/")}
            row.update(
                {
                    "step": step,
                    "trainer/global_step": step,
                    "timing/step_wall/unaccounted": 0,
                    "timing/step_wall/group_admission": speed,
                    "timing/step_wall/evaluation": 700,
                    "timing/step_wall/checkpoint_work": 900,
                    "generate/min_num_tokens": 4096,
                    "generate/max_num_tokens": 4096,
                    "policy/mismatch/staleness0/kl_k3": speed / 1000,
                    "policy/mismatch/staleness0/selected_tokens": 1000,
                    "policy/mismatch/staleness0/finite_fraction": 1.0,
                    "startup/init_weight_sync_state": speed / 10,
                    "async/performance/loss_tokens_per_configured_policy_gpu_second": speed,
                    "async/performance/response_tokens_per_configured_inference_gpu_second": 4 * speed,
                }
            )
            row.update(
                {
                    "generate/outcome/" + value: 512 if value == Outcome.GRADED else 0
                    for value in (*Outcome, "rollout_failure")
                }
            )
            if generating:
                row = {
                    key: value
                    for key, value in row.items()
                    if not key.startswith(("generate/outcome/", "loss/", "policy/", "timing/step_wall/"))
                }
                row.update({"generate/wall_seconds": 1.0, "generate/tokens_per_second_per_gpu": speed})
            stored_metrics[step] = row
        default, selected = recipe.task_selections(
            preset, recipe.selection_artifact(inputs.tasks) if inputs.tasks else None
        )
        for index, evaluation in enumerate(preset.evaluations):
            source = recipe.evaluation_source(evaluation, selected, default, preset.held_out_tasks)
            sources = (
                launch["inputs"]["validation_data"]
                if index == 0
                else launch["inputs"]["evaluation_data"][evaluation.name]
            )
            assert len(sources) == 1
            descriptor = sources[0]
            directory = Path(descriptor["uri"])
            directory.mkdir(parents=True, exist_ok=True)
            count = evaluation.sample or recipe.selection_summary(source)[f"{evaluation.file}_rows"]
            ids = [f"train-task-{i}" if evaluation.file == "train" else f"task-{i}" for i in range(count)]
            path = directory / descriptor["relative_path"]
            if not path.exists():
                pq.write_table(
                    pa.table({"task_spec": [task.model_copy(update={"id": item}).model_dump_json() for item in ids]}),
                    path,
                )
            sessions = [(-1 if generating else max_steps, score)]
            if preset.checkpoint_every and evaluation.every:
                sessions = [(step, score) for step in range(evaluation.every, max_steps, evaluation.every)] + sessions
            if evaluation.at_start:
                sessions.insert(0, (0, initial_score))
            for step, average in sessions:
                rows = [
                    answer(
                        item,
                        float(i < int(count * average) and sample == 0) if evaluation.file == "train" else average,
                        tokens=preset.recipe.fixed_reply_tokens or 1 if index == 0 else 1,
                    )
                    for i, item in enumerate(ids)
                    for sample in range(evaluation.answers)
                ]
                evaluation_name = f"eval/{evaluation.name}/" if index else "eval/"
                rollout_rows = evaluation_rollouts(
                    rows,
                    attempt_id=attempt,
                    step=step,
                    evaluation=evaluation_name,
                    selection=read_selection_manifest(str(directory)),
                )
                write_eval_rollouts(str(root / "exports"), rollout_rows)
                values = stored_metrics.setdefault(max(step, 0), {"step": max(step, 0)})
                prefix = f"eval/{evaluation.name}/all/outcome/" if index else "eval/all/outcome/"
                values.update(
                    {
                        prefix + value: len(rows) if value == Outcome.GRADED else 0
                        for value in (*Outcome, "rollout_failure")
                    }
                )
        for values in stored_metrics.values():
            values.update(metrics or {})
            values["attempt_id"] = attempt
        write_metrics(root, {step: values for step, values in stored_metrics.items() if step not in missing_steps})
        if control:
            stored = read_stored_skyrl_attempt(str(root))
            assert stored is not None
            indexed_controls[run_id, attempt] = rl_publication.build_record(
                str(root), preset, table=table, attempt=stored
            )
        return root

    return write


KL = "policy/mismatch/staleness0/kl_k3"


def compare(preset, *args):
    result = CliRunner().invoke(gate.command(snowball_model.SNOWBALL), ["--preset", preset, *args])
    assert result.exception is None or isinstance(result.exception, SystemExit), (result.output, result.exception)
    payload = json.loads(result.stdout.splitlines()[-1])
    assert result.exit_code == EXIT_CODES[payload["verdict"]], (
        result.output,
        result.exception,
    )
    return payload


def comparisons(report):
    return {row["metric"]: row for row in report["comparisons"]}


def edit_metrics(root, edit):
    metrics = read_skyrl_metrics(str(root))
    for values in metrics.values():
        edit(values)
    write_metrics(root, metrics)
