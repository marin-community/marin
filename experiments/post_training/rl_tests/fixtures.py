# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import marin.rl.skyrl as adapter
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from click.testing import CliRunner
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finestore.reader import ReadView
from finestore.rl.rl_progress import AttemptSummary
from finestore.rl.run_records import (
    EVALUATIONS_TABLE,
    METRIC_METADATA_KEYS,
    METRICS_TABLE,
    AttemptRecord,
    EvaluationAnswerRow,
    EvaluationTaskRow,
    LaunchReceipt,
    MetricRow,
    RunIndexIdentity,
    read_attempt,
    read_attempts,
    register_run_tables,
    run_records_root,
    update_attempt,
    write_attempt,
    write_evaluations,
)
from finestore.rl.strata import (
    MembershipState,
    SelectionDefinition,
    SelectionManifest,
    SelectionTaskRow,
    TaskStrata,
    read_selection_manifest,
)
from finestore.schema import arrow_schema
from finestore.store import DataStore
from fsspec.config import conf
from iris.cluster.client.job_info import set_job_info
from iris.cluster.types import JobName
from iris.resources.state import JobState
from iris.rpc import controller_pb2
from marin.execution.artifact import RECORD_FILENAME, ArtifactRecord, result_type_name
from marin.execution.lazy import StepContext
from marin.rl.skyrl import SkyRLRun
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import Provenance
from taskcompendium.convert.answers import answer_task
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import Source
from taskcompendium.pipeline.models import RawRow
from verifyit.spec import ExactSpec

from experiments.post_training import rl as runner
from experiments.post_training import rl_command as command
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_index, rl_nightly_controls, rl_publication, task_sets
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


def cli(table, preset, *options, version=None, **kwargs):
    args = ("--preset", preset, "--version", version or recipe.RUN_ARTIFACT_VERSION, *options)
    return CliRunner().invoke(runner.command(table, argv=args, **kwargs), args)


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


def write_hf_export(path: Path) -> None:
    path.mkdir(parents=True)
    for name in ("config.json", "tokenizer_config.json"):
        write_json(path / name, {})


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


class FakeIris:
    def __init__(self, monkeypatch, *, on_submit=None, name=None, owner="runner"):
        self.jobs = {}
        self.tasks = {}
        self.requests = []
        self.on_submit, self.name, self.owner = on_submit, name, owner
        self.state_for_wait = None
        monkeypatch.setenv("IRIS_USER", owner)
        monkeypatch.setenv("WANDB_API_KEY", "test-only-mocked-submission")
        monkeypatch.setattr("marin.rl.cli.open_iris_client", lambda **_: nullcontext(self))
        monkeypatch.setattr(runner, "open_iris_client", lambda **_: nullcontext(self))
        monkeypatch.setattr(rl_nightly_controls, "open_iris_client", lambda **_: nullcontext(self))

    def set_job(self, name, state, *, tasks=None, terminal_reason="", preemptions=0):
        job = JobName.from_wire(name)
        self.jobs[job] = SimpleNamespace(
            job_id=job, state=state, task_state_counts=tasks or {}, preemption_count=preemptions
        )
        attempts = (
            (SimpleNamespace(attempt_number=0, attempt_uid=None, terminal_reason=terminal_reason),)
            if terminal_reason
            else ()
        )
        self.tasks[job] = [SimpleNamespace(current_attempt_number=0, attempts=attempts)]
        return job

    def submit(self, **request):
        self.requests.append(request)
        job = JobName.root(self.owner, self.name or request["name"])
        if self.on_submit:
            self.on_submit(job, request)
        return self.jobs[self.set_job(str(job), JobState.PENDING)]

    def job(self, job):
        return SimpleNamespace(state_only=lambda: self.state_for_wait() if self.state_for_wait else self.job_state(job))

    def job_status(self, job):
        if job not in self.jobs:
            raise ConnectError(Code.NOT_FOUND, f"Job {job} not found")
        return self.jobs[job]

    def job_state(self, job):
        return self.job_status(job).state

    def list_tasks(self, job):
        return self.tasks[job]

    def task_status(self, task):
        if task.parent not in self.tasks:
            raise ConnectError(Code.NOT_FOUND, f"Task {task} not found")
        return self.tasks[task.parent][0]

    def list_jobs(self, *, state, prefix):
        return [
            SimpleNamespace(job_id=job, state=status.state)
            for job, status in self.jobs.items()
            if status.state == state and str(job).startswith(prefix)
        ]


class FakeMarina:
    def __init__(self, monkeypatch, *, initial=()):
        self.rows = {(record.run_id, record.attempt_id): record for record in initial}
        self.history = []
        self.control_health = {}
        self.fail_once = set()
        monkeypatch.setattr(rl_index, "list_attempts", lambda _url=None: list(self.rows.values()))
        monkeypatch.setattr(rl_publication, "publish_result", self.publish)
        monkeypatch.setattr(rl_index, "publish_control_health", self.publish_control_health)

    def publish_control_health(self, report):
        key = report.model, report.preset
        self.control_health.setdefault(key, {}).update(report.model_dump(exclude_none=True))

    def publish(self, record, _url):
        if record.attempt_id in self.fail_once:
            self.fail_once.remove(record.attempt_id)
            raise RuntimeError("Marina temporarily unavailable")
        self.rows[record.run_id, record.attempt_id] = record
        self.history.append(record)
        return (_url or "https://progress.test") + "/#" + urlencode({"run": record.run_id, "attempt": record.attempt_id})

    def by_attempt(self, attempt):
        return next(row for row in self.rows.values() if row.attempt_id == attempt)


class FakeLauncher:
    def __init__(self, monkeypatch, *, table=None):
        self.table = table
        self.requests = {}
        monkeypatch.setattr(rl_nightly_controls, "subprocess", SimpleNamespace(run=self.run))

    def run(self, argv, *, check):
        module, args = argv[2], argv[3:]
        preset = args[args.index("--preset") + 1]
        batch = args[args.index("--control") + 1]
        self.requests[preset, batch] = int(args[args.index("--replicates") + 1])
        code = 0
        if self.table is not None:
            code = runner.main(self.table, argv=args, entry_module=module)
        return SimpleNamespace(returncode=code)


def nightly_tick(monkeypatch, directory, batch, presets="", *, nightly=False):
    argv = ["nightly", "--batch", batch, "--presets", presets, "--state-dir", str(directory)]
    if nightly:
        argv.append("--nightly")
    monkeypatch.setattr(sys, "argv", argv)
    return rl_nightly_controls.main()


def set_receipt_fields(document, fields):
    for path, value in fields.items():
        *parents, name = path.split(".")
        target = document
        for parent in parents:
            target = target[int(parent)] if isinstance(target, list) else target[parent]
        target[int(name) if isinstance(target, list) else name] = value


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


def _rewrite_records(root: Path, *, metrics: list[dict] | None = None, evaluations: list[dict] | None = None) -> None:
    export_root = str(root / "exports")
    records = read_attempts(export_root)
    view = ReadView(run_records_root(export_root))
    metrics = list(view.iter_rows(METRICS_TABLE, columns=list(MetricRow.model_fields))) if metrics is None else metrics
    evaluations = (
        list(view.iter_rows(EVALUATIONS_TABLE, columns=list(EvaluationTaskRow.model_fields)))
        if evaluations is None
        else evaluations
    )
    shutil.rmtree(run_records_root(export_root), ignore_errors=True)
    with DataStore.open(run_records_root(export_root)) as store:
        tables = register_run_tables(store)
        for record in records.values():
            update_attempt(store, record)
        tables[METRICS_TABLE].extend(metrics)
        tables[EVALUATIONS_TABLE].extend(evaluations)


def write_metrics(root: Path, metrics: dict[int, dict]) -> None:
    _rewrite_records(root, metrics=list(metric_rows(metrics)))


def replace_evaluations(root: Path, rows: list[EvaluationTaskRow]) -> None:
    _rewrite_records(root, evaluations=[row.model_dump() for row in rows])


def copy_evaluations(root: Path, old_attempt: str, new_attempt: str) -> None:
    export_root = str(root / "exports")
    rows = list(
        ReadView(run_records_root(export_root)).iter_rows(
            EVALUATIONS_TABLE, columns=list(EvaluationTaskRow.model_fields), where=[("attempt_id", "==", old_attempt)]
        )
    )
    with DataStore.open(run_records_root(export_root)) as store:
        register_run_tables(store)[EVALUATIONS_TABLE].extend(dict(row, attempt_id=new_attempt) for row in rows)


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
    held_out_sets = {preset.held_out_tasks for preset in snowball_model.SNOWBALL.presets if preset.held_out_tasks}
    summary = selection_summary(910)
    for binding in training:
        root = Path(recipe.selection_artifact(binding).path())
        write_json(root / "summary.json", summary)
        # Plan-time launch validation reads the selection parquet even when the
        # row content is irrelevant to the fixture; give every binding one.
        write_training_families(StoragePath(str(root)), {"fixture": 0})
    locks = tmp_path / "task-sets"
    shutil.copytree(
        task_sets.TASK_SETS_DIRECTORY, locks, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.py", "__pycache__")
    )
    name, version = SELECTION_IDENTITY.split("@")
    write_json(locks / f"{name}.lock.json", {"kind": "selection", "version": version})
    monkeypatch.setattr(task_sets, "TASK_SETS_DIRECTORY", locks)
    candidate = recipe.selection_artifact(SELECTION_IDENTITY)
    candidate_summary = deepcopy(summary)
    counts = {"agentic": 256, "nonagentic": 256}
    candidate_summary["training_family_counts"] = counts
    candidate_summary["recipe"]["exclusions"] = [
        {
            "uri": str(Path(task_set.path()) / FULL_VALIDATION_FILENAME),
            "version": task_set.version,
            "format": "task_spec",
        }
        for binding in sorted(held_out_sets)
        for task_set in (recipe.selection_artifact(binding),)
    ]
    write_json(Path(candidate.path()) / "summary.json", candidate_summary)
    write_training_families(StoragePath(candidate.path()), counts)
    for binding in held_out_sets:
        write_json(
            Path(recipe.selection_artifact(binding).path()) / "summary.json",
            selection_summary(20),
        )
    for binding in training | held_out_sets:
        name = binding.partition("@")[0]
        panel = StoragePath(recipe.selection_artifact(binding).path())
        write_fixture_selection_manifest(name, panel)
    return candidate


def write_fixture_selection_manifest(name: str, panel: StoragePath) -> None:
    manifest = pa.table({"task_id": ["fixture"], "task_digest": ["0" * 64]})
    with (panel / task_sets.SELECTION_MANIFEST_FILENAME).open("wb") as stream:
        pq.write_table(manifest, stream)
    pin_fixture_manifest(name, panel)


def pin_fixture_manifest(name: str, panel: StoragePath | Path) -> None:
    """Record a fixture set's manifest hash in its fixture lock, as `lock` does for a published set."""
    lock = task_sets.TASK_SETS_DIRECTORY / f"{name}.lock.json"
    content = task_sets.content_sha256(StoragePath(str(panel)))
    write_json(lock, {**json.loads(lock.read_text()), "content_sha256": content})


def source_provenance(monkeypatch):
    monkeypatch.setattr(
        Provenance, "capture", lambda *args, **kwargs: Provenance("tree-one", "commit-one", False, "branch", "test")
    )


def answer(task, score, *, tokens=1, error=None, low=0, high=1, status="verified"):
    row = deepcopy(NATIVE_RECORD["answer"])
    row.update(task_id=task, response_token_ids=[1] * tokens, exception_type=error)
    row["verification"].update(status=status, score=score, score_min=low, score_max=high)
    return row


def evaluation_task_rows(
    rows: Sequence[dict],
    *,
    attempt_id: str,
    step: int,
    evaluation: str,
    selection: SelectionManifest | None,
    normalized: Sequence[float | None] | None = None,
) -> list[EvaluationTaskRow]:
    by_task = defaultdict(list)
    for ordinal, row in enumerate(rows):
        verification = row.get("verification") or {}
        raw, low, high = (verification.get(key) for key in ("score", "score_min", "score_max"))
        score = normalized[ordinal] if normalized is not None else (raw - low) / (high - low)
        by_task[row["task_id"]].append(
            EvaluationAnswerRow(
                ordinal=ordinal,
                native_uid=str(ordinal),
                optimization_reward=row.get("score", 0.0),
                verifier_score=score,
                raw_verifier_score=raw,
                score_min=low,
                score_max=high,
                verification_status=verification.get("status"),
                passed=score == 1,
                outcome=Outcome.GRADED if score is not None else Outcome.UNAVAILABLE,
                error_type=row.get("exception_type"),
                error_treatment=row.get("error_treatment"),
                response_token_count=len(row["response_token_ids"]),
            )
        )
    return [
        EvaluationTaskRow(
            attempt_id=attempt_id,
            step=step,
            evaluation=evaluation,
            task_id=item,
            data_source="fixture",
            panel_name=selection.definition.name if selection else None,
            panel_version=selection.definition.version if selection else None,
            strata=selection.identity(item).strata if selection else TaskStrata(),
            task_digest=selection.tasks[item].task_digest if selection else None,
            score=sum(answer.verifier_score or 0.0 for answer in answers) / len(answers),
            outcome=Outcome.GRADED,
            error_type=None,
            answers=answers,
        )
        for item, answers in by_task.items()
    ]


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
        pin_fixture_manifest(binding.partition("@")[0], task_set)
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
                model_family=model,
            )
            step = recipe.run_step(preset, spec, tasks=recipe.selection_artifact(inputs.tasks) if inputs.tasks else None)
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
        state="succeeded",
        coordinator=None,
        receipt=None,
        attempt_started_at=None,
        retry_attempt=None,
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
            state=state,
            iris_job_id=f"{coordinator}/training" if coordinator else "/tests/native-run",
            started_at="2026-11-06T18:40:00+00:00",
            finished_at=completed_at if state in {"succeeded", "failed"} else None,
        )
        if coordinator:
            launch["run"]["coordinator_iris_job_id"] = coordinator
        result["provenance"].update(
            base_commit="commit-one",
            dirty=False,
            command_line=["unrelated-command", "--preset", "train-long"],
        )
        set_receipt_fields(native, receipt or {})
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
        started_at = attempt_started_at or result["started_at"]
        write_attempt(
            str(root / "exports"),
            AttemptRecord(
                run_id=run_id,
                attempt_id=attempt,
                index=identity,
                started_at=started_at,
                metrics_started_at=started_at,
            ),
        )
        if retry_attempt:
            alternate = deepcopy(launch)
            alternate["run"]["attempt_id"] = retry_attempt
            write_attempt(
                str(root / "exports"),
                AttemptRecord(run_id=run_id, attempt_id=retry_attempt, config=alternate, index=identity),
            )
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
                task_rows = evaluation_task_rows(
                    rows,
                    attempt_id=attempt,
                    step=step,
                    evaluation=evaluation_name,
                    selection=read_selection_manifest(str(directory)),
                )
                write_evaluations(str(root / "exports"), task_rows)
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
