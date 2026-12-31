"""Iris task settings for sandbox backends and remote graders."""

import json
import sys
from pathlib import Path
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from loguru import logger
from omegaconf import OmegaConf
from rolloutengine.models import TASK_ROLLOUT_COLUMN
from shellbox.backends.daytona import snapshot
from shellbox.deployment import DAYTONA_EGRESS
from shellbox.machine import CommandSemantics, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from skyrl_gym.rollout_specs import rollout_spec
from transformers import AutoTokenizer
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    NoGrader,
    PlainText,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)

import cloud.iris.daytona_preflight as preflight
import cloud.iris.iris_backend as launcher
from cloud.iris import task_runtime
from cloud.iris.tests.launch_config_fixtures import raw_launch_config


TRAIN_CREDENTIAL = "TRAIN_TEST_KEY"
EVAL_CREDENTIAL = "EVAL_TEST_KEY"
LONG_PROMPT = "long prompt"


class FixtureTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1] * (2048 if any(LONG_PROMPT in str(message.get("content")) for message in messages) else 1)


def test_unlisted_daytona_needs_no_credentials(monkeypatch):
    monkeypatch.delenv("UNUSED_DAYTONA_KEY", raising=False)
    sessions = OmegaConf.create(
        {"factory_order": ["shellsim"], "daytona": {"api_key_env": "UNUSED_DAYTONA_KEY", "ttl_minutes": 60}}
    )
    config = OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {"environment": {"task_sessions": sessions}},
        }
    )

    settings = launcher.config_task_settings(config)
    assert settings.environment == {}
    assert not settings.egress_allow


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("backend", ["remote_judge", "daytona"])
def test_backend_secret_is_resolved_for_training_without_mutating_launch_config(monkeypatch, export, backend):
    config = OmegaConf.create(
        {
            "runtime": {
                "entrypoint": launcher.CHECKPOINT_EXPORT_ENTRYPOINT if export else "train",
                "task_env": {"SETTING": 1},
            },
            "skyrl": {
                "environment": {
                    "task_sessions": {
                        "factory_order": ["daytona"] if backend == "daytona" else ["shellsim"],
                        backend: {
                            "api_key_env": "JUDGE_TEST_KEY",
                            **({"base_url": "https://judge.example.org/v1"} if backend == "remote_judge" else {}),
                        },
                    }
                }
            },
        }
    )
    serialized = OmegaConf.to_yaml(config)
    monkeypatch.setenv("JUDGE_TEST_KEY", "secret-at-submission")
    monkeypatch.setenv("UNRELATED_SECRET", "do-not-forward")
    settings = launcher.config_task_settings(config)
    assert settings.environment == {"SETTING": "1"}
    assert settings.secrets == ({} if export else {"JUDGE_TEST_KEY": "secret-at-submission"})
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("JUDGE_TEST_KEY")
    if export:
        assert launcher.config_task_settings(config) == settings
    else:
        with pytest.raises(ValueError, match="JUDGE_TEST_KEY"):
            launcher.config_task_settings(config)


def test_task_rollouts_forward_separate_training_and_evaluation_credentials(monkeypatch):
    config = OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {
                "environment": {
                    "task_sessions": {
                        "factory_order": ["daytona"],
                        "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
                        "evaluation_backend_options": {"daytona": {"api_key_env": "EVAL_ORG_KEY"}},
                    }
                },
            },
        }
    )
    serialized = OmegaConf.to_yaml(config)
    monkeypatch.setenv("DAYTONA_RL_API_KEY", "rl-credential")
    monkeypatch.setenv("EVAL_ORG_KEY", "eval-credential")
    monkeypatch.setenv("DAYTONA_API_KEY", "generic-credential")
    assert launcher.config_task_settings(config).secrets == {
        "DAYTONA_RL_API_KEY": "rl-credential",
        "EVAL_ORG_KEY": "eval-credential",
    }
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("EVAL_ORG_KEY")
    with pytest.raises(ValueError, match="EVAL_ORG_KEY"):
        launcher.config_task_settings(config)


def test_launch_declares_daytona_and_remote_judge_hosts(tmp_path, monkeypatch):
    raw = raw_launch_config()
    raw["skyrl"]["data"] = {"train_data": [], "val_data": []}
    raw["run"]["submission"] = "detach"
    raw["skyrl"]["environment"] = {
        "task_sessions": {
            "factory_order": ["daytona"],
            "daytona": {"api_key_env": TRAIN_CREDENTIAL},
            "evaluation_backend_options": {"daytona": {"api_key_env": EVAL_CREDENTIAL}},
            "remote_judge": {"base_url": "https://api.together.ai/v1", "api_key_env": "JUDGE_TEST_KEY"},
        }
    }
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv(TRAIN_CREDENTIAL, "train-test")
    monkeypatch.setenv(EVAL_CREDENTIAL, "eval-test")
    monkeypatch.setenv("JUDGE_TEST_KEY", "judge-test")
    submitted = {}

    def submit(**kwargs):
        submitted.update(kwargs)
        return SimpleNamespace(job_id="/user/smoke")

    @contextmanager
    def submission_client(*_args):
        yield SimpleNamespace(submit=submit), None

    monkeypatch.setattr(launcher, "submission_client", submission_client)
    monkeypatch.setattr(launcher, "find_project_root", lambda _path: tmp_path)
    assert launcher.IrisBackend().launch(config_path).job_state == "submitted"
    assert set(submitted["egress_allow"]) == {*DAYTONA_EGRESS, "api.together.ai"}

def _write_preflight_task(tmp_path, route):
    linux = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="fixture@sha256:" + "0" * 64,
    )
    shellsim = EnvironmentRequirements(
        command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell", "filesystem")
    )
    verifier = route in {"daytona_verifier", "canonical_verifier", "evaluation_override", "evaluation_profile", "purge_failure"}
    task = TaskSpec(
        id="fixture",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Question"),)),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        environment_requirements=linux if route in {"daytona_actor", "declarative", "jsonl_daytona"} else shellsim,
        grader=(
            ScriptGrader(placement=GraderMachine(environment=linux), argv=("true",))
            if verifier
            else NoGrader(reason="Fixture has no verifier")
        ),
    )
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        startup_timeout=5,
        cleanup_timeout=5,
    )
    spec = rollout_spec(
        task,
        {
            "task_session": "shellbox",
            "max_turns": 2,
            "max_total_tokens": None,
            "model_turn_timeout": 5,
            "tool_turn_timeout": 5,
            "total_turn_timeout": None,
            "attempt_timeout": None,
            "verifier_timeout": 5,
            "cleanup_timeout": 5,
        },
        task_machine=runtime,
        verifier_machine=runtime if verifier else None,
    )
    path = tmp_path / "rows.parquet"
    row = (
        {"task_spec": task.model_dump_json()}
        if route == "canonical_verifier"
        else {TASK_ROLLOUT_COLUMN: spec.model_dump_json()}
    )
    if route == "json_shellsim":
        path = path.with_suffix(".json")
        path.write_text(json.dumps([row]))
    elif route == "jsonl_daytona":
        path = path.with_suffix(".jsonl")
        path.write_text(json.dumps(row) + "\n")
    else:
        pq.write_table(pa.Table.from_pylist([row]), path)
    return path, spec


def _preflight_config(path):
    raw = raw_launch_config()
    raw["run"]["submission"] = "detach"
    raw["inputs"]["data_kind"] = "parquet"
    raw["inputs"]["train_data"] = [{
        "kind": "directory",
        "uri": str(path.parent),
        "identity": "local-fixture",
        "local_path": str(path.parent),
        "relative_path": path.name,
    }]
    raw["skyrl"]["data"] = {"kind": "parquet", "train_data": [], "val_data": []}
    raw["skyrl"]["environment"] = {
        "task_sessions": {
            "factory_order": ["shellsim", "daytona"],
            "daytona": {"api_key_env": TRAIN_CREDENTIAL, "image_build": "snapshot"},
        }
    }
    return raw


@pytest.fixture
def preflight_launch(tmp_path, monkeypatch):
    events = []
    fake_daytona = object()
    monkeypatch.setenv(TRAIN_CREDENTIAL, "train-test")
    monkeypatch.setenv(EVAL_CREDENTIAL, "eval-test")

    @asynccontextmanager
    async def connect():
        events.append("connect")
        yield fake_daytona

    def client_factory(connection):
        assert connection.api_key == expected_key
        return connect

    async def purge(client):
        assert client is fake_daytona
        events.append("purge")
        if fail_purge:
            raise RuntimeError("snapshot inventory unavailable")
        return snapshot.SnapshotPurgeReport(
            deleted=("old",), skipped=(), unclassified=(), remaining=(), referenced=(), fresh_count=10
        )

    def submit(**_kwargs):
        events.append("submit")
        return SimpleNamespace(job_id="/user/smoke")

    @contextmanager
    def submission_client(*_args):
        yield SimpleNamespace(submit=submit), None

    monkeypatch.setattr(preflight.DaytonaConnection, "client_factory", client_factory)
    monkeypatch.setattr(snapshot, "purge_stale_snapshots", purge)
    monkeypatch.setattr(launcher, "submission_client", submission_client)
    monkeypatch.setattr(launcher, "find_project_root", lambda _path: tmp_path)

    def launch(raw, *, credential="train-test", purge_fails=False, real_tokenizer=False):
        nonlocal expected_key, fail_purge
        expected_key, fail_purge = credential, purge_fails
        if not real_tokenizer:
            monkeypatch.setattr(preflight, "_policy_tokenizer", lambda _config: FixtureTokenizer())
        config_path = tmp_path / "launch.yaml"
        config_path.write_text(yaml.safe_dump(raw))
        assert launcher.IrisBackend().launch(config_path).job_state == "submitted"

    expected_key, fail_purge = "train-test", False
    return launch, events


@pytest.mark.parametrize(
    "route",
    [
        "shellsim", "declarative", "daytona_actor", "daytona_verifier", "canonical_verifier",
        "evaluation_override", "evaluation_profile", "json_shellsim", "jsonl_daytona", "purge_failure",
    ],
)
def test_snapshot_preflight_precedes_iris_submission(tmp_path, preflight_launch, route):
    path, spec = _write_preflight_task(tmp_path, route)
    raw = _preflight_config(path)
    expected_key = "train-test"
    if route == "declarative":
        raw["skyrl"]["environment"]["task_sessions"]["daytona"]["image_build"] = "declarative"
    if route in {"evaluation_override", "evaluation_profile"}:
        raw["inputs"]["validation_data"] = raw["inputs"]["train_data"]
        raw["inputs"]["train_data"] = []
        raw["skyrl"]["trainer"]["eval_interval"] = 1
        raw["skyrl"]["environment"]["task_sessions"]["evaluation_backend_options"] = {
            "daytona": {"api_key_env": EVAL_CREDENTIAL}
        }
        expected_key = "eval-test"
        if route == "evaluation_profile":
            raw["run"]["export_hf"] = False
            primary_path = tmp_path / "shellsim.parquet"
            primary = spec.model_copy(update={
                "task": spec.task.model_copy(update={"grader": NoGrader(reason="ShellSim fixture")}),
                "verifier_machine": None,
            })
            pq.write_table(pa.table({TASK_ROLLOUT_COLUMN: [primary.model_dump_json()]}), primary_path)
            raw["inputs"]["validation_data"][0]["relative_path"] = primary_path.name
            raw["skyrl"]["trainer"]["callbacks"] = [{
                "type": "evaluation",
                "additional_evaluations": {"daytona": {"data_files": [str(path)]}},
            }]
    launch, events = preflight_launch
    if route == "purge_failure":
        with pytest.raises(RuntimeError, match="snapshot inventory unavailable"):
            launch(raw, purge_fails=True)
        assert events == ["connect", "purge"]
        return
    launch(raw, credential=expected_key)
    expected = ["submit"] if route in {"shellsim", "declarative", "json_shellsim"} else ["connect", "purge", "submit"]
    assert events == expected


@pytest.mark.parametrize("split", ["train_data", "val_data"])
def test_preflight_uses_direct_recipe_files(tmp_path, preflight_launch, split):
    path, _ = _write_preflight_task(tmp_path, "daytona_actor")
    raw = _preflight_config(path)
    raw["inputs"]["train_data"] = []
    raw["skyrl"]["data"][split] = [str(path)]
    if split == "val_data":
        raw["skyrl"]["trainer"]["eval_interval"] = 1

    launch, events = preflight_launch
    launch(raw)
    assert events == ["connect", "purge", "submit"]


@pytest.mark.parametrize("selection", ["eval_subsample", "prompt_filter"])
def test_preflight_skips_daytona_when_selected_rows_use_shellsim(tmp_path, preflight_launch, selection):
    path, daytona = _write_preflight_task(tmp_path, "daytona_actor")
    _, shellsim = _write_preflight_task(tmp_path, "shellsim")
    shellsim = shellsim.model_copy(update={"task": shellsim.task.model_copy(update={"id": "shellsim"})})
    raw = _preflight_config(path)
    if selection == "prompt_filter":
        context = ConversationInput(events=(TextMessage(role="user", content=LONG_PROMPT),))
        daytona = daytona.model_copy(update={"task": daytona.task.model_copy(update={"context": context})})
    else:
        raw["run"]["seed"] = 0  # The seeded one-row subset selects the first row.
        raw["skyrl"]["trainer"].update(eval_interval=1, eval_num_prompts=1)
        raw["inputs"]["validation_data"] = raw["inputs"]["train_data"]
        raw["inputs"]["train_data"] = []
    pq.write_table(pa.table({TASK_ROLLOUT_COLUMN: [shellsim.model_dump_json(), daytona.model_dump_json()]}), path)

    launch, events = preflight_launch
    launch(raw)
    assert events == ["submit"]


@pytest.mark.parametrize("source_path", ["absolute", "parent"])
def test_preflight_validates_directory_path_before_reading(tmp_path, monkeypatch, preflight_launch, source_path):
    path, _ = _write_preflight_task(tmp_path, "daytona_actor")
    raw = _preflight_config(path)
    invalid_path = path if source_path == "absolute" else Path("unused") / ".." / path.name
    raw["inputs"]["train_data"][0]["relative_path"] = str(invalid_path)

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("Invalid sources must be rejected before loading prompts")

    monkeypatch.setattr(preflight.SourceTaskDataset, "from_config", unexpected_load)
    launch, events = preflight_launch
    with pytest.raises(ValueError, match="must stay below its source root"):
        launch(raw)
    assert events == []


@pytest.mark.parametrize("staged", [False, True])
def test_preflight_refuses_tokenizers_that_require_custom_code(tmp_path, monkeypatch, preflight_launch, staged):
    path, _ = _write_preflight_task(tmp_path, "daytona_actor")
    raw = _preflight_config(path)
    if staged:
        monkeypatch.setattr(task_runtime, "load_model_manifest", lambda _uri: object())
        monkeypatch.setattr(task_runtime, "stage_model_metadata", lambda *_: None)
        monkeypatch.setattr(task_runtime, "_require_tokenizer_metadata", lambda *_: None)
    else:
        raw["inputs"]["model"].update(tokenizer_uri="fixture/tokenizer")

    def reject_custom_tokenizer(_source, *, trust_remote_code, **_kwargs):
        assert trust_remote_code is False
        raise ValueError("Fixture requires custom tokenizer code")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", reject_custom_tokenizer)
    launch, events = preflight_launch
    with pytest.raises(ValueError, match="requires custom tokenizer code"):
        launch(raw, real_tokenizer=True)
    assert events == []


def test_embedded_tokenizer_uses_pinned_worker_revision(tmp_path, monkeypatch, preflight_launch):
    path, daytona = _write_preflight_task(tmp_path, "daytona_actor")
    _, shellsim = _write_preflight_task(tmp_path, "shellsim")
    shellsim = shellsim.model_copy(update={"task": shellsim.task.model_copy(update={"id": "shellsim"})})
    context = ConversationInput(events=(TextMessage(role="user", content=LONG_PROMPT),))
    daytona = daytona.model_copy(update={"task": daytona.task.model_copy(update={"context": context})})
    pq.write_table(pa.table({TASK_ROLLOUT_COLUMN: [shellsim.model_dump_json(), daytona.model_dump_json()]}), path)
    raw = _preflight_config(path)
    revision = "a" * 40
    raw["inputs"]["model"].update(
        uri="fixture/model", local_path="fixture/model", identity=revision, tokenizer_uri=None, tokenizer_revision=None
    )

    def create(_path, *, revision, **_kwargs):
        context_budget = raw["skyrl"]["context_budget"]
        budget = context_budget["request_window_tokens"] - context_budget["max_new_tokens_per_turn"]
        if revision is not None:
            assert revision == raw["inputs"]["model"]["identity"]

        def tokenize(messages, **_kwargs):
            is_long = any(LONG_PROMPT in str(message.get("content")) for message in messages)
            return [1] * (budget + int(revision is not None) if is_long else 1)

        return SimpleNamespace(apply_chat_template=tokenize)

    monkeypatch.setattr(preflight, "create_tokenizer", create)
    launch, events = preflight_launch
    launch(raw, real_tokenizer=True)
    assert events == ["submit"]


@pytest.mark.parametrize(
    ("daytona_first", "evaluate", "reuse", "expected"),
    [
        (False, False, False, ["submit"]),
        (True, False, False, ["connect", "purge", "submit"]),
        (False, True, False, ["connect", "purge", "submit"]),
        (True, False, True, ["submit"]),
    ],
)
def test_preflight_matches_mismatch_probe_row_selection(
    tmp_path, preflight_launch, daytona_first, evaluate, reuse, expected
):
    path, daytona = _write_preflight_task(tmp_path, "daytona_actor")
    _, shellsim = _write_preflight_task(tmp_path, "shellsim")
    shellsim = shellsim.model_copy(update={"task": shellsim.task.model_copy(update={"id": "shellsim"})})
    rows = (daytona, shellsim) if daytona_first else (shellsim, daytona)
    pq.write_table(pa.table({TASK_ROLLOUT_COLUMN: [row.model_dump_json() for row in rows]}), path)

    raw = _preflight_config(path)
    raw["run"].update(export_hf=False, seed=1)  # A seeded one-row subset selects the second row.
    raw["inputs"]["validation_data"] = raw["inputs"]["train_data"]
    if not reuse:
        raw["inputs"]["train_data"] = []
    raw["skyrl"]["trainer"].update(
        eval_interval=int(evaluate),
        eval_num_prompts=1 if evaluate or daytona_first else None,
        mismatch_probe={
            "enabled": True,
            "prompts": {"count": 1, "samples_per_prompt": 2},
            "seed": 17,
            "updates": 0,
            "archive_uri": "s3://fixture/probe",
            "reuse_probe": "s3://fixture/reused" if reuse else None,
        },
    )
    raw["skyrl"]["generator"].update(
        sampling_params={"temperature": 1.0, "logprobs": 0},
        engine_init_kwargs={"logprobs_mode": "processed_logprobs", "generation_config": "vllm"},
    )

    launch, events = preflight_launch
    launch(raw)
    assert events == expected


def test_preflight_reports_purge_counts_on_stderr(tmp_path, preflight_launch, capsys):
    path, _ = _write_preflight_task(tmp_path, "daytona_actor")
    launch, _ = preflight_launch
    handler = logger.add(sys.stderr, level="INFO")
    try:
        launch(_preflight_config(path))
    finally:
        logger.remove(handler)
    output = capsys.readouterr()
    assert "deleted=1" in output.err
    assert "kept=10" in output.err
    assert "Daytona snapshot preflight" not in output.out
