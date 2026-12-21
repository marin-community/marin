"""Iris task settings for sandbox backends and remote graders."""

import json
from pathlib import Path
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from omegaconf import OmegaConf
from rolloutengine.models import TASK_ROLLOUT_COLUMN
from shellbox.backends.daytona import snapshot
from shellbox.deployment import DAYTONA_EGRESS
from shellbox.machine import CommandSemantics, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from skyrl_gym.rollout_specs import rollout_spec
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
from cloud.iris.tests.launch_config_fixtures import raw_launch_config


class FixtureTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1] * (2048 if any("long prompt" in str(message.get("content")) for message in messages) else 1)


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
            "daytona": {"api_key_env": "TRAIN_TEST_KEY"},
            "evaluation_backend_options": {"daytona": {"api_key_env": "EVAL_TEST_KEY"}},
            "remote_judge": {"base_url": "https://api.together.ai/v1", "api_key_env": "JUDGE_TEST_KEY"},
        }
    }
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("TRAIN_TEST_KEY", "train-test")
    monkeypatch.setenv("EVAL_TEST_KEY", "eval-test")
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


@pytest.mark.parametrize(
    "route",
    [
        "shellsim", "declarative", "daytona_actor", "daytona_verifier", "canonical_verifier",
        "evaluation_override", "evaluation_profile", "json_shellsim", "jsonl_daytona", "purge_failure",
        "eval_subsample", "prompt_filter", "direct_train", "direct_eval", "invalid_absolute", "invalid_parent",
    ],
)
def test_snapshot_preflight_precedes_iris_submission(tmp_path, monkeypatch, caplog, route):
    daytona_routes = {"eval_subsample", "prompt_filter", "direct_train", "direct_eval"}
    path, spec = _write_preflight_task(tmp_path, "daytona_actor" if route in daytona_routes else route)
    monkeypatch.setattr(preflight, "_policy_tokenizer", lambda _config: FixtureTokenizer())
    raw = raw_launch_config()
    raw["run"]["submission"] = "detach"
    raw["inputs"]["data_kind"] = "parquet"
    source = {
        "kind": "directory",
        "uri": str(tmp_path),
        "identity": "local-fixture",
        "local_path": str(tmp_path),
        "relative_path": path.name,
    }
    raw["inputs"]["train_data"] = [source]
    raw["skyrl"]["data"] = {"kind": "parquet", "train_data": [], "val_data": []}
    raw["skyrl"]["environment"] = {
        "task_sessions": {
            "factory_order": ["shellsim", "daytona"],
            "daytona": {
                "api_key_env": "TRAIN_TEST_KEY",
                "image_build": "declarative" if route == "declarative" else "snapshot",
            },
        }
    }
    expected_key = "train-test"
    if route in {"evaluation_override", "evaluation_profile"}:
        raw["inputs"]["train_data"] = []
        raw["inputs"]["validation_data"] = [source]
        raw["skyrl"]["trainer"]["eval_interval"] = 1
        raw["skyrl"]["environment"]["task_sessions"]["evaluation_backend_options"] = {
            "daytona": {"api_key_env": "EVAL_TEST_KEY"}
        }
        expected_key = "eval-test"
        monkeypatch.setenv("EVAL_TEST_KEY", expected_key)
        if route == "evaluation_profile":
            raw["run"]["export_hf"] = False
            primary_path = tmp_path / "shellsim.parquet"
            primary = spec.model_copy(update={
                "task": spec.task.model_copy(update={"grader": NoGrader(reason="ShellSim fixture")}),
                "verifier_machine": None,
            })
            pq.write_table(pa.table({TASK_ROLLOUT_COLUMN: [primary.model_dump_json()]}), primary_path)
            raw["inputs"]["validation_data"] = [{**source, "relative_path": primary_path.name}]
            raw["skyrl"]["trainer"]["callbacks"] = [{
                "type": "evaluation",
                "additional_evaluations": {"daytona": {"data_files": [str(path)]}},
            }]
    if route in {"direct_train", "direct_eval"}:
        raw["inputs"]["train_data"] = []
        key = "train_data" if route == "direct_train" else "val_data"
        raw["skyrl"]["data"][key] = [str(path)]
        if route == "direct_eval":
            raw["skyrl"]["trainer"]["eval_interval"] = 1
    if route in {"eval_subsample", "prompt_filter"}:
        shellsim_path = tmp_path / "shellsim"
        shellsim_path.mkdir()
        _, shellsim = _write_preflight_task(shellsim_path, "shellsim")
        shellsim = shellsim.model_copy(update={"task": shellsim.task.model_copy(update={"id": "shellsim"})})
        if route == "prompt_filter":
            context = ConversationInput(events=(TextMessage(role="user", content="long prompt"),))
            spec = spec.model_copy(update={"task": spec.task.model_copy(update={"context": context})})
        pq.write_table(
            pa.table({TASK_ROLLOUT_COLUMN: [shellsim.model_dump_json(), spec.model_dump_json()]}), path
        )
        if route == "eval_subsample":
            raw["run"]["seed"] = 0  # The seeded one-row subset selects the first row.
            raw["skyrl"]["trainer"].update(eval_interval=1, eval_num_prompts=1)
            raw["inputs"]["train_data"] = []
            raw["inputs"]["validation_data"] = [source]
    if route in {"invalid_absolute", "invalid_parent"}:
        def unexpected_load(*_args, **_kwargs):
            pytest.fail("Invalid sources must be rejected before loading prompts")

        monkeypatch.setattr(preflight, "SourceTaskDataset", unexpected_load)
    if route == "invalid_absolute":
        source["relative_path"] = str(path)
    if route == "invalid_parent":
        source["relative_path"] = str(Path("unused") / ".." / path.name)
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("TRAIN_TEST_KEY", "train-test")

    events = []
    fake_daytona = object()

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
        if route == "purge_failure":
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

    caplog.set_level("INFO", logger=preflight.__name__)
    if route in {"invalid_absolute", "invalid_parent"}:
        with pytest.raises(ValueError, match="must stay below its source root"):
            launcher.IrisBackend().launch(config_path)
        assert events == []
    elif route == "purge_failure":
        with pytest.raises(RuntimeError, match="snapshot inventory unavailable"):
            launcher.IrisBackend().launch(config_path)
        assert events == ["connect", "purge"]
    else:
        assert launcher.IrisBackend().launch(config_path).job_state == "submitted"
        if route in {"shellsim", "declarative", "json_shellsim", "eval_subsample", "prompt_filter"}:
            assert events == ["submit"]
        else:
            assert events == ["connect", "purge", "submit"]
            assert "kept=10" in caplog.text
