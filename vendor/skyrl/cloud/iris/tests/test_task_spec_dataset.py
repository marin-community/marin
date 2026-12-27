"""Load canonical task rows into the rollout worker's execution contract."""

import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marinskyrl.agent_harnesses import PI_HARNESS
from omegaconf import OmegaConf
from rolloutengine.harness.assistant_prefix import ASSISTANT_PREFIX_HARNESS
from rolloutengine.validation import validate_spec
from shellbox.context import ShellboxContext
from shellbox.backends.daytona.lifetime import DaytonaLifetime
from shellbox.backends.daytona.machine import DaytonaMachineFactory
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.machine import HostImage
from shellbox.image import RegistryImage
from shellbox.backends.local.machine import matches_local_environment
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, Machine, MachineSpec
from shellbox.requirements import MachineRuntimeSpec
from skyrl_gym.rollout_specs import is_shell_harness
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset.tasks import SourceTaskDataset
from marinskyrl.agent_harnesses import PI_HARNESS
from skyrl_train.task_inputs import TaskInput, task_messages
from taskcompendium.convert.structure_closure import structure_closure_task
from taskcompendium.models import (
    GraderMachine,
    ConversationInput,
    EnvironmentRequirements,
    ResourceGroups,
    ScriptGrader,
    Source,
    TextMessage,
)
from shellbox.machine import CommandSemantics
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource
from tests.cpu.task_specs import NATIVE_ENVIRONMENT, SHELL_ENVIRONMENT, text_task
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast


class LocalAdmissionFactory:
    """Admission-only stand-in for the local backend, ignoring its host-image platform limits."""

    backend = Backend.LOCAL

    def matches(self, spec: MachineSpec) -> bool:
        # Only the platform limits differ: admission checks the remaining requirements as shipped.
        platform_spec = replace(
            spec,
            source=HostImage() if isinstance(spec.source, RegistryImage) else spec.source,
            required_image=None if isinstance(spec.source, RegistryImage) else spec.required_image,
        )
        return matches_local_environment(platform_spec)

    async def create(self, spec: MachineSpec) -> Machine:
        raise AssertionError(f"Admission must not acquire a machine: {spec}")


def _load(tmp_path: Path, tasks, families=None, **task_spec_overrides) -> list[TaskInput]:
    path = tmp_path / "tasks.parquet"
    rows = [{"task_spec": task.model_dump_json()} for task in tasks]
    if families is not None:
        rows = [{**row, FAMILY_COLUMN: family} for row, family in zip(rows, families, strict=True)]
    pq.write_table(pa.Table.from_pylist(rows), path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message.content }} {% endfor %}",
    )
    configs = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)
    configs["task_spec"].update(task_spec_overrides)
    dataset = SourceTaskDataset([str(path)], tokenizer, 128, num_workers=1, environment_configs=configs)
    return [row["input"] for row in dataset.collate_fn(list(dataset))]


FACTORIES = {
    "daytona": DaytonaMachineFactory(
        DaytonaLifetime(ttl_minutes=120, auto_stop_minutes=60, auto_delete_minutes=30),
        client_factory=lambda: pytest.fail("No sandbox may be created"),
    ),
    "local": LocalAdmissionFactory(),
}


def test_a_machine_is_requested_only_for_rows_that_need_one(tmp_path: Path):
    shell = text_task("shell-task", source="probes").model_copy(update={"environment_requirements": SHELL_ENVIRONMENT})
    output = text_task("output-task", source="probes").model_copy(update={"output_paths": ("/workspace/answer.txt",)})
    reply = text_task("reply-task", source="probes")
    inputs = _load(tmp_path, (shell, output, reply))
    loaded = [item.spec for item in inputs]
    assert [spec.task_machine is not None for spec in loaded] == [True, True, False]
    for spec in (loaded[0], loaded[2]):
        validate_spec(spec, ShellboxContext((ShellSimMachineFactory(),)))


def test_mixed_dataset_leaves_placement_to_the_worker_deployment(tmp_path: Path):
    simulated = text_task("simulated-task", source="mixed").model_copy(
        update={"environment_requirements": SHELL_ENVIRONMENT}
    )
    linux = text_task("linux-task", source="mixed").model_copy(
        update={"environment_requirements": NATIVE_ENVIRONMENT}
    )
    reply = text_task("reply-task", source="mixed")
    inputs = _load(tmp_path, (simulated, linux, reply), linux_task_resources={"cpus": 1, "storage_mb": 10240})
    loaded = [item.spec for item in inputs]
    assert loaded[0].task_machine.cpus is None and loaded[0].task_machine.storage_mb is None
    assert (loaded[1].task_machine.cpus, loaded[1].task_machine.storage_mb) == (1, 10240)
    validate_spec(loaded[0], ShellboxContext((ShellSimMachineFactory(),)))
    validate_spec(loaded[1], ShellboxContext((FACTORIES["daytona"],)))
    validate_spec(loaded[1], ShellboxContext((DockerMachineFactory(),)))
    validate_spec(loaded[2], ShellboxContext())


def test_dataset_harness_binding_keeps_agent_and_assistant_prefix_execution(tmp_path: Path):
    agent = text_task("agent-task", source="agent-source")
    ordinary = text_task("ordinary-task", source="ordinary-source")
    prefix = agent.model_copy(
        update={
            "id": "prefix-task",
            "context": ConversationInput(
                events=(TextMessage(role="user", content="Complete"), TextMessage(role="assistant", content='{"a":['))
            ),
        }
    )

    inputs = _load(tmp_path, (agent, ordinary, prefix), harness_by_dataset={"agent-source": PI_HARNESS})
    loaded = [item.spec for item in inputs]

    assert loaded[0].harness == PI_HARNESS
    assert is_shell_harness(loaded[1].harness)
    assert loaded[2].harness == ASSISTANT_PREFIX_HARNESS


def test_family_settings_separate_families_that_share_a_dataset(tmp_path: Path):
    tasks = [
        text_task(f"{family}-task", source="shared").model_copy(update={"environment_requirements": NATIVE_ENVIRONMENT})
        for family in ("taco", "if_calendar", "taskforge")
    ]
    by_family = {
        "taco": {"session": {"max_turns": 128}, "task_machine": {"network": "deny"}},
        "taskforge": {"session": {"max_turns": 128}},
    }

    defaults = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)["task_spec"]
    online = {**defaults["task_machine"], "network": "allow"}

    inputs = _load(tmp_path, tasks, ("taco", "if_calendar", "taskforge"), task_machine=online, by_family=by_family)
    taco, calendar, taskforge = (item.spec for item in inputs)

    assert [spec.limits.max_turns for spec in (taco, calendar, taskforge)] == [128, 1, 128]
    assert [spec.task_machine.network for spec in (taco, calendar, taskforge)] == ["deny", "allow", "allow"]


def test_canonical_rows_lower_at_load_and_admit_image_and_package_graders(tmp_path: Path):
    image = text_task("image-task", source="nvidia/Nemotron-RL-Ultra-Training-Blends").model_copy(
        update={
            "labels": {"subset_id": "competitive-coding"},
            "grader": ScriptGrader(
                argv=("sh", "/tests/grade.sh"),
                placement=GraderMachine(environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    docker_image="fixture@sha256:" + "0" * 64,
                )),
            )
        }
    )
    prefix = text_task("prefix-task", source="structure-closure").model_copy(
        update={
            "context": ConversationInput(
                events=(TextMessage(role="user", content="Complete"), TextMessage(role="assistant", content='{"a":['))
            ),
            "grader": ScriptGrader(
                argv=("python", "/tests/grade.py"),
                placement=GraderMachine(environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    packages_lock="s3://fixture/grader.lock",
                )),
            ),
        }
    )
    inputs = _load(tmp_path, (image, prefix))
    assert [(item.metadata.task_id, item.metadata.subset_id) for item in inputs] == [
        ("image-task", "competitive-coding"),
        ("prefix-task", "structure-closure"),
    ]
    loaded = [item.spec for item in inputs]
    assert is_shell_harness(loaded[0].harness)
    assert loaded[1].harness == ASSISTANT_PREFIX_HARNESS
    for spec in loaded:
        validate_spec(spec, ShellboxContext(FACTORIES.values()))


def test_curated_structure_closure_row_keeps_its_prefix_last(tmp_path: Path):
    extras = {"prefix": '{"a":[1', "expected": '{"a":[1,2]}', "format": "json"}
    config = inline_resource("config.json", json.dumps({"extras": extras}).encode())
    native = text_task("native-id", source="structure-closure").model_copy(
        update={"resources": ResourceGroups(verifier=(config,))}
    )
    payload = {
        "task": {**native.model_dump(mode="json"), "grader": {"kind": "session"}},
        "runtime": {"task_machine": None, "verifier_machine": None},
        "session": {"task_session": "structure_closure", "max_turns": 1},
    }
    # Curation sets source.dataset to the source repository, so it is not "structure-closure".
    release = Source(dataset="published/release", revision="b" * 40, row="train.parquet:7", importer_revision="1")
    curated = structure_closure_task(RawRow("curated-id", release, {"lowered_task_spec": json.dumps(payload)})).task

    spec = _load(tmp_path, (curated,))[0].spec

    assert task_messages(spec)[-1] == {"role": "assistant", "content": '{"a":[1'}
    assert spec.harness == ASSISTANT_PREFIX_HARNESS
    validate_spec(spec, ShellboxContext())


def test_required_backend_routes_task_and_verifier_machines(tmp_path: Path):
    local = text_task("local-task", source="math-tir-release").model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="fixture@sha256:" + "1" * 64,
                required_backend="local",
            ),
            "grader": ScriptGrader(
                argv=("sh", "/tests/grade.sh"),
                placement=GraderMachine(environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    docker_image="fixture@sha256:" + "1" * 64,
                )),
            ),
        }
    )
    graded_local = text_task("graded-local-task", source="math-tir-release").model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="fixture@sha256:" + "1" * 64,
            ),
            "grader": ScriptGrader(
                argv=("sh", "/tests/grade.sh"),
                placement=GraderMachine(environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    docker_image="fixture@sha256:" + "1" * 64,
                    required_backend="local",
                )),
            ),
        }
    )
    unpinned = text_task("unpinned-task", source="math-tir-release")
    inputs = _load(tmp_path, (local, graded_local, unpinned))
    loaded = [item.spec for item in inputs]
    # The actor's declared backend selects the task machine; the verifier's settings come
    # from the grader's own declaration, overriding the verifier templates when it declares one.
    template = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)["task_spec"][
        "task_machine_by_backend"
    ]["local"]
    verifier_template = OmegaConf.to_container(
        get_default_config().environment.task_sessions, resolve=True
    )["task_spec"]["verifier_machine"]
    image_verifier_resources = OmegaConf.to_container(
        get_default_config().environment.task_sessions, resolve=True
    )["task_spec"]["image_verifier_resources"]
    assert loaded[0].task_machine == MachineRuntimeSpec.model_validate(template)
    # The grader did not declare a backend, so the verifier keeps the default verifier
    # settings with the image-verifier resource fill for an image-backed grader.
    assert loaded[0].verifier_machine == MachineRuntimeSpec.model_validate(
        {**verifier_template, **image_verifier_resources}
    )
    default_task_machine = OmegaConf.to_container(
        get_default_config().environment.task_sessions, resolve=True
    )["task_spec"]["task_machine"]
    assert loaded[1].task_machine == MachineRuntimeSpec.model_validate(default_task_machine)
    assert loaded[1].verifier_machine == MachineRuntimeSpec.model_validate(template)
    assert loaded[2].task_machine is None
    validate_spec(loaded[0], ShellboxContext(FACTORIES.values()))
    validate_spec(loaded[1], ShellboxContext(FACTORIES.values()))
    validate_spec(loaded[2], ShellboxContext(FACTORIES.values()))


def test_default_config_admits_a_daytona_task(tmp_path: Path):
    daytona = text_task("daytona-task", source="math-tir-release").model_copy(
        update={"environment_requirements": NATIVE_ENVIRONMENT.model_copy(update={"required_backend": "daytona"})}
    )

    (loaded,) = _load(tmp_path, (daytona,))

    validate_spec(loaded.spec, ShellboxContext((FACTORIES["daytona"],)))


def test_required_backend_without_a_template_is_refused(tmp_path: Path):
    local = text_task("local-task", source="math-tir-release").model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="fixture@sha256:" + "1" * 64,
                required_backend="local",
            )
        }
    )
    with pytest.raises(ValueError, match="No task_machine_by_backend template serves the required local backend"):
        _load(tmp_path, (local,), task_machine_by_backend={})
