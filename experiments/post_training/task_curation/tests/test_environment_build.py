# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The backend stage bakes declared setups into digest-pinned images before controls.

A declared setup may install Debian or Python packages, and the control sandboxes run
with the network denied: the declared environment is built into a digest-pinned image
in-region through the maintained taskforge Iris image builder (the census image
machinery's route), and the controls run offline on that image. The build context keeps
the declared base and replays the declared setup commands verbatim, with the setup's
lock files baked at the paths they install from.
"""


from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    ExecutionRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierCommand,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.sandbox.image_builder import RegistryCredential

from experiments.post_training.task_curation.ingest_stages.environment_build import (
    ROLLOUT_REPOSITORY,
    bake_environment,
    environment_image,
    referenced_lock_paths,
    rewrite_baked,
    setup_resource_files,
    write_context,
)

PINNED_BASE = "python:3.10-slim@sha256:" + "7" * 64
ACTOR_LOCK = "actor-lock-bytes"
GRADER_LOCK = "grader-lock-bytes"
BUILT = f"ghcr.io/{ROLLOUT_REPOSITORY}@sha256:{'e' * 64}"


def _credential() -> RegistryCredential:
    return RegistryCredential(registry="ghcr.io", user="publisher", password="unused")


def mix_task(*, setup: tuple[str, ...], grader_setup: tuple[str, ...]) -> TaskSpec:
    actor_environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        setup_commands=setup,
    )
    grader_environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        setup_commands=grader_setup,
    )
    return TaskSpec(
        id="task-0",
        source=Source(dataset="fixture/mix", revision="a" * 40, row="row-0", importer_revision="a" * 40),
        context=ConversationInput(events=(TextMessage(role="user", content="Solve it."),)),
        environment_requirements=actor_environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("pytest",),
            environment=grader_environment,
            collect=(VerifierCommand(argv=("true",), cwd="/"),),
            timeout=600.0,
        ),
        resources=ResourceGroups(
            worker=(_lock_resource("locks/actor.lock", ACTOR_LOCK),),
            verifier=(_lock_resource("locks/grader.lock", GRADER_LOCK),),
        ),
    )


def _lock_resource(path: str, data: str):
    return inline_resource(path, data.encode())


def test_referenced_lock_paths() -> None:
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        setup_commands=(
            "python3 -m pip install --break-system-packages --require-hashes -r /locks/actor.lock",
            "python3 -m pip install --break-system-packages --require-hashes -r /tests/locks/grader.lock",
        ),
    )
    assert referenced_lock_paths(environment) == ("/locks/actor.lock", "/tests/locks/grader.lock")


def test_write_context_runs_apt_setups_noninteractive(tmp_path):
    """A declared apt step bakes build-scoped noninteractive: a conffile prompt cannot
    hang the non-tty in-region build, the declared command replays verbatim, and the
    pushed image carries no added runtime env variable."""
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        setup_commands=("apt-get update && apt-get install -y python3 python3-pip",),
    )
    dockerfile = write_context(environment, {}, tmp_path)
    assert dockerfile.startswith(f"FROM {PINNED_BASE}\nARG DEBIAN_FRONTEND=noninteractive\n")
    assert "RUN apt-get update && apt-get install -y python3 python3-pip" in dockerfile
    assert "ENV DEBIAN_FRONTEND" not in dockerfile


def test_write_context_apt_detection_matches_shell_words_only(tmp_path):
    """``/usr/bin/apt-get`` matches; ``adapt`` and ``snappy`` never add the ARG."""
    apt_environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        setup_commands=("/usr/bin/apt-get install -y git",),
    )
    assert "ARG DEBIAN_FRONTEND=noninteractive" in write_context(apt_environment, {}, tmp_path)
    plain_environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        setup_commands=("echo adaptable snappy", "python3 -m pip install -r /locks/actor.lock"),
    )
    assert "DEBIAN_FRONTEND" not in write_context(plain_environment, {}, tmp_path)


def test_write_context_without_apt_has_no_arg_line(tmp_path):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=PINNED_BASE,
        setup_commands=("python3 -m pip install --require-hashes -r /locks/actor.lock",),
    )
    dockerfile = write_context(environment, {"/locks/actor.lock": ACTOR_LOCK.encode()}, tmp_path)
    assert "DEBIAN_FRONTEND" not in dockerfile
    assert "COPY locks/actor.lock /locks/actor.lock" in dockerfile


def _captured_build(monkeypatch, *, image: str = BUILT) -> dict:
    pushed = {}

    def fake_publish(context, repository, *, controller_url, credential):
        for name in ("locks/actor.lock", "tests/locks/grader.lock"):
            if (context / name).exists():
                pushed[name] = (context / name).read_bytes()
        pushed["dockerfile"] = (context / "Dockerfile").read_text()
        return image

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.publish_with_builder",
        fake_publish,
    )
    return pushed


def test_environment_image_replays_the_declared_setup(monkeypatch) -> None:
    """The build keeps the declared base and setup verbatim, with the lock files baked
    at the paths the setup installs from; the reference is digest-pinned."""
    pushed = _captured_build(monkeypatch)
    task = mix_task(
        setup=(
            "(cd /app && apt-get update && apt-get install -y git)",
            "python3 -m pip install --no-cache-dir --break-system-packages --require-hashes -r /locks/actor.lock",
        ),
        grader_setup=(
            "python3 -m pip install --no-cache-dir --break-system-packages --require-hashes -r /tests/locks/grader.lock",
        ),
    )
    environment = task.environment_requirements
    files = {"/locks/actor.lock": ACTOR_LOCK.encode(), "/tests/locks/grader.lock": GRADER_LOCK.encode()}
    reference, identity = environment_image(
        environment, files, repository=ROLLOUT_REPOSITORY, controller_url="http://controller", credential=_credential()
    )
    assert reference == BUILT
    dockerfile = pushed["dockerfile"]
    assert dockerfile.startswith(f"FROM {PINNED_BASE}\n")
    assert "ENV PIP_IGNORE_INSTALLED=1" in dockerfile
    assert "COPY locks/actor.lock /locks/actor.lock" in dockerfile
    assert "COPY tests/locks/grader.lock /tests/locks/grader.lock" in dockerfile
    assert "apt-get update && apt-get install -y git" in dockerfile
    assert "--require-hashes -r /locks/actor.lock" in dockerfile
    assert pushed["locks/actor.lock"] == ACTOR_LOCK.encode()
    assert pushed["tests/locks/grader.lock"] == GRADER_LOCK.encode()
    assert identity


def test_bake_environment_rewrites_both_roles(monkeypatch) -> None:
    """The actor and grader environments are rewritten to built images with their setup
    cleared; the declared bytes are untouched inside the build. The grader machine
    stages the actor machine's resources too — a workspace grader replays the actor
    setup — so its build carries the actor lock beside its verifier resources."""
    grader_files: list[tuple[str, ...]] = []
    real_write = write_context

    def spying_write(environment, files, directory):
        grader_files.append(tuple(sorted(files)))
        return real_write(environment, files, directory)

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.write_context", spying_write
    )
    _captured_build(monkeypatch)
    task = mix_task(
        setup=(
            "(cd /app && apt-get update && apt-get install -y git)",
            "python3 -m pip install --no-cache-dir --break-system-packages --require-hashes -r /locks/actor.lock",
        ),
        grader_setup=(
            "python3 -m pip install --no-cache-dir --break-system-packages --require-hashes -r /tests/locks/grader.lock",
        ),
    )
    task, actor_entry = bake_environment(
        task, grader=False, controller_url="http://controller", credential=_credential()
    )
    assert actor_entry["role"] == "actor" and actor_entry["identity"]
    assert task.environment_requirements.docker_image == BUILT
    assert task.environment_requirements.setup_commands == ()
    task, grader_entry = bake_environment(
        task, grader=True, controller_url="http://controller", credential=_credential()
    )
    assert grader_entry["role"] == "grader"
    assert task.grader.environment.docker_image == BUILT
    assert task.grader.environment.setup_commands == ()
    assert task.grader.collect
    assert "/locks/actor.lock" in grader_files[1] and "/tests/locks/grader.lock" in grader_files[1]
    assert "/tests/locks/grader.lock" not in grader_files[0]


def test_rewrite_baked_uses_an_existing_image_without_rebuilding(monkeypatch) -> None:
    shared = f"ghcr.io/{ROLLOUT_REPOSITORY}@sha256:{'f' * 64}"

    def refuse(build, repository):
        raise AssertionError("a shared environment must not rebuild")

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.publish_with_builder", refuse
    )
    task = rewrite_baked(
        mix_task(setup=("apt-get install -y git",), grader_setup=("true",)), grader=False, reference=shared
    )
    assert task.environment_requirements.docker_image == shared
    assert task.environment_requirements.setup_commands == ()


def _task_with_setup(setup_commands: tuple[str, ...]) -> TaskSpec:
    return TaskSpec(
        id="calibforge-rebuilt-task",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Prepare the environment."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="ubuntu:24.04@sha256:" + "1" * 64,
            setup_commands=setup_commands,
        ),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd="/app",
            answer_path=None,
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="ubuntu:24.04@sha256:" + "2" * 64,
            ),
        ),
        resources=ResourceGroups(
            all=(
                inline_resource("setup_files/calibforge-initialize.sh", b"# initialize the fixtures\n"),
                inline_resource("setup_files/calibforge-fixtures.tar.gz", b"fixtures"),
            ),
            verifier=(
                inline_resource("locks/grader.lock", b"grader-lock-bytes\n"),
                inline_resource("test.sh", b"exit 0\n"),
            ),
        ),
    )


def test_the_bake_context_carries_the_role_scoped_staged_resources():
    task = _task_with_setup(("sh /setup_files/calibforge-initialize.sh",))
    files = setup_resource_files(task, grader=False)
    # The setup replays against the machine's staged state: the initialize script reads
    # the fixture archive, which no setup command names directly.
    assert set(files) == {"/setup_files/calibforge-initialize.sh", "/setup_files/calibforge-fixtures.tar.gz"}
    assert files["/setup_files/calibforge-initialize.sh"] == b"# initialize the fixtures\n"


def test_the_bake_context_covers_the_lock_and_the_grader_setup_paths():
    task = _task_with_setup(("python3 -m pip install --require-hashes -r /locks/actor.lock",))
    task = task.model_copy(
        update={
            "resources": task.resources.model_copy(
                update={
                    "worker": (inline_resource("locks/actor.lock", b"actor-lock-bytes\n"),),
                    "verifier": (
                        *task.resources.verifier,
                        inline_resource("locks/grader-setup.sh", b"grader-setup\n"),
                    ),
                }
            ),
            "grader": task.grader.model_copy(
                update={
                    "environment": task.grader.environment.model_copy(
                        update={"setup_commands": ("sh /tests/locks/grader-setup.sh",)}
                    )
                }
            ),
        }
    )
    actor_files = setup_resource_files(task, grader=False)
    assert set(actor_files) == {
        "/locks/actor.lock",
        "/setup_files/calibforge-initialize.sh",
        "/setup_files/calibforge-fixtures.tar.gz",
    }
    grader_files = setup_resource_files(task, grader=True)
    # The grader machine stages everything the actor machine stages (a workspace grader
    # replays the actor setup, so the actor lock must be present) plus its verifier
    # resources below /tests.
    assert set(grader_files) == {
        "/locks/actor.lock",
        "/setup_files/calibforge-initialize.sh",
        "/setup_files/calibforge-fixtures.tar.gz",
        "/tests/locks/grader-setup.sh",
        "/tests/test.sh",
        "/tests/locks/grader.lock",
    }
