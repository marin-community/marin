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


def _captured_build(monkeypatch, *, image: str = BUILT) -> dict:
    pushed = {}

    def fake_publish(context, repository, *, controller_url, credential):
        for name in ("actor.lock", "grader.lock"):
            if (context / name).exists():
                pushed[name] = (context / name).read_bytes()
        pushed["dockerfile"] = (context / "Dockerfile").read_text()
        return image

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build._publish_with_builder",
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
    assert "COPY actor.lock /locks/actor.lock" in dockerfile
    assert "COPY grader.lock /tests/locks/grader.lock" in dockerfile
    assert "apt-get update && apt-get install -y git" in dockerfile
    assert "--require-hashes -r /locks/actor.lock" in dockerfile
    assert pushed["actor.lock"] == ACTOR_LOCK.encode() and pushed["grader.lock"] == GRADER_LOCK.encode()
    assert identity


def test_bake_environment_rewrites_both_roles(monkeypatch) -> None:
    """The actor and grader environments are rewritten to built images with their setup
    cleared; the declared bytes are untouched inside the build."""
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


def test_rewrite_baked_uses_an_existing_image_without_rebuilding(monkeypatch) -> None:
    shared = f"ghcr.io/{ROLLOUT_REPOSITORY}@sha256:{'f' * 64}"

    def refuse(build, repository):
        raise AssertionError("a shared environment must not rebuild")

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build._publish_with_builder", refuse
    )
    task = rewrite_baked(
        mix_task(setup=("apt-get install -y git",), grader_setup=("true",)), grader=False, reference=shared
    )
    assert task.environment_requirements.docker_image == shared
    assert task.environment_requirements.setup_commands == ()
