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

import json
from types import SimpleNamespace

import httpx
import pytest
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    DockerBuildContext,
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

from experiments.post_training.task_curation.ingest_stages import environment_build
from experiments.post_training.task_curation.ingest_stages.environment_build import (
    ROLLOUT_REPOSITORY,
    SETUP_SHELL_DISPATCH,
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
DECLARED_BASE = "jierun/sweb.eval.x86_64.fixture-1@sha256:" + "3" * 64
BOOTSTRAP_ARCHIVE = b"zlib-compressed-private-bootstrap-payload"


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


PRIVATE_BASE = "ghcr.io/marin-community/atlas-repair-actor-nl2bash-20261118@sha256:" + "b" * 64
MIRRORED_BASE = (
    "envreg.208261-marin-gpu.coreweave.app/marin-community/atlas-repair-actor-nl2bash-20261118@sha256:" + "b" * 64
)


def test_environment_image_mirrors_a_private_base_and_builds_from_the_mirror(monkeypatch) -> None:
    """A base the build cannot pull without credentials is mirrored first — the trusted
    pre-fetch's job, never the build's credential — and the FROM rewrites to the mirror's
    digest-identical reference; the receipt carries both, and the build job gets the pull
    credential nowhere."""
    pushed = _captured_build(monkeypatch)
    mirrored: list[str] = []

    def fake_mirror(reference, *, controller_url, credential, pull_config):
        mirrored.append(reference)
        return MIRRORED_BASE

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.probe_anonymous_manifest",
        lambda reference: False,
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.mirror_private_base",
        fake_mirror,
    )
    task = mix_task(
        setup=("python3 -m pip install --no-cache-dir --require-hashes -r /locks/actor.lock",),
        grader_setup=("true",),
    )
    environment = task.environment_requirements.model_copy(update={"docker_image": PRIVATE_BASE})
    reference, identity, base_mirror = environment_image(
        environment,
        {},
        repository=ROLLOUT_REPOSITORY,
        controller_url="http://controller",
        credential=_credential(),
        pull_config="{}",
    )
    assert reference == BUILT
    assert mirrored == [PRIVATE_BASE]
    assert base_mirror == {PRIVATE_BASE: MIRRORED_BASE}
    # The build pulled the mirror, not the private reference.
    assert pushed["dockerfile"].startswith(f"FROM {MIRRORED_BASE}\n")
    assert identity


def test_environment_image_without_a_pull_config_builds_the_declared_base(monkeypatch) -> None:
    """Without the pull config the mirror route never runs — the build carries the
    declared base exactly as before, and no probe touches the network."""
    pushed = _captured_build(monkeypatch)
    probed = []
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.probe_anonymous_manifest",
        lambda reference: probed.append(reference) or True,
    )
    task = mix_task(setup=("true",), grader_setup=("true",))
    reference, _identity, base_mirror = environment_image(
        task.environment_requirements,
        {},
        repository=ROLLOUT_REPOSITORY,
        controller_url="http://controller",
        credential=_credential(),
    )
    assert reference == BUILT
    assert base_mirror == {}
    assert probed == []
    assert pushed["dockerfile"].startswith(f"FROM {PINNED_BASE}\n")


def test_bake_environment_records_the_mirrored_base_in_the_receipt(monkeypatch) -> None:
    """The receipt entry names the mirrored base beside the image, so the landing's
    evidence records the pre-fetch's identical-digest claim."""
    _captured_build(monkeypatch)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.probe_anonymous_manifest",
        lambda reference: False,
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.mirror_private_base",
        lambda reference, *, controller_url, credential, pull_config: MIRRORED_BASE,
    )
    task = mix_task(setup=("true",), grader_setup=("true",))
    task = task.model_copy(
        update={
            "environment_requirements": task.environment_requirements.model_copy(update={"docker_image": PRIVATE_BASE})
        }
    )
    task, entry = bake_environment(
        task,
        grader=False,
        controller_url="http://controller",
        credential=_credential(),
        pull_config="{}",
    )
    assert entry["mirrored_bases"] == {PRIVATE_BASE: MIRRORED_BASE}


class _RealmHandler(httpx.MockTransport):
    """A registry that challenges the manifest GET and answers token requests as
    configured: the anonymous-token outcomes the probe must tolerate."""

    def __init__(self, token_status: int, manifest_status: int = 200, realm_body: str = '{"token": "anon"}'):
        self.requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if request.url.path == "/v2/marin-community/x/manifests/sha256:" + "b" * 64:
                if request.headers.get("authorization"):
                    return httpx.Response(manifest_status, text="{}")
                challenge = 'Bearer realm="https://ghcr.example/token",service="ghcr.example",scope="repository:marin-community/x:pull"'
                return httpx.Response(401, headers={"www-authenticate": challenge})
            if request.url.path == "/token":
                return httpx.Response(token_status, text=realm_body)
            raise AssertionError(f"unexpected request {request.url}")

        super().__init__(handler)


@pytest.fixture
def probing_a_realm(monkeypatch):
    """Point the probe's httpx.Client at a recording realm handler per test."""

    def install(handler: _RealmHandler):
        real_client = httpx.Client

        def patched_client(**kwargs):
            kwargs["transport"] = handler
            return real_client(**kwargs)

        # Patch the module's own Client reference, not httpx's (the shared module
        # would recurse).
        monkeypatch.setattr(environment_build, "httpx", SimpleNamespace(Client=patched_client))

    return install


def test_the_probe_mirrors_when_the_anonymous_token_is_refused(probing_a_realm) -> None:
    """A registry that answers the anonymous token GET with 403 (in-region egress,
    the nl2bash rerun's measured failure) means the base is not anonymously
    pullable: the probe returns False — the mirror route — instead of failing the
    bake."""
    handler = _RealmHandler(token_status=403)
    probing_a_realm(handler)
    assert environment_build.probe_anonymous_manifest(f"ghcr.example/marin-community/x@sha256:{'b' * 64}") is False
    # The token request carried the challenge's scope, so ghcr-shaped realms answer
    # rather than 403 on the missing parameter.
    token_request = next(request for request in handler.requests if request.url.path == "/token")
    assert token_request.url.params["scope"] == "repository:marin-community/x:pull"


def test_the_probe_reads_a_public_base_through_the_token_dance(probing_a_realm) -> None:
    """A registry whose anonymous token answers 200 and whose manifest answers 200
    under it is publicly pullable: the probe returns True and no mirror runs."""
    probing_a_realm(_RealmHandler(token_status=200))
    assert environment_build.probe_anonymous_manifest(f"ghcr.example/marin-community/x@sha256:{'b' * 64}") is True


def test_the_probe_fails_closed_on_an_unreachable_registry(monkeypatch) -> None:
    """A registry that cannot be reached at all still fails the bake: a base that
    cannot be probed cannot be built either way."""

    def unreachable(**kwargs):
        raise httpx.ConnectError("egress blocked")

    monkeypatch.setattr(environment_build, "httpx", SimpleNamespace(Client=unreachable))
    with pytest.raises(httpx.ConnectError):
        environment_build.probe_anonymous_manifest(f"ghcr.example/marin-community/x@sha256:{'b' * 64}")


class _HubHandler(httpx.MockTransport):
    """Docker Hub's API host shaped like a registry: the manifest GET is challenged,
    the anonymous token answers, and every request is recorded by path."""

    def __init__(self, manifest_status: int = 200):
        self.requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if request.url.host == "registry-1.docker.io" and request.url.path.startswith("/v2/"):
                if request.headers.get("authorization"):
                    return httpx.Response(manifest_status, text="{}")
                challenge = 'Bearer realm="https://auth.docker.io/token",service="registry.docker.io"'
                return httpx.Response(401, headers={"www-authenticate": challenge})
            if request.url.host == "auth.docker.io" and request.url.path == "/token":
                return httpx.Response(200, text='{"token": "anon"}')
            raise AssertionError(f"unexpected request {request.url}")

        super().__init__(handler)


@pytest.mark.parametrize(
    ("reference", "repository", "manifest"),
    [
        ("python:3.10-slim", "library/python", "3.10-slim"),
        ("python", "library/python", "latest"),
        ("bitnami/redis", "bitnami/redis", "latest"),
        (f"docker.io/library/python@sha256:{'a' * 64}", "library/python", f"sha256:{'a' * 64}"),
    ],
)
def test_the_probe_probes_docker_hub_bases_at_the_implicit_registry(probing_a_realm, reference, repository, manifest):
    """The pymethods2test-rebuilt bake's measured failure: a Docker Hub base without
    a registry host (``python:3.10-slim``) must not be parsed as ``https://host:tag``
    (httpx refuses '3.10-slim' as a port). The default-registry rule sends the probe
    to registry-1.docker.io, applies the implicit library/ namespace, and reads the
    tag (or latest, or the digest) as the manifest reference."""
    handler = _HubHandler()
    probing_a_realm(handler)
    assert environment_build.probe_anonymous_manifest(reference) is True
    manifest_request = next(request for request in handler.requests if request.url.path.startswith("/v2/"))
    assert manifest_request.url.path == f"/v2/{repository}/manifests/{manifest}"
    assert manifest_request.url.host == "registry-1.docker.io"


def test_manifest_target_splits_every_reference_shape():
    """The probe's URL grammar covers the reference shapes the declared environments
    carry: fully qualified registries with digests, Docker Hub's implicit forms with
    and without tags, and port-suffixed private registries."""
    cases = [
        ("python:3.10-slim", ("registry-1.docker.io", "library/python", "3.10-slim")),
        ("python", ("registry-1.docker.io", "library/python", "latest")),
        ("bitnami/redis", ("registry-1.docker.io", "bitnami/redis", "latest")),
        (
            f"docker.io/library/python@sha256:{'a' * 64}",
            ("registry-1.docker.io", "library/python", f"sha256:{'a' * 64}"),
        ),
        (
            f"ghcr.example/marin-community/x@sha256:{'b' * 64}",
            ("ghcr.example", "marin-community/x", f"sha256:{'b' * 64}"),
        ),
        ("registry.example:5000/org/img:v1", ("registry.example:5000", "org/img", "v1")),
        ("localhost/img", ("localhost", "img", "latest")),
    ]
    for reference, expected in cases:
        assert environment_build.manifest_target(reference) == expected


def _setup_run(command: str) -> str:
    """The RUN instruction the bake writes for one declared setup command."""
    return f"RUN {json.dumps(['/bin/sh', '-c', SETUP_SHELL_DISPATCH, 'setup', command])}"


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
    assert _setup_run("apt-get update && apt-get install -y python3 python3-pip") in dockerfile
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
    reference, identity, mirrored = environment_image(
        environment, files, repository=ROLLOUT_REPOSITORY, controller_url="http://controller", credential=_credential()
    )
    assert reference == BUILT
    assert mirrored == {}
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


def _declared_context_files() -> dict[str, bytes]:
    """A converted native-cohort row's declared context: the package Dockerfile."""
    dockerfile = (
        f"FROM {DECLARED_BASE}\n"
        "WORKDIR /testbed\n"
        "\n"
        "USER 0:0\n"
        "RUN useradd --create-home --uid 10001 --user-group taskcompendium-agent\n"
        "COPY taskcompendium-shared/control.py /opt/taskcompendium-shared-bootstrap/control.py\n"
        "RUN chmod -R go-w /opt/taskcompendium-shared-bootstrap\n"
    ).encode()
    return {
        "Dockerfile": dockerfile,
        "taskcompendium-shared/control.py": b"# shared controller\n",
    }


def _declared_context() -> DockerBuildContext:
    return DockerBuildContext(
        files=tuple(inline_resource(path, data) for path, data in sorted(_declared_context_files().items()))
    )


def _cohort_task() -> TaskSpec:
    """A converted native-cohort row: both roles declare the package context, the actor
    carries the task-start setup, and the bootstrap archive rides in verifier resources."""
    build = _declared_context()
    return TaskSpec(
        id="swe-lego-row-0",
        source=Source(dataset="fixture/swe-lego", revision="b" * 40, row="row-0", importer_revision="b" * 40),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the bug."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_build=build,
            working_directory="/testbed",
            setup_commands=("bash -c 'echo bootstrapping'",),
        ),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        output_paths=("/testbed/model.patch",),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd="/",
            answer_path=None,
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_build=build,
                working_directory="/",
            ),
            collect=(VerifierCommand(argv=("true",), cwd="/"),),
            timeout=600.0,
        ),
        resources=ResourceGroups(
            verifier=(
                inline_resource("setup_files/taskcompendium-source-input.zlib", BOOTSTRAP_ARCHIVE),
                inline_resource("tests/test.sh", b"#!/bin/bash\nexit 0\n"),
            ),
            oracle=(inline_resource("solution/solve.sh", b"cd /testbed && git apply /tests/solution/gold.patch\n"),),
        ),
    )


def test_the_actor_bake_context_stages_the_bootstrap_archive_at_its_raw_path():
    """The task-start setup reads the bootstrap archive at its package-relative path below
    ``/`` (the native layout the conversion retains), so the actor's staged files carry the
    verifier-rooted ``setup_files/`` archive — the actor machine stages no verifier
    resources itself, and the bake is the setup's only execution route."""
    task = _cohort_task()
    actor_files = setup_resource_files(task, grader=False)
    assert actor_files == {"/setup_files/taskcompendium-source-input.zlib": BOOTSTRAP_ARCHIVE}
    grader_files = setup_resource_files(task, grader=True)
    assert grader_files == {
        "/setup_files/taskcompendium-source-input.zlib": BOOTSTRAP_ARCHIVE,
        "/tests/tests/test.sh": b"#!/bin/bash\nexit 0\n",
    }


def test_write_context_keeps_a_multiline_setup_one_instruction(tmp_path):
    """A converted native-cohort row's setup is a multi-line shell script (SWE-Lego's
    23-line task-start bootstrap): a plain ``RUN <command>`` lets its continuation lines
    parse as Dockerfile instructions (the 2026-11-30 prepare failure, 'unknown
    instruction: for'), so the setup rides as one exec-array instruction — dispatched
    through the bash-preferring shell the native runtime replays it with, because the
    bootstrap starts ``set -euo pipefail`` and the sweb bases' ``/bin/sh`` is dash
    (the 2026-12-01 prepare failure, 'set: Illegal option -o pipefail')."""
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=_declared_context(),
        setup_commands=(
            "set -euo pipefail\nfor d in /opt/miniconda3/envs/testbed /opt/conda/envs/testbed; do\n"
            '  [ -d "$d" ] && echo "$d"\ndone',
        ),
    )
    dockerfile = write_context(environment, {}, tmp_path / "context")
    # The declared Dockerfile's own RUN lines (useradd, chmod) stay; the setup
    # adds exactly one more, the dispatched exec array.
    run_instructions = [line for line in dockerfile.splitlines() if line.startswith("RUN ")]
    assert len(run_instructions) == 3
    run = run_instructions[-1]
    decoded = json.loads(run.removeprefix("RUN "))
    assert decoded == ["/bin/sh", "-c", SETUP_SHELL_DISPATCH, "setup", environment.setup_commands[0]]
    assert decoded[2] == 'if [ -x /bin/bash ]; then exec /bin/bash -c "$1"; else exec /bin/sh -c "$1"; fi'


def test_write_context_composes_the_declared_context(tmp_path):
    """A docker_build-declared environment composes: the declared Dockerfile verbatim
    first, then the staged files at their absolute guest paths, then the declared setup
    commands; the pushed context keeps the declared context's own files."""
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=_declared_context(),
        setup_commands=("bash -c 'echo bootstrapping'",),
    )
    context = tmp_path / "context"
    dockerfile = write_context(
        environment, {"/setup_files/taskcompendium-source-input.zlib": BOOTSTRAP_ARCHIVE}, context
    )
    declared = _declared_context_files()
    assert dockerfile.startswith(declared["Dockerfile"].decode())
    assert "COPY setup_files/taskcompendium-source-input.zlib /setup_files/taskcompendium-source-input.zlib" in (
        dockerfile
    )
    assert _setup_run("bash -c 'echo bootstrapping'") in dockerfile
    assert (context / "Dockerfile").read_text() == dockerfile
    assert (context / "taskcompendium-shared/control.py").read_bytes() == declared["taskcompendium-shared/control.py"]
    assert (context / "setup_files/taskcompendium-source-input.zlib").read_bytes() == BOOTSTRAP_ARCHIVE


def test_write_context_refuses_a_mutable_declared_base(tmp_path):
    """A declared context whose Dockerfile FROM is not digest-pinned refuses: the bake
    must stay deterministic from pinned inputs."""
    files = _declared_context_files()
    files["Dockerfile"] = b"FROM jierun/sweb.eval.fixture:latest\nRUN true\n"
    build = DockerBuildContext(files=tuple(inline_resource(path, data) for path, data in sorted(files.items())))
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=build,
    )
    with pytest.raises(ValueError, match="digest-pinned"):
        write_context(environment, {}, tmp_path / "context")


def test_write_context_refuses_a_staged_file_colliding_with_the_declared_context(tmp_path):
    """A staged file that would overwrite a declared context file refuses: the declared
    bytes are the contract."""
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=_declared_context(),
    )
    with pytest.raises(ValueError, match="collides"):
        write_context(environment, {"/taskcompendium-shared/control.py": b"tampered"}, tmp_path / "context")


def test_bake_environment_bakes_both_roles_of_a_declared_context(monkeypatch) -> None:
    """Both roles of a docker_build-declared row bake: the actor's context composes with
    the bootstrap archive and the setup, the setup-less grader's builds bare (no private
    bytes embed into it), and both rewrites clear the declared context beside the setup."""
    pushed: dict[str, str] = {}

    def fake_publish(context, repository, *, controller_url, credential):
        pushed["dockerfile"] = (context / "Dockerfile").read_text()
        pushed["bootstrap"] = (
            (context / "setup_files/taskcompendium-source-input.zlib").read_bytes()
            if (context / "setup_files/taskcompendium-source-input.zlib").exists()
            else None
        )
        return BUILT

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.environment_build.publish_with_builder", fake_publish
    )
    task = _cohort_task()
    task, actor_entry = bake_environment(
        task, grader=False, controller_url="http://controller", credential=_credential()
    )
    assert actor_entry["role"] == "actor" and actor_entry["identity"]
    assert actor_entry["image"] == BUILT
    assert pushed["bootstrap"] == BOOTSTRAP_ARCHIVE
    assert _setup_run("bash -c 'echo bootstrapping'") in pushed["dockerfile"]
    actor = task.environment_requirements
    assert actor.docker_image == BUILT
    assert actor.docker_build is None
    assert actor.setup_commands == ()
    task, grader_entry = bake_environment(
        task, grader=True, controller_url="http://controller", credential=_credential()
    )
    assert grader_entry["role"] == "grader" and grader_entry["image"] == BUILT
    # The grader's setup-less declared context builds bare: the private bootstrap
    # archive never embeds into the grading image, and the composed Dockerfile is
    # the declared Dockerfile verbatim (no staged copies, no setup).
    assert pushed["bootstrap"] is None
    assert pushed["dockerfile"] == _declared_context_files()["Dockerfile"].decode()
    grader = task.grader.environment
    assert grader.docker_image == BUILT
    assert grader.docker_build is None


def test_rewrite_baked_clears_the_declared_context() -> None:
    task = rewrite_baked(_cohort_task(), grader=False, reference=BUILT)
    assert task.environment_requirements.docker_image == BUILT
    assert task.environment_requirements.docker_build is None
    assert task.environment_requirements.setup_commands == ()
    # The untouched grader role keeps its declared context.
    assert task.grader.environment.docker_build is not None
