# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a declared task environment into a digest-pinned image before backend controls.

A declared setup may install Debian or Python packages (the TaskTrove archives lower
``apt-get`` and locked ``pip install`` steps into setup commands), and the control
sandboxes run with the network denied: a machine that replays those commands at startup
cannot start. The census builds such environments into images before measuring; this
module is the ingest chain's equivalent (ruling 2026-11-28): the declared environment
bytes are kept intact, the setup is baked into a digest-pinned image in-region through
the maintained taskforge Iris image builder, the controls run on that image offline, and
the artifact digest is recorded in the receipt.

A converted native-cohort row may instead declare its environment as a ``docker_build``
context — the package Dockerfile whose ``FROM`` base the repair already digest-pinned —
with the package's task-start setup as declared setup commands (ruling 2026-11-30). The
bake materializes the declared context and extends it: the declared Dockerfile runs
first, then the role-scoped staged files copy in, then the declared setup replays on
top. The environment is rewritten onto the built image with its ``docker_build`` and
setup cleared, so both the controls and the production rollout — whose verifier machine
takes no declared context — resolve it. A ``docker_build`` environment without setup
commands bakes the declared context alone.
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from iris.cluster.platforms.gcp.worker_bootstrap import docker_hub_repo_path, registry_host
from iris.rpc import job_pb2
from rigging.timing import Duration
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.runtime.docker_build import materialize_docker_build
from taskcompendium.runtime.resources import resource_bytes
from taskforge.sandbox.image_builder import (
    MANIFEST_TYPES,
    REGISTRY_CREDENTIAL_ENV,
    TARGET_CLUSTER,
    ImageJobPolicy,
    IrisImageBuilder,
    RegistryCredential,
)

__all__ = [
    "PULL_CREDENTIAL_ENV",
    "REGISTRY_CREDENTIAL_ENV",
    "TARGET_CLUSTER",
    "bake_environment",
    "environment_image",
    "mirror_private_base",
    "rewrite_baked",
    "write_context",
]
from taskforge.sandbox.images import BUILD_LIMITS, docker_build_from_directory

BUILD_TIMEOUT_SECONDS = 3600
BUILD_SCHEDULING_TIMEOUT_SECONDS = 7200
"""TaskTrove environments install multi-gigabyte ML stacks (torch, CUDA, tensorflow):
the builder's default 4 GiB memory OOM-kills kaniko's final snapshot of the installed
stack (the silent death at afa7ec3ecb57) and the default 20 GiB disk cannot hold the
uncompressed image.tar the push job uploads, so the ingest route raises both."""
BUILD_MEMORY_BYTES = 32 * 1024**3
BUILD_DISK_BYTES = 80 * 1024**3
ROLLOUT_REPOSITORY = "marin-community/rollout-images"
"""The repository under ghcr.io/marin-community/ that task images push to."""

LOCK_INSTALL = re.compile(r"--require-hashes\s+-r\s+(\S+)")
"""The hashed-lock install a declared setup carries; its lock file rides the task's
resources and is baked into the build context at the referenced absolute path."""

APT_INVOCATION = re.compile(r"(?<![\w-])apt(?:-get)?(?![\w-])")
"""A declared setup command that invokes apt or apt-get (as a shell word, so
``adapt`` or ``snappy`` never match)."""

SETUP_FILES_PREFIX = "setup_files/"
"""The package-relative prefix the shared-source adapters' bootstrap material rides
under (the native package layout the conversion retains); the task-start setup
reads it at this raw path below ``/`` on the machine that runs the setup."""

SETUP_SHELL_DISPATCH = 'if [ -x /bin/bash ]; then exec /bin/bash -c "$1"; else exec /bin/sh -c "$1"; fi'
"""The shell the native Harbor runtime replays a declared setup through (its
``execute_shellbox_command``): bash when the base image provides it, ``sh``
otherwise. A converted native-cohort row's setup starts ``set -euo pipefail``
(bash-only), and the sweb bases carry bash with a dash ``/bin/sh`` — so the bake
must dispatch the same way or the declared bytes die at the first line."""

PULL_CREDENTIAL_ENV = "GHCR_READ_PULL_DOCKER_CONFIG"
"""The Iris secret name the read-only GHCR pull docker config arrives under: the bake's
trusted pre-fetch job holds it, never the build job that runs model-authored bytes."""

MIRRORED_BASES: dict[str, str] = {}
"""Private bases already mirrored this process: one mirror per digest, so a cohort
sharing a base (nl2bash's atlas-repair-actor image) prefetches once."""


def referenced_lock_paths(environment: EnvironmentRequirements) -> tuple[str, ...]:
    """The absolute lock-file paths the environment's setup commands install from."""
    paths = []
    for command in environment.setup_commands:
        paths.extend(match.group(1) for match in LOCK_INSTALL.finditer(command))
    return tuple(paths)


def setup_resource_files(task: TaskSpec, *, grader: bool) -> dict[str, bytes]:
    """The staged resources the declared setup replays against, at their guest paths.

    The setup replays on the machine the runtime prepares for the role: the actor's
    machine stages ``all`` and worker resources at their declared paths below ``/``,
    and the grader's machine stages the same resources again — a workspace grader
    replays the actor's setup, and the actor lock rides as a worker resource both
    machines see — plus its verifier resources below ``/tests``. The shared-source
    adapters' bootstrap archive rides in verifier resources at its package-relative
    ``setup_files/`` path, and the task-start setup reads it there (the native
    package layout the conversion retains), so a ``setup_files/``-rooted verifier
    resource stages at its raw path below ``/`` on both roles.
    """
    files: dict[str, bytes] = {}
    for resource in (*task.resources.all, *task.resources.worker):
        files[f"/{resource.path}"] = resource_bytes(resource)
    for resource in task.resources.verifier:
        if resource.path.startswith(SETUP_FILES_PREFIX):
            files[f"/{resource.path}"] = resource_bytes(resource)
        elif grader:
            files[f"/tests/{resource.path}"] = resource_bytes(resource)
    return files


def declared_base(dockerfile: str) -> str:
    """The first ``FROM`` base a declared Dockerfile builds on."""
    for line in dockerfile.splitlines():
        stripped = line.strip()
        if stripped.startswith("FROM"):
            parts = stripped.split()
            if len(parts) >= 2:
                return parts[1]
    raise ValueError("The declared Dockerfile carries no FROM instruction")


DOCKER_HUB_API_HOST = "registry-1.docker.io"
"""Docker Hub's registry API host: the implicit default registry's images are
probed (and mirrored) there, not at the docker.io web host."""


def manifest_target(reference: str) -> tuple[str, str, str]:
    """Split an image reference into (registry API host, repository, manifest reference).

    Docker's default-registry rule (iris's ``registry_host``): the first
    ``/``-segment is a registry host only when it looks like one; anything else
    names Docker Hub, whose API host is ``registry-1.docker.io`` and whose official
    single-name images live under the implicit ``library/`` namespace. A digest
    after ``@`` is the manifest reference; otherwise a tag after the repository's
    final colon is, and a reference with neither pulls ``latest``.
    """
    name, _, digest = reference.partition("@")
    hub_path = docker_hub_repo_path(name)
    if hub_path is not None:
        return DOCKER_HUB_API_HOST, *_split_tag(hub_path, digest)
    host = registry_host(name)
    if host is None:
        raise ValueError(f"the image reference {reference} names no registry")
    return host, *_split_tag(name.split("/", 1)[1], digest)


def _split_tag(path: str, digest: str) -> tuple[str, str]:
    """The repository path with its tag stripped, and the manifest reference.

    A tag rides the final path segment's colon (``library/python:3.10-slim``);
    a repository path itself never carries a colon. No tag pulls ``latest``;
    a digest after ``@`` overrides both.
    """
    last = path.rpartition("/")[2]
    _, _, tag = last.rpartition(":")
    if tag and ":" in last:
        return path.rsplit(":", 1)[0], digest or tag
    return path, digest or "latest"


def probe_anonymous_manifest(reference: str) -> bool:
    """Whether the pinned base's manifest is anonymously readable at its registry.

    The probe is the build job's own condition: a build that cannot pull the base
    without credentials needs the mirror. An anonymous manifest fetch that answers
    200 (after the registry's token dance) means public; anything else — a bearer
    challenge whose anonymous token the registry refuses, or a manifest GET that
    answers 401/403 directly — means the base needs the mirror. Only a registry
    that cannot be reached at all fails the bake: a base that cannot be probed
    cannot be built either way, but a registry refusing an anonymous token is an
    answer, not an outage. The probe decides the ROUTE only (mirror vs. direct);
    the prefetch job with the real pull credential is the step that decides
    whether the mirror itself can be made — this function never holds a credential.
    """
    registry, repository, manifest = manifest_target(reference)
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        base = f"https://{registry}/v2/{repository}/manifests/{manifest}"
        headers = {"Accept": ", ".join(MANIFEST_TYPES)}
        response = client.get(base, headers=headers)
        if response.status_code == 200:
            return True
        if response.status_code not in (401, 403):
            raise ValueError(f"the base {reference} answered {response.status_code}, not 200, 401, or 403")
        scheme, _, parameters = response.headers.get("www-authenticate", "").partition(" ")
        if scheme.lower() != "bearer":
            raise ValueError(f"the base {reference} challenges with {scheme or 'no scheme'}, not bearer")
        challenge = {}
        for item in parameters.split(","):
            key, _, value = item.partition("=")
            challenge[key.strip()] = value.strip().strip('"')
        params = {"service": challenge.get("service", "")}
        if "scope" in challenge:
            params["scope"] = challenge["scope"]
        token = client.get(challenge["realm"], params=params)
        if token.status_code != 200:
            # A registry that refuses the anonymous token is answering the question:
            # the base is not anonymously pullable, mirror it. ghcr.io does this from
            # some networks (in-region CoreWeave egress answers 403 on the token
            # endpoint while a laptop answers 401), so treat it as private rather
            # than failing the bake — the prefetch job with the real pull config
            # is the path that decides.
            return False
        payload = token.json()
        token_value = payload.get("token") or payload.get("access_token")
        if not isinstance(token_value, str) or not token_value:
            return False
        anonymous = client.get(base, headers=headers | {"Authorization": f"Bearer {token_value}"})
        return anonymous.status_code == 200


def requires_mirror(reference: str, *, probed: dict[str, bool]) -> bool:
    """Whether the pinned base needs the credential-free mirror, from a shared probe cache."""
    if reference not in probed:
        probed[reference] = not probe_anonymous_manifest(reference)
    return probed[reference]


def mirror_private_base(reference: str, *, controller_url: str, credential: RegistryCredential, pull_config: str) -> str:
    """Mirror a private digest-pinned base into the credential-free in-cluster registry.

    The build job that runs model-authored Dockerfile bytes carries no registry
    credential (the design rule), so a base a build cannot pull anonymously is
    mirrored first: a trusted pre-fetch job — the only holder of the read-only pull
    credential — copies the exact pinned digest into the in-cluster registry that
    serves the cluster without credentials. The copy preserves the digest (the
    manifest bytes move verbatim), so the returned reference names the same bytes as
    ``reference`` and the receipt can record both. One mirror per digest per process.
    """
    if reference in MIRRORED_BASES:
        return MIRRORED_BASES[reference]
    policy = ImageJobPolicy(
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(BUILD_TIMEOUT_SECONDS),
        scheduling_timeout=Duration.from_seconds(BUILD_SCHEDULING_TIMEOUT_SECONDS),
    )
    builder = IrisImageBuilder(controller_url=controller_url, target_cluster=None, credential=credential, policy=policy)
    MIRRORED_BASES[reference] = builder.mirror_private_base(reference, pull_config=pull_config)
    return MIRRORED_BASES[reference]


def _rewrite_bases(dockerfile: str, base_mirror: Mapping[str, str]) -> str:
    """Rewrite the first ``FROM`` base to its mirrored reference, once."""
    base = declared_base(dockerfile)
    if base not in base_mirror:
        return dockerfile
    return dockerfile.replace(f"FROM {base}", f"FROM {base_mirror[base]}", 1)


def compose_declared_context(environment: EnvironmentRequirements, files: Mapping[str, bytes], directory: Path) -> str:
    """Write the declared context extended with the staged files and setup; return its bytes.

    The declared Dockerfile runs first (its ``FROM`` must be digest-pinned: the build
    is deterministic from pinned inputs), then the role-scoped staged files copy in
    at their absolute guest paths, then the declared setup commands replay on top —
    the same noninteractive guards the image-declared route applies. A staged file
    must not collide with the declared context's own files.
    """
    if environment.docker_build is None:
        raise ValueError("A declared-context bake requires the environment's docker_build")
    if environment.docker_image is not None:
        raise ValueError("A declared-context bake requires no image beside the declared context")
    source = materialize_docker_build(environment.docker_build, directory)
    dockerfile_bytes = source.dockerfile.read_bytes()
    base = declared_base(dockerfile_bytes.decode())
    if "@" not in base:
        raise ValueError(f"The declared context's base must be digest-pinned: {base}")
    declared_paths = {resource.path for resource in environment.docker_build.files}
    dockerfile = dockerfile_bytes.decode()
    if not dockerfile.endswith("\n"):
        dockerfile += "\n"
    additions = []
    for path in sorted(files):
        mirror = Path(path).relative_to("/").as_posix()
        if mirror in declared_paths:
            raise ValueError(f"The staged file {path} collides with the declared context's {mirror}")
        target = directory / mirror
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[path])
        additions.append(f"COPY {mirror} {path}")
    if any(APT_INVOCATION.search(command) for command in environment.setup_commands):
        additions.append("ARG DEBIAN_FRONTEND=noninteractive")
    if any("pip install" in command for command in environment.setup_commands):
        additions.append("ENV PIP_IGNORE_INSTALLED=1")
    for command in environment.setup_commands:
        # The runtime replays a declared setup as one shell script, and a
        # converted native-cohort row's setup is a multi-line one (SWE-Lego's
        # task-start bootstrap): a plain ``RUN <command>`` would let its
        # continuation lines parse as Dockerfile instructions (the 2026-11-30
        # prepare failure, 'unknown instruction: for'). The exec array keeps
        # the script one instruction, dispatched through the same bash-preferring
        # shell the native runtime replays it with (the 2026-12-01 prepare
        # failure: 'set: Illegal option -o pipefail' under dash).
        additions.append(f"RUN {json.dumps(['/bin/sh', '-c', SETUP_SHELL_DISPATCH, 'setup', command])}")
    if additions:
        dockerfile = dockerfile + "\n".join(additions) + "\n"
    (directory / "Dockerfile").write_text(dockerfile)
    return dockerfile


def write_context(environment: EnvironmentRequirements, files: Mapping[str, bytes], directory: Path) -> str:
    """Write the build context: the declared base, the lock files, the declared setup.

    A ``docker_build``-declared environment composes its declared context instead: the
    declared Dockerfile first, then the staged files, then the setup. The directory
    must not exist for that route (the materializer writes a fresh context).
    """
    if environment.docker_image is None:
        if environment.docker_build is not None:
            return compose_declared_context(environment, files, directory)
        raise ValueError("An environment image builds from the task's declared pinned base")
    if "@" not in environment.docker_image:
        raise ValueError(f"The declared base must be digest-pinned: {environment.docker_image}")
    directory.mkdir(parents=True, exist_ok=True)
    mirrors: dict[str, str] = {}
    for path, data in files.items():
        mirror = Path(path).relative_to("/").as_posix()
        mirrors[path] = mirror
        target = directory / mirror
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    lines = [f"FROM {environment.docker_image}"]
    if any(APT_INVOCATION.search(command) for command in environment.setup_commands):
        # The bake runs noninteractively: a declared apt step that prompts on a conffile
        # (tzdata and friends) would otherwise hang the non-tty in-region build until the
        # timeout. ARG keeps the default build-scoped — the declared command bytes replay
        # verbatim and the pushed image's runtime env carries no added variable; a setup
        # that assigns its own DEBIAN_FRONTEND still overrides it inline.
        lines.append("ARG DEBIAN_FRONTEND=noninteractive")
    has_pip = any("pip install" in command for command in environment.setup_commands)
    if has_pip:
        # Locked installs upgrade distro-owned packages on Debian bases (python:3.10-slim
        # ships wheel without a RECORD); pip refuses the uninstall and the declared setup
        # exits 1. The bake installs the declared locks over them, byte-verbatim commands
        # unchanged; after baking the setup is cleared, so nothing replays at runtime.
        lines.append("ENV PIP_IGNORE_INSTALLED=1")
    for path in sorted(files):
        lines.append(f"COPY {mirrors[path]} {path}")
    for command in environment.setup_commands:
        # A declared setup replays as one shell script (a multi-line setup would
        # otherwise let its continuation lines parse as Dockerfile instructions),
        # so the RUN carries the exec array, dispatched through the same
        # bash-preferring shell the native runtime replays it with.
        lines.append(f"RUN {json.dumps(['/bin/sh', '-c', SETUP_SHELL_DISPATCH, 'setup', command])}")
    if not environment.setup_commands:
        lines.append("RUN true")
    dockerfile = "\n".join(lines) + "\n"
    (directory / "Dockerfile").write_text(dockerfile)
    return dockerfile


def publish_with_builder(context: Path, repository: str, *, controller_url: str, credential: RegistryCredential) -> str:
    """Publish a build context through the maintained Iris image builder.

    The build and push child jobs inherit the enclosing task's cluster placement
    (``target_cluster=None``): a pin of the enclosing cluster is refused by its own
    peer controller as a non-peer federation target.
    """
    policy = ImageJobPolicy(
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(BUILD_TIMEOUT_SECONDS),
        scheduling_timeout=Duration.from_seconds(BUILD_SCHEDULING_TIMEOUT_SECONDS),
    )
    builder = IrisImageBuilder(
        controller_url=controller_url,
        target_cluster=None,
        credential=credential,
        policy=policy,
    )
    build = docker_build_from_directory(context, BUILD_LIMITS)
    return builder.publish_with_timings(
        build, repository, memory_bytes=BUILD_MEMORY_BYTES, disk_bytes=BUILD_DISK_BYTES
    ).image


def environment_image(
    environment: EnvironmentRequirements,
    files: Mapping[str, bytes],
    *,
    repository: str,
    controller_url: str,
    credential: RegistryCredential,
    pull_config: str | None = None,
    probed: dict[str, bool] | None = None,
) -> tuple[str, str, dict[str, str]]:
    """Build ``environment``'s declared setup into a digest-pinned image.

    ``files`` are the build-context files at their absolute guest paths (the lock
    files the setup commands install from). The Dockerfile keeps the declared base
    and replays the declared setup commands verbatim, so the image is exactly the
    environment the task declares, with its setup already applied. A base the build
    cannot pull without credentials (grader-envs-2's nl2bash failure, 2026-12-01)
    is mirrored first through the trusted pre-fetch: ``pull_config`` names the
    read-only pull docker config and the mirror copy preserves the digest, so the
    build pulls the same bytes from the credential-free in-cluster registry. Returns
    the pushed digest-pinned reference, the build context's identity digest — the
    composed Dockerfile plus every context file's bytes, so a declared context's
    own files are part of the identity — and the base rewrites (original to mirror).
    """
    probed = {} if probed is None else probed
    base_mirror: dict[str, str] = {}
    with TemporaryDirectory(prefix="atlas-env-build-") as directory:
        context = Path(directory) / "context"
        dockerfile = write_context(environment, files, context)
        # The mirror route runs only when the pull credential is present: without it
        # a private base is a build failure at the pull, exactly as before. With it,
        # the first FROM names the base the build pulls — an image-declared
        # environment names it directly, and a declared context's Dockerfile carries
        # it as its first instruction.
        if pull_config is not None:
            original = declared_base(dockerfile)
            if requires_mirror(original, probed=probed):
                base_mirror[original] = mirror_private_base(
                    original, controller_url=controller_url, credential=credential, pull_config=pull_config
                )
                # The rewrite is deterministic from the mirror map, so the context is
                # rewritten in place before the build reads it.
                dockerfile = _rewrite_bases(dockerfile, base_mirror)
                (context / "Dockerfile").write_text(dockerfile)
        reference = publish_with_builder(context, repository, controller_url=controller_url, credential=credential)
        context_files = {
            path.relative_to(context).as_posix(): path.read_bytes().hex()
            for path in sorted(context.rglob("*"))
            if path.is_file() and path.name != "Dockerfile"
        }
    identity = canonical_sha256({"dockerfile": dockerfile, "files": context_files})
    return reference, identity, base_mirror


def bake_environment(
    task: TaskSpec,
    *,
    grader: bool,
    controller_url: str,
    credential: RegistryCredential,
    repository: str = ROLLOUT_REPOSITORY,
    pull_config: str | None = None,
    probed: dict[str, bool] | None = None,
) -> tuple[TaskSpec, dict]:
    """Build one of the task's declared environments into its digest-pinned image.

    The task's environment is rewritten to the built image with its setup cleared
    (the setup is baked), and the receipt entry carries the image reference and
    identity digest. The declared bytes ride unchanged inside the build. A
    ``docker_build``-declared environment bakes even without setup commands: the
    production rollout's verifier machine takes no declared context, so the
    environment must resolve to a digest-pinned image regardless. A private base
    is mirrored first when ``pull_config`` carries the read-only pull docker
    config; ``probed`` shares one anonymous-pull probe cache across a population.
    """
    environment = task.grader.environment if grader else task.environment_requirements
    if environment is None or (not environment.setup_commands and environment.docker_build is None):
        return task, {}
    # Staged files ride a context only when that role's setup replays against them: a
    # setup-less declared context builds bare (the private bootstrap archive must not
    # embed into an image nothing consumes it in).
    files = setup_resource_files(task, grader=grader) if environment.setup_commands else {}
    reference, identity, base_mirror = environment_image(
        environment,
        files,
        repository=repository,
        controller_url=controller_url,
        credential=credential,
        pull_config=pull_config,
        probed=probed,
    )
    task = rewrite_baked(task, grader=grader, reference=reference)
    entry: dict = {"role": "grader" if grader else "actor", "identity": identity, "image": reference}
    if base_mirror:
        # The receipt records that the mirrored base names the same digest: the
        # pre-fetch copied the exact pinned bytes, and the build pulled the mirror.
        entry["mirrored_bases"] = dict(sorted(base_mirror.items()))
    return task, entry


def rewrite_baked(task: TaskSpec, *, grader: bool, reference: str) -> TaskSpec:
    """Point one of the task's environments at an already-built image, setup cleared.

    A ``docker_build``-declared environment clears its context too: the model
    forbids an image beside a declared context, and the built image is that
    context's deterministic build.
    """
    current = task.grader.environment if grader else task.environment_requirements
    update: dict[str, str | tuple[str, ...] | None] = {"docker_image": reference, "setup_commands": ()}
    if current.docker_build is not None:
        update["docker_build"] = None
    baked = current.model_copy(update=update)
    if grader:
        return task.model_copy(update={"grader": task.grader.model_copy(update={"environment": baked})})
    return task.model_copy(update={"environment_requirements": baked})
