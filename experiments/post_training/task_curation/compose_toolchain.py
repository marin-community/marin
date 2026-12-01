# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compose a registered environment's toolchain image in-region and record its artifact.

The images artifact route (``images.build.build_environment``) pushes with a local
docker CLI, which an Iris worker does not have (the conversion stage's builder route,
2026-11-28): the standard in-region builder is taskforge's ``IrisImageBuilder`` — a
kaniko build job and a separate push job, linux/amd64, with the registry credential
isolated to the push job. This module composes a registered buildable environment
through that builder and records the built artifact at the regional environment root,
so ``toolchain_binding.resolved_toolchain_image`` binds frozen lock-only grader roles
to the composed digest-pinned image.

Run the compose body in-region (the Iris job the host submission launches):

    uv run --no-sync python -m experiments.post_training.task_curation.compose_toolchain \\
        compose --identity <identity-prefix>

Submit that job from the host (bundles a clean landed revision, registers nothing):

    uv run --no-sync python -m experiments.post_training.task_curation.compose_toolchain \\
        submit --identity <identity-prefix> --cluster cw-us-east-02a

The job name is ``atlas-images-compose-<identity[:16]>-<revision[:12]>``; send it to the
coordinator for registration before submitting.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from iris.cluster.client import get_job_info
from marin.execution.artifact import read_record, write_artifact
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.runtime.local import LOCK_FILE, RUNTIME_PACKAGES

from experiments.post_training.task_curation.difficulty_artifacts import REGIONAL_ENVIRONMENT_ROOT
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.images.__main__ import declared_environments
from experiments.post_training.task_curation.images.build import (
    ENVIRONMENT_ARTIFACT_VERSION,
    IDENTITY_CHARS,
    EnvironmentArtifact,
    image_tag,
    write_context,
)
from experiments.post_training.task_curation.ingest_stages.environment import WORKER_EXTRAS, WORKER_PACKAGES
from experiments.post_training.task_curation.ingest_stages.environment_build import (
    REGISTRY_CREDENTIAL_ENV,
    ROLLOUT_REPOSITORY,
    publish_with_builder,
)

SUBMISSION_CPU = 4
SUBMISSION_MEMORY = "16GB"
SUBMISSION_DISK = "32GB"
SUBMISSION_TIMEOUT = 14400
"""The compose job only orchestrates: the kaniko child carries the build's own limits."""
BUNDLE_EXCLUDE_PATTERN = r"^(?!(experiments/|lib/|infra/|config/|[^/]+$))"


def resolve_environment(identity_prefix: str) -> tuple[str, Environment]:
    """The one registered environment whose identity carries ``identity_prefix``."""
    matches: list[tuple[str, Environment]] = [
        (identity, environment)
        for identity, environment in declared_environments().items()
        if identity.startswith(identity_prefix)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"--identity {identity_prefix!r} matches {len(matches)} registered environments; "
            "a compose needs exactly one"
        )
    return matches[0]


def composed_artifact_path(identity: str) -> str:
    return f"{REGIONAL_ENVIRONMENT_ROOT}/env-{identity[:IDENTITY_CHARS]}/{ENVIRONMENT_ARTIFACT_VERSION}"


def flat_build_context(environment, directory: Path) -> None:
    """The environment's build context with the named runtime packages materialized into it.

    ``dockerfile()`` copies each runtime package from a named build context; the Iris image
    builder carries one flat context of bytes and modes, so the packages' files land in the
    context and the named copies become plain ones (the conversion stage's builder route).
    """
    write_context(environment, directory)
    for package in RUNTIME_PACKAGES:
        package_directory = directory / package.name
        package_directory.mkdir()
        for path in sorted(package.rglob("*")):
            if path.is_file():
                target = package_directory / path.relative_to(package)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
    dockerfile = directory / "Dockerfile"
    lines = []
    for line in dockerfile.read_text().splitlines():
        for package in RUNTIME_PACKAGES:
            named = f"COPY --from={package.name} . /opt/task-curation/runtime/{package.name}"
            if named in line:
                line = line.replace(named, f"COPY {package.name}/ /opt/task-curation/runtime/{package.name}")
        lines.append(line)
    dockerfile.write_text("\n".join(lines) + "\n")


def compose(identity_prefix: str) -> dict:
    """Build the environment's image in-region through the standard builder; record the artifact."""
    from taskforge.sandbox.image_builder import RegistryCredential  # noqa: PLC0415

    info = get_job_info()
    if info is None or not info.controller_address:
        raise ValueError("the compose runs in-region through the Iris image builder; the stage is outside Iris")
    configure_coreweave_s3()
    identity, environment = resolve_environment(identity_prefix)
    output_root = composed_artifact_path(identity)
    existing = read_record(output_root)
    if existing is not None:
        result = existing.result or {}
        if result.get("identity") == identity and result.get("image"):
            return {"status": "already-built", "image": result["image"], "artifact": output_root}
        raise ValueError(f"artifact {output_root} belongs to another identity: {result.get('identity')}")
    with tempfile.TemporaryDirectory(prefix="atlas-compose-") as directory:
        context = Path(directory)
        flat_build_context(environment, context)
        lock = (context / LOCK_FILE).read_bytes()
        credential = RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV))
        image = publish_with_builder(
            context, ROLLOUT_REPOSITORY, controller_url=info.controller_address, credential=credential
        )
    output = StoragePath(output_root)
    (output / LOCK_FILE).write_bytes(lock, auto_mkdir=True)
    if environment.files or environment.env:
        raise ValueError(
            "the compose records a lock-only toolchain environment; files/env environments ride "
            "the images artifact route and need their manifest recorded there instead"
        )
    write_artifact(EnvironmentArtifact(path=output_root, identity=identity, image=image), output_root)
    return {
        "status": "composed",
        "image": image,
        "artifact": output_root,
        "tag": image_tag(ROLLOUT_REPOSITORY, identity),
    }


def job_name(identity: str, source_revision: str) -> str:
    return f"atlas-images-compose-{identity[:IDENTITY_CHARS]}-{source_revision[:12]}"


def submit(identity_prefix: str, cluster: str) -> str:
    """Bundle a clean landed revision and launch the in-region compose job; print its name."""
    identity, _ = resolve_environment(identity_prefix)
    repo_root = Path(__file__).resolve().parents[3]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    name = job_name(identity, revision)
    command = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=marin",
        "job",
        "run",
        "--target-cluster",
        cluster,
        "--job-name",
        name,
        "--user",
        "benfeuer",
        "--cpu",
        str(SUBMISSION_CPU),
        "--memory",
        SUBMISSION_MEMORY,
        "--disk",
        SUBMISSION_DISK,
        "--container-profile",
        "CONTAINER_PROFILE_PRIVILEGED",
        "--priority",
        "interactive",
        "--timeout",
        str(SUBMISSION_TIMEOUT),
        "--max-retries",
        "0",
        "--no-cancel-on-exit",
        "--exclude",
        BUNDLE_EXCLUDE_PATTERN,
        *[flag for extra in WORKER_EXTRAS for flag in ("--extra", extra)],
        *[flag for package in WORKER_PACKAGES for flag in ("--sync-package", package)],
        "--secret",
        REGISTRY_CREDENTIAL_ENV,
        "gcp-secret://projects/hai-gcp-models/secrets/capability-registry-publisher/versions/1",
        "--secret",
        "CW_KEY_ID",
        "env:CW_KEY_ID",
        "--secret",
        "CW_KEY_SECRET",
        "env:CW_KEY_SECRET",
        "--",
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.post_training.task_curation.compose_toolchain",
        "compose",
        "--identity",
        identity_prefix,
    ]
    with tempfile.TemporaryDirectory(prefix=".atlas-compose-bundle-", dir=repo_root.parent) as temporary:
        bundle = Path(temporary) / "checkout"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(bundle), revision], cwd=repo_root, check=True, capture_output=True
        )
        try:
            (bundle / ".venv").symlink_to(repo_root / ".venv", target_is_directory=True)
            subprocess.run(command, cwd=bundle, check=True)
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(bundle)], cwd=repo_root, check=True, capture_output=True
            )
    return name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compose", "submit"))
    parser.add_argument("--identity", required=True, help="Identity prefix of one registered buildable environment")
    parser.add_argument("--cluster", default="cw-us-east-02a", help="Target cluster of the submit mode's job")
    args = parser.parse_args(argv)
    if args.mode == "submit":
        print(submit(args.identity, args.cluster))
        return 0
    print(compose(args.identity))
    return 0


if __name__ == "__main__":
    sys.exit(main())
