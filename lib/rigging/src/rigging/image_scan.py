# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Secret scanning for container images published to public registries.

Both checks run Trivy's secret scanner in a pinned container and fail when it
reports any finding.

``scan_build_context`` exports the files Docker would send for a Dockerfile,
after its ignore file is applied, and scans them. Local publishing commands
run it before pushing, because a developer checkout is the only build input
that can hold files absent from the repository.

``scan_image_layout`` scans every layer of a built image exported as an OCI
layout directory. The image publishing workflow runs it before each push.
"""

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import click
import yaml

TRIVY_IMAGE = "ghcr.io/aquasecurity/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36"
# Trivy exits 1 on its own errors, so findings use a distinct code.
FINDINGS_EXIT_CODE = 3
TRIVY_SECRET_ARGS = (
    "--scanners",
    "secret",
    "--exit-code",
    str(FINDINGS_EXIT_CODE),
    "--no-progress",
    "--disable-telemetry",
    "--skip-version-check",
)
SCAN_MOUNT = "/scan"
SECRET_CONFIG_MOUNT = "/trivy-secret.yaml"
CONTEXT_EXPORT_DOCKERFILE = "FROM scratch\nCOPY . /\n"


def _secret_config(allowed_paths: Sequence[str]) -> str:
    rules = [{"id": f"allowed-path-{i}", "path": path} for i, path in enumerate(allowed_paths)]
    return yaml.safe_dump({"allow-rules": rules})


def _run_trivy(mount_source: Path, target_args: list[str], description: str, allowed_paths: Sequence[str]) -> None:
    with tempfile.NamedTemporaryFile("w", prefix="trivy-secret-", suffix=".yaml") as secret_config:
        secret_config.write(_secret_config(allowed_paths))
        secret_config.flush()
        cmd = [
            "docker",
            "run",
            "--rm",
            "--volume",
            f"{mount_source}:{SCAN_MOUNT}:ro",
            "--volume",
            f"{secret_config.name}:{SECRET_CONFIG_MOUNT}:ro",
            TRIVY_IMAGE,
            *target_args,
            *TRIVY_SECRET_ARGS,
            "--secret-config",
            SECRET_CONFIG_MOUNT,
        ]
        click.echo(f"Scanning {description} for secrets...")
        returncode = subprocess.run(cmd).returncode
    if returncode == FINDINGS_EXIT_CODE:
        raise click.ClickException(
            f"Secrets found in {description}. Remove the reported files from the build "
            "context, or exclude them in the Dockerfile's .dockerignore, before publishing."
        )
    if returncode != 0:
        raise click.ClickException(f"Secret scanner failed on {description} (exit code {returncode}).")


def scan_build_context(dockerfile: Path, context: Path, *, allowed_paths: Sequence[str]) -> None:
    """Fail if the build context Docker sends for ``dockerfile`` contains secrets.

    The export applies the same ignore file as the real build: the
    ``<Dockerfile>.dockerignore`` beside ``dockerfile`` when present, otherwise
    ``context/.dockerignore``. ``allowed_paths`` are regular expressions for
    context-relative files whose findings are known, committed test fixtures.
    """
    with tempfile.TemporaryDirectory(prefix="image-context-scan-") as tmp:
        tmp_path = Path(tmp)
        export_dockerfile = tmp_path / "Dockerfile"
        export_dockerfile.write_text(CONTEXT_EXPORT_DOCKERFILE)
        dockerfile_ignore = dockerfile.with_name(f"{dockerfile.name}.dockerignore")
        if dockerfile_ignore.exists():
            shutil.copyfile(dockerfile_ignore, tmp_path / "Dockerfile.dockerignore")
        export_dir = tmp_path / "context"
        subprocess.run(
            [
                "docker",
                "buildx",
                "build",
                "--quiet",
                "--file",
                str(export_dockerfile),
                "--output",
                f"type=local,dest={export_dir}",
                str(context),
            ],
            check=True,
        )
        _run_trivy(export_dir, ["fs", SCAN_MOUNT], f"the build context of {dockerfile}", allowed_paths)


def scan_image_layout(layout: Path) -> None:
    """Fail if any layer of the image in OCI layout directory ``layout`` contains secrets."""
    _run_trivy(layout.resolve(), ["image", "--input", SCAN_MOUNT], f"image {layout}", allowed_paths=())


@click.command()
@click.argument("layout", type=click.Path(exists=True, file_okay=False, path_type=Path))
def main(layout: Path) -> None:
    """Scan the image in LAYOUT, written by `docker buildx build --output type=oci,tar=false,dest=LAYOUT`."""
    scan_image_layout(layout)


if __name__ == "__main__":
    main()
