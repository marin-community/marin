# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Secret scanning for container images published to public registries.

Every check runs Trivy's filesystem secret scanner in a pinned container and
fails when it reports any finding.

``scan_build_context`` exports the files Docker would send for a Dockerfile,
after its ignore file is applied, and scans them. Local build-and-push
commands run it before pushing, because a developer checkout is the only build
input that can hold files absent from the repository.

``scan_image_layout`` scans each layer and the configuration of an image in an
OCI layout directory. The image publishing workflow runs it before each push,
and ``scan_local_image`` runs it on an image saved from the local Docker
engine. Layers are scanned one at a time as plain directories because Trivy's
image mode skips the layers it guesses belong to a base image.
"""

import json
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path

import click
import yaml
import zstandard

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
# Trivy's built-in allow rules skip whole path classes. These three also match
# our own sources and build outputs (any path containing `test`, `examples/`, or
# ending in `.md`), so they are disabled.
DISABLED_BUILTIN_ALLOW_RULES = ("tests", "examples", "markdown")
# Installed Python distributions come from public package indexes; their test
# keys and documentation examples are not ours to leak.
INSTALLED_PACKAGE_PATHS = r"(^|/)(site|dist)-packages/"
IMAGE_CONFIG_FILENAME = "image-config.json"


def _secret_config(allowed_paths: Sequence[str]) -> str:
    paths = (INSTALLED_PACKAGE_PATHS, *allowed_paths)
    rules = [{"id": f"allowed-path-{i}", "path": path} for i, path in enumerate(paths)]
    return yaml.safe_dump({"allow-rules": rules, "disable-allow-rules": list(DISABLED_BUILTIN_ALLOW_RULES)})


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
            f"Secrets found in {description}. Remove the reported files from the image, or "
            "exclude them in the Dockerfile's .dockerignore, before publishing."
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


def _blob_path(layout: Path, digest: str) -> Path:
    algorithm, encoded = digest.split(":", 1)
    return layout / "blobs" / algorithm / encoded


def _image_manifests(layout: Path) -> list[dict]:
    """Return every image manifest present in the layout.

    ``docker save`` keeps the full index of a multi-platform image but only the
    blobs for platforms in the local engine, so absent manifests are skipped.
    """
    pending = list(json.loads((layout / "index.json").read_text())["manifests"])
    manifests = []
    while pending:
        blob = _blob_path(layout, pending.pop()["digest"])
        if not blob.exists():
            continue
        document = json.loads(blob.read_bytes())
        if "manifests" in document:
            pending.extend(document["manifests"])
        else:
            manifests.append(document)
    if not manifests:
        raise click.ClickException(f"No image manifests found in {layout}")
    return manifests


def _extract_regular_files(blob: Path, media_type: str, dest: Path) -> None:
    # Attestation manifests carry in-toto JSON layers, which are scanned as-is.
    if ".tar" not in media_type:
        shutil.copyfile(blob, dest / blob.name)
        return
    with blob.open("rb") as raw:
        if media_type.endswith("+zstd"):
            with (
                zstandard.ZstdDecompressor().stream_reader(raw) as stream,
                tarfile.open(fileobj=stream, mode="r|") as layer,
            ):
                _extract_members(layer, dest)
        else:
            # Uncompressed and gzip layers; "r|*" detects gzip from the stream.
            with tarfile.open(fileobj=raw, mode="r|*") as layer:
                _extract_members(layer, dest)


def _extract_members(layer: tarfile.TarFile, dest: Path) -> None:
    for member in layer:
        if member.isfile():
            layer.extract(member, dest, filter="data")


def scan_image_layout(layout: Path, *, allowed_paths: Sequence[str] = ()) -> None:
    """Fail if any layer or the configuration of the image in OCI layout ``layout`` contains secrets.

    Every layer is scanned, including base-image layers and files that later
    layers delete, because all of them are published with the image.
    ``allowed_paths`` are regular expressions for layer-relative files whose
    findings are accepted upstream artifacts (not applied to image config).
    """
    layout = layout.resolve()
    scanned: set[str] = set()
    for manifest in _image_manifests(layout):
        with tempfile.TemporaryDirectory(prefix="image-config-scan-") as tmp:
            config_dir = Path(tmp)
            shutil.copyfile(_blob_path(layout, manifest["config"]["digest"]), config_dir / IMAGE_CONFIG_FILENAME)
            _run_trivy(config_dir, ["fs", SCAN_MOUNT], f"the configuration of image {layout}", allowed_paths=())
        for descriptor in manifest["layers"]:
            digest = descriptor["digest"]
            if digest in scanned:
                continue
            scanned.add(digest)
            with tempfile.TemporaryDirectory(prefix="image-layer-scan-") as tmp:
                layer_dir = Path(tmp)
                _extract_regular_files(_blob_path(layout, digest), descriptor["mediaType"], layer_dir)
                _run_trivy(layer_dir, ["fs", SCAN_MOUNT], f"layer {digest} of image {layout}", allowed_paths)


def scan_local_image(image: str) -> None:
    """Fail if the image ``image`` in the local Docker engine contains secrets."""
    with tempfile.TemporaryDirectory(prefix="image-save-scan-") as tmp:
        archive = Path(tmp) / "image.tar"
        subprocess.run(["docker", "save", "--output", str(archive), image], check=True)
        layout = Path(tmp) / "layout"
        with tarfile.open(archive) as saved:
            saved.extractall(layout, filter="data")
        archive.unlink()
        scan_image_layout(layout)


@click.command()
@click.argument("layout", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--allow-path",
    "allowed_paths",
    multiple=True,
    help="Regex for a layer-relative file path whose secret-scanner finding is an accepted upstream artifact.",
)
def main(layout: Path, allowed_paths: tuple[str, ...]) -> None:
    """Scan the image in LAYOUT, written by `docker buildx build --output type=oci,tar=false,dest=LAYOUT`."""
    scan_image_layout(layout, allowed_paths=allowed_paths)


if __name__ == "__main__":
    main()
