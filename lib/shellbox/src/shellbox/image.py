# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve registry images and Dockerfiles into local, pinned OCI layouts."""

import base64
import binascii
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from rigging.filesystem.path_validation import validate_relative_file_path, validate_relative_file_paths

OCI_TAG = "image"


@dataclass(frozen=True)
class RegistryImage:
    """An OCI registry reference such as ghcr.io/org/image:tag."""

    reference: str


@dataclass(frozen=True)
class DockerfileSource:
    """A Dockerfile and its build context."""

    context: Path
    dockerfile: Path


class InlineFile(BaseModel):
    """File bytes encoded as canonical base64, including UTF-8 text files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["inline_file"] = "inline_file"
    content_base64: str

    @field_validator("content_base64")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        try:
            payload = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("Invalid base64 resource content") from error
        if base64.b64encode(payload).decode("ascii") != value:
            raise ValueError("Base64 resource content must be canonical")
        return value


class TaskResource(BaseModel):
    """One inline regular file in a workspace or build context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    source: InlineFile
    mode: str | None = Field(default=None, pattern=r"^[0-7]{3,4}$")
    mtime_ns: int | None = Field(default=None, strict=True)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validate_relative_file_path(value)
        return value


def write_resource(resource: TaskResource, target: Path) -> None:
    """Materialize an inline file with its declared metadata."""
    target.write_bytes(base64.b64decode(resource.source.content_base64))
    target.chmod(0o644 if resource.mode is None else int(resource.mode, 8))
    if resource.mtime_ns is not None:
        os.utime(target, ns=(resource.mtime_ns, resource.mtime_ns))


DOCKERFILE = "Dockerfile"
"""The path of a Docker build context's Dockerfile."""


class BuildDirectory(BaseModel):
    """An explicit empty directory retained from an original build archive."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    mode: str = Field(pattern=r"^[0-7]{3,4}$")
    mtime_ns: int = Field(strict=True)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validate_relative_file_path(value)
        return value


class DockerBuildContext(BaseModel):
    """Unresolved Docker build inputs, preserved as data without executing the recipe.

    Paths are relative to the context root, including ``Dockerfile``. Retaining the
    recipe does not pin mutable base images or downloads made during a build.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[TaskResource, ...]
    empty_directories: tuple[BuildDirectory, ...] = Field(default=(), exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def validate_files(self) -> "DockerBuildContext":
        validate_relative_file_paths(resource.path for resource in self.files)
        directory_paths = [entry.path for entry in self.empty_directories]
        validate_relative_file_paths(directory_paths)
        for directory in directory_paths:
            for resource in self.files:
                if (
                    resource.path == directory
                    or resource.path.startswith(directory + "/")
                    or directory.startswith(resource.path + "/")
                ):
                    raise ValueError(f"Empty build directory conflicts with a file: {directory}")
        if not any(resource.path == DOCKERFILE for resource in self.files):
            raise ValueError("A Docker build context requires Dockerfile")
        return self


@contextmanager
def stage_image(
    source: RegistryImage | DockerfileSource | DockerBuildContext,
) -> Iterator[RegistryImage | DockerfileSource]:
    """Keep inline build inputs on disk for the duration of a build."""
    if not isinstance(source, DockerBuildContext):
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="task-build-") as directory:
        root = Path(directory)
        for resource in source.files:
            target = root / resource.path
            target.parent.mkdir(parents=True, exist_ok=True)
            write_resource(resource, target)
        for entry in source.empty_directories:
            target = root / entry.path
            target.mkdir(parents=True, exist_ok=True)
            target.chmod(int(entry.mode, 8))
            os.utime(target, ns=(entry.mtime_ns, entry.mtime_ns))
        yield DockerfileSource(root, root / DOCKERFILE)


@dataclass(frozen=True)
class PreparedImage:
    """One Linux amd64 image resolved to a content-addressed OCI layout."""

    layout: Path
    manifest_digest: str
    source: RegistryImage | DockerfileSource


class UnsupportedImagePlatform(ValueError):
    """The verified image configuration declares a platform the runtime cannot use."""


OCI_OS = "linux"
OCI_ARCHITECTURE = "amd64"


def validate_image_platform(config: dict[str, Any]) -> None:
    """Validate the platform selected for Shellbox OCI preparation."""
    if config["os"] != OCI_OS or config["architecture"] != OCI_ARCHITECTURE:
        raise UnsupportedImagePlatform(f"Only {OCI_OS}/{OCI_ARCHITECTURE} images are supported")


def _skopeo_reference(reference: str) -> str:
    """Drop the tag from a digest-pinned reference: Skopeo rejects a tag and a digest together.

    The digest alone selects the same image, so ``python:3.10-slim@sha256:...`` becomes ``python@sha256:...``.
    """
    name, separator, digest = reference.partition("@")
    if not separator:
        return reference
    repository, slash, last = name.rpartition("/")
    return f"{repository}{slash}{last.partition(':')[0]}@{digest}"


def _oci_blob(layout: Path, digest: str) -> Path:
    if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
        raise ValueError("Only sha256 OCI digests are supported")
    path = layout / "blobs" / "sha256" / digest.removeprefix("sha256:")
    with path.open("rb") as blob:
        actual = hashlib.file_digest(blob, "sha256").hexdigest()
    if f"sha256:{actual}" != digest:
        raise ValueError("Prepared image blob digest mismatch")
    return path


def _oci_json_blob(layout: Path, digest: str) -> dict[str, Any]:
    return json.loads(_oci_blob(layout, digest).read_bytes())


def _tagged_manifest_digest(layout: Path) -> str:
    index = json.loads((layout / "index.json").read_text())
    matching = [
        entry
        for entry in index["manifests"]
        if entry.get("annotations", {}).get("org.opencontainers.image.ref.name") == OCI_TAG
    ]
    if len(matching) != 1:
        raise ValueError("OCI layout must contain one image tag")
    return matching[0]["digest"]


def prepared_image_config(image: PreparedImage) -> dict[str, Any]:
    """Read the digest-verified image config, requiring its OCI tag to remain pinned."""
    if _tagged_manifest_digest(image.layout) != image.manifest_digest:
        raise ValueError("Prepared image tag no longer selects its pinned manifest")
    manifest = _oci_json_blob(image.layout, image.manifest_digest)
    return _oci_json_blob(image.layout, manifest["config"]["digest"])


def prepared_image_workdir(image: PreparedImage) -> str:
    """Read the selected image's initial working directory from its verified OCI config."""
    config = prepared_image_config(image)
    return config.get("config", {}).get("WorkingDir") or "/"


def image_source_key(source: RegistryImage | DockerfileSource) -> str:
    """Identify a registry reference or the current contents of a build context."""
    if isinstance(source, RegistryImage):
        return f"registry:{source.reference}"
    context = source.context.resolve()
    dockerfile = source.dockerfile.resolve()
    digest = hashlib.sha256()
    dockerfile_name = str(dockerfile.relative_to(context)) if dockerfile.is_relative_to(context) else "<external>"
    digest.update(f"{dockerfile_name}\0".encode())
    for path in sorted(context.rglob("*")):
        relative = path.relative_to(context)
        digest.update(f"{relative}\0".encode())
        stat = path.lstat()
        digest.update(f"{stat.st_mode}\0".encode())
        if path.is_symlink():
            digest.update(os.readlink(path).encode())
        elif path.is_file():
            digest.update(path.read_bytes())
    if not dockerfile.is_relative_to(context):
        digest.update(dockerfile.read_bytes())
    return f"dockerfile:{digest.hexdigest()}"


class ImageCache:
    """Reuse prepared sources within one Python process.

    Without a signature policy, registry references are process-lifetime snapshots.
    Dockerfile contexts are fingerprinted on each call so edits cause a new build.
    """

    def __init__(self, directory: Path, *, authfile: Path | None = None, policy: Path | None = None):
        self.directory = directory
        self.authfile = authfile
        self.policy = policy
        self._images: dict[str, PreparedImage] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def prepare(self, source: RegistryImage | DockerfileSource) -> PreparedImage:
        """Serialize preparation per source, reusing content unless a policy requires verification."""
        key = image_source_key(source)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            image = self._images.get(key)
            if image is not None and self.policy is None:
                _manifest_digest(image.layout, expected=image.manifest_digest)
                return replace(image, source=source)
            image = prepare_image(
                source,
                self.directory,
                authfile=self.authfile,
                policy=self.policy,
            )
            self._images[key] = image
            return image


@cache
def process_image_cache(directory: Path, authfile: Path | None, policy: Path | None) -> ImageCache:
    return ImageCache(directory.resolve(), authfile=authfile, policy=policy)


def _run(*args: str) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args[:2])} failed: {result.stderr[-2000:]}")


def _manifest_digest(layout: Path, *, expected: str | None = None) -> str:
    digest = _tagged_manifest_digest(layout)
    if expected is not None and digest != expected:
        raise ValueError("Prepared image tag no longer selects its pinned manifest")
    manifest = _oci_json_blob(layout, digest)
    config = _oci_json_blob(layout, manifest["config"]["digest"])
    validate_image_platform(config)
    for layer in manifest["layers"]:
        _oci_blob(layout, layer["digest"])
    return digest


def prepare_image(
    source: RegistryImage | DockerfileSource,
    cache: Path,
    *,
    authfile: Path | None = None,
    policy: Path | None = None,
) -> PreparedImage:
    """Copy or build an image and retain its selected platform by manifest digest.

    The default Skopeo policy accepts unsigned images. TLS verification remains
    enabled. Digest-pinned platform manifests already present in the cache are
    verified locally. A signature policy requires a fresh verified copy instead.
    """
    cache.mkdir(parents=True, exist_ok=True)
    if isinstance(source, RegistryImage) and ("://" in source.reference or not source.reference.strip()):
        raise ValueError("RegistryImage requires a container image reference without a URL scheme")
    pinned_digest = None
    if isinstance(source, RegistryImage):
        match = re.fullmatch(r".+@(sha256:[0-9a-f]{64})", source.reference)
        if match is not None:
            pinned_digest = match[1]
    if pinned_digest is not None and policy is None:
        destination = cache / pinned_digest.replace(":", "-")
        if destination.exists():
            _manifest_digest(destination, expected=pinned_digest)
            return PreparedImage(destination, pinned_digest, source)
    with tempfile.TemporaryDirectory(prefix="image-", dir=cache) as temporary:
        layout = Path(temporary) / "oci"
        skopeo_args = ["skopeo"]
        skopeo_args.extend(("--policy", str(policy)) if policy is not None else ("--insecure-policy",))
        skopeo_args.extend(("--override-os", OCI_OS, "--override-arch", OCI_ARCHITECTURE, "copy"))
        if authfile is not None:
            skopeo_args.extend(("--src-authfile", str(authfile)))
        if isinstance(source, RegistryImage):
            source_ref = f"docker://{_skopeo_reference(source.reference)}"
        else:
            tag = f"harbor-image-build:{uuid.uuid4().hex}"
            try:
                _run(
                    "docker",
                    "build",
                    "--platform",
                    f"{OCI_OS}/{OCI_ARCHITECTURE}",
                    "-f",
                    str(source.dockerfile),
                    "-t",
                    tag,
                    str(source.context),
                )
                source_ref = f"docker-daemon:{tag}"
                _run(*skopeo_args, source_ref, f"oci:{layout}:{OCI_TAG}")
            finally:
                subprocess.run(("docker", "image", "rm", tag), capture_output=True)
        if isinstance(source, RegistryImage):
            _run(*skopeo_args, source_ref, f"oci:{layout}:{OCI_TAG}")
        digest = _manifest_digest(layout)
        destination = cache / digest.replace(":", "-")
        if not destination.exists():
            try:
                layout.rename(destination)
            except FileExistsError:
                pass  # Another process published this content-addressed layout.
        _manifest_digest(destination, expected=digest)
        return PreparedImage(destination, digest, source)
