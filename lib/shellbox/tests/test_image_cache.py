# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Image build reuse across temporary task directories."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from shellbox.backends.local import images as images_module
from shellbox.backends.local.images import (
    UNPACK_CACHE_SUBDIR,
    UNPACK_TREE_PREFIX,
    clone_rootfs,
    image_bundle_parent,
    unpack_cached_rootfs,
)
from shellbox.backends.qemu.image import QemuAssets, stage_qemu_image
from shellbox.image import (
    DockerfileSource,
    ImageCache,
    PreparedImage,
    RegistryImage,
    image_source_key,
    prepared_image_workdir,
    qualify_registry_reference,
    strip_redundant_tag,
)
from shellbox.machine import UnsupportedMachineSpec


def test_strip_redundant_tag_drops_a_tag_only_when_a_digest_is_present():
    digest = "sha256:" + "a" * 64
    tagged = RegistryImage(f"registry.test:5000/org/image:release@{digest}")
    plain = RegistryImage(f"registry.test:5000/org/image@{digest}")

    assert strip_redundant_tag(tagged.reference) == plain.reference
    assert strip_redundant_tag(plain.reference) == plain.reference
    assert strip_redundant_tag("registry.test:5000/org/image:release") == "registry.test:5000/org/image:release"
    assert image_source_key(tagged) == image_source_key(plain)


def test_qualify_registry_reference_names_docker_hub_images():
    digest = "sha256:" + "a" * 64

    assert qualify_registry_reference(f"alexgshaw/image@{digest}") == f"docker.io/alexgshaw/image@{digest}"
    assert qualify_registry_reference(f"ghcr.io/org/image@{digest}") == f"ghcr.io/org/image@{digest}"
    assert qualify_registry_reference("localhost:5000/org/image") == "localhost:5000/org/image"
    assert qualify_registry_reference("ubuntu:24.04") == "docker.io/library/ubuntu:24.04"


@pytest.mark.parametrize("working_directory,expected", [("/task workspace", "/task workspace"), ("", "/")])
def test_image_working_directory(tmp_path, working_directory, expected):
    blobs = tmp_path / "blobs" / "sha256"
    blobs.mkdir(parents=True)
    config = json.dumps({"config": {"WorkingDir": working_directory}}).encode()
    config_digest = hashlib.sha256(config).hexdigest()
    config_path = blobs / config_digest
    config_path.write_bytes(config)
    manifest = json.dumps({"config": {"digest": f"sha256:{config_digest}"}}).encode()
    manifest_digest = hashlib.sha256(manifest).hexdigest()
    (blobs / manifest_digest).write_bytes(manifest)
    (tmp_path / "index.json").write_text(
        json.dumps(
            {
                "manifests": [
                    {
                        "digest": f"sha256:{manifest_digest}",
                        "annotations": {"org.opencontainers.image.ref.name": "image"},
                    }
                ]
            }
        )
    )
    image = PreparedImage(tmp_path, f"sha256:{manifest_digest}", RegistryImage("fixture"))
    assert prepared_image_workdir(image) == expected
    config_path.write_bytes(json.dumps({"config": {"WorkingDir": "/changed"}}).encode())
    with pytest.raises(ValueError):
        prepared_image_workdir(image)


@pytest.fixture
def layered_oci_image(oci_image):
    layers = []
    for files in ({"data/payload": b"original", "data/deleted": b"lower"}, {"data/.wh.deleted": b""}):
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as output:
            for name, contents in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(contents)
                entry.mode = 0o644
                output.addfile(entry, io.BytesIO(contents))
        layers.append(archive.getvalue())
    return oci_image(
        tuple(layers),
        {
            "Env": ["PATH=/bin", "FIXTURE=from=image"],
            "WorkingDir": "/data",
            "Entrypoint": ["/bin/service", "--foreground"],
            "Cmd": ["--port", "8000"],
            "User": "0:0",
        },
    )


def test_local_image_unpack_applies_layers_and_keeps_each_unpack_independent(tmp_path, layered_oci_image, umoci_path):
    first = unpack_cached_rootfs(layered_oci_image, tmp_path / "first", umoci_path)
    second = unpack_cached_rootfs(layered_oci_image, tmp_path / "second", umoci_path)
    assert (first.root / "data/payload").read_bytes() == b"original"
    assert not (first.root / "data/deleted").exists()
    (first.root / "data/payload").write_bytes(b"changed")
    assert (second.root / "data/payload").read_bytes() == b"original"
    assert first.environment == {"PATH": "/bin", "FIXTURE": "from=image"}
    assert first.workdir == "/data"
    assert first.entrypoint + first.arguments == ("/bin/service", "--foreground", "--port", "8000")


def test_local_image_refuses_nonroot_default_user_before_unpack(tmp_path, oci_image):
    image = oci_image((), {"User": "1000:1000"})
    cache = tmp_path / UNPACK_CACHE_SUBDIR
    with pytest.raises(UnsupportedMachineSpec):
        unpack_cached_rootfs(image, cache, umoci=tmp_path / "must-not-run")
    assert not (cache / f"{UNPACK_TREE_PREFIX}{image.manifest_digest.replace(':', '-')}").exists()


def test_unpack_cache_unpacks_once_per_digest_and_shares_the_tree(
    tmp_path, layered_oci_image, umoci_unpack_calls, umoci_path
):
    """Two callers of one digest share one cached rootfs; only the first unpacks."""
    image = layered_oci_image
    cache = tmp_path / UNPACK_CACHE_SUBDIR
    calls = umoci_unpack_calls
    first = unpack_cached_rootfs(image, cache, umoci_path)
    second = unpack_cached_rootfs(image, cache, umoci_path)
    assert len(calls) == 1, "the second caller must reuse the digest-keyed tree, not unpack again"
    tree = cache / f"{UNPACK_TREE_PREFIX}{image.manifest_digest.replace(':', '-')}"
    assert first.root == second.root == tree / "rootfs"
    assert (first.root / "data/payload").read_bytes() == b"original"
    assert first.environment == second.environment
    assert first.root_marker == second.root_marker
    if first.root_marker is not None:
        assert (first.root / first.root_marker).exists()


def test_unpack_cache_failed_owner_removes_its_tree(tmp_path, layered_oci_image, monkeypatch):
    """An owner whose unpack fails removes the partial tree, so no waiter verifies it."""

    def failed_unpack(args, *rest, **kwargs):
        directory = Path(args[-1])
        (directory / "rootfs").mkdir(parents=True)
        (directory / "rootfs" / "partial").write_text("half-written")
        raise RuntimeError("unpack exploded")

    monkeypatch.setattr(subprocess, "run", failed_unpack)
    cache = tmp_path / UNPACK_CACHE_SUBDIR
    with pytest.raises(RuntimeError, match="unpack exploded"):
        unpack_cached_rootfs(layered_oci_image, cache, tmp_path / "umoci")
    tree = cache / f"{UNPACK_TREE_PREFIX}{layered_oci_image.manifest_digest.replace(':', '-')}"
    assert not tree.exists(), "the failed owner's partial tree must be removed before the lock releases"


def test_unpack_cache_wipes_a_partial_tree_from_a_killed_owner(tmp_path, layered_oci_image, umoci_path):
    """A SIGKILLed owner leaves an unverified tree; the next holder wipes it and unpacks."""
    digest = layered_oci_image.manifest_digest.replace(":", "-")
    cache = tmp_path / UNPACK_CACHE_SUBDIR
    tree = cache / f"{UNPACK_TREE_PREFIX}{digest}"
    # A killed owner's partial tree: files landed, but no umoci.json.
    (tree / "rootfs").mkdir(parents=True)
    (tree / "rootfs" / "partial").write_text("half-written")
    cached = unpack_cached_rootfs(layered_oci_image, cache, umoci_path)
    # The holder re-unpacked rather than trusting the partial tree.
    assert not (cached.root / "partial").exists()
    assert (tree / "umoci.json").is_file()
    # The rebuilt tree verifies as this digest.
    verified = unpack_cached_rootfs(layered_oci_image, cache, umoci_path)
    assert verified.root == cached.root


@pytest.mark.skipif(sys.platform != "linux", reason="clone_rootfs shells out to GNU cp --reflink")
def test_clone_rootfs_makes_a_private_writable_copy(tmp_path, layered_oci_image, umoci_path):
    cached = unpack_cached_rootfs(layered_oci_image, tmp_path / UNPACK_CACHE_SUBDIR, umoci_path)
    clone = clone_rootfs(cached.root, tmp_path / "clone")
    assert (clone / "data/payload").read_bytes() == b"original"
    (clone / "data/payload").write_bytes(b"changed")
    assert (cached.root / "data/payload").read_bytes() == b"original"
    with pytest.raises(FileExistsError):
        clone_rootfs(cached.root, tmp_path / "clone")


def test_image_bundle_parent_falls_back_to_the_temp_root_without_reflink(tmp_path, monkeypatch):
    """A cache whose filesystem cannot reflink keeps the legacy temp-root placement."""
    monkeypatch.setattr(images_module, "reflink_supported", lambda source, target: False)
    assert image_bundle_parent(tmp_path / "cache") == Path(tempfile.gettempdir())


@pytest.mark.parametrize("tampering", ["config", "tag", "manifest-path"])
def test_local_image_rejects_changed_or_invalid_identity_before_unpack(tmp_path, layered_oci_image, tampering):
    image = layered_oci_image
    if tampering == "config":
        manifest = json.loads((image.layout / "blobs/sha256" / image.manifest_digest.split(":")[1]).read_bytes())
        (image.layout / "blobs/sha256" / manifest["config"]["digest"].split(":")[1]).write_bytes(b"{}")
    elif tampering == "tag":
        index = json.loads((image.layout / "index.json").read_text())
        index["manifests"][0]["digest"] = f"sha256:{'0' * 64}"
        (image.layout / "index.json").write_text(json.dumps(index))
    else:
        invalid_digest = "sha256:../../outside"
        image = replace(image, manifest_digest=invalid_digest)
        index = json.loads((image.layout / "index.json").read_text())
        index["manifests"][0]["digest"] = invalid_digest
        (image.layout / "index.json").write_text(json.dumps(index))
    cache = tmp_path / "unpacked"
    with pytest.raises(ValueError):
        unpack_cached_rootfs(image, cache, tmp_path / "must-not-run")
    tree = cache / f"{UNPACK_TREE_PREFIX}{image.manifest_digest.replace(':', '-')}"
    assert not tree.exists()


def test_pinned_registry_image_reuses_verified_local_layout_offline(tmp_path, layered_oci_image, monkeypatch):
    image = layered_oci_image
    cache_dir = tmp_path / "cache"
    destination = cache_dir / image.manifest_digest.replace(":", "-")
    shutil.copytree(image.layout, destination)

    def unavailable(*_args, **_kwargs):
        pytest.fail("An immutable local cache hit must not invoke an external image tool")

    monkeypatch.setattr(subprocess, "run", unavailable)
    source = RegistryImage(f"registry.invalid/task@{image.manifest_digest}")
    prepared = ImageCache(cache_dir).prepare(source)
    assert prepared.manifest_digest == image.manifest_digest
    assert prepared.layout == destination
    assert prepared_image_workdir(prepared) == "/data"


@pytest.mark.parametrize("tampering", ["config", "layer", "tag"])
@pytest.mark.parametrize("already_loaded", [False, True])
def test_pinned_registry_cache_rejects_corruption(tmp_path, layered_oci_image, monkeypatch, tampering, already_loaded):
    image = layered_oci_image
    cache_dir = tmp_path / "cache"
    destination = cache_dir / image.manifest_digest.replace(":", "-")
    shutil.copytree(image.layout, destination)
    cache = ImageCache(cache_dir)
    source = RegistryImage(f"registry.invalid/task@{image.manifest_digest}")
    if already_loaded:
        cache.prepare(source)
    manifest = json.loads((destination / "blobs/sha256" / image.manifest_digest.split(":")[1]).read_bytes())
    if tampering == "tag":
        index = json.loads((destination / "index.json").read_text())
        index["manifests"][0]["digest"] = manifest["config"]["digest"]
        (destination / "index.json").write_text(json.dumps(index))
    else:
        descriptor = manifest["config"] if tampering == "config" else manifest["layers"][0]
        (destination / "blobs/sha256" / descriptor["digest"].split(":")[1]).write_bytes(b"corrupt")

    def unavailable(*_args, **_kwargs):
        pytest.fail("Corrupt local cache entries must fail closed")

    monkeypatch.setattr(subprocess, "run", unavailable)
    with pytest.raises(ValueError):
        cache.prepare(source)


def test_pinned_registry_cache_still_requires_configured_signature_verification(
    tmp_path, layered_oci_image, monkeypatch
):
    image = layered_oci_image
    cache_dir = tmp_path / "cache"
    shutil.copytree(image.layout, cache_dir / image.manifest_digest.replace(":", "-"))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"default": [{"type": "reject"}]}))

    def rejected(args, **_kwargs):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="signature verification rejected")

    monkeypatch.setattr(subprocess, "run", rejected)
    with pytest.raises(RuntimeError, match="signature verification rejected"):
        ImageCache(cache_dir, policy=policy).prepare(RegistryImage(f"registry.invalid/task@{image.manifest_digest}"))


def test_registry_index_pin_can_resolve_platform_manifest_online(tmp_path, layered_oci_image, monkeypatch):
    image = layered_oci_image

    def copy(args, **_kwargs):
        destination = Path(args[-1].removeprefix("oci:").removesuffix(":image"))
        shutil.copytree(image.layout, destination)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", copy)
    prepared = ImageCache(tmp_path / "cache").prepare(RegistryImage(f"registry.invalid/task@sha256:{'0' * 64}"))
    assert prepared.manifest_digest == image.manifest_digest
    assert prepared_image_workdir(prepared) == "/data"


@pytest.mark.parametrize(
    "reference,copied",
    [
        (f"python:3.10-slim@sha256:{'1' * 64}", f"docker://python@sha256:{'1' * 64}"),
        (
            f"registry.invalid:5000/team/task:v1@sha256:{'1' * 64}",
            f"docker://registry.invalid:5000/team/task@sha256:{'1' * 64}",
        ),
        ("registry.invalid:5000/team/task:v1", "docker://registry.invalid:5000/team/task:v1"),
    ],
)
def test_registry_copy_drops_the_tag_of_a_digest_pinned_reference(
    tmp_path, layered_oci_image, monkeypatch, reference, copied
):
    sources = []

    def copy(args, **_kwargs):
        sources.append(args[-2])
        destination = Path(args[-1].removeprefix("oci:").removesuffix(":image"))
        shutil.copytree(layered_oci_image.layout, destination)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", copy)
    ImageCache(tmp_path / "cache").prepare(RegistryImage(reference))
    assert sources == [copied]


def test_identical_contexts_share_a_build_and_content_changes_rebuild(tmp_path, monkeypatch):
    contexts = [tmp_path / name for name in ("first", "second")]
    contexts[0].mkdir()
    (contexts[0] / "Dockerfile").write_text("FROM fixture\nCOPY payload /payload\n")
    (contexts[0] / "payload").write_bytes(b"first")
    shutil.copytree(contexts[0], contexts[1])
    builds = []

    def run(args, **_kwargs):
        if args[:2] == ("docker", "build"):
            builds.append((Path(args[-1]) / "payload").read_bytes())
        elif args[0] == "skopeo":
            layout = Path(args[-1].removeprefix("oci:").removesuffix(":image"))
            blobs = layout / "blobs/sha256"
            blobs.mkdir(parents=True)
            config = json.dumps(
                {
                    "os": "linux",
                    "architecture": "amd64",
                    "config": {"WorkingDir": "/task workspace"},
                    "payload": builds[-1].decode(),
                }
            ).encode()
            config_digest = hashlib.sha256(config).hexdigest()
            (blobs / config_digest).write_bytes(config)
            manifest = json.dumps({"config": {"digest": f"sha256:{config_digest}"}, "layers": []}).encode()
            manifest_digest = hashlib.sha256(manifest).hexdigest()
            (blobs / manifest_digest).write_bytes(manifest)
            (layout / "index.json").write_text(
                json.dumps(
                    {
                        "manifests": [
                            {
                                "digest": f"sha256:{manifest_digest}",
                                "annotations": {"org.opencontainers.image.ref.name": "image"},
                            }
                        ]
                    }
                )
            )
        elif args[0] == "umoci":
            layout = Path(args[args.index("--image") + 1].removesuffix(":image"))
            descriptor = json.loads((layout / "index.json").read_text())["manifests"][0]
            bundle = Path(args[-1])
            (bundle / "rootfs/bin").mkdir(parents=True)
            (bundle / "rootfs/bin/sh").write_bytes(b"shell fixture")
            (bundle / "config.json").write_text(json.dumps({"process": {"user": {"uid": 0, "gid": 0}}}))
            (bundle / "umoci.json").write_text(json.dumps({"from_descriptor_path": {"descriptor_walk": [descriptor]}}))
        elif args[0] == "cc":
            Path(args[args.index("-o") + 1]).write_bytes(b"agent fixture")
        elif args[0] == "cpio":
            return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    cache = ImageCache(tmp_path / "cache")
    first = cache.prepare(DockerfileSource(contexts[0], contexts[0] / "Dockerfile"))
    shutil.rmtree(contexts[0])
    second = cache.prepare(DockerfileSource(contexts[1], contexts[1] / "Dockerfile"))
    assert builds == [b"first"]
    assert first.manifest_digest == second.manifest_digest
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    for name in ("qemu", "kernel", "busybox"):
        (assets_dir / name).write_bytes(b"runtime fixture")
    (assets_dir / "firmware").mkdir()
    (assets_dir / "firmware/bios-microvm.bin").write_bytes(b"firmware fixture")
    (assets_dir / "libraries").mkdir()
    assets = QemuAssets(
        qemu=assets_dir / "qemu",
        kernel=assets_dir / "kernel",
        busybox=assets_dir / "busybox",
        firmware=assets_dir / "firmware",
        libraries=assets_dir / "libraries",
        umoci=Path("umoci"),
        disk_size_mb=1,
        runtime_id="fixture",
    )
    bundle = stage_qemu_image(second, assets, tmp_path / "bundles")
    metadata = json.loads((bundle / "image.json").read_text())
    assert metadata["manifest_digest"] == second.manifest_digest
    assert metadata["cwd"] == "/task workspace"
    manifest = json.loads((second.layout / "blobs/sha256" / second.manifest_digest.split(":")[1]).read_bytes())
    config_path = second.layout / "blobs/sha256" / manifest["config"]["digest"].split(":")[1]
    original_config = config_path.read_bytes()
    config_path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        stage_qemu_image(second, assets, tmp_path / "bundles")
    config_path.write_bytes(original_config)
    assert metadata["dockerfile_sha256"] == hashlib.sha256((contexts[1] / "Dockerfile").read_bytes()).hexdigest()
    (contexts[1] / "payload").write_bytes(b"changed")
    changed = cache.prepare(DockerfileSource(contexts[1], contexts[1] / "Dockerfile"))
    assert builds == [b"first", b"changed"]
    assert changed.manifest_digest != first.manifest_digest
