# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lay out the pinned index and state as a Docker build context over the retrieval runtime image.

The full-index actor image adds the verified Lucene index and the ``state.json`` pin from
``environment.py`` to the runtime image built by ``runtime.py``. Files are split into COPY layers
below the registry layer limit and archived reproducibly so the build is auditable and repeatable.
"""

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.openresearcher import OpenResearcherState

from experiments.post_training.task_curation.datasets.openresearcher.environment import RETRIEVAL
from experiments.post_training.task_curation.environment import PINNED_IMAGE

MAX_LAYER_BYTES = 6 * 1024**3
STATE_PATH = "/opt/openresearcher/state.json"
INDEX_PATH = "/opt/openresearcher/index/bm25/"


@dataclass(frozen=True)
class ActorImageContext:
    directory: Path
    archive: Path
    layer_bytes: tuple[int, ...]


def verify_index(index: Path, manifest: Path, state: OpenResearcherState) -> None:
    """Require the downloaded index manifest and every listed file to match the pinned state."""
    data = manifest.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != state.index_manifest_sha256:
        raise ValueError(
            f"Index manifest has SHA-256 {digest}, not the pinned {state.index_manifest_sha256}"
        )
    listed = set()
    for entry in json.loads(data):
        relative = PurePosixPath(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Index manifest path escapes the index root: {relative}")
        path = index / relative
        if path.stat().st_size != entry["bytes"] or file_sha256(StoragePath(str(path))) != entry["sha256"]:
            raise ValueError(f"Index file differs from the sealed manifest: {relative}")
        listed.add(relative.as_posix())
    actual = {path.relative_to(index).as_posix() for path in index.rglob("*") if path.is_file()}
    if actual != listed:
        raise ValueError(f"Index files differ from the sealed manifest: {sorted(actual ^ listed)}")


def layer_index(directory: Path, context: Path, *, max_layer_bytes: int = MAX_LAYER_BYTES) -> tuple[int, ...]:
    """Move the staged index files into bounded COPY layer directories and return their byte sizes."""
    sizes: list[int] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > max_layer_bytes:
            raise ValueError(f"Index file exceeds the layer budget: {path.name}")
        if not sizes or sizes[-1] + size > max_layer_bytes:
            sizes.append(0)
        target = context / f"index-{len(sizes) - 1:04d}" / path.relative_to(directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        sizes[-1] += size
    return tuple(sizes)


def write_context(
    index: Path,
    manifest: Path,
    context: Path,
    *,
    base_image: str,
    state: OpenResearcherState = RETRIEVAL,
    max_layer_bytes: int = MAX_LAYER_BYTES,
) -> tuple[int, ...]:
    """Write the state, index layers and final Dockerfile for a digest-pinned base image."""
    if PINNED_IMAGE.fullmatch(base_image) is None:
        raise ValueError("Actor runtime image requires an immutable digest")
    verify_index(index, manifest, state)
    context.mkdir(parents=True, exist_ok=False)
    layers = layer_index(index, context, max_layer_bytes=max_layer_bytes)
    (context / "state.json").write_text(state.model_dump_json(indent=2))
    lines = [f"FROM {base_image}", f"COPY state.json {STATE_PATH}"]
    lines.extend(f"COPY index-{position:04d}/ {INDEX_PATH}" for position in range(len(layers)))
    (context / "Dockerfile").write_text("\n".join(lines) + "\n")
    return layers


def write_archive(context: Path, archive: Path) -> None:
    """Write a deterministic gzip tar of ``context`` for the image builder."""
    paths = sorted(context.rglob("*"), key=lambda path: (path.is_file(), path.relative_to(context).as_posix()))
    with archive.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=1) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as tar:
                for path in paths:
                    info = tar.gettarinfo(str(path), arcname="./" + path.relative_to(context).as_posix())
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    if path.is_file():
                        with path.open("rb") as stream:
                            tar.addfile(info, stream)
                    else:
                        tar.addfile(info)


def prepare_context(
    workdir: Path,
    index: Path,
    manifest: Path,
    *,
    base_image: str,
    state: OpenResearcherState = RETRIEVAL,
    max_layer_bytes: int = MAX_LAYER_BYTES,
) -> ActorImageContext:
    """Prepare the build context and its reproducible archive under ``workdir``."""
    context = workdir / "context"
    layers = write_context(
        index, manifest, context, base_image=base_image, state=state, max_layer_bytes=max_layer_bytes
    )
    archive = workdir / "context.tar.gz"
    write_archive(context, archive)
    return ActorImageContext(directory=context, archive=archive, layer_bytes=layers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-image", required=True, help="Digest-pinned runtime image built by runtime.py.")
    parser.add_argument("--index", type=Path, required=True, help="Downloaded bm25 index directory to layer.")
    parser.add_argument("--manifest", type=Path, required=True, help="Sealed index-manifest.json beside the index.")
    parser.add_argument("--workdir", type=Path, required=True, help="Work directory for the prepared build context.")
    args = parser.parse_args()
    result = prepare_context(args.workdir, args.index, args.manifest, base_image=args.base_image)
    summary = {
        "archive": str(result.archive),
        "archive_sha256": file_sha256(StoragePath(str(result.archive))),
        "dockerfile": str(result.directory / "Dockerfile"),
        "state": str(result.directory / "state.json"),
        "layer_bytes": list(result.layer_bytes),
        "index_manifest_sha256": RETRIEVAL.index_manifest_sha256,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
