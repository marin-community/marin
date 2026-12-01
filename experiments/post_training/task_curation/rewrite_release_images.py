# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Republish a retained release with its build contexts resolved to digest-pinned images.

The backend-image repair's second step (coordinator image-rewrite GO, ruling
259a9715, 2026-11-30): a retained release whose rows declare an unresolved
``docker_build`` context cannot execute — ``require_resolved_environment``
refuses every machine spec — so the repair builds the context in-region
(``launch_cohort_image_build``), then rewrites the release rows onto the built
image's digest through this command. The tool generalizes the e2egit
curl-repair-20261130a republish (commits 79ad0499/468be1f4) into a maintained,
idempotent command:

- every row's actor AND grader ``environment_requirements`` moves from
  ``docker_build`` to the binding's digest-pinned ``docker_image``. The binding
  verifies end to end before any rewrite: the staged contexts manifest must
  name exactly this release pin, its recorded tarball digest must match the
  staged archive's bytes, every rewritten row's declared context must share
  one canonical digest (recorded in the provenance), and the bindings line
  must name the same source. A mismatch anywhere refuses the rewrite — the
  built image came from different bytes than the release declares;
- ``task_sha256`` is recomputed for every rewritten row — the conversion
  layer verifies ``sha256(task_spec) == task_sha256`` on read, so stale hashes
  would refuse the release;
- each row's serialized bytes keep the release's own JSON style (detected per
  row: compact or spaced), so untouched values reserialize identically;
- ``--baked-setup`` removes setup commands the image baked in, verbatim by
  exact string; every other command survives;
- ``repair-provenance.json`` lands beside the rows recording the changed
  fields, the input and output release pins, the image digest, the declared
  context digest and the ruling;
- the rewrite commits to the SAME release repository as a new revision, so
  every prior revision stays byte-identical history.

The command is idempotent: a release whose rows already carry the binding's
digest with no ``docker_build`` re-verifies and prints the existing revision
without creating a new commit.
"""

import argparse
import base64
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

PROVENANCE_FILENAME = "repair-provenance.json"
TASKS_FILENAME = "tasks.parquet"
STAGED_MANIFEST_FILENAME = "contexts-manifest.json"


DOCKER_IMAGE_REFERENCE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")


def canonical_image_reference(image: str) -> str:
    """The canonical ``repo@sha256:digest`` pin a TaskSpec accepts.

    A bindings destination may carry a tag (``repo:tag@repo@sha256:…``);
    the reference written into rows is the final canonical member. A
    reference already in canonical form passes through unchanged.
    """
    match = DOCKER_IMAGE_REFERENCE.fullmatch(image)
    if match is not None:
        return image
    match = re.fullmatch(r"(?:[^\s@]+@)?([^\s@]+@sha256:[0-9a-f]{64})", image)
    if match is None:
        raise ValueError(f"The pinned image is not a canonical repo@sha256:digest reference: {image}")
    return match.group(1)


@dataclass(frozen=True)
class ImageBinding:
    """One built context: the source it belongs to and the digest-pinned image it produced."""

    source_id: str
    image: str

    @classmethod
    def parse(cls, line: str) -> "ImageBinding":
        """Parse a bindings.txt line: ``<source_id> <pinned reference>``.

        The launch CLI emits the pinned reference as the line's final member,
        ending at the digest (its shape is ``<repo>:<tag>@<repo>@sha256:…``
        when the destination carries a tag). The reference the TaskSpec
        schema accepts is the canonical digest pin — ``<repo>@sha256:<64
        hex>`` — so a tagged destination reduces to its canonical final
        ``repo@sha256:digest`` member before use.
        """
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed binding line: {line!r}")
        return cls(source_id=parts[0], image=canonical_image_reference(parts[-1]))


def read_bindings(path: str) -> tuple[ImageBinding, ...]:
    """Read every non-empty, non-comment bindings.txt line."""
    configure_coreweave_s3()
    text = Path(path).read_text() if not path.startswith("s3://") else StoragePath(path).read_text()
    bindings = tuple(
        ImageBinding.parse(line) for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )
    if not bindings:
        raise ValueError(f"No image bindings in {path}")
    return bindings


@dataclass(frozen=True)
class VerifiedBinding:
    """A binding proven to describe exactly this release's declared context."""

    source_id: str
    image: str
    context_uri: str
    context_sha256: str
    declared_context_sha256: str


def verify_binding(
    *,
    repo: str,
    revision: str,
    binding: ImageBinding,
    contexts_manifest: dict,
) -> VerifiedBinding:
    """Verify the built image came from exactly this release's declared bytes.

    The chain: the staged contexts manifest names the release pin the context
    was materialized from; its recorded tarball digest matches the staged
    archive's bytes; the bindings line names the manifest's source; the
    manifest carries exactly one entry for that source. A rewrite may target
    the original pin or any revision whose ``repair-provenance.json`` chains
    back to it with the same context digest and image — that is what makes the
    command idempotent rather than refusing its own output. A mismatch
    anywhere means the image was built from different bytes than the release
    declares, and the rewrite refuses.
    """
    entries = [entry for entry in contexts_manifest if entry.get("source_id") == binding.source_id]
    if len(entries) != 1:
        raise ValueError(
            f"The staged contexts manifest carries {len(entries)} entries for {binding.source_id}; exactly one expected"
        )
    entry = entries[0]
    if entry["release_repo"] != repo:
        raise ValueError(
            f"The staged context was materialized from {entry['release_repo']}; this rewrite targets {repo}"
        )
    resolve_rewrite_origin(repo, revision, entry, binding)
    archive = StoragePath(entry["context_uri"]).read_bytes()
    staged_context_sha256 = hashlib.sha256(archive).hexdigest()
    if entry["context_sha256"] != staged_context_sha256:
        raise ValueError(
            f"The staged archive hashes to {staged_context_sha256[:12]}; the manifest records "
            f"{entry['context_sha256'][:12]}"
        )
    return VerifiedBinding(
        source_id=binding.source_id,
        image=binding.image,
        context_uri=entry["context_uri"],
        context_sha256=staged_context_sha256,
        declared_context_sha256="",
    )


SUPERSEDED_REWRITES_KEY = "superseded_rewrites"
"""The manifest key naming (context digest, image digest) pairs an earlier
repair of this same release recorded before a corrected-context rebuild
replaced them. The chain walk accepts a hop whose recorded pair matches one of
these (fail-closed: absent the key, every hop must record exactly the
manifest's staged context and the binding's image)."""


def _canonical_superseded_rewrites(entry: dict) -> tuple[tuple[str, str], ...]:
    """Canonicalize the declared superseded rewrites; refuse a malformed pair.

    Each pair names the context digest and the image digest one defective
    earlier repair recorded; the image canonicalizes so a tagged destination
    recorded by an older tool build still matches.
    """
    pairs = []
    for pair in entry.get(SUPERSEDED_REWRITES_KEY, ()):
        try:
            image = canonical_image_reference(pair["docker_image"])
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"The manifest's {SUPERSEDED_REWRITES_KEY} entry is not a context+image pair: {pair!r}"
            ) from error
        context = pair["context_sha256"]
        if not isinstance(context, str) or len(context) != 64:
            raise ValueError(f"The manifest's {SUPERSEDED_REWRITES_KEY} context digest is malformed: {context!r}")
        pairs.append((context, image))
    return tuple(pairs)


def resolve_rewrite_origin(repo: str, revision: str, entry: dict, binding: ImageBinding) -> None:
    """Accept the manifest's pin or any provenance-chained rewrite of it.

    Each hop must record the manifest's staged context digest with the pinned
    image the binding names — or a (context, image) pair the manifest
    explicitly declares superseded, the record of a corrected-context rebuild
    replacing an earlier defective build of this same release. A provenance
    chain that reaches the manifest's release pin proves the rows this
    rewrite targets were produced by this same repair. Anything else refuses.
    """
    origin = entry["release_revision"]
    superseded = _canonical_superseded_rewrites(entry)
    seen = set()
    current = revision
    while current != origin:
        if current in seen:
            raise ValueError(f"Repair provenance cycles at {current[:12]}: {repo}")
        seen.add(current)
        try:
            path = hf_hub_download(repo, PROVENANCE_FILENAME, repo_type="dataset", revision=current)
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise ValueError(
                f"Revision {current[:12]} is neither the manifest's release pin {origin[:12]} nor a "
                "provenance-carrying rewrite of it"
            ) from exc
        provenance = json.loads(Path(path).read_bytes())
        recorded_context = provenance.get("context_sha256")
        recorded_image = canonical_image_reference(provenance["docker_image"])
        pair = (recorded_context, recorded_image)
        if pair != (entry["context_sha256"], binding.image) and pair not in superseded:
            if recorded_context == entry["context_sha256"] or recorded_context in {context for context, _ in superseded}:
                raise ValueError(f"Revision {current[:12]} was rewritten onto a different image than the binding pins")
            raise ValueError(f"Revision {current[:12]} was rewritten from a different context than the manifest staged")
        current = provenance["source_revision"]
    return


def row_json_style(serialized: str) -> str:
    """Detect a row's JSON serialization style: ``compact`` or ``spaced``.

    The rewrite reserializes every row it touches; rows whose values the
    rewrite does not change must come back byte-identical, so the style
    follows each release's own convention rather than imposing one.
    """
    document = json.loads(serialized)
    if json.dumps(document, separators=(",", ":"), ensure_ascii=False) == serialized:
        return "compact"
    if json.dumps(document, ensure_ascii=False) == serialized:
        return "spaced"
    raise ValueError("Release row uses an unrecognized JSON serialization style")


def serialize(document: dict, style: str) -> str:
    """Reserialize a row in its release's detected style."""
    if style == "compact":
        return json.dumps(document, separators=(",", ":"), ensure_ascii=False)
    return json.dumps(document, ensure_ascii=False)


def rewrite_spec(spec: dict, image: str, baked_setup: tuple[str, ...]) -> tuple[dict, list[str]]:
    """Rewrite one task spec's environments onto the pinned image; return spec and changed fields."""
    changed = []
    requirements = [
        entry
        for entry in (spec.get("environment_requirements"), (spec.get("grader") or {}).get("environment"))
        if entry is not None
    ]
    for environment in requirements:
        if environment.get("docker_build") is not None:
            environment["docker_build"] = None
            changed.append("docker_build")
        if environment.get("docker_image") != image:
            environment["docker_image"] = image
            changed.append("docker_image")
        if baked_setup:
            surviving = [command for command in environment.get("setup_commands") or [] if command not in baked_setup]
            if len(surviving) != len(environment.get("setup_commands") or []):
                environment["setup_commands"] = surviving
                changed.append("setup_commands")
    return spec, sorted(set(changed))


def context_content_digest(build: dict) -> str:
    """The content identity of one declared build: what a Docker build would consume.

    File modification timestamps are archival noise — every row of a converted
    cohort carries its own — while the bytes, paths and modes a build consumes
    are identical across those rows. The digest therefore covers exactly the
    build-relevant material, so a context shared in content counts as one
    however many distinct mtimes the rows record.
    """
    files = sorted(
        (
            resource["path"],
            hashlib.sha256(base64.b64decode(resource["source"]["content_base64"], validate=True)).hexdigest(),
            resource.get("mode"),
        )
        for resource in build.get("files") or ()
    )
    directories = sorted((entry["path"], entry["mode"]) for entry in build.get("empty_directories") or ())
    return hashlib.sha256(json.dumps([files, directories], separators=(",", ":")).encode()).hexdigest()


def declared_context_digests(records: list[dict]) -> set[str]:
    """Every distinct declared context content across the release's rows and environments.

    The rewritten release must have shared one context in content: a per-row
    variety means the single-image binding cannot cover it, and the rewrite
    refuses. Timestamps are excluded (see ``context_content_digest``) — only
    material a Docker build consumes counts.
    """
    digests = set()
    for record in records:
        spec = json.loads(record["task_spec"])
        for environment in (
            spec.get("environment_requirements"),
            (spec.get("grader") or {}).get("environment"),
        ):
            build = environment.get("docker_build") if environment else None
            if build is not None:
                digests.add(context_content_digest(build))
    return digests


def republish(
    *,
    repo: str,
    revision: str,
    binding: ImageBinding,
    contexts_manifest: dict,
    baked_setup: tuple[str, ...],
    ruling: str,
    repair_name: str,
    reason: str,
) -> dict:
    """Rewrite the release at ``revision`` onto the bound image and commit; idempotent."""
    binding = ImageBinding(source_id=binding.source_id, image=canonical_image_reference(binding.image))
    verified = verify_binding(
        repo=repo,
        revision=revision,
        binding=binding,
        contexts_manifest=contexts_manifest,
    )
    local = hf_hub_download(repo, TASKS_FILENAME, repo_type="dataset", revision=revision)
    table = pq.read_table(local)
    columns = table.column_names
    if "task_spec" not in columns:
        raise ValueError(f"Release {repo}@{revision[:12]} carries no task_spec column: {columns}")
    records = table.to_pylist()
    declared = declared_context_digests(records)
    if len(declared) > 1:
        raise ValueError(f"The release declares {len(declared)} distinct contexts; the single-image binding covers one")
    verified = VerifiedBinding(
        source_id=verified.source_id,
        image=verified.image,
        context_uri=verified.context_uri,
        context_sha256=verified.context_sha256,
        declared_context_sha256=next(iter(declared)) if declared else "",
    )
    styles = [row_json_style(record["task_spec"]) for record in records]
    rewritten = []
    changed_fields = []
    for record, style in zip(records, styles, strict=True):
        spec = json.loads(record["task_spec"])
        spec, changed = rewrite_spec(spec, verified.image, baked_setup)
        changed_fields.extend(changed)
        serialized = serialize(spec, style)
        record["task_spec"] = serialized
        record["task_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
        rewritten.append(record)
    task_count = len(records)
    if not changed_fields:
        provenance = _provenance(
            verified=verified,
            input_revision=revision,
            output_revision=revision,
            changed_fields=[],
            ruling=ruling,
            repair_name=repair_name,
            reason=reason,
            task_count=task_count,
        )
        provenance["head_revision"] = revision
        print(json.dumps({"state": "already-pinned", "revision": revision, "provenance": provenance}, indent=2))
        return provenance
    scratch = Path(tempfile.mkdtemp(prefix="atlas-image-rewrite-"))
    tasks_out = scratch / TASKS_FILENAME
    pq.write_table(pa.Table.from_pylist(rewritten, schema=table.schema), tasks_out, compression="zstd")
    provenance = _provenance(
        verified=verified,
        input_revision=revision,
        output_revision=None,
        changed_fields=changed_fields,
        ruling=ruling,
        repair_name=repair_name,
        reason=reason,
        task_count=task_count,
    )
    rows_revision = api_commit(
        repo=repo,
        parent=revision,
        message=f"{repair_name}: rewrite the build contexts to the digest-pinned image ({task_count} specs)",
        files={TASKS_FILENAME: tasks_out},
    )
    provenance["output_revision"] = rows_revision
    provenance_out = scratch / PROVENANCE_FILENAME
    provenance_out.write_text(json.dumps(provenance, indent=2) + "\n")
    head_revision = api_commit(
        repo=repo,
        parent=rows_revision,
        message=f"{repair_name}: the repair provenance",
        files={PROVENANCE_FILENAME: provenance_out},
    )
    provenance["head_revision"] = head_revision
    print(
        json.dumps(
            {"state": "republished", "revision": head_revision, "provenance": provenance},
            indent=2,
            sort_keys=True,
        )
    )
    return provenance


def api_commit(*, repo: str, parent: str, message: str, files: dict[str, Path]) -> str:
    """Commit the staged files at a parent revision; return the new revision."""
    commit = HfApi().create_commit(
        repo_id=repo,
        repo_type="dataset",
        parent_commit=parent,
        commit_message=message,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in files.items()],
    )
    return commit.oid


def _provenance(
    *,
    verified: VerifiedBinding,
    input_revision: str,
    output_revision: str | None,
    changed_fields: list[str],
    ruling: str,
    repair_name: str,
    reason: str,
    task_count: int,
) -> dict:
    return {
        "repair": repair_name,
        "ruling": ruling,
        "reason": reason,
        "source_id": verified.source_id,
        "source_revision": input_revision,
        "output_revision": output_revision,
        "docker_image": verified.image,
        "context_uri": verified.context_uri,
        "context_sha256": verified.context_sha256,
        "declared_context_sha256": verified.declared_context_sha256 or None,
        "changed_fields": sorted(set(changed_fields)),
        "task_count": task_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="the retained release repository to rewrite")
    parser.add_argument("--revision", required=True, help="the pinned release revision to rewrite")
    parser.add_argument("--bindings", required=True, help="the cohort build's bindings.txt (local or s3 URI)")
    parser.add_argument(
        "--contexts-manifest",
        required=True,
        help="the staged cohort-to-context manifest the build consumed (local or s3 URI)",
    )
    parser.add_argument(
        "--baked-setup",
        default="",
        help="pipe-separated setup commands the image baked in; removed from the rewritten rows",
    )
    parser.add_argument("--ruling", required=True, help="the coordinator ruling authorizing the rewrite")
    parser.add_argument("--repair-name", required=True, help="the repair campaign name (the provenance key)")
    parser.add_argument("--reason", required=True, help="why the rewrite is safe (the provenance reason)")
    args = parser.parse_args()
    bindings = read_bindings(args.bindings)
    if len(bindings) != 1:
        raise SystemExit("This release carries exactly one cohort context; pass one binding")
    configure_coreweave_s3()
    manifest_bytes = (
        Path(args.contexts_manifest).read_bytes()
        if not args.contexts_manifest.startswith("s3://")
        else StoragePath(args.contexts_manifest).read_bytes()
    )
    contexts_manifest = json.loads(manifest_bytes)
    baked = tuple(command for command in args.baked_setup.split("|") if command)
    republish(
        repo=args.repo,
        revision=args.revision,
        binding=bindings[0],
        contexts_manifest=contexts_manifest,
        baked_setup=baked,
        ruling=args.ruling,
        repair_name=args.repair_name,
        reason=args.reason,
    )


if __name__ == "__main__":
    main()
