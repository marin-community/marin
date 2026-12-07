# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Republish a retained release with its build contexts resolved to digest-pinned images.

The backend-image repair's second step (coordinator image-rewrite GO, ruling
259a9715, 2026-11-30; per-row binding ruling, 2026-12-01): a retained release
whose rows declare an unresolved ``docker_build`` context cannot execute —
``require_resolved_environment`` refuses every machine spec — so the repair
builds the context in-region (``launch_cohort_image_build``), then rewrites
the release rows onto the built image's digest through this command. The tool
generalizes the e2egit curl-repair-20261130a republish (commits
79ad0499/468be1f4) into a maintained, idempotent command:

- every row's actor AND grader ``environment_requirements`` moves from
  ``docker_build`` to the binding's digest-pinned ``docker_image``. The binding
  verifies end to end before any rewrite: the staged contexts manifest must
  name exactly this release pin, its recorded tarball digest must match the
  staged archive's bytes, every rewritten row's declared context must be
  covered by a binding, and the bindings line must name the same source. A
  mismatch anywhere refuses the rewrite — the built image came from different
  bytes than the release declares;
- a release may declare MANY distinct contexts (the SWE trio shape: one
  context per repo-and-environment, crossing rows). Each row binds its OWN
  declared context digest to that context's built image — one build per
  distinct context (2026-12-01 ruling) — so a row's actor and grader may pin
  different images when they declare different contexts. A bindings line
  names its context: ``<source_id> <context_digest> <pinned reference>``. The
  landed single-context lines (``<source_id> <pinned reference>``) still bind
  a release that declares exactly one context;
- a row an earlier repair already pinned rebinds through the provenance
  chain: its recorded image maps back to the context digest it was built
  from, and re-pins onto that context's current binding. An image no earlier
  hop records refuses — the repair never guesses which context a pinned row
  came from;
- ``task_sha256`` is recomputed for every rewritten row — the conversion
  layer verifies ``sha256(task_spec) == task_sha256`` on read, so stale hashes
  would refuse the release;
- each row's serialized bytes keep the release's own JSON style (detected per
  row: compact or spaced), so untouched values reserialize identically;
- ``--baked-setup`` removes setup commands the image baked in, verbatim by
  exact string; every other command survives;
- ``repair-provenance.json`` lands beside the rows recording the changed
  fields, the input release pin, every (context, image) binding and the ruling;
  the returned report also records the output pin;
- the rewrite commits to the SAME release repository as a new revision, so
  every prior revision stays byte-identical history.

The command is idempotent: a release whose rows already carry the bindings'
digests with no ``docker_build`` re-verifies and prints the existing revision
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
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.license_publication import publish_licensed_population
from experiments.post_training.task_curation.sources import configured_sources

PROVENANCE_FILENAME = "repair-provenance.json"
TASKS_FILENAME = "tasks.parquet"
STAGED_MANIFEST_FILENAME = "contexts-manifest.json"


DOCKER_IMAGE_REFERENCE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
CONTEXT_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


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
    context_digest: str | None = None
    """The declared context content digest the image was built from; ``None``
    on a landed single-context line, which binds a release declaring exactly
    one context."""

    @classmethod
    def parse(cls, line: str) -> "ImageBinding":
        """Parse a bindings.txt line.

        The per-context shape names the declared context the image was built
        from: ``<source_id> <context_digest> <pinned reference>``. The landed
        single-context shape ``<source_id> <pinned reference>`` still binds a
        release that declares exactly one context. The launch CLI emits the
        pinned reference as the line's final member, ending at the digest
        (its shape is ``<repo>:<tag>@<repo>@sha256:…`` when the destination
        carries a tag). The reference the TaskSpec schema accepts is the
        canonical digest pin — ``<repo>@sha256:<64 hex>`` — so a tagged
        destination reduces to its canonical final ``repo@sha256:digest``
        member before use.
        """
        parts = line.split()
        if len(parts) not in (2, 3):
            raise ValueError(f"Malformed binding line: {line!r}")
        context_digest = parts[1] if len(parts) == 3 and CONTEXT_DIGEST_PATTERN.fullmatch(parts[1]) else None
        return cls(
            source_id=parts[0],
            image=canonical_image_reference(parts[-1]),
            context_digest=context_digest,
        )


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
    context_digest: str | None
    declared_context_sha256: str


def verify_bindings(
    *,
    repo: str,
    revision: str,
    bindings: tuple[ImageBinding, ...],
    contexts_manifest: list,
) -> tuple[dict[str, VerifiedBinding], tuple[tuple[str, str], ...]]:
    """Verify every binding describes exactly this release's declared bytes.

    The chain per binding: the staged contexts manifest names the release pin
    the context was materialized from; its recorded tarball digest matches the
    staged archive's bytes; the manifest carries exactly one entry for the
    binding's source and context. A rewrite may target the original pin or any
    revision whose ``repair-provenance.json`` chains back to it with an
    accepted (context, image) pair set — that is what makes the command
    idempotent rather than refusing its own output. A mismatch anywhere means
    an image was built from different bytes than the release declares, and
    the rewrite refuses.

    Returns the verified bindings keyed by declared context digest (an empty
    key for the single-context shape) and the chain's accepted (context,
    image) pairs in content space. A binding without a context digest (a
    landed single-context line) matches the manifest's only entry for its
    source; the rewrite then requires the release to declare exactly one
    context.
    """
    resolved = []
    for binding in bindings:
        candidates = [
            entry
            for entry in contexts_manifest
            if entry.get("source_id") == binding.source_id
            and (binding.context_digest is None or entry.get("context_digest") == binding.context_digest)
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"The staged contexts manifest carries {len(candidates)} entries for {binding.source_id}"
                f"{' context ' + binding.context_digest[:12] if binding.context_digest else ''}; exactly one expected"
            )
        resolved.append((candidates[0], binding))
    for entry, _ in resolved:
        if entry["release_repo"] != repo:
            raise ValueError(
                f"The staged context was materialized from {entry['release_repo']}; this rewrite targets {repo}"
            )
    accepted_pairs = resolve_rewrite_origin(repo, revision, resolved)
    verified: dict[str, VerifiedBinding] = {}
    for entry, binding in resolved:
        archive = StoragePath(entry["context_uri"]).read_bytes()
        staged_context_sha256 = hashlib.sha256(archive).hexdigest()
        if entry["context_sha256"] != staged_context_sha256:
            raise ValueError(
                f"The staged archive hashes to {staged_context_sha256[:12]}; the manifest records "
                f"{entry['context_sha256'][:12]}"
            )
        context_digest = binding.context_digest or entry.get("context_digest")
        if context_digest is not None and context_digest in verified:
            raise ValueError(f"Two bindings cover the same declared context {context_digest[:12]}")
        verified[context_digest or ""] = VerifiedBinding(
            source_id=binding.source_id,
            image=binding.image,
            context_uri=entry["context_uri"],
            context_sha256=staged_context_sha256,
            context_digest=context_digest,
            declared_context_sha256="",
        )
    return verified, accepted_pairs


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


def record_pairs(provenance: dict) -> tuple[tuple[str, str], ...]:
    """The (context digest, canonical image) pairs one provenance hop records.

    A per-context rewrite records every binding it applied, so its hop
    accepts a row pinned to any of its contexts' images. The landed
    single-context shape recorded one pair and stays readable.
    """
    if "bindings" in provenance:
        pairs = []
        for recorded in provenance["bindings"]:
            context = recorded["context_digest"]
            if not isinstance(context, str) or CONTEXT_DIGEST_PATTERN.fullmatch(context) is None:
                raise ValueError(f"The provenance hop records a malformed context digest: {context!r}")
            pairs.append((context, canonical_image_reference(recorded["docker_image"])))
        return tuple(pairs)
    return ((provenance["context_sha256"], canonical_image_reference(provenance["docker_image"])),)


def resolve_rewrite_origin(
    repo: str, revision: str, resolved: list[tuple[dict, ImageBinding]]
) -> tuple[tuple[str, str], ...]:
    """Accept the manifest's pin or any provenance-chained rewrite of it.

    Each hop must record a (context, image) pair set covered by this rewrite —
    the manifest's staged contexts with the pinned images the bindings name,
    a declared superseded pair (the record of a corrected-context rebuild
    replacing an earlier defective build of this same release), or a pair an
    earlier hop in this same walk already accepted. A provenance chain that
    reaches the manifest's release pin proves the rows this rewrite targets
    were produced by this same repair. Anything else refuses.

    Returns the accepted (declared context digest, image) pairs in content
    space, so the rewrite can attribute an already-pinned row onto its
    context's binding. A landed single-context hop records its archive digest
    rather than a content digest — those releases carry exactly one binding,
    where attribution does not consult the pairs, so the walk accepts them
    without translating.
    """
    origins = {entry["release_revision"] for entry, _ in resolved}
    if len(origins) != 1:
        raise ValueError(f"The staged contexts name {len(origins)} different release pins; exactly one expected")
    origin = next(iter(origins))
    accepted = set()
    content_pairs = set()
    for entry, binding in resolved:
        accepted.add((entry["context_sha256"], binding.image))
        if entry.get("context_digest") is not None:
            accepted.add((entry["context_digest"], binding.image))
            content_pairs.add((entry["context_digest"], binding.image))
        accepted.update(_canonical_superseded_rewrites(entry))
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
        pair_set = set(record_pairs(provenance))
        if not pair_set <= accepted:
            recorded_contexts = {context for context, _ in pair_set}
            if recorded_contexts <= {context for context, _ in accepted}:
                raise ValueError(f"Revision {current[:12]} was rewritten onto a different image than the binding pins")
            raise ValueError(f"Revision {current[:12]} was rewritten from a different context than the manifest staged")
        accepted.update(pair_set)
        if "bindings" in provenance:
            content_pairs.update(pair_set)
        current = provenance["source_revision"]
    return tuple(sorted(content_pairs))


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


def rewrite_spec(
    spec: dict,
    by_context: dict[str, VerifiedBinding],
    accepted_pairs: tuple[tuple[str, str], ...],
    baked_setup: tuple[str, ...],
) -> tuple[dict, list[str]]:
    """Rewrite one task spec's environments onto their own contexts' pinned images.

    Each environment resolves through its OWN declared context: a
    build-bearing environment binds the binding covering its declared content
    digest; an already-pinned environment (an earlier repair of this same
    release, chain-verified) attributes its image back through the walk's
    accepted pairs onto that context's current binding. The repair never
    guesses: an unattributable pinned image refuses.
    """
    image_contexts: dict[str, set[str]] = {}
    for digest, image in accepted_pairs:
        image_contexts.setdefault(image, set()).add(digest)
    single = len(by_context) == 1
    changed = []
    requirements = [
        entry
        for entry in (spec.get("environment_requirements"), (spec.get("grader") or {}).get("environment"))
        if entry is not None
    ]
    for environment in requirements:
        image = _environment_image(environment, by_context, image_contexts, single)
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


def _environment_image(
    environment: dict,
    by_context: dict[str, VerifiedBinding],
    image_contexts: dict[str, set[str]],
    single: bool,
) -> str:
    """The pinned image one environment rewrites onto; refuse an unattributable row."""
    build = environment.get("docker_build")
    if build is not None:
        binding = by_context.get(context_content_digest(build))
        if binding is None:
            raise ValueError("The release declares a build context no binding covers")
        return binding.image
    image = environment.get("docker_image")
    if image is None:
        raise ValueError("The environment declares neither a build context nor a pinned image")
    canonical = canonical_image_reference(image)
    if canonical in {binding.image for binding in by_context.values()}:
        return canonical
    if single:
        return next(iter(by_context.values())).image
    contexts = image_contexts.get(canonical, set())
    targets = {by_context[digest].image for digest in contexts if digest in by_context}
    if contexts - by_context.keys() or len(targets) != 1:
        raise ValueError(
            f"An already-pinned environment's image {canonical} attributes to no single current binding; refusing"
        )
    return next(iter(targets))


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

    Timestamps are excluded (see ``context_content_digest``) — only material a
    Docker build consumes counts. The rewrite requires every declared digest
    to be covered by a binding.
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
    intended_use: IntendedUse,
    repo: str,
    revision: str,
    bindings: tuple[ImageBinding, ...],
    contexts_manifest: list,
    baked_setup: tuple[str, ...],
    ruling: str,
    repair_name: str,
    reason: str,
) -> dict:
    """Rewrite the release at ``revision`` onto the bound images and commit; idempotent."""
    bindings = tuple(
        ImageBinding(
            source_id=binding.source_id,
            image=canonical_image_reference(binding.image),
            context_digest=binding.context_digest,
        )
        for binding in bindings
    )
    by_context, accepted_pairs = verify_bindings(
        repo=repo,
        revision=revision,
        bindings=bindings,
        contexts_manifest=contexts_manifest,
    )
    local = hf_hub_download(repo, TASKS_FILENAME, repo_type="dataset", revision=revision)
    table = pq.read_table(local)
    columns = table.column_names
    if "task_spec" not in columns:
        raise ValueError(f"Release {repo}@{revision[:12]} carries no task_spec column: {columns}")
    records = table.to_pylist()
    declared = declared_context_digests(records)
    if "" in by_context:
        if len(declared) > 1:
            raise ValueError(
                f"The release declares {len(declared)} distinct contexts; the single-context binding covers one"
            )
        # The landed single-context shape names no context digest; the release's
        # one declared digest keys the binding for the row rewrite.
        if declared:
            by_context = {next(iter(declared)): by_context[""]}
    else:
        uncovered = declared - set(by_context)
        if uncovered:
            raise ValueError(
                f"The release declares {len(declared)} distinct contexts; {len(uncovered)} have no binding "
                f"(first: {sorted(uncovered)[0][:12]})"
            )
    styles = [row_json_style(record["task_spec"]) for record in records]
    rewritten = []
    changed_fields = []
    for record, style in zip(records, styles, strict=True):
        spec = json.loads(record["task_spec"])
        spec, changed = rewrite_spec(spec, by_context, accepted_pairs, baked_setup)
        changed_fields.extend(changed)
        serialized = serialize(spec, style)
        record["task_spec"] = serialized
        record["task_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
        rewritten.append(record)
    task_count = len(records)
    if not changed_fields:
        provenance = _provenance(
            verified=by_context,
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
        verified=by_context,
        input_revision=revision,
        output_revision=None,
        changed_fields=changed_fields,
        ruling=ruling,
        repair_name=repair_name,
        reason=reason,
        task_count=task_count,
    )
    provenance_out = scratch / PROVENANCE_FILENAME
    provenance_out.write_text(json.dumps(provenance, indent=2) + "\n")
    published = publish_licensed_population(
        next(iter(by_context.values())).source_id,
        repo,
        scratch,
        (TASKS_FILENAME, PROVENANCE_FILENAME),
        body=f"# {repair_name}\n\n{reason}\n",
        pretty_name=repair_name,
        use=intended_use.value,
        expected_parent=revision,
    )
    # The embedded provenance cannot name its own commit. The returned report
    # records that pin; rows and provenance are published atomically.
    head_revision = published.revision
    provenance["output_revision"] = head_revision
    provenance["head_revision"] = head_revision
    print(
        json.dumps(
            {"state": "republished", "revision": head_revision, "provenance": provenance},
            indent=2,
            sort_keys=True,
        )
    )
    return provenance


def _provenance(
    *,
    verified: dict[str, VerifiedBinding],
    input_revision: str,
    output_revision: str | None,
    changed_fields: list[str],
    ruling: str,
    repair_name: str,
    reason: str,
    task_count: int,
) -> dict:
    single = next(iter(verified.values()))
    return {
        "repair": repair_name,
        "ruling": ruling,
        "reason": reason,
        "source_id": single.source_id,
        "source_revision": input_revision,
        "output_revision": output_revision,
        "bindings": [
            {
                "context_digest": binding.context_digest,
                "context_uri": binding.context_uri,
                "context_sha256": binding.context_sha256,
                "docker_image": binding.image,
            }
            for binding in sorted(verified.values(), key=lambda binding: binding.context_digest or "")
        ],
        "docker_image": single.image,
        "context_uri": single.context_uri,
        "context_sha256": single.context_sha256,
        "declared_context_sha256": single.declared_context_sha256 or None,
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
    sources = {binding.source_id for binding in bindings}
    if len(sources) != 1:
        raise SystemExit(f"All bindings must name one source; got {sorted(sources)}")
    source_id = next(iter(sources))
    source = {source.info.id: source for source in configured_sources()}[source_id]
    configure_coreweave_s3()
    manifest_bytes = (
        Path(args.contexts_manifest).read_bytes()
        if not args.contexts_manifest.startswith("s3://")
        else StoragePath(args.contexts_manifest).read_bytes()
    )
    contexts_manifest = json.loads(manifest_bytes)
    baked = tuple(command for command in args.baked_setup.split("|") if command)
    republish(
        intended_use=source.intended_use,
        repo=args.repo,
        revision=args.revision,
        bindings=bindings,
        contexts_manifest=contexts_manifest,
        baked_setup=baked,
        ruling=args.ruling,
        repair_name=args.repair_name,
        reason=args.reason,
    )


if __name__ == "__main__":
    main()
