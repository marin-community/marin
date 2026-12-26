# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census each task's target language from a published Atlas cohort's own artifacts.

The census ranks evidence the way the Atlas tag policy does: a declared deliverable file, a declared
language tag or a frozen upstream language label first; then a pinned gold patch or the implementation
paths a task instructs the solver to create; and only then prompt text. Prompt-only evidence is
reported separately and never counted as supported language mass.

Usage:

    python -m experiments.post_training.task_curation.language_census \
        --cohorts cohorts.json --archives archives.json --receipt-uri s3://bucket/receipts

``cohorts.json`` describes one frozen load::

    {"load_id": "…", "revision": 67,
     "sources": {"source:id": {"status": "Available", "intended_use": "train",
                               "task_count": 5000, "final_tasks_uri": "s3://…/tasks.parquet",
                               "api_grader_type": "unit-tests", "parent_source_id": null}}}

``archives.json`` maps a legacy source that has no task artifact to a pinned TaskTrove archive::

    {"TaskTrove:laion__exp_rpt_stack-jest-v5": "open-thoughts/TaskTrove@0292300…:laion__…/tasks.parquet"}
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import tarfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath

JS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs")
TS_SUFFIXES = (".ts", ".tsx")
EXECUTABLE_GRADERS = frozenset({"unit-tests", "unit_test", "script", "math-verify", "answer-graded"})
"""Source grader types that run a program or a script; a judge or absent grader is not executable."""
CREATED_PATH = re.compile(
    r"\b(?:create|write|implement|save|add|put|place|produce|generate|define)\b[^.\n]{0,180}?"
    r"(/app/[A-Za-z0-9_./+-]+\.(js|jsx|mjs|cjs|ts|tsx))(?![A-Za-z0-9])",
    re.IGNORECASE,
)
PROMPT_JS = re.compile(
    r"\b(?:in|using|with)\s+(?:the\s+)?(?:javascript|node\.?js)\b|\bjavascript\b[^.\n]{0,80}\b(?:file|module|program|script)\b"
    r"|\b(?:file|module|program|script)\b[^.\n]{0,80}\bjavascript\b|\b(?:node\.?js|jest|npm)\b|```js\b",
    re.IGNORECASE,
)
PROMPT_TS = re.compile(r"\btypescript\b|```ts\b", re.IGNORECASE)
FENCE_LANGUAGE = re.compile(r"```([A-Za-z0-9+#._-]*)")
PATCH_FILE = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
THREEJS_SOURCE = "ccore:ThreeJS-3D-Scenes-v2"
THREEJS_MODULE = re.compile(r"\.js\b|Three\.js", re.IGNORECASE)
JS_TEST_PATH = re.compile(r"tests/.*\.(?:js|jsx|mjs|cjs|ts|tsx)$")
B64_KEYS = ("content_b64", "content_base64", "data_b64", "base64")


class EvidenceStrength(StrEnum):
    """How directly a verdict follows from the frozen task artifact."""

    STRUCTURED = "structured"
    PROMPT = "prompt"


@dataclass(frozen=True)
class CohortSource:
    """One source's frozen row: status, intended use, artifact and grader."""

    source_id: str
    status: str
    intended_use: str
    task_count: int | None
    final_tasks_uri: str | None
    api_grader_type: str | None
    parent_source_id: str | None

    @property
    def executable(self) -> bool:
        """Whether the source's verifier runs a program or a script."""
        return self.api_grader_type in EXECUTABLE_GRADERS

    @property
    def censused(self) -> bool:
        """Whether this source is a top-level Available train cohort."""
        return self.status == "Available" and self.intended_use == "train"


@dataclass(frozen=True)
class FrozenLoad:
    """A frozen Atlas load's declared sources."""

    load_id: str
    revision: int
    sources: Mapping[str, CohortSource]

    @classmethod
    def from_json(cls, document: Mapping) -> FrozenLoad:
        """Parse the census input file."""
        return cls(
            load_id=str(document["load_id"]),
            revision=int(document["revision"]),
            sources={
                source_id: CohortSource(
                    source_id=source_id,
                    status=str(row.get("status") or ""),
                    intended_use=str(row.get("intended_use") or ""),
                    task_count=row.get("task_count"),
                    final_tasks_uri=row.get("final_tasks_uri"),
                    api_grader_type=row.get("api_grader_type"),
                    parent_source_id=row.get("parent_source_id"),
                )
                for source_id, row in document["sources"].items()
            },
        )


@dataclass(frozen=True)
class LanguageVerdict:
    """One task's target language, the evidence behind it, and that evidence's strength."""

    language: str | None
    strength: EvidenceStrength | None
    evidence: str


@dataclass
class SourceCensus:
    """Exact per-source language counts and the task ids behind them."""

    source_id: str
    artifact: str | None
    rows: int = 0
    structured: Counter[str] = field(default_factory=Counter)
    prompt: Counter[str] = field(default_factory=Counter)
    unresolved: int = 0
    evidence: Counter[str] = field(default_factory=Counter)
    executable: bool = False
    javascript_positive_controls: int = 0
    language_task_ids: dict[str, list[str]] = field(default_factory=dict)
    skipped: str | None = None

    def record(self, verdict: LanguageVerdict, task_id: str, *, positive_control: bool) -> None:
        self.evidence[verdict.evidence] += 1
        if verdict.language is None:
            self.unresolved += 1
            return
        counts = self.structured if verdict.strength is EvidenceStrength.STRUCTURED else self.prompt
        counts[verdict.language] += 1
        self.language_task_ids.setdefault(verdict.language, []).append(task_id)
        if verdict.language == "javascript" and positive_control:
            self.javascript_positive_controls += 1

    def language_counts(self, strength: EvidenceStrength) -> dict[str, int]:
        counts = self.structured if strength is EvidenceStrength.STRUCTURED else self.prompt
        return dict(counts)


def suffix_language(path: str) -> str | None:
    """The Atlas language a file path's extension names, or ``None`` for a non-JS/TS path."""
    lowered = path.lower()
    if lowered.endswith(JS_SUFFIXES):
        return "javascript"
    if lowered.endswith(TS_SUFFIXES):
        return "typescript"
    return None


def deliverable_language(task: Mapping) -> str | None:
    """The language of a task's declared output file, when exactly one language is declared."""
    if str(task.get("answer_type") or "") != "file":
        return None
    languages = {suffix_language(str(path)) for path in task.get("output_paths") or ()} - {None}
    return languages.pop() if len(languages) == 1 else None


def declared_tag_language(task: Mapping) -> str | None:
    """The language a task's own tags declare, keeping JavaScript and TypeScript distinct."""
    tags = {str(tag) for tag in task.get("tags") or ()}
    if "language:javascript" in tags:
        return "javascript"
    if "language:typescript" in tags:
        return "typescript"
    return None


def resource_payload(entry: Mapping) -> bytes | None:
    """A resource's inline bytes across the encodings the releases use."""
    source = entry.get("source")
    if isinstance(source, Mapping) and source is not entry:
        payload = resource_payload(source)
        if payload is not None:
            return payload
    for key in ("content", "data", "bytes", "inline", "body", "payload"):
        value = entry.get(key)
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        if isinstance(value, str):
            return value.encode()
    for key in B64_KEYS:
        value = entry.get(key)
        if isinstance(value, str):
            try:
                return base64.b64decode(value, validate=True)
            except ValueError as error:
                raise ValueError(f"Resource {entry.get('path')!r} carries invalid base64") from error
    return None


def find_resource(task: Mapping, suffix: str) -> bytes | None:
    """The first resource whose path ends with ``suffix`` and carries inline bytes."""
    for group in (task.get("resources") or {}).values():
        for entry in group or ():
            if isinstance(entry, Mapping) and str(entry.get("path", "")).endswith(suffix):
                payload = resource_payload(entry)
                if payload is not None:
                    return payload
    return None


def gold_patch_language(patch: bytes) -> str | None:
    """The language a gold patch touches more often; a tie goes to JavaScript."""
    counts: Counter[str] = Counter()
    for name in PATCH_FILE.findall(patch.decode("utf-8", "replace")):
        lowered = name.lower()
        if lowered.endswith(".d.ts"):
            continue
        if lowered.endswith(JS_SUFFIXES):
            counts["javascript"] += 1
        elif lowered.endswith(TS_SUFFIXES):
            counts["typescript"] += 1
    if counts["javascript"] == counts["typescript"] == 0:
        return None
    return "javascript" if counts["javascript"] >= counts["typescript"] else "typescript"


def created_implementation_language(text: str) -> str | None:
    """The language of the implementation files a task instructs the solver to create."""
    languages = {suffix_language(path) for path in (match[0] for match in CREATED_PATH.findall(text))} - {None}
    if len(languages) == 1:
        return languages.pop()
    if languages:
        return "javascript" if "javascript" in languages else "typescript"
    return None


def prompt_language(text: str) -> LanguageVerdict | None:
    """Weaker prompt-only evidence, recorded separately from a structured verdict."""
    if PROMPT_TS.search(text):
        return LanguageVerdict("typescript", EvidenceStrength.PROMPT, "prompt_typescript")
    if PROMPT_JS.search(text):
        return LanguageVerdict("javascript", EvidenceStrength.PROMPT, "prompt_javascript")
    fences = {tag.lower() for tag in FENCE_LANGUAGE.findall(text)}
    if fences & {"js", "javascript", "jsx", "node"}:
        return LanguageVerdict("javascript", EvidenceStrength.PROMPT, "prompt_fence")
    return None


def classify_task(task: Mapping, prompt: str, source_id: str) -> LanguageVerdict:
    """Classify one frozen task, preferring its own declared fields over prompt text."""
    if language := deliverable_language(task):
        return LanguageVerdict(language, EvidenceStrength.STRUCTURED, "deliverable_file")
    if language := declared_tag_language(task):
        return LanguageVerdict(language, EvidenceStrength.STRUCTURED, "declared_tag")

    labels = task.get("labels") or {}
    base_group = str(labels.get("swe_rebench_base_group") or "")
    if base_group == "node":
        patch = find_resource(task, "solution/gold.patch")
        language = gold_patch_language(patch) if patch else None
        if language:
            return LanguageVerdict(language, EvidenceStrength.STRUCTURED, "gold_patch")
        return LanguageVerdict("node_unknown", EvidenceStrength.STRUCTURED, "gold_patch_missing")
    if base_group:
        return LanguageVerdict(base_group, EvidenceStrength.STRUCTURED, "base_group")

    if source_id == THREEJS_SOURCE:
        if THREEJS_MODULE.search(prompt):
            return LanguageVerdict("javascript", EvidenceStrength.STRUCTURED, "required_threejs_module")
        return LanguageVerdict("html", EvidenceStrength.STRUCTURED, "html_only_prompt")

    if language := created_implementation_language(prompt):
        return LanguageVerdict(language, EvidenceStrength.STRUCTURED, "created_implementation_path")
    if verdict := prompt_language(prompt):
        return verdict
    return LanguageVerdict(None, None, "no_code_evidence")


def archive_files(blob: bytes) -> dict[str, bytes]:
    """Decode one TaskTrove task archive's member bytes, ignoring link metadata the audit does not read."""
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile():
                continue
            handle = archive.extractfile(member)
            if handle is not None:
                files[name] = handle.read()
    return files


def classify_archive(files: Mapping[str, bytes], source_id: str) -> LanguageVerdict:
    """Classify a legacy TaskTrove archive from its required files and its test targets."""
    instruction = files.get("instruction.md", b"").decode("utf-8", "replace")
    if language := created_implementation_language(instruction):
        return LanguageVerdict(language, EvidenceStrength.STRUCTURED, "created_implementation_path")
    test_suffixes = Counter(name.rsplit(".", 1)[-1].lower() for name in files if JS_TEST_PATH.match(name))
    if test_suffixes.get("ts") or test_suffixes.get("tsx"):
        return LanguageVerdict("typescript", EvidenceStrength.STRUCTURED, "test_extension")
    if test_suffixes.get("js") or test_suffixes.get("jsx") or test_suffixes.get("mjs") or test_suffixes.get("cjs"):
        return LanguageVerdict("javascript", EvidenceStrength.STRUCTURED, "test_extension")
    return classify_task({}, instruction, source_id)


def parquet_batches(uri: str, columns: list[str], batch: int = 512) -> Iterator[list[dict]]:
    """Stream a task artifact in bounded batches without materializing the table."""
    path = StoragePath(uri)
    with path.open("rb") as handle:
        for rows in pq.ParquetFile(handle).iter_batches(batch_size=batch, columns=columns):
            yield rows.to_pylist()


@dataclass(frozen=True)
class ArchiveReference:
    """A pinned legacy TaskTrove archive that stands in for a source with no task artifact."""

    repo: str
    revision: str
    path: str

    @classmethod
    def parse(cls, value: str) -> ArchiveReference:
        """Parse ``repo@revision:path``."""
        repo_revision, separator, path = value.partition(":")
        repo, at, revision = repo_revision.partition("@")
        if not separator or not at:
            raise ValueError(f"Archive reference must be repo@revision:path, got {value!r}")
        return cls(repo, revision, path)


def iter_tasktrove_archives(reference: ArchiveReference) -> Iterator[tuple[str, dict[str, bytes]]]:
    """Stream one pinned TaskTrove archive as ``(identifier, files)`` pairs."""
    local = hf_hub_download(
        repo_id=reference.repo, filename=reference.path, revision=reference.revision, repo_type="dataset"
    )
    schema = pq.ParquetFile(local).schema_arrow
    identity_columns = [name for name in ("path", "id") if name in schema.names]
    index = 0
    for batch in pq.ParquetFile(local).iter_batches(batch_size=64, columns=["task_binary", *identity_columns]):
        for row in batch.to_pylist():
            identifier = str(row.get("path") or row.get("id") or index)
            yield identifier, archive_files(row["task_binary"])
            index += 1


def census_task_artifact(source: CohortSource) -> SourceCensus:
    """Count every task in one source's final task artifact."""
    census = SourceCensus(source_id=source.source_id, artifact=source.final_tasks_uri, executable=source.executable)
    uri = source.final_tasks_uri
    if not uri:
        census.skipped = "no final task artifact"
        return census
    for rows in parquet_batches(uri, ["task_id", "prompt", "task_json", "has_golden_control"]):
        for row in rows:
            census.rows += 1
            task = json.loads(row["task_json"]) if row.get("task_json") else {}
            verdict = classify_task(task, row.get("prompt") or "", source.source_id)
            census.record(verdict, str(row["task_id"]), positive_control=bool(row.get("has_golden_control")))
    return census


def census_archive(reference: ArchiveReference, source_id: str, executable: bool) -> SourceCensus:
    """Count every task in one pinned legacy TaskTrove archive."""
    census = SourceCensus(
        source_id=source_id, artifact=f"{reference.repo}@{reference.revision}:{reference.path}", executable=executable
    )
    for identifier, files in iter_tasktrove_archives(reference):
        census.rows += 1
        census.record(classify_archive(files, source_id), identifier, positive_control=False)
    return census


def census_sources(load: FrozenLoad, archives: Mapping[str, ArchiveReference]) -> dict[str, SourceCensus]:
    """Census every Available train cohort in a frozen load."""
    results: dict[str, SourceCensus] = {}
    for source_id, source in sorted(load.sources.items()):
        if not source.censused:
            continue
        if source_id in archives:
            results[source_id] = census_archive(archives[source_id], source_id, source.executable)
        else:
            results[source_id] = census_task_artifact(source)
    return results


def supported_totals(censuses: Iterable[SourceCensus], load: FrozenLoad) -> dict:
    """Sum structured and prompt-only JavaScript over top-level sources with an executable verifier."""
    top_level = [
        census for census in censuses if census.executable and not load.sources[census.source_id].parent_source_id
    ]
    return {
        "javascript_structured": sum(census.structured["javascript"] for census in top_level),
        "javascript_prompt_only": sum(census.prompt["javascript"] for census in top_level),
        "typescript_structured": sum(census.structured["typescript"] for census in top_level),
        "javascript_with_positive_control": sum(census.javascript_positive_controls for census in top_level),
        "top_level_sources": [census.source_id for census in top_level],
    }


def receipt(censuses: Mapping[str, SourceCensus], load: FrozenLoad) -> dict:
    """A serializable census receipt with counts, evidence, digests and per-language task ids."""
    sources = {}
    for source_id, census in censuses.items():
        identifiers = {language: sorted(ids) for language, ids in census.language_task_ids.items()}
        sources[source_id] = {
            "artifact": census.artifact,
            "rows": census.rows,
            "structured": dict(census.structured),
            "prompt_only": dict(census.prompt),
            "unresolved": census.unresolved,
            "evidence": dict(census.evidence),
            "executable": census.executable,
            "javascript_positive_controls": census.javascript_positive_controls,
            "skipped": census.skipped,
            "task_id_sha256": {
                language: hashlib.sha256("\n".join(ids).encode()).hexdigest() for language, ids in identifiers.items()
            },
            "task_ids": identifiers,
        }
    return {
        "load_id": load.load_id,
        "revision": load.revision,
        "sources": sources,
        "totals": supported_totals(censuses.values(), load),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts", required=True, type=str, help="Frozen load description (JSON)")
    parser.add_argument("--archives", default=None, type=str, help="Legacy source to pinned archive (JSON)")
    parser.add_argument("--receipt-uri", required=True, type=str, help="Where to write the receipt")
    args = parser.parse_args()
    load = FrozenLoad.from_json(json.loads(Path(args.cohorts).read_text(encoding="utf-8")))
    archive_map = json.loads(Path(args.archives).read_text(encoding="utf-8")) if args.archives else {}
    archives = {source_id: ArchiveReference.parse(value) for source_id, value in archive_map.items()}
    censuses = census_sources(load, archives)
    document = receipt(censuses, load)
    StoragePath(args.receipt_uri).write_bytes(
        json.dumps(document, indent=1, ensure_ascii=False).encode(), auto_mkdir=True
    )
    print(json.dumps(document["totals"], indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
