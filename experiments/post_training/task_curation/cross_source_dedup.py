# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Durable cross-source duplicate map over the whole Atlas catalog.

Computes a versioned duplicate map per load_id over all Available, Drifted,
and Pending sources that have task payloads, completely separate from curriculum build.
A curriculum selection reads the map through :class:`DuplicateMapIndex` and drops each
cluster's non-canonical members among the sources it reads. Scanning a load's sources by
their published task payloads is the Atlas v2 pipeline's ``cross_source_dedup`` workflow.

Two match types are tracked and reported separately:
  1. ``exact_dedup_key``: exact ``taskcompendium.pipeline.fingerprints.deduplication_key``.
  2. ``subset_content_hash``: normalized instruction text + normalized verifier/test content
     hash, catching repackaged subset sources (e.g., FWeindel facet_v2/v3 subset of
     FACET-Terminal) whose environment or packaging metadata differs.

Canonical copy selection rule (``CANONICAL_RULE_VERSION = "v1"``):
  1. Source status rank: Available < Drifted < Pending.
  2. Upstream original over repackager (non-repackager < repackager).
  3. Larger parent source corpus (higher source raw task count).
  4. Has Atlas v2 S3 ``final_tasks_uri`` (v2-verified < legacy-only).
  5. Deterministic tie-breaker: ``(source_id, task_id)`` ascending.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import posixpath
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import SUBSET_LABEL
from taskcompendium.models import (
    TaskSpec as TaskCompendiumSpec,
)

LOGGER = logging.getLogger(__name__)

TASKCOMPENDIUM_SPEC_KEY = "taskcompendium_spec"
"""Key under which a published row's ``grader_config_json`` embeds the complete TaskCompendium spec."""

CANONICAL_RULE_VERSION = "v1"
REPACKAGER_PREFIXES: tuple[str, ...] = ("FWeindel:",)
OPAQUE_GRADER_MODES: frozenset[str] = frozenset({"script", "structure_closure"})
"""Verifyit modes whose private parameters and verifier files are part of a task's identity."""
GRADER_CLASS_NAMES: dict[str, str] = {
    "none": "NoGrader",
    "script": "ScriptGrader",
    "verifyit": "VerifyitGrader",
    "matched": "MatchedGrader",
    "session": "SessionGrader",
}
LEGACY_FALLBACK_GRADER_REASON = "atlas_v2_cross_source_dedup_legacy_row"
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
_WHITESPACE_RE = re.compile(r"\s+")

_STATUS_RANK: dict[str, int] = {
    "Available": 0,
    "Drifted": 1,
    "Pending": 2,
}
"""Canonical-copy preference by the catalog status a load recorded for a source."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DuplicateMatchType(StrEnum):
    EXACT_DEDUP_KEY = "exact_dedup_key"
    SUBSET_CONTENT_HASH = "subset_content_hash"


@dataclass(frozen=True)
class SourceInput:
    """Metadata for one catalog source scanned by cross-source dedup."""

    source_id: str
    status: str
    task_count: int
    has_v2_s3_uri: bool
    is_repackager: bool = False


@dataclass(frozen=True)
class TaskFingerprintRecord:
    """Compact per-task key pair used to build cross-source duplicate clusters."""

    source_id: str
    task_id: str
    exact_dedup_key: str
    subset_content_hash: str


@dataclass(frozen=True)
class DuplicateMemberRow:
    """One member row in the durable duplicate map."""

    cluster_id: str
    canonical_source_id: str
    canonical_task_id: str
    member_source_id: str
    member_task_id: str
    is_canonical: bool
    match_type: DuplicateMatchType
    exact_dedup_key: str
    subset_content_hash: str


@dataclass(frozen=True)
class SourceDedupStats:
    """Per-source unique and duplicate counts derived from the duplicate map."""

    source_id: str
    status: str
    raw_task_count: int
    unique_task_count: int
    duplicate_task_count: int
    exact_duplicate_count: int
    subset_duplicate_count: int


@dataclass(frozen=True)
class SourcePairOverlap:
    """Pairwise task overlap between two sources."""

    source_a: str
    source_b: str
    total_shared: int
    exact_shared: int
    subset_shared: int
    overlap_fraction_min: float


@dataclass(frozen=True)
class CrossSourceDedupResult:
    """Complete output of one cross-source dedup run for a load_id."""

    load_id: str
    canonical_rule_version: str
    raw_total_tasks: int
    unique_total_tasks: int
    total_duplicate_tasks: int
    exact_duplicate_tasks: int
    subset_duplicate_tasks: int
    members: tuple[DuplicateMemberRow, ...]
    source_stats: tuple[SourceDedupStats, ...]
    pair_overlaps: tuple[SourcePairOverlap, ...]


def normalize_instruction(text: str) -> str:
    """Normalize instruction text across repackagers (line endings, heading levels, whitespace, case)."""
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    s = _MD_HEADING_RE.sub("# ", s)
    s = _WHITESPACE_RE.sub(" ", s)
    return s.lower()


def _user_instruction(events: Sequence[Mapping[str, Any]]) -> str:
    """Join the user messages of a serialized conversation, preferring them over any other content."""
    parts = [str(event["content"]) for event in events if event.get("role") == "user" and event.get("content")]
    if parts:
        return "\n".join(parts)
    return "\n".join(str(event["content"]) for event in events if event.get("content"))


def _verifier_resource_digest(document: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Hash verifier files by normalized basename + content, ignoring directory prefix differences."""
    entries: list[tuple[str, str]] = []
    resources = document.get("resources") or {}
    for res in resources.get("verifier") or ():
        name = posixpath.basename(str(res.get("path") or "").strip())
        source = res.get("source") or {}
        if source.get("kind") == "inline_file":
            raw_b64 = source.get("content_base64") or ""
            raw = base64.b64decode(raw_b64) if raw_b64 else b""
            # Normalize CRLF so Windows/Linux line endings match across repackagers.
            entries.append((name, hashlib.sha256(raw.replace(b"\r\n", b"\n").strip()).hexdigest()))
        else:
            entries.append((name, canonical_sha256(source)))
    entries.sort()
    return entries


def verifier_content_hash(document: Mapping[str, Any], *, fallback_reference: str | None = None) -> str:
    """Packaging-invariant hash of the verifier and test content of one serialized task document."""
    verifier_files = _verifier_resource_digest(document)
    if verifier_files:
        return canonical_sha256({"kind": "verifier_files", "files": verifier_files})

    grader = document.get("grader") or {}
    kind = grader.get("kind")
    if kind == "verifyit":
        return canonical_sha256({"kind": "verifyit", "mode": grader.get("mode"), "parameters": grader.get("parameters")})
    if kind == "script":
        return canonical_sha256({"kind": "script", "argv": grader.get("argv")})
    if fallback_reference:
        return canonical_sha256({"kind": "reference", "ref": normalize_instruction(fallback_reference)})
    return canonical_sha256({"kind": GRADER_CLASS_NAMES.get(str(kind), str(kind))})


def compute_subset_content_hash(
    document: Mapping[str, Any],
    *,
    prompt_override: str | None = None,
    fallback_reference: str | None = None,
) -> str:
    """Subset-aware content hash: normalized instruction text + verifier/test content hash."""
    events = (document.get("context") or {}).get("events") or ()
    instruction = prompt_override if prompt_override is not None else _user_instruction(events)
    v_hash = verifier_content_hash(document, fallback_reference=fallback_reference)
    return sha256_bytes(f"{normalize_instruction(instruction)}\0{v_hash}".encode())


def exact_dedup_key(document: Mapping[str, Any]) -> str:
    """Content key with the semantics of ``deduplication_key``, computed without schema validation.

    Published cohorts keep the schema they were written under, and a payload this checkout's schema
    refuses (a non-null field a sibling publisher defined) still carries the content a duplicate
    scan needs, so the key is taken from the document rather than a reparsed ``TaskSpec``.
    """
    content = {key: value for key, value in document.items() if key not in ("id", "source")}
    labels = dict(content.get("labels") or {})
    labels.pop(SUBSET_LABEL, None)
    content["labels"] = labels
    resources = dict(content.get("resources") or {})
    resources["oracle"] = []
    content["resources"] = resources

    grader = document.get("grader") or {}
    kind, mode = grader.get("kind"), grader.get("mode")
    if kind == "verifyit":
        include_reference = mode in OPAQUE_GRADER_MODES
    else:
        include_reference = kind in ("script", "none")
    if include_reference and kind == "verifyit" and mode in ("math", "mcq"):
        resources["verifier"] = []
    if not include_reference:
        content.pop("grader")
        resources["verifier"] = []
    return canonical_sha256(content)


def fingerprint_document(
    *,
    source_id: str,
    task_id: str,
    document: Mapping[str, Any],
    prompt_override: str | None = None,
    fallback_reference: str | None = None,
) -> TaskFingerprintRecord:
    """Compute both keys for one serialized task document."""
    return TaskFingerprintRecord(
        source_id=source_id,
        task_id=task_id,
        exact_dedup_key=exact_dedup_key(document),
        subset_content_hash=compute_subset_content_hash(
            document,
            prompt_override=prompt_override,
            fallback_reference=fallback_reference,
        ),
    )


def fingerprint_task_spec(
    *,
    source_id: str,
    task_id: str,
    tc_spec: TaskCompendiumSpec,
    prompt_override: str | None = None,
    fallback_reference: str | None = None,
) -> TaskFingerprintRecord:
    """Compute both keys for one validated TaskSpec."""
    return fingerprint_document(
        source_id=source_id,
        task_id=task_id,
        document=tc_spec.model_dump(mode="json"),
        prompt_override=prompt_override,
        fallback_reference=fallback_reference,
    )


TASK_SPEC_COLUMNS: tuple[str, ...] = ("task_json", "task_spec", "task_spec_json", "lowered_task_spec")
"""Columns carrying a complete serialized TaskCompendium spec: Atlas v2 finals, cohorts, envelopes."""


def _task_document_from_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the serialized task document of a published Atlas or retained-cohort row."""
    for col in TASK_SPEC_COLUMNS:
        raw = row.get(col)
        if not raw:
            continue
        obj = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(obj, dict):
            raise ValueError(f"{col} is not a JSON object")
        if isinstance(obj.get("task"), dict):
            obj = obj["task"]
        return obj
    return None


def fingerprint_parquet_row(source_id: str, row: Mapping[str, Any]) -> TaskFingerprintRecord | None:
    """Extract (exact_dedup_key, subset_content_hash) from an Atlas v2 or open-athena parquet row."""
    document = _task_document_from_row(row)
    if document is not None:
        task_id = str(row.get("task_id") or row.get("id") or document.get("id") or "")
        return fingerprint_document(source_id=source_id, task_id=task_id, document=document)

    # Legacy Atlas v2 rows without a serialized spec: fingerprint the flat columns they do carry.
    task_id = str(row.get("task_id") or row.get("id") or "")
    prompt = str(row.get("prompt") or "")
    if not task_id and not prompt:
        return None
    gc_raw = row.get("grader_config_json")
    grader_config = (
        json.loads(gc_raw)
        if isinstance(gc_raw, str) and gc_raw.strip()
        else (gc_raw if isinstance(gc_raw, dict) else {})
    )
    embedded = grader_config.get(TASKCOMPENDIUM_SPEC_KEY) if isinstance(grader_config, dict) else None
    if isinstance(embedded, dict):
        return fingerprint_document(
            source_id=source_id,
            task_id=task_id or str(embedded.get("id") or ""),
            document=embedded,
            prompt_override=prompt or None,
            fallback_reference=str(row["reference_solution"]) if row.get("reference_solution") is not None else None,
        )
    document = {
        "id": task_id or sha256_bytes(prompt.encode()),
        "context": {"events": [{"type": "message", "role": "user", "content": prompt}]},
        "grader": {"kind": "none", "reason": LEGACY_FALLBACK_GRADER_REASON},
        "resources": {},
    }
    reference = row.get("reference_solution")
    return fingerprint_document(
        source_id=source_id,
        task_id=str(document["id"]),
        document=document,
        prompt_override=prompt,
        fallback_reference=(
            str(reference) if reference is not None else (json.dumps(grader_config, sort_keys=True) or None)
        ),
    )


def _canonical_sort_key(
    rec: TaskFingerprintRecord,
    source_meta: Mapping[str, SourceInput],
) -> tuple[int, int, int, int, str, str]:
    meta = source_meta.get(rec.source_id)
    if meta is None:
        return (99, 1, 0, 1, rec.source_id, rec.task_id)
    is_repack = meta.is_repackager or any(rec.source_id.startswith(p) for p in REPACKAGER_PREFIXES)
    return (
        _STATUS_RANK.get(meta.status, 99),
        1 if is_repack else 0,
        -meta.task_count,
        0 if meta.has_v2_s3_uri else 1,
        rec.source_id,
        rec.task_id,
    )


def build_duplicate_map(
    *,
    load_id: str,
    sources: Sequence[SourceInput],
    records: Iterable[TaskFingerprintRecord],
) -> CrossSourceDedupResult:
    """Cluster duplicate tasks by exact_dedup_key and subset_content_hash and elect canonical copies."""
    source_meta = {s.source_id: s for s in sources}
    all_records = list(records)
    raw_by_source: Counter[str] = Counter(r.source_id for r in all_records)
    n = len(all_records)

    # Union-Find over record indices so exact_dedup_key and subset_content_hash form consistent
    # clusters: a repackaged task shares one key with its original and the other with its copies.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    exact_first: dict[str, int] = {}
    subset_first: dict[str, int] = {}
    for idx, rec in enumerate(all_records):
        if (first := exact_first.setdefault(rec.exact_dedup_key, idx)) != idx:
            union(first, idx)
        if (first := subset_first.setdefault(rec.subset_content_hash, idx)) != idx:
            union(first, idx)

    clusters_by_root: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters_by_root[find(idx)].append(idx)

    members: list[DuplicateMemberRow] = []
    exact_dup_by_source: Counter[str] = Counter()
    subset_dup_by_source: Counter[str] = Counter()
    pair_exact: Counter[tuple[str, str]] = Counter()
    pair_subset: Counter[tuple[str, str]] = Counter()

    exact_dup_total = 0
    subset_dup_total = 0

    for indices in clusters_by_root.values():
        if len(indices) < 2:
            continue
        group = sorted((all_records[idx] for idx in indices), key=lambda r: _canonical_sort_key(r, source_meta))
        canonical = group[0]
        cluster_id = sha256_bytes(f"{canonical.source_id}\0{canonical.task_id}\0{canonical.exact_dedup_key}".encode())[
            :24
        ]

        # Track exact_dedup_key counts inside this cluster so any member matching an earlier
        # exact_dedup_key in the cluster is classified as exact_dedup_key rather than subset_content_hash.
        seen_exact_keys = {canonical.exact_dedup_key}
        cluster_sources_exact: dict[str, set[str]] = defaultdict(set)
        cluster_sources_exact[canonical.exact_dedup_key].add(canonical.source_id)
        cluster_all_sources = {canonical.source_id}

        members.append(
            DuplicateMemberRow(
                cluster_id=cluster_id,
                canonical_source_id=canonical.source_id,
                canonical_task_id=canonical.task_id,
                member_source_id=canonical.source_id,
                member_task_id=canonical.task_id,
                is_canonical=True,
                match_type=DuplicateMatchType.EXACT_DEDUP_KEY,
                exact_dedup_key=canonical.exact_dedup_key,
                subset_content_hash=canonical.subset_content_hash,
            )
        )

        for member in group[1:]:
            if member.exact_dedup_key in seen_exact_keys:
                mtype = DuplicateMatchType.EXACT_DEDUP_KEY
                exact_dup_total += 1
                exact_dup_by_source[member.source_id] += 1
            else:
                mtype = DuplicateMatchType.SUBSET_CONTENT_HASH
                subset_dup_total += 1
                subset_dup_by_source[member.source_id] += 1
                seen_exact_keys.add(member.exact_dedup_key)

            cluster_sources_exact[member.exact_dedup_key].add(member.source_id)
            cluster_all_sources.add(member.source_id)
            members.append(
                DuplicateMemberRow(
                    cluster_id=cluster_id,
                    canonical_source_id=canonical.source_id,
                    canonical_task_id=canonical.task_id,
                    member_source_id=member.source_id,
                    member_task_id=member.task_id,
                    is_canonical=False,
                    match_type=mtype,
                    exact_dedup_key=member.exact_dedup_key,
                    subset_content_hash=member.subset_content_hash,
                )
            )

        # Pairwise source overlap attribution (one count per cluster per pair of distinct sources).
        if len(cluster_all_sources) >= 2:
            exact_pairs_in_cluster: set[tuple[str, str]] = set()
            for srcs in cluster_sources_exact.values():
                if len(srcs) >= 2:
                    ordered = sorted(srcs)
                    for i, sa in enumerate(ordered):
                        for sb in ordered[i + 1 :]:
                            exact_pairs_in_cluster.add((sa, sb))
                            pair_exact[(sa, sb)] += 1
            ordered_all = sorted(cluster_all_sources)
            for i, sa in enumerate(ordered_all):
                for sb in ordered_all[i + 1 :]:
                    if (sa, sb) not in exact_pairs_in_cluster:
                        pair_subset[(sa, sb)] += 1

    # Per-source stats for all scanned sources.
    source_stats: list[SourceDedupStats] = []
    for src in sorted(sources, key=lambda s: s.source_id):
        raw_n = raw_by_source.get(src.source_id, 0)
        ex_n = exact_dup_by_source.get(src.source_id, 0)
        sub_n = subset_dup_by_source.get(src.source_id, 0)
        dup_n = ex_n + sub_n
        source_stats.append(
            SourceDedupStats(
                source_id=src.source_id,
                status=src.status,
                raw_task_count=raw_n,
                unique_task_count=max(0, raw_n - dup_n),
                duplicate_task_count=dup_n,
                exact_duplicate_count=ex_n,
                subset_duplicate_count=sub_n,
            )
        )

    # Top pairwise overlaps.
    all_pairs = set(pair_exact.keys()) | set(pair_subset.keys())
    pair_overlaps: list[SourcePairOverlap] = []
    for sa, sb in all_pairs:
        ex_s = pair_exact.get((sa, sb), 0)
        sub_s = pair_subset.get((sa, sb), 0)
        tot_s = ex_s + sub_s
        denom = min(raw_by_source.get(sa, 0), raw_by_source.get(sb, 0))
        pair_overlaps.append(
            SourcePairOverlap(
                source_a=sa,
                source_b=sb,
                total_shared=tot_s,
                exact_shared=ex_s,
                subset_shared=sub_s,
                overlap_fraction_min=(tot_s / denom) if denom > 0 else 0.0,
            )
        )
    pair_overlaps.sort(key=lambda p: (-p.total_shared, -p.overlap_fraction_min, p.source_a, p.source_b))

    total_dups = exact_dup_total + subset_dup_total
    return CrossSourceDedupResult(
        load_id=load_id,
        canonical_rule_version=CANONICAL_RULE_VERSION,
        raw_total_tasks=n,
        unique_total_tasks=n - total_dups,
        total_duplicate_tasks=total_dups,
        exact_duplicate_tasks=exact_dup_total,
        subset_duplicate_tasks=subset_dup_total,
        members=tuple(members),
        source_stats=tuple(source_stats),
        pair_overlaps=tuple(pair_overlaps),
    )


def write_duplicate_map_artifacts(result: CrossSourceDedupResult, out_dir: str | Path) -> dict[str, Any]:
    """Write durable versioned duplicate_map.parquet, source_stats.parquet, pair_overlaps.parquet, and manifest.json."""
    out_str = str(out_dir).rstrip("/")
    fs, base_path = fsspec.core.url_to_fs(out_str)
    fs.makedirs(base_path, exist_ok=True)

    members_table = pa.Table.from_pylist(
        [
            {
                "cluster_id": m.cluster_id,
                "canonical_source_id": m.canonical_source_id,
                "canonical_task_id": m.canonical_task_id,
                "member_source_id": m.member_source_id,
                "member_task_id": m.member_task_id,
                "is_canonical": m.is_canonical,
                "match_type": m.match_type.value,
                "exact_dedup_key": m.exact_dedup_key,
                "subset_content_hash": m.subset_content_hash,
            }
            for m in result.members
        ],
        schema=pa.schema(
            [
                ("cluster_id", pa.string()),
                ("canonical_source_id", pa.string()),
                ("canonical_task_id", pa.string()),
                ("member_source_id", pa.string()),
                ("member_task_id", pa.string()),
                ("is_canonical", pa.bool_()),
                ("match_type", pa.string()),
                ("exact_dedup_key", pa.string()),
                ("subset_content_hash", pa.string()),
            ]
        ),
    )
    map_path = f"{base_path}/duplicate_map.parquet"
    buf = pa.BufferOutputStream()
    pq.write_table(members_table, buf, compression="zstd")
    map_bytes = buf.getvalue().to_pybytes()
    map_sha256 = sha256_bytes(map_bytes)
    with fs.open(map_path, "wb") as f:
        f.write(map_bytes)

    stats_table = pa.Table.from_pylist(
        [
            {
                "source_id": s.source_id,
                "status": s.status,
                "raw_task_count": s.raw_task_count,
                "unique_task_count": s.unique_task_count,
                "duplicate_task_count": s.duplicate_task_count,
                "exact_duplicate_count": s.exact_duplicate_count,
                "subset_duplicate_count": s.subset_duplicate_count,
            }
            for s in result.source_stats
        ]
    )
    with fs.open(f"{base_path}/source_stats.parquet", "wb") as f:
        pq.write_table(stats_table, f, compression="zstd")

    pairs_table = pa.Table.from_pylist(
        [
            {
                "source_a": p.source_a,
                "source_b": p.source_b,
                "total_shared": p.total_shared,
                "exact_shared": p.exact_shared,
                "subset_shared": p.subset_shared,
                "overlap_fraction_min": p.overlap_fraction_min,
            }
            for p in result.pair_overlaps
        ]
    )
    with fs.open(f"{base_path}/pair_overlaps.parquet", "wb") as f:
        pq.write_table(pairs_table, f, compression="zstd")

    manifest = {
        "load_id": result.load_id,
        "created_at": datetime.now(UTC).isoformat(),
        "canonical_rule_version": result.canonical_rule_version,
        "raw_total_tasks": result.raw_total_tasks,
        "unique_total_tasks": result.unique_total_tasks,
        "total_duplicate_tasks": result.total_duplicate_tasks,
        "exact_duplicate_tasks": result.exact_duplicate_tasks,
        "subset_duplicate_tasks": result.subset_duplicate_tasks,
        "duplicate_map_uri": f"{out_str}/duplicate_map.parquet",
        "duplicate_map_sha256": map_sha256,
        "source_stats_uri": f"{out_str}/source_stats.parquet",
        "pair_overlaps_uri": f"{out_str}/pair_overlaps.parquet",
        "sources_scanned": len(result.source_stats),
        "cluster_member_rows": len(result.members),
        "overlapping_source_pairs": len(result.pair_overlaps),
    }
    with fs.open(f"{base_path}/manifest.json", "wb") as f:
        f.write(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    return manifest


class DuplicateMapIndex:
    """Read-only lookup index over a versioned duplicate_map.parquet for curriculum selection."""

    def __init__(self, clusters: Mapping[str, tuple[tuple[str, str], ...]]) -> None:
        self._clusters = clusters
        self._member_to_cluster: dict[tuple[str, str], str] = {}
        for cid, ordered_members in clusters.items():
            for member in ordered_members:
                self._member_to_cluster[member] = cid

    @classmethod
    def from_parquet(cls, path: str | Path) -> DuplicateMapIndex:
        fs, fs_path = fsspec.core.url_to_fs(str(path))
        with fs.open(fs_path, "rb") as f:
            table = pq.read_table(
                f,
                columns=["cluster_id", "member_source_id", "member_task_id", "is_canonical"],
            )
        by_cluster: dict[str, list[tuple[bool, str, str]]] = defaultdict(list)
        for row in table.to_pylist():
            by_cluster[str(row["cluster_id"])].append(
                (bool(row["is_canonical"]), str(row["member_source_id"]), str(row["member_task_id"]))
            )
        clusters: dict[str, tuple[tuple[str, str], ...]] = {}
        for cid, items in by_cluster.items():
            # Canonical copy first, then deterministic (source_id, task_id).
            items.sort(key=lambda t: (0 if t[0] else 1, t[1], t[2]))
            clusters[cid] = tuple((src, tid) for _, src, tid in items)
        return cls(clusters)

    def dropped_members_for_sources(self, selected_sources: frozenset[str]) -> frozenset[tuple[str, str]]:
        """Return every (source_id, task_id) duplicate to drop when building a curriculum over selected_sources.

        For each cluster with >= 2 members inside selected_sources, keeps the highest-priority
        member present in selected_sources (canonical first) and drops the remaining duplicates.
        """
        dropped: set[tuple[str, str]] = set()
        for ordered_members in self._clusters.values():
            present = [m for m in ordered_members if m[0] in selected_sources]
            if len(present) >= 2:
                dropped.update(present[1:])
        return frozenset(dropped)


@dataclass(frozen=True)
class SourceScan:
    """Fingerprints read from one source, with the rows that could not be fingerprinted."""

    records: tuple[TaskFingerprintRecord, ...]
    raw_rows: int
    rejections: dict[str, int]


def scan_task_specs(source_id: str, specs: Iterable[tuple[str, TaskCompendiumSpec]]) -> SourceScan:
    """Fingerprint converted (task_id, spec) pairs, tallying rows the fingerprint cannot read."""
    records: list[TaskFingerprintRecord] = []
    rejections: Counter[str] = Counter()
    for task_id, tc_spec in specs:
        try:
            records.append(fingerprint_task_spec(source_id=source_id, task_id=task_id, tc_spec=tc_spec))
        except ValueError as error:
            rejections[f"fingerprint/{type(error).__name__}"] += 1
    return SourceScan(tuple(records), len(records) + sum(rejections.values()), dict(sorted(rejections.items())))


FINGERPRINT_COLUMNS: tuple[str, ...] = (
    "id",
    "task_id",
    "prompt",
    "grader_config_json",
    "reference_solution",
    *TASK_SPEC_COLUMNS,
)
"""Columns a fingerprint reads; projecting them keeps a wide row's other payload out of memory."""


def scan_parquet_source(source_id: str, parquet_uri: str, *, batch_size: int = 8) -> SourceScan:
    """Fingerprint one published parquet of task rows, tallying rows without a readable spec.

    A row can embed a whole research document, so the scan projects only the fingerprint columns,
    reads a small batch without worker threads, and materializes one row at a time: a whole-batch
    ``to_pylist`` multiplies a large document by the batch size on every worker.
    """
    records: list[TaskFingerprintRecord] = []
    rejections: Counter[str] = Counter()
    raw_rows = 0
    fs, path = fsspec.core.url_to_fs(parquet_uri)
    with fs.open(path, "rb") as f:
        pf = pq.ParquetFile(f)
        available = set(pf.schema_arrow.names)
        columns = [column for column in FINGERPRINT_COLUMNS if column in available]
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
            arrays = [batch.column(index) for index in range(batch.num_columns)]
            for row_index in range(batch.num_rows):
                row = {name: array[row_index].as_py() for name, array in zip(batch.schema.names, arrays, strict=True)}
                raw_rows += 1
                try:
                    fp = fingerprint_parquet_row(source_id, row)
                except ValueError as error:
                    rejections[f"read/{type(error).__name__}"] += 1
                    continue
                if fp is None:
                    rejections["read/no_task_spec"] += 1
                    continue
                records.append(fp)
    return SourceScan(tuple(records), raw_rows, dict(sorted(rejections.items())))
