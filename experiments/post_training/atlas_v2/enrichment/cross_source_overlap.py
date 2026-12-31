# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: cross_source_overlap reusing taskcompendium.source_fingerprints."""

from dataclasses import dataclass

from taskcompendium.pipeline.fingerprints import normalized_prompt_text
from taskcompendium.source_fingerprints import DuplicateLabel, PairVerdict

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    OVERLAP_GROUP_PREFIX,
    DuplicateGroupMember,
    SourceStatus,
    StageName,
    sha256_bytes,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

DEFAULT_EXACT_THRESHOLD = 0.5
DEFAULT_JACCARD_THRESHOLD = 0.5


@dataclass(frozen=True)
class PairwiseOverlap:
    source_a: str
    source_b: str
    exact_containment: float
    minhash_jaccard: float
    shared_exact_prompts: int
    verdict: PairVerdict


def _classify_pair_verdict(
    *,
    exact_containment: float,
    minhash_jaccard: float,
    size_a: int,
    size_b: int,
) -> PairVerdict:
    overlap = max(exact_containment, minhash_jaccard)
    if overlap == 1.0 and min(size_a, size_b) >= 0.9 * max(size_a, size_b, 1):
        label = DuplicateLabel.DUPLICATE
    else:
        label = DuplicateLabel.PARTIAL_OVERLAP
    return PairVerdict(
        label=label,
        overlap_fraction=min(1.0, max(0.0, overlap)),
        reason=f"exact_containment={exact_containment:.3f}, minhash_jaccard={minhash_jaccard:.3f}",
    )


def _minhash_jaccard(sigs_a: list[tuple[int, ...]], sigs_b: list[tuple[int, ...]]) -> float:
    if not sigs_a or not sigs_b:
        return 0.0
    # Flatten band-hash pairs (band_index, value) for fast set-level Jaccard across sources.
    bands_a = {(idx, val) for sig in sigs_a for idx, val in enumerate(sig)}
    bands_b = {(idx, val) for sig in sigs_b for idx, val in enumerate(sig)}
    union = len(bands_a | bands_b)
    return len(bands_a & bands_b) / union if union else 0.0


def compute_cross_source_overlap(
    *,
    db: AtlasDb,
    store: ObjectStore,
    exact_threshold: float = DEFAULT_EXACT_THRESHOLD,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
) -> tuple[list[PairwiseOverlap], list[DuplicateGroupMember]]:
    """Compute pairwise overlap across Available sources' Stage 4 fingerprints and persist groups."""
    available_rows = [r for r in db.list_registry_rows() if r.status == SourceStatus.AVAILABLE]

    prompt_sets: dict[str, set[str]] = {}
    minhash_sigs: dict[str, list[tuple[int, ...]]] = {}
    task_counts: dict[str, int] = {}

    for row in available_rows:
        dedup = db.get_valid_receipt(row.source_id, StageName.DEDUP)
        if dedup is None:
            continue
        fp_uri = dedup.output_ref.get("fingerprints_uri")
        fp_sha = dedup.output_ref.get("fingerprints_sha256")
        if not fp_uri or not fp_sha:
            continue
        fp_rows = store.read_parquet_verified(str(fp_uri), expected_sha256=str(fp_sha))
        if fp_rows and "normalized_prompt_sha256" not in fp_rows[0]:
            # Earlier fingerprints hash the task specification. Read the archived prompts for exact containment.
            task_rows = store.read_parquet_verified(
                dedup.output_ref["tasks_uri"], expected_sha256=dedup.output_ref["tasks_sha256"]
            )
            hashes = {sha256_bytes(normalized_prompt_text(task["prompt"]).encode("utf-8")) for task in task_rows}
        else:
            hashes = {r["normalized_prompt_sha256"] for r in fp_rows}
        prompt_sets[row.source_id] = hashes
        minhash_sigs[row.source_id] = [tuple(int(v) for v in r["minhash"]) for r in fp_rows if r.get("minhash")]
        task_counts[row.source_id] = len(fp_rows)

    source_ids = sorted(prompt_sets.keys())
    overlaps: list[PairwiseOverlap] = []
    adjacency: dict[str, set[str]] = {sid: set() for sid in source_ids}
    pair_score: dict[tuple[str, str], float] = {}

    for i, sid_a in enumerate(source_ids):
        set_a = prompt_sets[sid_a]
        for sid_b in source_ids[i + 1 :]:
            set_b = prompt_sets[sid_b]
            shared = len(set_a & set_b)
            denom = min(len(set_a), len(set_b))
            exact_cont = (shared / denom) if denom > 0 else 0.0
            mh_jacc = _minhash_jaccard(minhash_sigs[sid_a], minhash_sigs[sid_b])

            if max(exact_cont, mh_jacc) > 0 and (exact_cont >= exact_threshold or mh_jacc >= jaccard_threshold):
                verdict = _classify_pair_verdict(
                    exact_containment=exact_cont,
                    minhash_jaccard=mh_jacc,
                    size_a=len(set_a),
                    size_b=len(set_b),
                )
                overlaps.append(
                    PairwiseOverlap(
                        source_a=sid_a,
                        source_b=sid_b,
                        exact_containment=exact_cont,
                        minhash_jaccard=mh_jacc,
                        shared_exact_prompts=shared,
                        verdict=verdict,
                    )
                )
                adjacency[sid_a].add(sid_b)
                adjacency[sid_b].add(sid_a)
                best = max(exact_cont, mh_jacc)
                pair_score[(sid_a, sid_b)] = best
                pair_score[(sid_b, sid_a)] = best

    # Connected components -> duplicate_groups (largest source elected canonical parent).
    visited: set[str] = set()
    members: list[DuplicateGroupMember] = []
    for sid in source_ids:
        if sid in visited or not adjacency[sid]:
            continue
        component: list[str] = []
        stack = [sid]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            component.append(curr)
            stack.extend(adjacency[curr] - visited)

        component.sort(key=lambda s: (-task_counts.get(s, 0), s))
        parent = component[0]
        group_id = OVERLAP_GROUP_PREFIX + slug(parent)
        members.append(
            DuplicateGroupMember(
                group_id=group_id,
                source_id=parent,
                parent_source_id=None,
                overlap_fraction=1.0,
                relation="canonical_parent",
            )
        )
        for child in component[1:]:
            members.append(
                DuplicateGroupMember(
                    group_id=group_id,
                    source_id=child,
                    parent_source_id=parent,
                    overlap_fraction=pair_score.get((parent, child), exact_threshold),
                    relation="cross_source_overlap",
                )
            )

    with db.transaction() as tx:
        tx.replace_overlap_group_members(members)

    return overlaps, members
