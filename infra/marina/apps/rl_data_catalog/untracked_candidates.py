# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the untracked-candidate list from the ingest inputs and the live Atlas catalog.

A candidate is a source that has no Atlas catalog row in any status. The three
inputs are the Source queue app's rows, every source issue #155 evaluated, and
the ingest queue in ``CANDIDATES.md``. A source that names one Atlas declaration
is not a candidate; sources that several inputs name are one candidate with
every input recorded as provenance.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from .server.json_digest import json_sha256

# Atlas declarations the #155 evidence maps to an upstream the heuristics cannot
# derive from the pool label. Evidence: the Atlas relink in
# marin-logbooks/155-seed-task-rollouts (notebook.md, 2026-12-22 23:55 UTC).
POOL_ATLAS_IDS: Mapping[str, str] = {
    "openswe_oss": "TaskTrove:GAIR__OpenSWE__openswe_oss",
    "swe_rebench_v2_1": "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
    "calibforge": "TaskTrove:smartie-calibforge-rebuilt-v1",
    "math_tir": "Nemotron:Nemotron-ultra-math-tir-boxed-v11-dedup",
    "goedel_v3": "PrincetonPLI:Goedel-Prover-V3-train/iter1",
    "nvidia_nemotron_rl_instruction_following_structured_outputs_v2": (
        "Nemotron:Nemotron-RL-instruction_following-structured_outputs"
    ),
}

# Names that point at a declaration the heuristics miss because the input drops the
# origin prefix. Keep each alias tied to the Atlas source id it resolves to.
NAME_ALIASES: Mapping[str, str] = {
    "nvidia/nemotron-rl-instruction-following-structured-outputs-v2": (
        "Nemotron:Nemotron-RL-instruction_following-structured_outputs"
    ),
    "nemotron-rl-instruction-following-structured-outputs-v2": (
        "Nemotron:Nemotron-RL-instruction_following-structured_outputs"
    ),
    "nemotron-cascade-2-rl-data": "Nemotron:Nemotron-Cascade-2-RL-data/MOPD",
}

# CANDIDATES.md rows that name a collection rather than one source.
AGGREGATE_MARKERS = (
    "components",
    "declarations",
    "projections",
    "cohorts",
    "registry entries",
    "declared-but-not-live",
    "deprecated/ set",
)

STOP_WORDS = frozenset({"the", "and", "of", "a", "an"})

INPUT_QUEUE = "#12649 queue"
INPUT_ROLLOUTS = "#155"
INPUT_CANDIDATES = "CANDIDATES.md"
INPUT_ORDER = (INPUT_QUEUE, INPUT_ROLLOUTS, INPUT_CANDIDATES)

CANDIDATES_TABLE = "atlas_v2_untracked_candidates"
LOADS_TABLE = "atlas_v2_untracked_candidate_loads"


class CandidateUse(StrEnum):
    """The training use a source is proposed for."""

    RL = "RL"
    SFT = "SFT"
    RL_SFT = "RL + SFT"
    EVAL = "Eval"
    RL_EVAL = "RL + Eval"

    @classmethod
    def merge(cls, uses: Iterable["CandidateUse"]) -> "CandidateUse":
        """Combine the uses several inputs propose for the same source."""
        values = set(uses)
        training = values & {cls.RL, cls.SFT, cls.RL_SFT}
        if not training:
            return cls.EVAL
        if len(training) > 1 or cls.RL_SFT in training:
            training_use = cls.RL_SFT
        else:
            training_use = next(iter(training))
        if training_use is cls.RL and cls.EVAL in values:
            return cls.RL_EVAL
        return training_use


@dataclass(frozen=True)
class AtlasIdentity:
    """The identities one live Atlas catalog row answers to."""

    source_id: str
    names: frozenset[str]
    repos: frozenset[str]


@dataclass(frozen=True)
class InputCount:
    """How many rows one input contributed and how many already have an Atlas row."""

    input: str
    rows: int
    already_in_atlas: int
    candidates: int


@dataclass(frozen=True)
class Provenance:
    """One input that names a candidate, with the input's own status detail."""

    input: str
    detail: str


@dataclass(frozen=True)
class UntrackedCandidate:
    """One source with no Atlas catalog row in any status."""

    candidate_id: str
    name: str
    source_key: str
    origin_url: str | None
    proposed_use: CandidateUse
    rationale: str
    provenance: tuple[Provenance, ...]


@dataclass(frozen=True)
class CandidateReport:
    """The candidate list and the per-input reconciliation counts."""

    candidates: tuple[UntrackedCandidate, ...]
    inputs: tuple[InputCount, ...]
    skipped_rows: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class _CandidateRow:
    input: str
    source_key: str
    name: str
    url: str | None
    repo: str | None
    use: CandidateUse
    detail: str


def normalize(value: str) -> str:
    """Normalize a name or repo path to the comparison alphabet."""
    return re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")


def _tokens(value: str) -> frozenset[str]:
    return frozenset(token for token in normalize(value).split("-") if token and token not in STOP_WORDS)


def _basename(value: str) -> str:
    return re.sub(r"\s*\(.*$", "", value or "").strip().rsplit("/", 1)[-1]


def _name_variants(value: str | None) -> set[str]:
    """Name forms one identity answers to.

    A bare trailing path segment cannot identify a source on its own, so callers
    accept one only when it is the whole candidate name or spans several tokens.
    """
    if not value:
        return set()
    variants = {value}
    if "/" in value:
        variants.add(value.rsplit("/", 1)[-1])
    if " · " in value:
        variants.add(value.split(" · ", 1)[-1])
    if ":" in value:
        variants.add(value.split(":", 1)[-1])
    return variants


def repo_of(url: str | None) -> str | None:
    """Return the owner/name a Hugging Face or GitHub URL names."""
    if not url:
        return None
    url = url.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    match = re.search(r"huggingface\.co/(?:datasets/)?([^/]+)/([^/]+)", url)
    if match:
        return f"{match.group(1).lower()}/{match.group(2).lower()}"
    match = re.search(r"github\.com/([^/]+)/([^/]+)", url)
    if match:
        return f"{match.group(1).lower()}/{match.group(2).lower()}"
    return None


def atlas_identities(records: Sequence[Mapping[str, object]]) -> tuple[AtlasIdentity, ...]:
    """Collect every identity one live catalog row answers to.

    ``records`` is the union of the status payload (every status) and the source
    payload (which carries the declaration URL and dataset id). Duplicate ids
    merge their identities.
    """
    rows: dict[str, tuple[set[str], set[str]]] = {}
    for record in records:
        source_id = str(record.get("id") or record.get("source_id") or "")
        if not source_id:
            raise ValueError("Atlas record has no id")
        names, repos = rows.setdefault(source_id, (set(), set()))
        name_values = set(_name_variants(source_id))
        for key in ("display_name", "name", "dataset_id"):
            value = record.get(key)
            if isinstance(value, str):
                name_values |= _name_variants(value)
        for value in name_values:
            names.add(normalize(value))
        for value in (record.get("url"), record.get("dataset_id")):
            repo = repo_of(value if isinstance(value, str) else None)
            if repo:
                repos.add(repo)
    return tuple(
        AtlasIdentity(source_id, frozenset(names), frozenset(repos))
        for source_id, (names, repos) in sorted(rows.items())
    )


def _distinctive(variant: str, whole: frozenset[str]) -> bool:
    """A shared name form identifies a source when it is the whole name or multi-token."""
    return variant in whole or len(variant.split("-")) >= 2


def _match(candidate: _CandidateRow, identities: Sequence[AtlasIdentity]) -> str | None:
    exact = {identity.source_id.lower(): identity for identity in identities}
    if candidate.source_key.lower() in exact:
        return exact[candidate.source_key.lower()].source_id

    for value in (candidate.name, candidate.source_key, _basename(candidate.name)):
        alias = NAME_ALIASES.get(normalize(value))
        if alias and alias.lower() in exact:
            return exact[alias.lower()].source_id

    wanted_names = {
        normalize(variant) for value in (candidate.name, candidate.source_key) for variant in _name_variants(value)
    }
    whole = frozenset({normalize(candidate.name), normalize(candidate.source_key)} - {""})
    if candidate.repo:
        repo_matches = [identity for identity in identities if candidate.repo in identity.repos]
        if len(repo_matches) == 1:
            return repo_matches[0].source_id
        if len(repo_matches) > 1:
            # A hub repo publishes several declarations; the candidate name has to
            # pick one, otherwise the repo alone cannot decide.
            named = [identity for identity in repo_matches if identity.names & wanted_names]
            if len(named) == 1:
                return named[0].source_id
    named = [
        identity
        for identity in identities
        if any(_distinctive(shared, whole) for shared in identity.names & wanted_names)
    ]
    if len(named) == 1:
        return named[0].source_id

    match_tokens = _tokens(candidate.name)
    if len(match_tokens) >= 2:
        token_matches = [
            identity
            for identity in identities
            if any(frozenset(name.split("-")) - STOP_WORDS == match_tokens for name in identity.names)
        ]
        if len(token_matches) == 1:
            return token_matches[0].source_id
    return None


def _queue_rows(rows: Sequence[Mapping[str, object]]) -> list[_CandidateRow]:
    return [
        _CandidateRow(
            input=INPUT_QUEUE,
            source_key=str(row["key"]),
            name=re.sub(r"\s*\(.*$", "", str(row["name"])).strip(),
            url=str(row["url"]) if row.get("url") else None,
            repo=repo_of(str(row["url"]) if row.get("url") else None),
            use=CandidateUse.RL if str(row.get("kind")) == "rl" else CandidateUse.SFT,
            detail=" · ".join(part for part in (str(row.get("category") or ""), str(row.get("state") or "")) if part),
        )
        for row in rows
    ]


def _pool_rows(sources: Sequence[Mapping[str, object]]) -> list[_CandidateRow]:
    rows = []
    for source in sources:
        repo = str(source["repo"])
        rows.append(
            _CandidateRow(
                input=INPUT_ROLLOUTS,
                source_key=str(source["slug"]),
                name=str(source.get("label") or source["slug"]),
                url=f"https://huggingface.co/datasets/{repo}",
                repo=repo_of(repo) or repo.lower(),
                use=CandidateUse.SFT if source.get("sft_tasks_only") else CandidateUse.RL,
                detail=" · ".join(
                    part
                    for part in ("agentic" if source.get("agentic") else "non-agentic", str(source.get("license") or ""))
                    if part
                ),
            )
        )
    return rows


def parse_candidates_markdown(text: str) -> tuple[list[_CandidateRow], list[str]]:
    """Read the ingest queue's table rows; collection rows are skipped and reported."""
    rows: list[_CandidateRow] = []
    skipped: list[str] = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        name, link = cells[0], cells[1]
        if name.lower().startswith("dataset") or set(name) <= set("-: "):
            continue
        status = cells[2] if len(cells) > 2 else ""
        clean = re.sub(r"\s*\(.*?\)\s*$", "", name).strip("` ")
        if not clean or not re.match(r"[A-Za-z0-9]", clean):
            continue
        if any(marker in clean.lower() for marker in AGGREGATE_MARKERS):
            skipped.append(clean)
            continue
        lowered = f"{name} {status}".lower()
        if "eval only" in lowered:
            use = CandidateUse.EVAL
        elif "sft" in lowered:
            use = CandidateUse.SFT
        else:
            use = CandidateUse.RL
        rows.append(
            _CandidateRow(
                input=INPUT_CANDIDATES,
                source_key=clean,
                name=clean,
                url=link or None,
                repo=repo_of(link or None),
                use=use,
                detail=status[:240],
            )
        )
    return rows, skipped


def _rationale(provenance: Sequence[Provenance]) -> str:
    parts = []
    for item in sorted(provenance, key=lambda entry: INPUT_ORDER.index(entry.input)):
        if item.input == INPUT_QUEUE:
            parts.append(f"Queued in the #12649 source queue ({item.detail}).")
        elif item.input == INPUT_ROLLOUTS:
            parts.append(f"Evaluated in #155 seed-task rollouts ({item.detail}).")
        else:
            parts.append(f"Listed in the Atlas ingest queue ({item.detail}).")
    return " ".join(parts)


def _dedupe_key(row: "_CandidateRow") -> tuple[str, str]:
    """Name a source by its repo plus whatever its name adds beyond that repo."""
    repo = row.repo or ""
    base = normalize(_basename(row.name))
    if repo:
        owner, _, name = repo.partition("/")
        for fragment in (normalize(owner), normalize(name), normalize(repo)):
            if not fragment:
                continue
            if base == fragment:
                base = ""
            else:
                base = base.replace(f"{fragment}-", "").replace(f"-{fragment}", "")
            base = base.strip("-")
    return repo, base


def _merge(rows: Sequence[_CandidateRow]) -> list[UntrackedCandidate]:
    groups: dict[tuple[str, str], list[_CandidateRow]] = {}
    for row in rows:
        groups.setdefault(_dedupe_key(row), []).append(row)
    candidates = []
    for key, members in groups.items():
        first = members[0]
        name = max((member.name for member in members), key=lambda value: ("/" in value, len(value), value))
        url = next((member.url for member in members if member.url), None)
        use = CandidateUse.merge(member.use for member in members)
        provenance = tuple(
            sorted(
                {Provenance(member.input, member.detail) for member in members},
                key=lambda item: (INPUT_ORDER.index(item.input), item.detail),
            )
        )
        digest = hashlib.sha256(f"{key[0]}|{key[1]}".encode()).hexdigest()[:16]
        candidates.append(
            UntrackedCandidate(
                candidate_id=f"uc-{digest}",
                name=name,
                source_key=first.source_key,
                origin_url=url,
                proposed_use=use,
                rationale=_rationale(provenance),
                provenance=provenance,
            )
        )
    return sorted(candidates, key=lambda candidate: (candidate.name.casefold(), candidate.candidate_id))


def build_candidate_report(
    *,
    atlas_records: Sequence[Mapping[str, object]],
    queue_rows: Sequence[Mapping[str, object]],
    pool_sources: Sequence[Mapping[str, object]],
    candidates_markdown: str,
) -> CandidateReport:
    """Diff the three ingest inputs against every Atlas catalog row."""
    identities = atlas_identities(atlas_records)
    known_ids = {identity.source_id.lower() for identity in identities}
    markdown_rows, skipped = parse_candidates_markdown(candidates_markdown)
    inputs = (
        (INPUT_QUEUE, _queue_rows(queue_rows)),
        (INPUT_ROLLOUTS, _pool_rows(pool_sources)),
        (INPUT_CANDIDATES, markdown_rows),
    )
    unknown: list[_CandidateRow] = []
    counts = []
    for name, rows in inputs:
        already = 0
        for row in rows:
            explicit = POOL_ATLAS_IDS.get(row.source_key) if name == INPUT_ROLLOUTS else None
            atlas_id = explicit if explicit and explicit.lower() in known_ids else None
            if explicit and atlas_id is None:
                raise ValueError(f"Reviewed Atlas id {explicit} for {row.source_key} is not a live catalog row")
            if atlas_id is None:
                atlas_id = _match(row, identities)
            if atlas_id is None:
                unknown.append(row)
            else:
                already += 1
        counts.append(InputCount(name, len(rows), already, len(rows) - already))
    return CandidateReport(tuple(_merge(unknown)), tuple(counts), tuple(skipped))


def report_payload(report: CandidateReport, *, atlas_load_id: str | None) -> dict[str, object]:
    """Render the report as the JSON the seed loader and the app view share."""
    return {
        "atlas_load_id": atlas_load_id,
        "inputs": [
            {
                "input": count.input,
                "rows": count.rows,
                "already_in_atlas": count.already_in_atlas,
                "candidates": count.candidates,
            }
            for count in report.inputs
        ],
        "skipped_rows": list(report.skipped_rows),
        "candidates": [
            {
                "candidate_id": candidate.candidate_id,
                "name": candidate.name,
                "source_key": candidate.source_key,
                "origin_url": candidate.origin_url,
                "proposed_use": candidate.proposed_use.value,
                "rationale": candidate.rationale,
                "provenance": [{"input": item.input, "detail": item.detail} for item in candidate.provenance],
            }
            for candidate in report.candidates
        ],
    }


def report_digest(payload: Mapping[str, object]) -> str:
    """Return the content digest that identifies one seeded candidate snapshot."""
    return json_sha256(payload)
