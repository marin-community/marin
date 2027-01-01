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
from urllib.parse import urlparse

from .server.json_digest import json_sha256


class ProposedUse(StrEnum):
    """The training use a source is proposed for."""

    RL = "RL"
    SFT = "SFT"
    RL_SFT = "RL + SFT"
    EVAL = "Eval"
    RL_EVAL = "RL + Eval"

    @classmethod
    def merge(cls, uses: Iterable["ProposedUse"]) -> "ProposedUse":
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


class CandidatePriority(StrEnum):
    """The human triage priority of a candidate; NULL means unprioritized."""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"

    @property
    def rank(self) -> int:
        return tuple(CandidatePriority).index(self)


class CandidateInput(StrEnum):
    """The ingest input that proposed a candidate."""

    QUEUE = "#12649 queue"
    ROLLOUTS = "#155"
    CANDIDATES = "CANDIDATES.md"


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
    "cybench": "CyBench:andyzorigin-cybench",
    "hal-harness": "HAL:princeton-pli-hal-harness",
    "litmus-bench-v0-2": "Nvidia:Nemotron-RL-litmus-bench-v0.2/train",
    "mai-gym": "MAI-Gym:tasks",
    "miroverse": "MiroVerse:miromind-ai-MiroVerse-v0.1",
    "opengcua": "OpenGCUA:trajectories",
    "openresearcher": "OpenResearcher:OpenResearcher-Dataset",
    "econevals": "EconEvals:synth_sampled_dwas",
    "fweindel-endless-v2-v3": "FWeindel:validated-tasks/endless",
    "fweindel-facet-v2-v3": "FWeindel:validated-tasks/facet_v2",
    "fweindel-fineenvs-v2-v3": "FWeindel:validated-tasks/fineenvs_v2",
    "fweindel-mimo-code-v1": "FWeindel:validated-tasks/mimo_v1",
    "fweindel-pymethods2test": "FWeindel:validated-tasks/pymethods2test_v1",
    "tasktrove-pymethods2test-large-v2-backfilled-20261122": (
        "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2@backfilled-20261122"
    ),
    "tasktrove-unitsyn-python-large-v2-backfilled-20261122": (
        "TaskTrove:DCAgent__exp_rpt_unitsyn-python-large-v2@backfilled-20261122"
    ),
    "polaris-53k": "POLARIS-Project:Polaris-Dataset-53K",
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

INPUT_QUEUE = CandidateInput.QUEUE.value
INPUT_ROLLOUTS = CandidateInput.ROLLOUTS.value
INPUT_CANDIDATES = CandidateInput.CANDIDATES.value
INPUT_ORDER = (INPUT_QUEUE, INPUT_ROLLOUTS, INPUT_CANDIDATES)

CANDIDATES_TABLE = "atlas_v2_untracked_candidates"
LOADS_TABLE = "atlas_v2_untracked_candidate_loads"
PRIORITIES_TABLE = "atlas_v2_untracked_candidate_priorities"

HF_DATASET_ROOT = "https://huggingface.co/datasets/"
FINEENVS_REPO2RLENV_PATTERN = re.compile(r"^FineEnvs repo2rlenv (?:apache family|repackages):\s*(.+)$", re.I)
FINEENVS_MIMO_HARBOR_PATTERN = re.compile(r"^FineEnvs MiMo-V2\.6-RL Harbor:\s*(.+)$", re.I)
FINEENVS_SFT_TRACES_PATTERN = re.compile(r"^FineEnvs SFT traces:\s*(.+)$", re.I)

NON_DATASET_HOSTS = frozenset(
    {
        "arxiv.org",
        "www.arxiv.org",
        "archive.org",
        "www.archive.org",
        "openreward.ai",
        "www.openreward.ai",
        "app.primeintellect.ai",
    }
)
NON_DATASET_NAME_MARKERS = (
    "converted-then-dropped",
    "current versions + repairs",
    "registry entries",
    "declared-but-not-live",
    "deprecated/ set",
    "harness-only",
    "no task dataset",
    "env-only",
    "environments hub",
    "interactive-runtime sets",
    "repackages:",
    "family:",
    "sets:",
    "tool/harness",
    "suite",
)
NON_DATASET_NAME_PATTERNS = (
    re.compile(r"^#\d+"),
    re.compile(r"(?<![\w-])harness(?![\w-])", re.I),
    re.compile(r"(?<![\w-])hub(?![\w-])", re.I),
    re.compile(r"(?<![\w-])environments(?![\w-])", re.I),
    re.compile(r"(?<![\w-])components(?![\w-])", re.I),
    re.compile(r"(?<![\w-])declarations(?![\w-])", re.I),
    re.compile(r"(?<![\w-])projections(?![\w-])", re.I),
    re.compile(r"(?<![\w-])cohorts(?![\w-])", re.I),
)
GITHUB_NON_REPO_SEGMENTS = frozenset(
    {"issues", "pull", "pulls", "discussions", "releases", "actions", "commit", "commits"}
)
UNPINNED_REFS = frozenset({"main", "master"})


@dataclass(frozen=True)
class AtlasIdentity:
    """The identities one live Atlas catalog row answers to."""

    source_id: str
    names: frozenset[str]
    repos: frozenset[str]
    tokens: frozenset[str] = frozenset()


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

    input: CandidateInput
    detail: str


@dataclass(frozen=True)
class UntrackedCandidate:
    """One source with no Atlas catalog row in any status."""

    candidate_id: str
    name: str
    source_key: str
    origin_url: str | None
    proposed_use: ProposedUse
    rationale: str
    provenance: tuple[Provenance, ...]
    priority: CandidatePriority | None = None


@dataclass(frozen=True)
class CandidateReport:
    """The candidate list and the per-input reconciliation counts."""

    candidates: tuple[UntrackedCandidate, ...]
    inputs: tuple[InputCount, ...]
    skipped_rows: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class _CandidateRow:
    input: CandidateInput
    source_key: str
    name: str
    url: str | None
    repo: str | None
    use: ProposedUse
    detail: str
    priority: CandidatePriority | None = None


def normalize(value: str) -> str:
    """Normalize a name or repo path to the comparison alphabet."""
    return re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")


def _tokens(value: str) -> frozenset[str]:
    return frozenset(token for token in normalize(value).split("-") if token and token not in STOP_WORDS)


def _basename(value: str) -> str:
    return re.sub(r"\s*\(.*$", "", value or "").strip().rsplit("/", 1)[-1]


SPLIT_SUFFIXES = frozenset({"train", "test", "validation", "val", "eval", "dev"})


def _name_variants(value: str | None) -> set[str]:
    """Name forms one identity answers to.

    A bare trailing path segment cannot identify a source on its own, so callers
    accept one only when it is the whole candidate name or spans several tokens.
    """
    if not value:
        return set()
    seeds = {value}
    if "@" in value:
        seeds.add(value.split("@", 1)[0])
    for item in list(seeds):
        head, sep, tail = item.rpartition("/")
        if sep and head and tail.lower() in SPLIT_SUFFIXES:
            seeds.add(head)
    variants: set[str] = set()
    for item in seeds:
        variants.add(item)
        if "/" in item:
            variants.add(item.rsplit("/", 1)[-1])
        if " · " in item:
            variants.add(item.split(" · ", 1)[-1])
        if ":" in item:
            variants.add(item.split(":", 1)[-1])
    return variants


def _is_multi_dataset_name(name: str) -> bool:
    """True when a display name separates multiple datasets with `,`, `;` or ` / `."""
    return "," in name or ";" in name or " / " in name


def _non_dataset_name(name: str) -> bool:
    """True when a display name is a tool, harness, issue, paper, collection or note."""
    lowered = name.lower()
    if any(marker in lowered for marker in NON_DATASET_NAME_MARKERS):
        return True
    return any(pattern.search(name) for pattern in NON_DATASET_NAME_PATTERNS)


def invalid_origin_url(url: str | None) -> str | None:
    """Return why a URL is not one concrete dataset identifier, or None when valid."""
    if not url or not url.strip():
        return "candidate has no origin URL"
    url = url.strip()
    if any(character.isspace() for character in url):
        return f"origin URL contains whitespace: {url}"
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return f"origin URL is not an https URL: {url}"
    host = parsed.netloc.lower()
    if host in NON_DATASET_HOSTS:
        return f"origin URL points at a tool, paper or archive host: {url}"
    segments = [segment for segment in parsed.path.split("/") if segment]
    if host == "huggingface.co":
        if segments[:1] == ["collections"]:
            return f"Hugging Face collection URL is not one dataset: {url}"
        if segments[:1] in (["spaces"], ["models"]):
            return f"Hugging Face {segments[0]} URL is not one dataset: {url}"
        if segments[:1] != ["datasets"] or len(segments) < 3:
            return f"Hugging Face URL does not name one dataset repository: {url}"
        if len(segments) >= 5 and segments[3] == "tree" and segments[4] in UNPINNED_REFS:
            return f"Hugging Face URL points at an unpinned branch: {url}"
        return None
    if host == "github.com":
        if len(segments) < 2:
            return f"GitHub URL does not name one repository: {url}"
        owner, repository = segments[0].lower(), segments[1].lower()
        if owner == "marin-community" and repository == "marin":
            return f"GitHub issue or app repository URL is not one dataset: {url}"
        if len(segments) >= 3 and segments[2].lower() in GITHUB_NON_REPO_SEGMENTS:
            return f"GitHub issue or pull request URL is not one dataset: {url}"
        if len(segments) >= 4 and segments[2] == "tree" and segments[3] in UNPINNED_REFS:
            return f"GitHub URL points at an unpinned branch directory: {url}"
        return None
    if len(segments) < 2:
        return f"origin URL does not name one concrete dataset: {url}"
    return None


def _canonicalize_alias_name(name: str, url: str | None) -> str:
    """Collapse a two-name slash alias when one side names the linked repository."""
    if " / " not in name:
        return name
    repo = repo_of(url)
    if not repo:
        return name
    repo_name = normalize(repo.rsplit("/", 1)[-1])
    parts = [part.strip() for part in name.split(" / ")]
    matching = [part for part in parts if normalize(part) == repo_name]
    return matching[0] if len(matching) == 1 else name


def _expand_fineenvs_row(name: str, url: str | None) -> list[tuple[str, str | None]]:
    """Split FineEnvs list rows and point each variant at its concrete dataset URL."""
    for pattern, prefix in (
        (FINEENVS_REPO2RLENV_PATTERN, "repo2rlenv-"),
        (FINEENVS_MIMO_HARBOR_PATTERN, "MiMo-V2.6-RL-harbor-"),
    ):
        match = pattern.match(name)
        if match:
            rows: list[tuple[str, str | None]] = []
            for item in (part.strip().lower() for part in match.group(1).split(",")):
                if not item:
                    continue
                dataset = f"FineEnvs/{prefix}{item}"
                rows.append((dataset, f"{HF_DATASET_ROOT}{dataset}"))
            return rows
    match = FINEENVS_SFT_TRACES_PATTERN.match(name)
    if match:
        rows = []
        for item in (part.strip() for part in match.group(1).split(",")):
            if not item:
                continue
            dataset = f"FineEnvs/{item}"
            rows.append((dataset, f"{HF_DATASET_ROOT}{dataset}"))
        return rows
    return [(name, url)]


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


def _repo_value(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    repo = repo_of(value)
    if repo:
        return repo
    text = value.strip().lower()
    if re.fullmatch(r"[^/\s]+/[^/\s]+", text):
        return text
    return None


def atlas_identities(records: Sequence[Mapping[str, object]]) -> tuple[AtlasIdentity, ...]:
    """Collect every identity one live catalog row answers to.

    ``records`` is the union of the status payload (every status) and the source
    payload (which carries the declaration URL and dataset id). Duplicate ids
    merge their identities.
    """
    rows: dict[str, tuple[set[str], set[str], set[str]]] = {}
    for record in records:
        source_id = str(record.get("id") or record.get("source_id") or "")
        if not source_id:
            raise ValueError("Atlas record has no id")
        names, repos, tokens = rows.setdefault(source_id, (set(), set(), set()))
        name_values = set(_name_variants(source_id))
        for key in ("display_name", "name", "dataset_id", "upstream_dataset"):
            value = record.get(key)
            if isinstance(value, str):
                name_values |= _name_variants(value)
        for value in name_values:
            names.add(normalize(value))
        for key in ("id", "display_name", "name", "dataset_id", "upstream_name", "upstream_dataset"):
            value = record.get(key)
            if isinstance(value, str):
                tokens |= _tokens(value)
        for value in (record.get("url"), record.get("upstream_url"), record.get("dataset_id")):
            repo = _repo_value(value)
            if repo:
                repos.add(repo)
    return tuple(
        AtlasIdentity(source_id, frozenset(names), frozenset(repos), frozenset(tokens))
        for source_id, (names, repos, tokens) in sorted(rows.items())
    )


def _distinctive(variant: str, whole: frozenset[str]) -> bool:
    """A shared name form identifies a source when it is the whole name or multi-token."""
    return variant in whole or len(variant.split("-")) >= 2


def overlap_ids(
    candidate_name: str, candidate_source_key: str, candidate_url: str | None, identities: Sequence[AtlasIdentity]
) -> list[str]:
    """Return every Atlas source id the candidate overlaps by id, name, repo or tokens."""
    exact = {identity.source_id.lower(): identity for identity in identities}
    hits: set[str] = set()
    if candidate_source_key.lower() in exact:
        hits.add(exact[candidate_source_key.lower()].source_id)

    for value in (candidate_name, candidate_source_key, _basename(candidate_name)):
        alias = NAME_ALIASES.get(normalize(value))
        if alias and alias.lower() in exact:
            hits.add(exact[alias.lower()].source_id)

    candidate_repo = repo_of(candidate_url)
    if candidate_repo:
        for identity in identities:
            if candidate_repo in identity.repos:
                hits.add(identity.source_id)

    wanted_names = {
        normalize(variant) for value in (candidate_name, candidate_source_key) for variant in _name_variants(value)
    }
    whole = frozenset({normalize(candidate_name), normalize(candidate_source_key)} - {""})
    candidate_tokens = _tokens(candidate_name)
    name_norm = normalize(candidate_name)
    key_norm = normalize(candidate_source_key)
    for identity in identities:
        shared = identity.names & wanted_names
        if any(_distinctive(shared_name, whole) for shared_name in shared):
            hits.add(identity.source_id)
        namespace = normalize(identity.source_id.split(":", 1)[0])
        if namespace and namespace in (name_norm, key_norm):
            hits.add(identity.source_id)
        if len(candidate_tokens) >= 2 and any(
            frozenset(name.split("-")) - STOP_WORDS == candidate_tokens for name in identity.names
        ):
            hits.add(identity.source_id)
    return sorted(hits)


def _match(candidate: _CandidateRow, identities: Sequence[AtlasIdentity]) -> str | None:
    matches = overlap_ids(candidate.name, candidate.source_key, candidate.url, identities)
    return matches[0] if matches else None


def _candidate_rejection_reason(row: _CandidateRow) -> str | None:
    if _is_multi_dataset_name(row.name):
        return f"candidate names multiple datasets: {row.name!r}"
    if _non_dataset_name(row.name):
        return f"candidate is not a dataset: {row.name!r}"
    reason = invalid_origin_url(row.url)
    if reason is not None:
        return f"{reason} ({row.name!r})"
    return None


def _expand_rows(rows: Sequence[_CandidateRow]) -> list[_CandidateRow]:
    """Expand FineEnvs list rows into one row per concrete dataset repository."""
    expanded_rows: list[_CandidateRow] = []
    for row in rows:
        name = _canonicalize_alias_name(row.name.strip(), row.url)
        for expanded_name, expanded_url in _expand_fineenvs_row(name, row.url):
            expanded_name = _canonicalize_alias_name(expanded_name.strip(), expanded_url)
            source_key = row.source_key
            if expanded_name != row.name or expanded_url != row.url:
                source_key = f"candidate:{normalize(expanded_name)}"
            expanded_rows.append(
                _CandidateRow(
                    input=row.input,
                    source_key=source_key,
                    name=expanded_name,
                    url=expanded_url,
                    repo=repo_of(expanded_url),
                    use=row.use,
                    detail=row.detail,
                    priority=row.priority,
                )
            )
    return expanded_rows


def _parse_priority(value: object) -> CandidatePriority | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return CandidatePriority(text)


def _queue_rows(rows: Sequence[Mapping[str, object]]) -> list[_CandidateRow]:
    return [
        _CandidateRow(
            input=CandidateInput.QUEUE,
            source_key=str(row["key"]),
            name=re.sub(r"\s*\(.*$", "", str(row["name"])).strip(),
            url=str(row["url"]) if row.get("url") else None,
            repo=repo_of(str(row["url"]) if row.get("url") else None),
            use=ProposedUse.RL if str(row.get("kind")) == "rl" else ProposedUse.SFT,
            detail=" · ".join(part for part in (str(row.get("category") or ""), str(row.get("state") or "")) if part),
            priority=_parse_priority(row.get("priority")),
        )
        for row in rows
    ]


def _pool_rows(sources: Sequence[Mapping[str, object]]) -> list[_CandidateRow]:
    rows = []
    for source in sources:
        repo = str(source["repo"])
        rows.append(
            _CandidateRow(
                input=CandidateInput.ROLLOUTS,
                source_key=str(source["slug"]),
                name=str(source.get("label") or source["slug"]),
                url=f"{HF_DATASET_ROOT}{repo}",
                repo=repo_of(repo) or repo.lower(),
                use=ProposedUse.SFT if source.get("sft_tasks_only") else ProposedUse.RL,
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
            use = ProposedUse.EVAL
        elif "sft" in lowered:
            use = ProposedUse.SFT
        else:
            use = ProposedUse.RL
        priority = None
        if len(cells) > 3 and cells[3] in {item.value for item in CandidatePriority}:
            priority = CandidatePriority(cells[3])
        rows.append(
            _CandidateRow(
                input=CandidateInput.CANDIDATES,
                source_key=clean,
                name=clean,
                url=link or None,
                repo=repo_of(link or None),
                use=use,
                detail=status[:240],
                priority=priority,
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


def _name_residue(name: str, repo: str) -> str:
    owner, _, repo_name = repo.partition("/")
    removed = {token for fragment in (owner, repo_name) for token in normalize(fragment).split("-") if token}
    parts = [token for token in normalize(name).split("-") if token and token not in removed]
    return "-".join(parts) or normalize(name)


def _dataset_identity(url: str | None, name: str) -> tuple[str, str, str]:
    """Return the canonical dataset key: one repository plus its pinned subpath."""
    parsed = urlparse(url or "")
    host = parsed.netloc.lower()
    segments = [segment for segment in parsed.path.split("/") if segment]
    repo = None
    if host == "huggingface.co" and len(segments) >= 3 and segments[0] == "datasets":
        repo = f"{segments[1].lower()}/{segments[2].lower()}"
    elif host == "github.com" and len(segments) >= 2:
        repo = f"{segments[0].lower()}/{segments[1].lower()}"
    if repo is None:
        return "url", normalize(url or ""), normalize(name)
    subpath = ""
    if repo == "fweindel/validated-tasks":
        if host == "huggingface.co" and len(segments) >= 5 and segments[3] == "tree":
            subpath = "/".join(segments[5:]).lower()
        if not subpath:
            subpath = _name_residue(name, repo)
    elif host == "github.com" and len(segments) >= 4 and segments[2] == "tree":
        subpath = "/".join(segments[4:]).lower()
    return "repo", repo, subpath


def _dedupe_key(row: "_CandidateRow") -> tuple[str, str, str]:
    return _dataset_identity(row.url, row.name)


def _display_name(members: Sequence[_CandidateRow]) -> str:
    repo = members[0].repo or ""
    repo_name = normalize(repo.rsplit("/", 1)[-1]) if repo else ""
    return max(
        (member.name for member in members),
        key=lambda value: (
            bool(repo_name) and normalize(_basename(value)) == repo_name,
            " / " not in value and "," not in value and ";" not in value,
            "," not in value and ";" not in value,
            len(value),
            value,
        ),
    )


def _merge(rows: Sequence[_CandidateRow]) -> list[UntrackedCandidate]:
    groups: dict[tuple[str, str, str], list[_CandidateRow]] = {}
    for row in rows:
        groups.setdefault(_dedupe_key(row), []).append(row)
    candidates = []
    for key, members in groups.items():
        first = members[0]
        name = _display_name(members)
        url = next((member.url for member in members if member.url), None)
        use = ProposedUse.merge(member.use for member in members)
        priorities = [member.priority for member in members if member.priority is not None]
        priority = min(priorities, key=lambda item: item.rank) if priorities else None
        provenance = tuple(
            sorted(
                {Provenance(member.input, member.detail) for member in members},
                key=lambda item: (INPUT_ORDER.index(item.input), item.detail),
            )
        )
        digest = hashlib.sha256("|".join(key).encode()).hexdigest()[:16]
        candidates.append(
            UntrackedCandidate(
                candidate_id=f"uc-{digest}",
                name=name,
                source_key=first.source_key,
                origin_url=url,
                proposed_use=use,
                rationale=_rationale(provenance),
                provenance=provenance,
                priority=priority,
            )
        )
    return sorted(candidates, key=lambda candidate: (candidate.name.casefold(), candidate.candidate_id))


def validate_candidate(candidate: UntrackedCandidate, identities: Sequence[AtlasIdentity]) -> None:
    """Raise ValueError when a candidate is not exactly one untracked concrete dataset."""
    if not candidate.name.strip():
        raise ValueError("candidate has an empty name")
    if _is_multi_dataset_name(candidate.name):
        raise ValueError(f"candidate names multiple datasets: {candidate.name!r}")
    if _non_dataset_name(candidate.name):
        raise ValueError(f"candidate is not a dataset: {candidate.name!r}")
    reason = invalid_origin_url(candidate.origin_url)
    if reason is not None:
        raise ValueError(f"{reason} ({candidate.name!r})")
    if not isinstance(candidate.proposed_use, ProposedUse):
        raise ValueError(f"candidate has an invalid proposed use: {candidate.proposed_use!r}")
    if candidate.priority is not None and not isinstance(candidate.priority, CandidatePriority):
        raise ValueError(f"candidate has an invalid priority: {candidate.priority!r}")
    if not candidate.provenance:
        raise ValueError(f"candidate has no provenance: {candidate.name!r}")
    for item in candidate.provenance:
        if not isinstance(item.input, CandidateInput):
            raise ValueError(f"candidate has an invalid provenance input: {item.input!r}")
        if not item.detail.strip():
            raise ValueError(f"candidate provenance is missing detail: {candidate.name!r}")
    overlaps = overlap_ids(candidate.name, candidate.source_key, candidate.origin_url, identities)
    if overlaps:
        raise ValueError(f"candidate overlaps Atlas source(s) {overlaps}: {candidate.name!r}")


def validate_candidates(candidates: Sequence[UntrackedCandidate], identities: Sequence[AtlasIdentity]) -> None:
    """Validate every candidate row against the single-dataset and Atlas rules."""
    for candidate in candidates:
        validate_candidate(candidate, identities)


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
    raw_inputs = (
        (CandidateInput.QUEUE, _queue_rows(queue_rows)),
        (CandidateInput.ROLLOUTS, _pool_rows(pool_sources)),
        (CandidateInput.CANDIDATES, markdown_rows),
    )
    unknown: list[_CandidateRow] = []
    counts = []
    skipped_rows = list(skipped)
    for name, raw_rows in raw_inputs:
        rows = _expand_rows(raw_rows)
        already = 0
        counted = 0
        for row in rows:
            explicit = POOL_ATLAS_IDS.get(row.source_key) if name is CandidateInput.ROLLOUTS else None
            atlas_id = explicit if explicit and explicit.lower() in known_ids else None
            if explicit and atlas_id is None:
                raise ValueError(f"Reviewed Atlas id {explicit} for {row.source_key} is not a live catalog row")
            if atlas_id is None:
                atlas_id = _match(row, identities)
            if atlas_id is not None:
                already += 1
                counted += 1
                continue
            if _candidate_rejection_reason(row) is not None:
                skipped_rows.append(row.name)
                continue
            unknown.append(row)
            counted += 1
        counts.append(InputCount(name, counted, already, counted - already))
    candidates = tuple(_merge(unknown))
    validate_candidates(candidates, identities)
    return CandidateReport(candidates, tuple(counts), tuple(dict.fromkeys(skipped_rows)))


def report_payload(report: CandidateReport, *, atlas_load_id: str | None) -> dict[str, object]:
    """Render the report as the JSON the seed loader and the app view share."""
    return {
        "atlas_load_id": atlas_load_id,
        "inputs": [
            {
                "input": count.input.value if isinstance(count.input, CandidateInput) else str(count.input),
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
                "priority": candidate.priority.value if candidate.priority is not None else None,
                "rationale": candidate.rationale,
                "provenance": [
                    {
                        "input": item.input.value if isinstance(item.input, CandidateInput) else str(item.input),
                        "detail": item.detail,
                    }
                    for item in candidate.provenance
                ],
            }
            for candidate in report.candidates
        ],
    }


def report_digest(payload: Mapping[str, object]) -> str:
    """Return the content digest that identifies one seeded candidate snapshot."""
    return json_sha256(payload)
