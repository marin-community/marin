# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Match Ricardo Stage 3 upstream task traces against Marin's benchmark corpora."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from experiments.seed_rollouts.ricardo_bindings.corpora import CorpusTask

WORD = re.compile(r"[a-z0-9_]+")
TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)+")
GITHUB_URL = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
OWNER_REPO = re.compile(r"([A-Za-z0-9_.-]+)__([A-Za-z0-9_.-]+)")
PAPER_ID = re.compile(r"pb-([0-9]{4}_[0-9]{4,5})")
TASK_SYNTH = re.compile(r"tasksynth-[A-Za-z0-9-]+")
PR_NUMBER = re.compile(r"(?:-pr|-)([0-9]{2,})")

STOPWORDS = frozenset(
    "the and for with from that this your you are into its their there these those have will"
    " should must can may not but all any each both more most less than then also only"
    " use using given provide provides provided task tasks write create make new file files".split()
)


def normalized_text(text: str | None) -> str:
    text = re.sub(r"<!--.*?-->", " ", text or "", flags=re.S)
    return " ".join(WORD.findall(text.lower()))


def word_tokens(text: str | None) -> frozenset[str]:
    return frozenset(token for token in WORD.findall((text or "").lower()) if len(token) >= 3 and token not in STOPWORDS)


def extract_identifiers(text: str) -> set[str]:
    ids: set[str] = set()
    for owner, repo in GITHUB_URL.findall(text or ""):
        repo = repo.removesuffix(".git").strip(".,;:)'\"")
        ids.add(f"github.com/{owner}/{repo}".lower())
        ids.add(f"{owner}/{repo}".lower())
        ids.add(f"{owner}__{repo}".lower())
    for owner, repo in OWNER_REPO.findall(text or ""):
        ids.add(f"{owner}/{repo}".lower())
        ids.add(f"{owner}__{repo}".lower())
    for token in TOKEN.findall(text or ""):
        if "__" in token or "-" in token:
            ids.add(token.lower())
    return ids


def parse_task_repos(task_id: str) -> tuple[str, ...]:
    """Repository keys encoded in an upstream task id, when one is present."""
    keys: set[str] = set()
    if "__" in task_id:
        owner, rest = task_id.split("__", 1)
        # swebench_pro uses org__repo-issue; swebench_science uses org__repo-a1-prN;
        # deepswe uses owner__repo[-pN]-NN.
        repo = re.split(r"-(?:a1-)?pr?[0-9]|-(?:p?[0-9]+-$|p?[0-9]+$)", rest, maxsplit=1)[0]
        repo = re.sub(r"-p?[0-9]+-[0-9]+$", "", repo)
        repo = re.sub(r"-[0-9]+$", "", repo)
        if owner and repo:
            keys.add(f"{owner}/{repo}".lower())
            keys.add(f"{owner}__{repo}".lower())
    return tuple(sorted(keys))


@dataclass
class CorpusIndex:
    corpus: str
    tasks: list[CorpusTask]
    exact_prompt: dict[str, list[CorpusTask]] = field(default_factory=dict)
    by_repo: dict[str, list[CorpusTask]] = field(default_factory=dict)
    by_alias: dict[str, list[CorpusTask]] = field(default_factory=dict)
    tokens: dict[int, frozenset[str]] = field(default_factory=dict)
    inverted: dict[str, set[int]] = field(default_factory=dict)
    norms: list[str] = field(default_factory=list)

    def build(self) -> "CorpusIndex":
        self.norms = [normalized_text(task.prompt) for task in self.tasks]
        for position, task in enumerate(self.tasks):
            norm = self.norms[position]
            self.exact_prompt.setdefault(norm, []).append(task)
            for key in task.repo_keys:
                self.by_repo.setdefault(key.lower(), []).append(task)
            for alias in (task.task_spec_id, *task.aliases):
                if not alias:
                    continue
                self.by_alias.setdefault(alias.lower(), []).append(task)
                basename = alias.lower().rsplit("/", 1)[-1]
                if basename != alias.lower() and not basename.isdigit():
                    self.by_alias.setdefault(basename, []).append(task)
            tokens = word_tokens(task.prompt)
            self.tokens[position] = tokens
            for token in tokens:
                if len(token) >= 5:
                    self.inverted.setdefault(token, set()).add(position)
        return self

    def match_prompt(self, text: str) -> dict[str, Any]:
        norm = normalized_text(text)
        if not norm:
            return {"kind": "none", "score": 0.0}
        exact = self.exact_prompt.get(norm)
        if exact:
            return {"kind": "exact", "score": 1.0, "tasks": exact}
        # A full-instruction containment only counts when the shorter prompt is a substantial
        # fraction of the longer one: shared boilerplate prefixes alone are not a match.
        for position, task in enumerate(self.tasks):
            other = self.norms[position]
            if len(other) < 300:
                continue
            shorter, longer = (norm, other) if len(norm) <= len(other) else (other, norm)
            if len(shorter) >= 300 and len(shorter) >= 0.5 * len(longer) and shorter in longer:
                return {"kind": "contains", "score": 0.95, "tasks": [task]}
        tokens = word_tokens(text)
        if not tokens:
            return {"kind": "none", "score": 0.0}
        counts: Counter[int] = Counter()
        for token in tokens:
            if len(token) >= 5:
                for position in self.inverted.get(token, ()):
                    counts[position] += 1
        best_score = 0.0
        best: list[CorpusTask] = []
        for position, shared in counts.most_common(20):
            task_tokens = self.tokens[position]
            union = len(tokens | task_tokens)
            score = shared / union if union else 0.0
            if score > best_score + 1e-12:
                best_score = score
                best = [self.tasks[position]]
            elif abs(score - best_score) <= 1e-12:
                best.append(self.tasks[position])
        if best_score >= 0.85:
            return {"kind": "fuzzy", "score": round(best_score, 4), "tasks": best}
        return {"kind": "none", "score": round(best_score, 4), "best": best[:3]}

    def match_alias(self, identifiers: set[str], task_id: str) -> list[CorpusTask]:
        hits: list[CorpusTask] = []
        seen: set[str] = set()
        candidates = set(identifiers)
        candidates.add(task_id.lower())
        for candidate in sorted(candidates):
            for task in self.by_alias.get(candidate, []):
                if task.task_spec_id not in seen:
                    seen.add(task.task_spec_id)
                    hits.append(task)
        return hits

    def match_repos(self, repo_keys: tuple[str, ...]) -> list[CorpusTask]:
        hits: list[CorpusTask] = []
        seen: set[str] = set()
        for key in repo_keys:
            for task in self.by_repo.get(key.lower(), []):
                if task.task_spec_id not in seen:
                    seen.add(task.task_spec_id)
                    hits.append(task)
        return hits


def build_indexes(corpora: dict[str, list[CorpusTask]]) -> dict[str, CorpusIndex]:
    return {name: CorpusIndex(name, tasks).build() for name, tasks in corpora.items()}


@dataclass
class UpstreamTask:
    split: str
    upstream_task_id: str
    row_count: int = 0
    kept_row_count: int = 0
    record_types: Counter[str] = field(default_factory=Counter)
    prompt_samples: dict[str, str] = field(default_factory=dict)
    identifiers: set[str] = field(default_factory=set)
    structured_identifiers: set[str] = field(default_factory=set)
    repos: set[str] = field(default_factory=set)
    commits: set[str] = field(default_factory=set)
    task_tokens: set[str] = field(default_factory=set)
    trace_ids: set[str] = field(default_factory=set)

    def observe(
        self,
        *,
        row_id: str,
        trace_id: str,
        record_type: str,
        user_text: str,
        full_text: str | None,
        kept: bool,
    ) -> None:
        self.row_count += 1
        self.record_types[record_type or "unknown"] += 1
        self.kept_row_count += int(kept)
        if trace_id:
            self.trace_ids.add(trace_id)
        key = "trace" if record_type == "trace" else (record_type or "other")
        if key not in self.prompt_samples or len(user_text) > len(self.prompt_samples[key]):
            self.prompt_samples[key] = user_text
        structured = extract_identifiers(row_id) | extract_identifiers(trace_id) | set(parse_task_repos(self.upstream_task_id))
        self.structured_identifiers.update(structured)
        self.identifiers.update(structured)
        if full_text:
            for owner, repo in GITHUB_URL.findall(full_text):
                repo = repo.removesuffix(".git").strip(".,;:)'\"")
                key = f"{owner}/{repo}".lower()
                self.repos.add(key)
                self.repos.add(f"{owner}__{repo}".lower())
                self.identifiers.add(key)
            for owner, repo in OWNER_REPO.findall(full_text):
                key = f"{owner}/{repo}".lower()
                self.repos.add(key)
                self.repos.add(f"{owner}__{repo}".lower())
                self.identifiers.add(key)
            self.commits.update(m.lower() for m in re.findall(r"\b[0-9a-f]{40}\b", full_text))
        self.task_tokens.update(word_tokens(user_text))
        # Keep the prompt data compact: the matcher recomputes tokens from samples.

    def best_prompt(self) -> str:
        return self.prompt_samples.get("trace") or max(self.prompt_samples.values(), key=len, default="")


def match_upstream_task(
    task: UpstreamTask, indexes: dict[str, CorpusIndex], corpus_names: list[str]
) -> dict[str, Any]:
    prompt = task.best_prompt()
    repo_keys = tuple(sorted(set(parse_task_repos(task.upstream_task_id)) | task.repos))
    result: dict[str, Any] = {
        "repo_keys": list(repo_keys),
        "commit_count": len(task.commits),
        "prompt_chars": len(prompt),
        "corpora": {},
        "bound": False,
    }
    for name in corpus_names:
        index = indexes[name]
        alias_hits = index.match_alias(task.structured_identifiers, task.upstream_task_id)
        prompt_match = index.match_prompt(prompt)
        repo_hits = index.match_repos(repo_keys)
        matched_tasks = []
        kind = None
        score = 0.0
        if alias_hits:
            matched_tasks = alias_hits
            kind = "identifier"
            score = 1.0
        elif prompt_match["kind"] != "none":
            matched_tasks = prompt_match.get("tasks") or []
            kind = prompt_match["kind"]
            score = float(prompt_match.get("score") or 0.0)
        entry = {
            "alias_hits": [t.task_spec_id for t in alias_hits[:10]],
            "prompt_kind": prompt_match["kind"],
            "prompt_score": prompt_match["score"],
            "prompt_best": [t.task_spec_id for t in prompt_match.get("tasks", prompt_match.get("best", []))[:5]],
            "repo_hits": [t.task_spec_id for t in repo_hits[:10]],
        }
        if matched_tasks:
            entry["matched_tasks"] = [t.task_spec_id for t in matched_tasks[:10]]
            entry["matched"] = [t.task_spec_id for t in matched_tasks[:10]]
            result["bound"] = True
            result.setdefault("bound_corpus", name)
            result.setdefault("bound_tasks", [t.task_spec_id for t in matched_tasks[:10]])
            result["match_kind"] = kind
            result["match_score"] = score
        result["corpora"][name] = entry
    return result
