# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Match Ricardo Stage 3 upstream task traces against Marin's benchmark corpora."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from experiments.seed_rollouts.ricardo_bindings.corpora import (
    HTML_COMMENT,
    CorpusTask,
    repo_keys_from_text,
)

WORD = re.compile(r"[a-z0-9_]+")
TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)+")
COMMIT_HEX = re.compile(r"\b[0-9a-f]{40}\b")

STOPWORDS = frozenset(
    "the and for with from that this your you are into its their there these those have will"
    " should must can may not but all any each both more most less than then also only"
    " use using given provide provides provided task tasks write create make new file files".split()
)


def normalized_text(text: str | None) -> str:
    text = HTML_COMMENT.sub(" ", text or "")
    return " ".join(WORD.findall(text.lower()))


def word_tokens(text: str | None) -> frozenset[str]:
    return frozenset(token for token in WORD.findall((text or "").lower()) if len(token) >= 3 and token not in STOPWORDS)


def extract_identifiers(text: str) -> set[str]:
    identifiers = set(repo_keys_from_text(text))
    for key in list(identifiers):
        if "/" in key:
            identifiers.add(f"github.com/{key}")
    for token in TOKEN.findall(text or ""):
        if "__" in token or "-" in token:
            identifiers.add(token.lower())
    return identifiers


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


@dataclass(frozen=True)
class PromptMatch:
    kind: str
    score: float
    tasks: tuple[CorpusTask, ...] = ()
    best: tuple[CorpusTask, ...] = ()


@dataclass(frozen=True)
class CorpusMatch:
    alias_hits: tuple[str, ...]
    prompt_kind: str
    prompt_score: float
    prompt_best: tuple[str, ...]
    repo_hits: tuple[str, ...]
    matched: tuple[str, ...]


@dataclass
class TaskMatch:
    repo_keys: tuple[str, ...]
    commit_count: int
    prompt_chars: int
    corpora: dict[str, CorpusMatch]
    bound: bool = False
    bound_corpus: str | None = None
    bound_tasks: tuple[str, ...] = ()
    match_kind: str | None = None
    match_score: float | None = None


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

    def build(self) -> CorpusIndex:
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

    def match_prompt(self, text: str) -> PromptMatch:
        norm = normalized_text(text)
        if not norm:
            return PromptMatch(kind="none", score=0.0)
        exact = self.exact_prompt.get(norm)
        if exact:
            return PromptMatch(kind="exact", score=1.0, tasks=tuple(exact))
        # A full-instruction containment only counts when the shorter prompt is a substantial
        # fraction of the longer one: shared boilerplate prefixes alone are not a match.
        for position, task in enumerate(self.tasks):
            other = self.norms[position]
            if len(other) < 300:
                continue
            shorter, longer = (norm, other) if len(norm) <= len(other) else (other, norm)
            if len(shorter) >= 300 and len(shorter) >= 0.5 * len(longer) and shorter in longer:
                return PromptMatch(kind="contains", score=0.95, tasks=(task,))
        tokens = word_tokens(text)
        if not tokens:
            return PromptMatch(kind="none", score=0.0)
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
            return PromptMatch(kind="fuzzy", score=round(best_score, 4), tasks=tuple(best))
        return PromptMatch(kind="none", score=round(best_score, 4), best=tuple(best[:3]))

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
    record_types: Counter[str] = field(default_factory=Counter)
    prompt_samples: dict[str, str] = field(default_factory=dict)
    identifiers: set[str] = field(default_factory=set)
    structured_identifiers: set[str] = field(default_factory=set)
    repos: set[str] = field(default_factory=set)
    commits: set[str] = field(default_factory=set)

    def observe(
        self,
        *,
        row_id: str,
        trace_id: str,
        record_type: str,
        user_text: str,
        full_text: str | None,
    ) -> None:
        self.row_count += 1
        self.record_types[record_type or "unknown"] += 1
        key = "trace" if record_type == "trace" else (record_type or "other")
        if key not in self.prompt_samples or len(user_text) > len(self.prompt_samples[key]):
            self.prompt_samples[key] = user_text
        structured = (
            extract_identifiers(row_id) | extract_identifiers(trace_id) | set(parse_task_repos(self.upstream_task_id))
        )
        self.structured_identifiers.update(structured)
        self.identifiers.update(structured)
        if full_text:
            keys = repo_keys_from_text(full_text)
            repos = {key for key in keys if "/" in key}
            self.repos.update(repos)
            self.identifiers.update(repos)
            self.identifiers.update(key for key in keys if "__" in key)
            self.commits.update(match.lower() for match in COMMIT_HEX.findall(full_text))

    def best_prompt(self) -> str:
        return self.prompt_samples.get("trace") or max(self.prompt_samples.values(), key=len, default="")


def match_upstream_task(task: UpstreamTask, indexes: dict[str, CorpusIndex], corpus_names: list[str]) -> TaskMatch:
    prompt = task.best_prompt()
    repo_keys = tuple(sorted(set(parse_task_repos(task.upstream_task_id)) | task.repos))
    result = TaskMatch(
        repo_keys=repo_keys,
        commit_count=len(task.commits),
        prompt_chars=len(prompt),
        corpora={},
    )
    for name in corpus_names:
        index = indexes[name]
        alias_hits = index.match_alias(task.structured_identifiers, task.upstream_task_id)
        prompt_match = index.match_prompt(prompt)
        repo_hits = index.match_repos(repo_keys)
        matched_tasks: list[CorpusTask] = []
        kind: str | None = None
        score = 0.0
        if alias_hits:
            matched_tasks = alias_hits
            kind = "identifier"
            score = 1.0
        elif prompt_match.kind != "none":
            matched_tasks = list(prompt_match.tasks)
            kind = prompt_match.kind
            score = prompt_match.score
        matched_ids = tuple(task.task_spec_id for task in matched_tasks[:10])
        if matched_tasks:
            result.bound = True
            result.bound_corpus = result.bound_corpus or name
            result.bound_tasks = result.bound_tasks or matched_ids
            result.match_kind = result.match_kind or kind
            result.match_score = score if result.match_score is None else result.match_score
        result.corpora[name] = CorpusMatch(
            alias_hits=tuple(task.task_spec_id for task in alias_hits[:10]),
            prompt_kind=prompt_match.kind,
            prompt_score=prompt_match.score,
            prompt_best=tuple(task.task_spec_id for task in (prompt_match.tasks or prompt_match.best)[:5]),
            repo_hits=tuple(task.task_spec_id for task in repo_hits[:10]),
            matched=matched_ids,
        )
    return result
