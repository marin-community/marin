# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive a source population's task-target languages from its frozen tasks.

Atlas publishes ``language:*`` source facets from a build-time census instead of
authored tags. The census reads the frozen task artifact — the normalized
``task_json``, the retained ``raw_json``, and the task's resources — and ranks
the evidence a task carries about the language it asks the model to produce:

1. A structured target: an explicit language field, the verifier's own input
   payload, or the required output path.
2. The gold patch's file extensions, which name the files the task changes.
3. The test patch, for repository tasks whose gold patch is absent.
4. A stable upstream join: a repackaged task resolves to the language its
   original release's own census recorded, never to a prompt cue.
5. Repository metadata, a reference solution, then an explicit output contract.
6. The prompt's stated target, only for tasks that carry no patch or identity.

A terminal harness is not a language: a command-oriented task records terminal
evidence and no language facet, and ``Shell`` is derived only when the task's own
answer is a shell program. Incidental Python test runners, Markdown fences and a
repository's primary language never establish a task target.

The census records one :class:`LanguageFacetReceipt` per source, with per-role
counts inside it: the population digest, detector version, evidence counts and
the number of unresolved rows. :func:`serve_language_facets` projects that receipt into the
source API: computed facets replace the authored ``language:*`` tags while the
declaration keeps its provenance, licensing and other tags.
"""

import base64
import collections
import hashlib
import json
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from finestore.rl.curation import LanguageFacetCounts, LanguageFacetReceipt, LanguageRole

DETECTOR_VERSION = "atlas-language-census-v1"
"""The detector whose output a receipt records; a change to the ranking bumps it."""

LANGUAGE_EXTENSIONS: dict[str, str] = {
    "py": "Python",
    "pyw": "Python",
    "pyi": "Python",
    "c": "C",
    "h": "C",
    "cpp": "C++",
    "cxx": "C++",
    "cc": "C++",
    "hh": "C++",
    "hpp": "C++",
    "hxx": "C++",
    "cu": "C++",
    "cuh": "C++",
    "cs": "C#",
    "csx": "C#",
    "java": "Java",
    "js": "JavaScript",
    "jsx": "JavaScript",
    "mjs": "JavaScript",
    "cjs": "JavaScript",
    "ts": "TypeScript",
    "tsx": "TypeScript",
    "mts": "TypeScript",
    "cts": "TypeScript",
    "r": "R",
    "rmd": "R",
    "sql": "SQL",
    "rs": "Rust",
    "php": "PHP",
    "phtml": "PHP",
    "vb": "Visual Basic",
    "vbs": "Visual Basic",
    "bas": "Visual Basic",
    "sb2": "Scratch",
    "sb3": "Scratch",
    "go": "Go",
    "m": "MATLAB",
    "mlx": "MATLAB",
    "pl": "Perl",
    "pm": "Perl",
    "swift": "Swift",
    "f": "Fortran",
    "f77": "Fortran",
    "f90": "Fortran",
    "f95": "Fortran",
    "f03": "Fortran",
    "for": "Fortran",
    "dart": "Dart",
    "asm": "Assembly",
    "s": "Assembly",
    "pas": "Delphi/Object Pascal",
    "pp": "Delphi/Object Pascal",
    "dpr": "Delphi/Object Pascal",
    "lpr": "Delphi/Object Pascal",
    "sas": "SAS",
    "jl": "Julia",
    "wl": "Wolfram",
    "wls": "Wolfram",
    "lean": "Lean",
    "sh": "Shell",
    "bash": "Shell",
    "zsh": "Shell",
    "fish": "Shell",
    "scala": "Scala",
    "sc": "Scala",
    "kt": "Kotlin",
    "kts": "Kotlin",
    "rb": "Ruby",
    "rake": "Ruby",
    "lua": "Lua",
    "hs": "Haskell",
    "lhs": "Haskell",
    "ml": "OCaml",
    "mli": "OCaml",
    "ex": "Elixir",
    "exs": "Elixir",
    "erl": "Erlang",
    "hrl": "Erlang",
    "zig": "Zig",
    "clj": "Clojure",
    "cljs": "Clojure",
    "sv": "SystemVerilog",
    "svh": "SystemVerilog",
    "v": "Verilog",
    "vh": "Verilog",
    "vhd": "VHDL",
    "vhdl": "VHDL",
    "rkt": "Racket",
    "lisp": "Common Lisp",
    "lsp": "Common Lisp",
    "fs": "F#",
    "fsx": "F#",
    "sol": "Solidity",
    "ps1": "PowerShell",
    "psm1": "PowerShell",
    "nix": "Nix",
    "coq": "Coq",
    "html": "HTML",
    "htm": "HTML",
    "css": "CSS",
    "scss": "CSS",
    "sass": "CSS",
}

TAG_SLUGS: dict[str, str] = {
    "Shell": "bash",
    "C#": "csharp",
    "C++": "cpp",
    "F#": "fsharp",
    "Delphi/Object Pascal": "object-pascal",
    "Visual Basic": "visual-basic",
    "Common Lisp": "common-lisp",
    "Objective-C": "objective-c",
}
"""Canonical languages whose Atlas tag is not the lower-cased language name."""

SLUG_LANGUAGES: dict[str, str] = {slug: language for language, slug in TAG_SLUGS.items()}
"""Canonical languages keyed by their Atlas tag slug, so an authored ``language:*`` tag resolves back."""

LANGUAGE_ALIASES: dict[str, str] = {
    "sh": "Shell",
    "shell": "Shell",
    "zsh": "Shell",
    "bash": "Shell",
    "shell script": "Shell",
    "py": "Python",
    "python3": "Python",
    "py3": "Python",
    "js": "JavaScript",
    "node.js": "JavaScript",
    "nodejs": "JavaScript",
    "ts": "TypeScript",
    "cs": "C#",
    "csharp": "C#",
    "c sharp": "C#",
    "cpp": "C++",
    "cxx": "C++",
    "cplusplus": "C++",
    "g++": "C++",
    "gnu c": "C",
    "golang": "Go",
    "lean4": "Lean",
    "system-verilog": "SystemVerilog",
    "x86 assembly": "Assembly",
    "x86-64 assembly": "Assembly",
    "vb.net": "Visual Basic",
    "vbnet": "Visual Basic",
    "visual basic .net": "Visual Basic",
    "mathematica": "Wolfram",
    "wolfram language": "Wolfram",
    "octave": "MATLAB",
    "matlab/octave": "MATLAB",
    "pascal": "Delphi/Object Pascal",
    "object pascal": "Delphi/Object Pascal",
    "delphi": "Delphi/Object Pascal",
    "postgresql": "SQL",
    "sqlite": "SQL",
    "mysql": "SQL",
}
LANGUAGE_ALIASES.update({language.lower(): language for language in LANGUAGE_EXTENSIONS.values()})

LANGUAGE_FIELD_KEYS = (
    "target_language",
    "programming_language",
    "language",
    "lang",
)
REPOSITORY_LANGUAGE_KEYS = ("primary_language", "repo_language")
GOLD_PATCH_KEYS = ("gold_patch", "patch", "reference_patch", "solution_patch", "implementation_patch", "fix_patch")
TEST_PATCH_KEYS = ("test_patch", "tests_patch", "test_diff")
REFERENCE_KEYS = ("reference_solution", "canonical_solution", "reference_code", "code", "reference_sql", "solution")

STRUCTURED_PAYLOAD_PATHS = ("task.json", "ground_truth.json", "config.json", "grader.json", "task.toml")
MAX_PAYLOAD_BYTES = 4_000_000
"""Bound on one decoded resource or retained row field; longer text is not parsed."""
MAX_PROMPT_CHARS = 75_000
"""Bound on the prompt text a cue search reads."""

_PATCH_PATH = re.compile(r"(?m)^(?:diff --git \S+ [ab]/|\+\+\+ [ab]/|--- [ab]/)([^\n\t\r]+)")
_FENCE = re.compile(r"(?m)^\s*```([A-Za-z][\w+#.-]*)[^\S\n]*\n")
_SWE_IDENTITY = re.compile(r"(?i)([\w.-]{2,}__[\w.-]+)-(?:pr-|pull-)?([0-9]{1,8})(?:\b|_)")
_PR_LINK = re.compile(r"github\.com/([\w.-]+/[\w.-]+)/(?:pull|commit)/([a-z0-9]+)", re.I)
_REPOSITORY_ACTION = re.compile(r"(?i)\b(?:git diff|test patch|codebase|repo(?:sitory)?|failing tests|patch the)\b")
_CODE_ACTION = re.compile(
    r"(?i)\b(?:function|method|compiler|code|program|query|script|implementation|source file|"
    r"file extension|test cases|proof)\b"
)
_TERMINAL_ACTION = re.compile(
    r"(?i)\b(?:shell commands?|shell script|terminal commands?|command line|command-line|bash script)\b"
)
_THREEJS = re.compile(r"(?i)\bthree\.js\b|three\.module\.min\.js|\bTHREE\.(?:Scene|Mesh|WebGLRenderer)")
_SHELL_PROGRAM = re.compile(r"(?m)^\s*#!\s*/?(?:usr/)?bin/(?:env\s+)?(?:ba|z|da)?sh\b")
CODE_VERBS = (
    "write",
    "implement",
    "generate",
    "complete",
    "create",
    "provide",
    "return",
    "produce",
    "develop",
    "fix",
    "port",
    "convert",
    "translate",
    "patch",
    "transform",
)
"""The verbs a task uses to ask for a deliverable, shared by the prompt patterns."""
_CODE_VERB_ALTERNATION = "|".join(CODE_VERBS)
_CODE_VERBS = re.compile(r"(?i)\b(?:" + _CODE_VERB_ALTERNATION + r")\b")

_TEXT_LANGUAGE_NAMES = sorted(
    {
        *LANGUAGE_ALIASES,
        *(language.lower() for language in LANGUAGE_EXTENSIONS.values()),
    },
    key=lambda name: (-len(name), name),
)
_TARGET_LINE = re.compile(
    r"(?im)^(?:[ \t#*_-]*)(?:target (?:programming )?language|programming language|language)\s*[:=]\s*[`* ]*("
    + "|".join(re.escape(name) for name in _TEXT_LANGUAGE_NAMES)
    + r")(?![\w+#])"
)
_REQUEST = re.compile(
    r"(?i)\b(?:" + _CODE_VERB_ALTERNATION + r")"
    r"[^.\n]{0,100}?\b(?:in|using|to)\s+(?:the\s+)?[`*]*("
    + "|".join(re.escape(name) for name in _TEXT_LANGUAGE_NAMES)
    + r")(?![\w+#])"
)
_PREFIX = re.compile(
    r"(?im)^\s*(?:" + _CODE_VERB_ALTERNATION + r")"
    r"\s+(?:(?:an?|the)\s+)?[`*]*("
    + "|".join(re.escape(name) for name in _TEXT_LANGUAGE_NAMES)
    + r")[`*]*\s+(?:code|function|program|script|query|class|proof|solution|method|file|module)\b"
)


class LanguageEvidence(StrEnum):
    """Where a task's language came from, strongest first."""

    STRUCTURED_TARGET = "structured target"
    GOLD_PATCH = "gold patch"
    TEST_PATCH = "test patch"
    UPSTREAM_JOIN = "upstream task join"
    REPOSITORY_METADATA = "repository metadata"
    REFERENCE_SOLUTION = "reference solution"
    OUTPUT_CONTRACT = "required output contract"
    VERIFIER_CONTRACT = "verifier contract"
    PROMPT_TARGET = "target in prompt"
    TERMINAL = "terminal task contract"
    UNRESOLVED = "task evidence lacks a language"
    NO_EVIDENCE = "no task evidence"


@dataclass(frozen=True)
class TaskLanguage:
    """The task target one frozen row resolves, with the evidence that resolved it."""

    language: str | None
    evidence: LanguageEvidence


def canonical_language(value: str) -> str | None:
    """Normalize a language name, Atlas tag slug or file extension onto the Atlas vocabulary."""
    name = value.strip().lower()
    return LANGUAGE_ALIASES.get(name) or SLUG_LANGUAGES.get(name)


def language_tag(language: str) -> str:
    """The Atlas source tag for a canonical language."""
    return "language:" + TAG_SLUGS.get(language, language.lower().replace(" ", "-"))


def file_language(path: str) -> str | None:
    """The language a path's extension names, ignoring the surrounding directories."""
    filename = path.rsplit("/", 1)[-1].strip().strip('"').rstrip(",")
    extension = filename.rpartition(".")[2]
    if extension in {"C", "H"}:
        return "C++"
    return LANGUAGE_EXTENSIONS.get(extension.lower())


def dominant_language(languages: Iterable[str | None]) -> str | None:
    """The single most frequent language, or ``None`` when two tie."""
    counts = collections.Counter(language for language in languages if language)
    if not counts:
        return None
    ranked = counts.most_common(2)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


@dataclass(frozen=True)
class UpstreamLanguageIndex:
    """Languages the original release recorded, keyed by stable task identity.

    A repackaged task keeps its upstream identity in its instance ID, the
    repository and pull-request number, its original path, or the source row it
    came from. The index resolves through those keys only; a row that does not
    match stays unresolved.
    """

    by_identity: Mapping[str, str]

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> "UpstreamLanguageIndex":
        """Index an upstream population's own resolution by stable identity."""
        by_identity: dict[str, str] = {}
        for row in rows:
            resolved = detect_task_language(row)
            if resolved.language is None:
                continue
            for key in identity_keys(row):
                by_identity.setdefault(key, resolved.language)
        return cls(by_identity)

    def language(self, keys: Iterable[str]) -> str | None:
        for key in keys:
            language = self.by_identity.get(key)
            if language:
                return language
        return None


def identity_keys(row: Mapping[str, Any]) -> list[str]:
    """Stable keys that join a repack to the task it was built from."""
    fields = _task_fields(row)
    keys: list[str] = []
    candidate = _join_identity(fields, str(row.get("task_id") or ""), _prompt(row))
    if candidate is not None:
        keys.append(f"repo:{candidate[0]}#{candidate[1]}")
    for name in ("instance_id", "original_path"):
        value = fields.get(name)
        if isinstance(value, str) and value.strip():
            keys.append(f"{name}:{value.strip()}")
    for name in ("row", "row_id", "source_row"):
        value = row.get("source_row") or fields.get(name)
        if isinstance(value, str) and value.strip():
            keys.append(f"row:{value.strip()}")
    return keys


def detect_task_language(row: Mapping[str, Any], *, upstream: UpstreamLanguageIndex | None = None) -> TaskLanguage:
    """Resolve one frozen task row's target language from its own evidence.

    ``row`` carries the curation export's frozen columns: ``task_json`` holds the
    normalized task, ``raw_json`` the retained source row, ``tags`` the admitted
    task's tags, and ``labels`` and ``task_id`` its identity. ``upstream``
    supplies the join a repackaged task needs when it retains no patch of its own.
    """
    task = _as_dict(row.get("task_json"), field="task_json")
    fields = _task_fields(row)
    prompt = _prompt(row)
    gold = _text_fields(fields, GOLD_PATCH_KEYS)
    tests = _text_fields(fields, TEST_PATCH_KEYS)
    references = _text_fields(fields, REFERENCE_KEYS)
    output_paths = [path for path in task.get("output_paths") or () if isinstance(path, str)]
    resources = _resources(task)
    gold.extend(
        text for path, text in resources if path.lower().endswith((".patch", ".diff")) and "test" not in path.lower()
    )
    tests.extend(
        text for path, text in resources if path.lower().endswith((".patch", ".diff")) and "test" in path.lower()
    )
    identity = _join_identity(fields, str(row.get("task_id") or ""), prompt)
    repository_task = bool(gold or tests or identity or (fields.get("repo") and _REPOSITORY_ACTION.search(prompt)))

    structured = _structured_target(fields, resources)
    if structured is not None:
        return TaskLanguage(structured, LanguageEvidence.STRUCTURED_TARGET)
    if language := _patch_language(gold):
        return TaskLanguage(language, LanguageEvidence.GOLD_PATCH)
    if language := _patch_language(tests):
        return TaskLanguage(language, LanguageEvidence.TEST_PATCH)
    if upstream is not None and (language := upstream.language(identity_keys(row))):
        return TaskLanguage(language, LanguageEvidence.UPSTREAM_JOIN)
    if repository_task and (language := _repository_language(fields)):
        return TaskLanguage(language, LanguageEvidence.REPOSITORY_METADATA)
    if language := _reference_language(references):
        return TaskLanguage(language, LanguageEvidence.REFERENCE_SOLUTION)
    if language := _output_language(task, output_paths, "" if repository_task else prompt):
        return TaskLanguage(language, LanguageEvidence.OUTPUT_CONTRACT)
    if language := _verifier_language(task, resources):
        return TaskLanguage(language, LanguageEvidence.VERIFIER_CONTRACT)
    if repository_task:
        return TaskLanguage(None, LanguageEvidence.UNRESOLVED)
    if language := _prompt_language(prompt):
        return TaskLanguage(language, LanguageEvidence.PROMPT_TARGET)
    if _is_terminal(prompt, set(row.get("tags") or task.get("tags") or ())):
        return TaskLanguage(None, LanguageEvidence.TERMINAL)
    if _has_code_intent(prompt):
        return TaskLanguage(None, LanguageEvidence.UNRESOLVED)
    return TaskLanguage(None, LanguageEvidence.NO_EVIDENCE)


def _json_value(value: Any, *, field: str) -> Any:
    """Decode a frozen row's JSON text, refusing a corrupt export rather than censusing it."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value[:MAX_PAYLOAD_BYTES])
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Frozen task field {field} is not valid JSON") from error


def _as_dict(value: Any, *, field: str = "value") -> dict[str, Any]:
    value = _json_value(value, field=field)
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, list) and all(isinstance(item, (list, tuple)) and len(item) == 2 for item in value):
        return {str(item[0]): item[1] for item in value}
    return {}


def _merged(*values: Any, field: str = "value") -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for value in values:
        merged.update(_as_dict(value, field=field))
    return merged


def _task_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """Every metadata layer a frozen row keeps, with later layers overriding."""
    task = _as_dict(row.get("task_json"), field="task_json")
    fields = _merged(row.get("raw_json"), field="raw_json")
    for key in ("metadata", "meta", "contract", "repo_metadata", "extra", "parameters", "config", "source_config"):
        fields.update(_merged(fields.get(key)))
    grader = _as_dict(task.get("grader"))
    fields.update(_merged(grader.get("parameters"), grader.get("contract")))
    fields.update(_merged(task.get("labels"), row.get("labels")))
    answer_format = _as_dict(task.get("answer_format"))
    if isinstance(answer_format.get("language"), str):
        fields.setdefault("target_language", answer_format["language"])
    return fields


def _prompt(row: Mapping[str, Any]) -> str:
    task = _as_dict(row.get("task_json"))
    raw = _as_dict(row.get("raw_json"), field="raw_json")
    for value in (raw.get("prompt"), raw.get("description"), raw.get("question"), raw.get("instruction")):
        if isinstance(value, str) and value.strip():
            return value[:MAX_PROMPT_CHARS]
    events = _as_dict(task.get("context")).get("events") or ()
    return "\n".join(
        event["content"]
        for event in events
        if isinstance(event, dict) and event.get("role") == "user" and isinstance(event.get("content"), str)
    )[:MAX_PROMPT_CHARS]


def _system_text(row: Mapping[str, Any]) -> str:
    task = _as_dict(row.get("task_json"))
    events = _as_dict(task.get("context")).get("events") or ()
    return "\n".join(
        event["content"][:12_000]
        for event in events
        if isinstance(event, dict) and event.get("role") == "system" and isinstance(event.get("content"), str)
    )


def _resources(task: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Decoded task resources as ``(path, text)`` pairs."""
    groups = _as_dict(task.get("resources"))
    decoded: list[tuple[str, str]] = []
    for scope in ("all", "oracle", "verifier", "worker"):
        for resource in groups.get(scope) or ():
            if not isinstance(resource, Mapping):
                continue
            path = str(resource.get("path") or "")
            if not path:
                continue
            text = _resource_text(resource, path)
            if text:
                decoded.append((path, text))
    return decoded


def _resource_text(resource: Mapping[str, Any], path: str) -> str:
    """Decode one inline resource, refusing a corrupt export rather than dropping its evidence."""
    encoded = _as_dict(resource.get("source")).get("content_base64")
    if not isinstance(encoded, str) or len(encoded) > MAX_PAYLOAD_BYTES:
        return ""
    try:
        return base64.b64decode(encoded, validate=True).decode("utf-8", errors="replace")
    except ValueError as error:
        raise ValueError(f"Frozen task resource {path} is not valid base64") from error


def _text_fields(fields: Mapping[str, Any], keys: Iterable[str]) -> list[str]:
    """The non-empty text values a row carries under any of ``keys``."""
    return [value for key in keys if isinstance(value := fields.get(key), str) and value.strip()]


def _patch_language(patches: Iterable[str]) -> str | None:
    """The dominant language across the files a patch set touches."""
    paths = {path.strip().strip('"') for patch in patches for path in _PATCH_PATH.findall(patch[:MAX_PAYLOAD_BYTES])}
    languages = [file_language(path) for path in paths]
    substantive = [language for language in languages if language not in {None, "Shell", "CSS", "HTML"}]
    if substantive:
        languages = substantive
    language = dominant_language(languages)
    if language == "MATLAB" and any(path.endswith(".m") for path in paths):
        objective_c = any(
            re.search(r"(?m)^[+ -]?(?:#import|@(?:implementation|interface|end)\b)", patch) for patch in patches
        )
        return "Objective-C" if objective_c else language
    return language


def _structured_target(fields: Mapping[str, Any], resources: Iterable[tuple[str, str]]) -> str | None:
    """An explicit language the task or its verifier payload declares."""
    for key in LANGUAGE_FIELD_KEYS:
        value = fields.get(key)
        if isinstance(value, str) and (language := canonical_language(value)):
            return language
    for path, text in resources:
        name = path.rsplit("/", 1)[-1].lower()
        if name not in STRUCTURED_PAYLOAD_PATHS:
            continue
        if name.endswith(".toml"):
            try:
                metadata = _as_dict(tomllib.loads(text)).get("metadata")
            except (ValueError, RecursionError):
                continue
            payload: Any = _as_dict(metadata)
        else:
            try:
                payload = json.loads(text)
            except (ValueError, RecursionError):
                continue
        for key in LANGUAGE_FIELD_KEYS:
            value = _as_dict(payload).get(key)
            if isinstance(value, str) and (language := canonical_language(value)):
                return language
    return None


def _join_identity(fields: Mapping[str, Any], task_id: str, prompt: str) -> tuple[str, str] | None:
    """The repository and pull request a repackaged task came from, when it names one."""
    repo = next(
        (
            fields[key]
            for key in ("repo", "repository", "repository_name", "repo_name")
            if isinstance(fields.get(key), str)
        ),
        None,
    )
    pr = next(
        (
            fields[key]
            for key in ("pr_number", "pull_number", "pull_request_number")
            if isinstance(fields.get(key), (str, int))
        ),
        None,
    )
    for identifier in (
        *[str(fields[key]) for key in ("instance_id", "task_id", "original_path") if fields.get(key)],
        task_id,
    ):
        match = _SWE_IDENTITY.search(identifier)
        if match:
            return (match.group(1).replace("__", "/").lower(), str(match.group(2)))
    if isinstance(repo, str) and pr is not None:
        return (repo.lower().removesuffix(".git"), str(pr))
    link = _PR_LINK.search(prompt)
    if link is not None and isinstance(repo, str) and repo.lower().removesuffix(".git") == link.group(1).lower():
        return (link.group(1).lower(), link.group(2).lower())
    return None


def _repository_language(fields: Mapping[str, Any]) -> str | None:
    """The primary language the source row records for a repository task."""
    value = next((fields[key] for key in REPOSITORY_LANGUAGE_KEYS if isinstance(fields.get(key), str)), None)
    return canonical_language(value) if isinstance(value, str) else None


def _reference_language(references: Iterable[str]) -> str | None:
    """The language of a reference solution's fenced block or signature."""
    fenced = dominant_language(
        canonical_language(name) for text in references for name in _FENCE.findall(text[:100_000])
    )
    if fenced:
        return fenced
    signatures = {
        "Python": r"(?m)^\s*(?:async )?def \w+\([^\n]*\)\s*(?:->[^:\n]+)?\s*:",
        "C": r"(?m)^\s*#include\s*<(?:stdio|stdlib|string|stdint)\.h>",
        "C++": r"(?m)^\s*(?:#include\s*<(?:bits/stdc\+\+\.h|iostream|vector)>|using namespace std[ ;])",
        "Rust": r"(?m)^\s*(?:pub\s+)?fn\s+\w+\([^\n]*\)\s*(?:->|\{)",
        "Go": r"(?m)^\s*(?:package main\b|func\s+\w+\s*\()",
        "Java": r"(?m)^\s*(?:import java\.|public (?:final )?class \w+)",
        "C#": r"(?m)^\s*using System[.;]",
        "JavaScript": r"(?m)^\s*(?:export )?(?:async )?function \w+\([^\n]*\)\s*\{",
        "TypeScript": (
            r"(?m)^\s*(?:export\s+)?(?:interface \w+\s*\{|function \w+\([^\n]*:\s*(?:string|number|boolean)\b)"
        ),
        "PHP": r"(?i)<\?php\b",
        "SQL": r"(?is)^\s*(?:select\b.+?\bfrom\b|with\s+\w+\s+as\s*\()",
        "Lean": r"(?m)^\s*(?:theorem|lemma|example)\s+[^\n]+:=\s*(?:by\b|\n)",
        "Fortran": r"(?im)^\s*implicit none\b",
        "Shell": _SHELL_PROGRAM.pattern,
    }
    matches = {
        language for text in references for language, pattern in signatures.items() if re.search(pattern, text[:30_000])
    }
    if "C++" in matches:
        matches.discard("C")
    return next(iter(matches)) if len(matches) == 1 else None


def _output_language(task: Mapping[str, Any], output_paths: Iterable[str], prompt: str) -> str | None:
    """The language an explicitly required output path or module names."""
    paths = [path for path in output_paths if path]
    if not paths:
        return None
    language = dominant_language(file_language(path) for path in paths)
    if language == "HTML" and _THREEJS.search(prompt + _system_text(task)):
        return "JavaScript"
    return language


def _verifier_language(task: Mapping[str, Any], resources: Iterable[tuple[str, str]]) -> str | None:
    """The language the grader's mode or its own test files name."""
    modes = {"pytest": "Python", "junit": "Java", "gotest": "Go", "lean": "Lean", "lean4": "Lean", "sql": "SQL"}
    grader = _as_dict(task.get("grader"))
    if language := modes.get(str(grader.get("mode") or "").lower()):
        return language
    test_paths = [path for path, _text in resources if re.search(r"(?:test|spec|harness)", path, re.I)]
    return dominant_language(file_language(path) for path in test_paths if file_language(path) != "Shell")


def _prompt_language(prompt: str) -> str | None:
    """A language the prompt names as the deliverable, never a fence or an example."""
    if not _has_code_intent(prompt):
        return None
    if match := _TARGET_LINE.search(prompt):
        if language := canonical_language(match.group(1)):
            return language
    for pattern in (_PREFIX, _REQUEST):
        if match := pattern.search(prompt):
            language = canonical_language(match.group(1))
            context = prompt[max(0, match.start() - 50) : match.end() + 80]
            ambiguous = language in {"C", "R", "Go"} and match.group(1).strip().lower() != language.lower()
            if language and not ambiguous and not _incidental(match.group(1), context):
                return language
    return None


def _incidental(name: str, context: str) -> bool:
    """Whether a language word is an unrelated noun rather than the task target."""
    lowered = name.strip().lower()
    if lowered == "scratch":
        return not re.search(r"(?i)\b(?:sprite|stage|blocks?|sb3|scratch vm|scratch programming)\b", context)
    if lowered in {"assembly", "x86 assembly", "x86-64 assembly"}:
        return not re.search(
            r"(?i)\b(?:x86|arm|risc-v|assembly code|assembly language|assemble|registers?|nasm|assembler)\b", context
        )
    return False


def _has_code_intent(prompt: str) -> bool:
    """Whether the prompt asks for code or names a code artifact at all."""
    return bool(_CODE_ACTION.search(prompt) or _CODE_VERBS.search(prompt))


def _is_terminal(prompt: str, tags: set[str]) -> bool:
    """Whether the task's contract is a command-oriented terminal interaction."""
    if _SHELL_PROGRAM.search(prompt) or _TERMINAL_ACTION.search(prompt):
        return True
    return bool(tags & {"terminal", "terminal-bench", "shell", "bash", "terminal-use"})


def population_digest(task_ids: Iterable[str]) -> str:
    """A stable digest of the population a census measured."""
    digest = hashlib.sha256()
    for task_id in sorted(task_ids):
        digest.update(task_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_language_receipt(
    rows: Iterable[tuple[LanguageRole, Mapping[str, Any]]],
    *,
    source_id: str,
    task_digest: str | None = None,
    upstream: UpstreamLanguageIndex | None = None,
    detector_version: str = DETECTOR_VERSION,
) -> LanguageFacetReceipt:
    """Census a source's frozen tasks into one receipt.

    ``task_digest`` names the frozen artifact the census read; without one the
    receipt records the digest of the task identities it measured.
    """
    measured = list(rows)
    task_ids = [str(row.get("task_id") or "") for _role, row in measured]
    roles: dict[str, LanguageFacetCounts] = {}
    for role in LanguageRole:
        counts: collections.Counter[str] = collections.Counter()
        evidence: collections.Counter[str] = collections.Counter()
        task_count = 0
        resolved = 0
        for row_role, row in measured:
            if row_role is not role:
                continue
            task_count += 1
            result = detect_task_language(row, upstream=upstream)
            evidence[result.evidence.value] += 1
            if result.language is None:
                continue
            resolved += 1
            counts[result.language] += 1
        if task_count == 0:
            continue
        roles[role.value] = LanguageFacetCounts(
            task_count=task_count,
            resolved_count=resolved,
            unresolved_count=task_count - resolved,
            language_counts=dict(sorted(counts.items())),
            evidence_counts=dict(sorted(evidence.items())),
        )
    return LanguageFacetReceipt(
        source_id=source_id,
        detector_version=detector_version,
        task_digest=task_digest or population_digest(task_ids),
        roles=roles,
    )


def code_language_facet(tag: str) -> bool:
    """Whether an authored ``language:*`` tag names a task target rather than a spoken language.

    A source may carry ``language:zh`` for the language its prompts are written in;
    that is not a code-target facet and the census never supersedes it.
    """
    if not tag.startswith("language:"):
        return False
    name = tag.removeprefix("language:")
    return name == "unknown" or canonical_language(name) is not None


def project_language_tags(authored: Iterable[str], receipt: LanguageFacetReceipt | None) -> list[str]:
    """Replace authored language facets with the receipt's computed ones.

    A declaration without a receipt keeps its authored tags: the census
    supersedes them only where it measured the population. Spoken-language tags
    and every non-language tag stay as declared.
    """
    tags = list(authored)
    if receipt is None:
        return tags
    kept = [tag for tag in tags if not code_language_facet(tag)]
    counts = receipt.language_counts
    computed = sorted(counts, key=lambda language: (-counts[language], language_tag(language)))
    return [*kept, *(language_tag(language) for language in computed)]


def serve_language_facets(declaration: Mapping[str, Any]) -> dict[str, Any]:
    """Project a served source declaration's language facets from its receipt."""
    served = dict(declaration)
    raw = served.pop("language_facets", None)
    if not raw:
        return served
    receipt = LanguageFacetReceipt.model_validate(raw)
    served["tags"] = project_language_tags(served.get("tags") or (), receipt)
    served["language_counts"] = receipt.language_counts
    served["language_facets"] = {
        "detector_version": receipt.detector_version,
        "task_digest": receipt.task_digest,
        "task_count": receipt.task_count,
        "unresolved_count": receipt.unresolved_count,
        "evidence_counts": receipt.evidence_counts,
    }
    return served
