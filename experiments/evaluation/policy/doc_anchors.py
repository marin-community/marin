# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve, hash, and format GitHub permalinks for code anchors in evaluation docs."""

import ast
import functools
import hashlib
import importlib.util
import inspect
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_REPO_URL = "https://github.com/marin-community/marin"
DEFAULT_REF = "main"
_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)
_REPO_REF_RE = re.compile(rf"({re.escape(DEFAULT_REPO_URL)}/(?:blob|tree)/)(?:main|eval-policy-[^/\s)\]>]+)(/)")


@dataclass(frozen=True)
class CodeAnchor:
    """One code reference declared in a Markdown file's frontmatter."""

    target: str
    sha256: str | None = None


@dataclass(frozen=True)
class ResolvedAnchor:
    """A resolved file or Python symbol in the repository, with its line range and content digest."""

    target: str
    path: str
    start_line: int | None
    end_line: int | None
    sha256: str


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_ast_node(tree: ast.Module, qualname: str) -> ast.AST:
    """Locate a top-level or nested symbol (function, class, or assignment) by dotted name."""
    parts = qualname.split(".")
    scope: list[ast.stmt] = tree.body
    found: ast.AST | None = None
    for index, name in enumerate(parts):
        found = None
        for stmt in scope:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name == name:
                found = stmt
                break
            if isinstance(stmt, ast.Assign):
                if any(isinstance(target, ast.Name) and target.id == name for target in stmt.targets):
                    found = stmt
                    break
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                found = stmt
                break
        if found is None:
            raise KeyError(f"symbol {qualname!r} not found (missing {name!r})")
        if index < len(parts) - 1:
            if not isinstance(found, ast.ClassDef):
                raise KeyError(f"cannot descend into non-class {name!r} in {qualname!r}")
            scope = found.body
    assert found is not None
    return found


def resolve_anchor(target: str, root: Path) -> ResolvedAnchor:
    """Resolve a ``module:symbol`` or repo-relative path to its file, line range, and SHA-256."""
    resolved_root = root.resolve()
    if ":" in target:
        module_name, qualname = target.split(":", 1)
        spec = importlib.util.find_spec(module_name)
        if spec is None or spec.origin is None:
            raise FileNotFoundError(f"module {module_name!r} not found for anchor {target!r}")
        file_path = Path(spec.origin).resolve()
        try:
            rel_path = file_path.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(f"anchor {target!r} resolves outside repo root: {file_path}") from error
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        try:
            node = _find_ast_node(tree, qualname)
        except KeyError as error:
            raise KeyError(f"{rel_path}: {error}") from error
        start_line = getattr(node, "lineno", None)
        end_line = getattr(node, "end_lineno", None)
        if start_line is None or end_line is None:
            raise ValueError(f"anchor {target!r} has no source line span")
        lines = source.splitlines()
        snippet = "\n".join(lines[start_line - 1 : end_line]).encode("utf-8")
        return ResolvedAnchor(
            target=target,
            path=rel_path,
            start_line=start_line,
            end_line=end_line,
            sha256=_sha256_bytes(snippet),
        )

    file_path = (resolved_root / target).resolve()
    try:
        rel_path = file_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(f"path anchor {target!r} escapes repo root") from error
    if not file_path.is_file():
        raise FileNotFoundError(f"file anchor not found: {target}")
    return ResolvedAnchor(
        target=target,
        path=rel_path,
        start_line=None,
        end_line=None,
        sha256=_sha256_bytes(file_path.read_bytes()),
    )


def callable_anchor(obj: object, root: Path) -> ResolvedAnchor | None:
    """Resolve a callable or callable instance inside ``root`` to a :class:`ResolvedAnchor`.

    Returns ``None`` when ``obj`` has no Python source file (for example a built-in) or when its
    defining file lies outside ``root`` (for example a third-party package in ``site-packages``).
    """
    current = obj
    while isinstance(current, functools.partial):
        current = current.func
    target = (
        current
        if inspect.isfunction(current) or inspect.isclass(current) or inspect.ismethod(current)
        else type(current)
    )
    try:
        source_file = inspect.getsourcefile(target)
    except TypeError:
        return None
    if source_file is None:
        return None
    file_path = Path(source_file).resolve()
    try:
        rel_path = file_path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    lines, start_line = inspect.getsourcelines(target)
    end_line = start_line + len(lines) - 1
    snippet = "".join(lines).rstrip("\n").encode("utf-8")
    qualname = getattr(target, "__qualname__", getattr(target, "__name__", rel_path))
    module = getattr(target, "__module__", "")
    anchor_target = f"{module}:{qualname}" if module else rel_path
    return ResolvedAnchor(
        target=anchor_target,
        path=rel_path,
        start_line=start_line,
        end_line=end_line,
        sha256=_sha256_bytes(snippet),
    )


def code_link(
    resolved: ResolvedAnchor,
    *,
    ref: str = DEFAULT_REF,
    repo_url: str = DEFAULT_REPO_URL,
    label: str | None = None,
) -> str:
    """Format a GitHub blob permalink for ``resolved`` at ``ref``."""
    base_name = Path(resolved.path).name
    if resolved.start_line is None:
        fragment = ""
        default_label = base_name
    elif resolved.end_line is None or resolved.end_line == resolved.start_line:
        fragment = f"#L{resolved.start_line}"
        default_label = f"{base_name}#L{resolved.start_line}"
    else:
        fragment = f"#L{resolved.start_line}-L{resolved.end_line}"
        default_label = f"{base_name}#L{resolved.start_line}-L{resolved.end_line}"
    text = label or default_label
    return f"[`{text}`]({repo_url}/blob/{ref}/{resolved.path}{fragment})"


def symbol_link(target: str, root: Path, ref: str, *, label: str | None = None) -> str:
    """Resolve ``target`` inside ``root`` and format its GitHub permalink at ``ref``."""
    return code_link(resolve_anchor(target, root), ref=ref, label=label)


def split_frontmatter(text: str) -> tuple[str, dict[str, Any], str]:
    """Split optional YAML frontmatter into ``(raw_frontmatter, parsed_mapping, body)``."""
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return "", {}, text
    loaded = yaml.safe_load(match.group(1))
    data = loaded if isinstance(loaded, dict) else {}
    return match.group(0), data, text[match.end() :]


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from the Markdown body."""
    _, data, body = split_frontmatter(text)
    return data, body


def rewrite_repo_blob_ref(body: str, ref: str) -> str:
    """Rewrite Marin ``blob/`` and ``tree/`` links on ``main`` or ``eval-policy-*`` outside fences to ``ref``."""
    lines: list[str] = []
    in_fence = False
    for line in body.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            lines.append(line)
            continue
        lines.append(line if in_fence else _REPO_REF_RE.sub(rf"\g<1>{ref}\g<2>", line))
    return "".join(lines)


def render_frontmatter(data: Mapping[str, Any]) -> str:
    """Serialize frontmatter mapping back to a leading ``---`` YAML block."""
    if not data:
        return ""
    dumped = yaml.safe_dump(dict(data), sort_keys=False, width=120)
    return f"---\n{dumped}---\n"


def parse_anchors(frontmatter: Mapping[str, Any]) -> tuple[CodeAnchor, ...]:
    """Parse ``code_anchors`` entries from a document's frontmatter mapping."""
    raw = frontmatter.get("code_anchors") or ()
    anchors: list[CodeAnchor] = []
    for entry in raw:
        if isinstance(entry, str):
            anchors.append(CodeAnchor(target=entry))
        elif isinstance(entry, Mapping):
            anchors.append(CodeAnchor(target=str(entry["target"]), sha256=entry.get("sha256")))
        else:
            raise ValueError(f"unsupported code_anchors entry: {entry!r}")
    return tuple(anchors)


def serialize_anchor(anchor: CodeAnchor) -> dict[str, str]:
    """Serialize one :class:`CodeAnchor` to its frontmatter YAML mapping."""
    entry = {"target": anchor.target}
    if anchor.sha256 is not None:
        entry["sha256"] = anchor.sha256
    return entry
