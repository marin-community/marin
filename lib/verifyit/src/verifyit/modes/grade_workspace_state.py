# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate private assertions against a stopped worker's files and directories."""

import json
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from verifyit.file_ops.read import read_regular_bytes
from verifyit.grade import InvalidTask, Reward, scored
from verifyit.json_comparison import NumericTypePolicy, json_values_equal
from verifyit.json_objects import unique_object
from verifyit.modes.run import workdir
from verifyit.spec import WorkspaceStateSpec


@dataclass(frozen=True)
class Assertion:
    path: PurePosixPath
    kind: Literal["file", "directory", "absent"]
    mode: int | None
    contents: bytes | None
    compare_json: bool
    entries: frozenset[str] | None


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("workspace assertion paths must be relative and confined to their root")
    return path


def inside(root: Path, path: PurePosixPath) -> Path:
    candidate = root
    for part in path.parts:
        candidate /= part
        if candidate.is_symlink():
            raise ValueError("workspace assertions do not follow symbolic links")
    return candidate


def parse_json(raw: bytes):
    value = json.loads(raw, object_pairs_hook=unique_object)
    json.dumps(value, allow_nan=False)
    return value


def read_assertions(manifest: str, read: Callable[[PurePosixPath], bytes]) -> tuple[Assertion, ...]:
    """Read and validate the private manifest and its references."""
    try:
        rows = parse_json(read(relative_path(manifest)))
        if not isinstance(rows, list) or not rows:
            raise ValueError("workspace manifest needs a nonempty list")
        checks = []
        for row in rows:
            if not isinstance(row, dict) or row.keys() - {"path", "kind", "mode", "reference", "format", "entries"}:
                raise ValueError("unknown workspace assertion fields")
            path, kind = relative_path(row["path"]), row["kind"]
            if kind not in {"file", "directory", "absent"}:
                raise ValueError("unknown workspace entry kind")
            mode = row.get("mode")
            if mode is not None and (kind == "absent" or type(mode) is not int or not 0 <= mode <= 0o7777):
                raise ValueError("workspace permissions must be an integer mode")
            format_name = row.get("format", "bytes")
            if format_name not in {"bytes", "json"} or (
                (format_name == "json" or "reference" in row) and (kind != "file" or "reference" not in row)
            ):
                raise ValueError("content comparison requires a file reference")
            contents = read(relative_path(row["reference"])) if "reference" in row else None
            if contents is not None and format_name == "json":
                parse_json(contents)
            names = row.get("entries")
            entries = None
            if names is not None:
                if (
                    kind != "directory"
                    or not isinstance(names, list)
                    or any(not isinstance(name, str) or name in {"", ".", ".."} or "/" in name for name in names)
                ):
                    raise ValueError("directory entries must be names without path separators")
                entries = frozenset(names)
                if len(entries) != len(names):
                    raise ValueError("directory entries must be distinct")
            checks.append(Assertion(path, kind, mode, contents, format_name == "json", entries))
        if len({item.path for item in checks}) != len(checks):
            raise ValueError("paths must occur once in a workspace manifest")
        return tuple(checks)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as error:
        raise InvalidTask(f"invalid workspace manifest: {error}") from error


def assertions(tests_dir: Path, manifest: str) -> tuple[Assertion, ...]:
    return read_assertions(manifest, lambda path: read_regular_bytes(inside(tests_dir, path)))


def matches(root: Path, check: Assertion) -> bool:
    try:
        path = inside(root, check.path)
        info = path.lstat()
        expected_type = {"file": stat.S_IFREG, "directory": stat.S_IFDIR}.get(check.kind)
        if stat.S_IFMT(info.st_mode) != expected_type:
            return False
        if check.mode is not None and stat.S_IMODE(info.st_mode) != check.mode:
            return False
        if check.entries is not None and {entry.name for entry in path.iterdir()} != check.entries:
            return False
        if check.contents is None:
            return True
        payload = read_regular_bytes(path)
        if check.compare_json:
            return json_values_equal(
                parse_json(check.contents), parse_json(payload), numeric_types=NumericTypePolicy.STRICT
            )
        return payload == check.contents
    except FileNotFoundError:
        return check.kind == "absent"
    except (NotADirectoryError, PermissionError, ValueError, RecursionError):
        return False


def grade(spec: WorkspaceStateSpec, tests_dir: Path, workspace: Path) -> Reward:
    checks = assertions(tests_dir, spec.manifest)
    root = workdir(spec, workspace)
    verdicts = {str(check.path): matches(root, check) for check in checks}
    results = [{"name": path, "passed": met, "weight": 1} for path, met in verdicts.items()]
    passed = sum(verdicts.values())
    return scored(float(passed == len(checks)), passed=passed, total=len(checks), checks=results)
