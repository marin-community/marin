# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``xlangai/CUA-Gym`` desktop task declaration and upstream converter.

The pinned public release is a parquet metadata table plus one compressed archive of native
task bundles (``task.json``, ``reward.py`` and one setup file). This converter lowers the
office application families (LibreOffice Calc/Writer/Impress and PDF) onto the shared
``cua-desktop-office`` image: the image starts the canonical ``:0`` Xvfb/openbox/dbus session,
each task stages its native setup under ``/setup_files``, and the native Python reward runs on
the agent machine through a small wrapper that normalizes ``verify_task`` and standalone
``REWARD:`` entrypoints. Other app families (VS Code, GIMP, VLC, multi-apps, mock web) are
outside this converter's office scope.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shlex
import sys
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any

import zstandard
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from huggingface_hub import hf_hub_download
from pyarrow import parquet as pq
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FunctionDefinition,
    PlainText,
    ProviderRequirement,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.images.cua_desktop.recipes import CUA_ENV
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "CUA-Gym"
REPO = "xlangai/CUA-Gym"
REVISION = "3c021d06e2b01bbb6ad28cfddec41d856e4a78c5"
TASKS_PARQUET = "data/tasks.parquet"
ARCHIVE_PATH = "artifacts/cua_gym_tasks_v1.tar.zst"
ARCHIVE_SHA256 = "2198e335a8670297cad10405e58b06f3ee7acd8cceaf2d572a5c005e3736f79e"
README_SHA256 = "962cd9162bea83f7adfedb3da50129bcf4203ae65176bdf53f0af6788b9603ef"
SOURCE_ID = source_identifier(SourceOrigin.XLANGAI, DATASET, None, None)
VERSION = "2027.01.02.1"
IMPORTER_REVISION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T15:20:00+00:00"

# Digest of the private cua-desktop-office image built from the shared office recipe.
CUA_DESKTOP_OFFICE_IMAGE = (
    "cr.hf.co/open-athena/cua-desktop-office@sha256:91db0058ffa5f288cf49eb843699b8be6d7d462cf24b30903ac14a4e59625eb3"
)

OFFICE_APP_TYPES = ("libreoffice_calc", "libreoffice_writer", "libreoffice_impress", "pdf")
APP_SUFFIXES: dict[str, tuple[str, ...]] = {
    "libreoffice_calc": (".xlsx", ".xls", ".ods", ".csv"),
    "libreoffice_writer": (".docx", ".doc", ".odt", ".pdf"),
    "libreoffice_impress": (".pptx", ".ppt", ".odp", ".pdf"),
    "pdf": (".pdf", ".txt", ".png", ".jpg", ".jpeg"),
}
DOCUMENT_SUFFIXES = frozenset(
    {".xlsx", ".xls", ".ods", ".csv", ".docx", ".doc", ".odt", ".pptx", ".ppt", ".odp", ".pdf"}
)
ALLOWED_PYTHON_MODULES = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "openpyxl",
        "pyautogui",
        "lxml",
        "docx",
        "pptx",
        "odf",
        "fpdf",
        "fitz",
        "pymupdf",
        "PIL",
        "numpy",
        "pandas",
        "pikepdf",
        "mutagen",
        "msoffcrypto",
        "pyexcel_ods3",
        "pyexcel_ods",
        "PyPDF2",
        "pypdf",
        "yaml",
        "skimage",
        "requests",
        "ezodf",
        "reportlab",
        "pip",
    }
)
UNAVAILABLE_EXECUTABLES = frozenset(
    {
        "apt",
        "apt-get",
        "cargo",
        "chromium-browser",
        "code",
        "curl",
        "docker",
        "ffmpeg",
        "ffprobe",
        "gedit",
        "gimp",
        "gnome-terminal",
        "java",
        "javac",
        "nautilus",
        "node",
        "npm",
        "okular",
        "pip",
        "pip3",
        "rustc",
        "sfc",
        "sudo",
        "systemctl",
        "terraform",
        "vlc",
        "wget",
        "xclip",
        "xsel",
    }
)
COMMAND_TOKEN_RE = re.compile(r"""^\s*(?:"([^"]+)"|'([^']+)'|([^\s]+))""")
COMMAND_SEPARATOR_RE = re.compile(r"(?:^|[;&|]\n?|\n)\s*([A-Za-z0-9_.-]+)\b")
PATH_RE = re.compile(
    r"""["']((?:/home/user/|/tmp/|~/|Documents/|Desktop/|Downloads/)[^"'\n]+?"""
    r"""\.(?:xlsx|xls|ods|csv|docx|doc|odt|pptx|ppt|odp|pdf))["']""",
    re.IGNORECASE,
)
SETUP_ROOT = "setup_files"
DESKTOP_INTERFACE = "desktop-v1"


def _reject(kind: ImportFailureKind, reason: str, detail: str) -> ImportRejection:
    return ImportRejection(kind=kind, reason=reason, detail=detail)


DESKTOP_TOOLS = (
    FunctionDefinition(
        name="screenshot",
        description="View the isolated 1024 by 768 desktop.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    FunctionDefinition(
        name="click",
        description="Click an absolute screenshot pixel.",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1023},
                "y": {"type": "integer", "minimum": 0, "maximum": 767},
            },
            "required": ["x", "y"],
            "additionalProperties": False,
        },
    ),
    FunctionDefinition(
        name="key",
        description="Press one key or key combination, for example ctrl+s.",
        parameters={
            "type": "object",
            "properties": {"keys": {"type": "string", "pattern": r"^[A-Za-z0-9_+]{1,48}$"}},
            "required": ["keys"],
            "additionalProperties": False,
        },
    ),
    FunctionDefinition(
        name="type_text",
        description="Type literal text into the focused desktop control.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 4096}},
            "required": ["text"],
            "additionalProperties": False,
        },
    ),
)

ENVIRONMENT_VARIABLES = dict(CUA_ENV)

CUA_GRADE_SCRIPT = r"""
import ast
import contextlib
import io
import json
import math
import os
import re
import runpy
import sys
import traceback
from pathlib import Path

META_PATH = Path("/tests/meta.json")
ARTIFACTS_PATH = Path("/tmp/cua-artifacts.json")
READY_PATH = Path("/tmp/cua-ready.json")
REWARD_PATH = Path("/tests/reward.py")
REWARD_RE = re.compile(r"REWARD:\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _number(value):
    if isinstance(value, dict):
        for key in ("score", "reward", "value"):
            if key in value:
                return _number(value[key])
        return None
    if isinstance(value, tuple | list):
        for item in value:
            number = _number(item)
            if number is not None:
                return number
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _pick_path(meta):
    if meta.get("arg_kind") == "dir":
        return "/home/user"
    artifacts = _load_json(ARTIFACTS_PATH, {})
    open_path = artifacts.get("open_path")
    hints = [path for path in (artifacts.get("static_hints") or []) if isinstance(path, str)]
    candidates = artifacts.get("candidates") or []
    preferred = list(meta.get("preferred_suffixes") or [])
    order = {suffix.lower(): index for index, suffix in enumerate(preferred)}

    def exists(path):
        return bool(path) and Path(path).exists()

    if exists(open_path):
        return open_path
    existing_hints = [path for path in hints if exists(path)]
    if len(existing_hints) == 1:
        return existing_hints[0]
    hint_set = {path for path in hints if exists(path)}
    if hint_set:
        hinted = [item for item in candidates if item.get("path") in hint_set]
        if hinted:
            candidates = hinted
    if not candidates:
        if existing_hints:
            return existing_hints[0]
        return open_path
    candidates = sorted(
        candidates,
        key=lambda item: (
            0 if item.get("path", "").startswith("/home/user/") else 1,
            order.get(str(item.get("suffix", "")).lower(), len(order) + 1),
            -int(item.get("mtime_ns") or 0),
            str(item.get("path", "")),
        ),
    )
    return str(candidates[0]["path"])


def _workspace_snapshot(meta):
    suffixes = {
        str(suffix).lower()
        for suffix in [*(meta.get("all_suffixes") or []), *(meta.get("preferred_suffixes") or [])]
    }
    files = {}
    for root in ("/home/user", "/tmp"):
        if not os.path.isdir(root):
            continue
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in {".cache", ".config", "__pycache__"}]
            for name in filenames:
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    continue
                text = str(path)
                if text.startswith("/tmp/cua-") or name.endswith(".log") or name.startswith(".~lock"):
                    continue
                if path.suffix.lower() not in suffixes:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                files[text] = [stat.st_mtime_ns, stat.st_size]
    return files


def _coerce_reply(value):
    number = _number(value)
    if number is None:
        raise ValueError(f"reward returned a non-numeric value: {value!r}")
    return number


def _parse_reward_text(text):
    matches = REWARD_RE.findall(text or "")
    if matches:
        return float(matches[-1])
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            value = float(line)
        except ValueError:
            continue
        if math.isfinite(value):
            return value
    raise ValueError("reward produced no numeric REWARD")


def _run_reward(meta, buffer):
    mode = meta.get("mode")
    if mode == "verify_task":
        namespace = runpy.run_path(str(REWARD_PATH), run_name="cua_native_reward")
        function = namespace.get("verify_task")
        if not callable(function):
            raise ValueError("reward.py has no callable verify_task")
        argument = meta.get("arg_name")
        if argument:
            path = _pick_path(meta)
            if not path:
                if meta.get("arg_optional"):
                    argument = None
                else:
                    raise ValueError(f"no artifact path found for verify_task({argument})")
        else:
            argument = None
        with contextlib.redirect_stdout(buffer):
            value = function(path) if argument else function()
        number = _number(value)
        if number is None:
            number = _parse_reward_text(buffer.getvalue())
        return number
    if mode == "main":
        try:
            with contextlib.redirect_stdout(buffer):
                runpy.run_path(str(REWARD_PATH), run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
        return _parse_reward_text(buffer.getvalue())
    raise ValueError(f"unknown reward mode {mode!r}")


def main():
    meta = _load_json(META_PATH, {})
    if not REWARD_PATH.is_file():
        print("reward.py is missing from /tests", file=sys.stderr)
        return 1
    buffer = io.StringIO()
    saved_stdout = os.dup(1)
    ready = _load_json(READY_PATH, None)
    unchanged = isinstance(ready, dict) and _workspace_snapshot(meta) == ready
    try:
        with open(os.devnull, "wb") as devnull:
            os.dup2(devnull.fileno(), 1)
            try:
                score = 0.0 if unchanged else _run_reward(meta, buffer)
            finally:
                sys.stdout.flush()
                os.dup2(saved_stdout, 1)
        os.write(saved_stdout, (f"{float(score)}\n").encode("ascii"))
        print(
            f"cua_grade score={score} mode={meta.get('mode')} unchanged={unchanged}",
            file=sys.stderr,
        )
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        print("cua_grade failed", file=sys.stderr)
        return 1
    finally:
        os.close(saved_stdout)


if __name__ == "__main__":
    raise SystemExit(main())
"""

SETUP_SNAPSHOT_SCRIPT = r"""
import json
import os
from pathlib import Path


def snapshot():
    files = {}
    for root in ("/home/user", "/tmp"):
        if not os.path.isdir(root):
            continue
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in {".cache", ".config", "__pycache__"}]
            for name in filenames:
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    continue
                if str(path).startswith("/tmp/cua-") or name.endswith(".log"):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                files[str(path)] = {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    Path("/tmp/cua-before.json").write_text(json.dumps(files), encoding="utf-8")


snapshot()
"""

SETUP_CAPTURE_SCRIPT = r"""
import json
import os
from pathlib import Path

SETTINGS = __SETTINGS__


def main():
    try:
        before = json.loads(Path("/tmp/cua-before.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        before = {}
    suffixes = {suffix.lower() for suffix in SETTINGS["all_suffixes"]}
    candidates = []
    seen = set()
    for root in ("/home/user", "/tmp"):
        if not os.path.isdir(root):
            continue
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in {".cache", ".config", "__pycache__"}]
            for name in filenames:
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    continue
                text = str(path)
                if text in seen or text.startswith("/tmp/cua-") or name.endswith(".log"):
                    continue
                if path.suffix.lower() not in suffixes:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                previous = before.get(text)
                changed = (
                    previous is None
                    or previous.get("mtime_ns") != stat.st_mtime_ns
                    or previous.get("size") != stat.st_size
                )
                if changed:
                    seen.add(text)
                    candidates.append(
                        {
                            "path": text,
                            "suffix": path.suffix.lower(),
                            "mtime_ns": stat.st_mtime_ns,
                            "size": stat.st_size,
                        }
                    )
    payload = {
        "app_type": SETTINGS["app_type"],
        "preferred_suffixes": SETTINGS["preferred_suffixes"],
        "static_hints": SETTINGS["static_hints"],
        "open_path": SETTINGS["open_path"],
        "candidates": candidates,
    }
    Path("/tmp/cua-artifacts.json").write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    ready_suffixes = {suffix.lower() for suffix in SETTINGS["all_suffixes"]} | {
        suffix.lower() for suffix in SETTINGS["preferred_suffixes"]
    }
    ready = {}
    for root in ("/home/user", "/tmp"):
        if not os.path.isdir(root):
            continue
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in {".cache", ".config", "__pycache__"}]
            for name in filenames:
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    continue
                text = str(path)
                if text.startswith("/tmp/cua-") or name.endswith(".log") or name.startswith(".~lock"):
                    continue
                if path.suffix.lower() not in ready_suffixes:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                ready[text] = [stat.st_mtime_ns, stat.st_size]
    Path("/tmp/cua-ready.json").write_text(json.dumps(ready, sort_keys=True), encoding="utf-8")


main()
"""


def _ast_string(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            value.value for value in node.values if isinstance(value, ast.Constant) and isinstance(value.value, str)
        )
    return None


def _first_command_token(text: str) -> str | None:
    match = COMMAND_TOKEN_RE.match(text)
    if match is None:
        return None
    return next(group for group in match.groups() if group is not None)


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _unavailable_in_tree(tree: ast.AST) -> set[str]:
    unavailable: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for argument in node.args:
                if isinstance(argument, ast.List | ast.Tuple) and argument.elts:
                    token = _ast_string(argument.elts[0])
                    if token in UNAVAILABLE_EXECUTABLES:
                        unavailable.add(token)
                value = _ast_string(argument)
                if value is not None and "\n" not in value.strip():
                    token = _first_command_token(value)
                    if token in UNAVAILABLE_EXECUTABLES:
                        unavailable.add(token)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for match in COMMAND_SEPARATOR_RE.finditer(node.value):
                token = match.group(1)
                if token in UNAVAILABLE_EXECUTABLES:
                    unavailable.add(token)
    return unavailable


def _unavailable_in_command(command: str) -> set[str]:
    unavailable: set[str] = set()
    token = _first_command_token(command)
    if token in UNAVAILABLE_EXECUTABLES:
        unavailable.add(token)
    for match in COMMAND_SEPARATOR_RE.finditer(command):
        if match.group(1) in UNAVAILABLE_EXECUTABLES:
            unavailable.add(match.group(1))
    return unavailable


def _blocking_interactions(tree: ast.AST) -> set[str]:
    blocking: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            name = (
                function.id
                if isinstance(function, ast.Name)
                else (function.attr if isinstance(function, ast.Attribute) else None)
            )
            if name in {"input", "mainloop", "serve_forever"}:
                blocking.add(name)
        elif isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True:
            if not any(isinstance(child, ast.Break) for child in ast.walk(node)):
                blocking.add("while_true")
    return blocking


def _static_document_paths(text: str) -> list[str]:
    paths = set()
    for match in PATH_RE.finditer(text):
        path = match.group(1)
        if path.startswith("~/"):
            path = "/home/user/" + path[2:]
        elif not path.startswith("/"):
            path = "/home/user/" + path
        paths.add(path)
    return sorted(paths)


@dataclass(frozen=True)
class RewardMetadata:
    mode: str
    arg_name: str | None
    arg_kind: str | None
    arg_optional: bool


def _reward_metadata(reward_text: str) -> RewardMetadata | ImportRejection:
    try:
        tree = ast.parse(reward_text)
    except SyntaxError as error:
        return _reject(
            kind=ImportFailureKind.SOURCE_DEFECT,
            reason="invalid_reward_script",
            detail=f"reward.py syntax error: {error}",
        )
    missing = sorted(root for root in _imported_roots(tree) if root not in ALLOWED_PYTHON_MODULES)
    if missing:
        return _reject(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="unsupported_reward_dependencies",
            detail=f"reward.py imports modules not installed in the office image: {', '.join(missing)}",
        )
    verify = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "verify_task"),
        None,
    )
    if verify is None:
        return RewardMetadata(mode="main", arg_name=None, arg_kind=None, arg_optional=False)
    args = (*verify.args.posonlyargs, *verify.args.args)
    default_count = len(verify.args.defaults)
    required_args = args[: len(args) - default_count]
    optional_args = args[len(args) - default_count :]
    required = [arg.arg for arg in required_args] + [
        arg.arg for arg, default in zip(verify.args.kwonlyargs, verify.args.kw_defaults, strict=True) if default is None
    ]

    def kind_for(name: str) -> str | None:
        lowered = name.lower()
        if lowered in {"directory", "base_dir", "project_dir", "desktop_dir"}:
            return "dir"
        if lowered in {"fp", "file", "path"} or lowered.endswith(("_path", "_file", "_pptx", "_docx", "_pdf")):
            return "file"
        return None

    if len(required) == 0:
        optional_name = optional_args[0].arg if len(optional_args) == 1 else None
        optional_kind = kind_for(optional_name) if optional_name else None
        return RewardMetadata(
            mode="verify_task",
            arg_name=optional_name if optional_kind else None,
            arg_kind=optional_kind,
            arg_optional=bool(optional_kind),
        )
    if len(required) == 1:
        arg_kind = kind_for(required[0])
        if arg_kind is None:
            return _reject(
                kind=ImportFailureKind.UNSUPPORTED,
                reason="unsupported_reward_signature",
                detail=f"verify_task requires unsupported argument {required[0]!r}",
            )
        return RewardMetadata(mode="verify_task", arg_name=required[0], arg_kind=arg_kind, arg_optional=False)
    return _reject(
        kind=ImportFailureKind.UNSUPPORTED,
        reason="unsupported_reward_signature",
        detail=f"verify_task requires multiple arguments: {required}",
    )


def _shell_command(command: Any) -> tuple[str | None, str | None]:
    if isinstance(command, str):
        return f"bash -lc {shlex.quote(command)}", None
    if isinstance(command, list) and all(isinstance(part, str) for part in command) and command:
        return shlex.join(command), None
    return None, f"unsupported command shape {type(command).__name__}"


def _setup_script(
    *,
    app_type: str,
    config: list[dict[str, Any]],
    staged_guest: str,
    open_path: str | None,
    static_hints: list[str],
) -> str | ImportRejection:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *[f"export {key}={shlex.quote(str(value))}" for key, value in sorted(ENVIRONMENT_VARIABLES.items())],
        "mkdir -p /home/user /tmp",
        "python3 - <<'CUA_SETUP_SNAPSHOT'",
        SETUP_SNAPSHOT_SCRIPT.strip(),
        "CUA_SETUP_SNAPSHOT",
    ]
    for step in config:
        step_type = step.get("type")
        parameters = step.get("parameters") or {}
        if step_type == "download":
            files = parameters.get("files") or []
            if not files:
                return _reject(ImportFailureKind.UNSUPPORTED, "unsupported_setup_step", "empty download step")
            if len(files) != 1:
                return _reject(
                    ImportFailureKind.UNSUPPORTED,
                    "unsupported_setup_layout",
                    f"download step has {len(files)} files, expected 1",
                )
            target = str(files[0].get("path") or "")
            target_path_obj = PurePosixPath(target)
            if not target or not target_path_obj.is_absolute() or ".." in target_path_obj.parts:
                return _reject(
                    ImportFailureKind.UNSUPPORTED, "unsupported_setup_layout", f"unsafe download path {target!r}"
                )
            lines.append(
                f"mkdir -p {shlex.quote(str(target_path_obj.parent))} && cp {shlex.quote(staged_guest)} "
                f"{shlex.quote(target)} && chmod 0644 {shlex.quote(target)}"
            )
            if target.endswith(".sh"):
                lines.append(f"chmod 0755 {shlex.quote(target)}")
        elif step_type == "execute":
            shell_line, error = _shell_command(parameters.get("command"))
            if error is not None:
                return _reject(ImportFailureKind.UNSUPPORTED, "unsupported_setup_step", error)
            lines.append(shell_line)
        elif step_type == "open":
            path = parameters.get("path")
            if not isinstance(path, str) or not path:
                return _reject(ImportFailureKind.UNSUPPORTED, "unsupported_setup_step", "open without path")
            lines.append(f"cua-launch --name open --wait 1 open {shlex.quote(path)}")
        elif step_type == "launch":
            joined, error = _shell_command(parameters.get("command"))
            if error is not None:
                return _reject(ImportFailureKind.UNSUPPORTED, "unsupported_setup_step", "malformed launch")
            lines.append(f"cua-launch --name launch --wait 1 launch {joined}")
        elif step_type == "sleep":
            try:
                seconds = max(0.0, min(float(parameters.get("seconds", 0)), 30.0))
            except (TypeError, ValueError):
                return _reject(ImportFailureKind.UNSUPPORTED, "unsupported_setup_step", "malformed sleep")
            lines.append(f"sleep {seconds:g}")
        else:
            return _reject(
                ImportFailureKind.UNSUPPORTED, "unsupported_setup_step", f"unsupported setup step {step_type!r}"
            )
    settings = {
        "app_type": app_type,
        "preferred_suffixes": list(APP_SUFFIXES[app_type]),
        "all_suffixes": sorted(DOCUMENT_SUFFIXES),
        "static_hints": static_hints,
        "open_path": open_path,
    }
    lines.extend(
        [
            "python3 - <<'CUA_SETUP_CAPTURE'",
            SETUP_CAPTURE_SCRIPT.replace("__SETTINGS__", repr(settings)).strip(),
            "CUA_SETUP_CAPTURE",
        ]
    )
    return "\n".join(lines) + "\n"


def convert_row_with_files(row: RawRow, archive_files: Mapping[str, Mapping[str, bytes]]) -> TaskSpec | ImportRejection:
    """Convert one CUA-Gym metadata row whose task bundle members are in ``archive_files``."""
    data = dict(row.data)
    row_id = str(data.get("id") or row.id)
    app_type = str(data.get("app_type") or "")
    if app_type not in OFFICE_APP_TYPES:
        return _reject(
            ImportFailureKind.UNSUPPORTED,
            "app_family_outside_office_scope",
            f"app_type {app_type!r} is outside the office families ({', '.join(OFFICE_APP_TYPES)})",
        )
    if data.get("archive_path") != ARCHIVE_PATH or data.get("archive_member") != row_id:
        return _reject(
            ImportFailureKind.SOURCE_DEFECT,
            "incomplete_task_bundle",
            f"row {row_id} points outside the pinned task archive",
        )
    task_member = str(data.get("task_json_member") or "")
    reward_member = str(data.get("reward_member") or "")
    setup_members = list(data.get("setup_file_members") or [])
    if not task_member or not reward_member or len(setup_members) != 1:
        return _reject(
            ImportFailureKind.SOURCE_DEFECT,
            "incomplete_task_bundle",
            f"row {row_id} has incomplete task/reward/setup members",
        )
    files = archive_files.get(row_id, {})
    prefix = f"{row_id}/"

    def member_bytes(member: str) -> bytes | None:
        if not member.startswith(prefix):
            return None
        return files.get(member.removeprefix(prefix))

    task_bytes = member_bytes(task_member)
    reward_bytes = member_bytes(reward_member)
    setup_member = str(setup_members[0])
    setup_bytes = member_bytes(setup_member)
    if task_bytes is None or reward_bytes is None or setup_bytes is None:
        return _reject(
            ImportFailureKind.SOURCE_DEFECT,
            "missing_archive_member",
            f"row {row_id} is missing task.json, reward.py or its setup file",
        )
    try:
        task_document = json.loads(task_bytes)
    except json.JSONDecodeError as error:
        return _reject(
            ImportFailureKind.SOURCE_DEFECT, "invalid_task_json", f"row {row_id} task.json is invalid: {error}"
        )
    instruction = str(task_document.get("instruction") or data.get("instruction") or "").strip()
    if not instruction:
        return _reject(ImportFailureKind.SOURCE_DEFECT, "empty_instruction", f"row {row_id} has no instruction")
    config = task_document.get("config")
    if not isinstance(config, list) or not config:
        return _reject(ImportFailureKind.SOURCE_DEFECT, "invalid_task_json", f"row {row_id} has no config steps")
    for step in config:
        if not isinstance(step, dict) or "type" not in step:
            return _reject(
                ImportFailureKind.SOURCE_DEFECT, "invalid_task_json", f"row {row_id} has a malformed setup step"
            )
    download_steps = [step for step in config if step.get("type") == "download"]
    if len(download_steps) != 1:
        return _reject(
            ImportFailureKind.UNSUPPORTED, "unsupported_setup_layout", f"row {row_id} has no single download step"
        )
    download_files = (download_steps[0].get("parameters") or {}).get("files") or []
    if not isinstance(download_files, list) or len(download_files) != 1 or not isinstance(download_files[0], dict):
        return _reject(
            ImportFailureKind.UNSUPPORTED, "unsupported_setup_layout", f"row {row_id} download files malformed"
        )
    download_url = str(download_files[0].get("url") or "")
    if download_url.startswith(("http://", "https://")) or "{" in download_url:
        return _reject(ImportFailureKind.UNSUPPORTED, "network_setup", f"row {row_id} downloads from {download_url!r}")

    open_paths = []
    for step in config:
        step_type = step.get("type")
        parameters = step.get("parameters") or {}
        if step_type == "open" and isinstance(parameters.get("path"), str):
            open_paths.append(parameters["path"])
        if step_type in ("execute", "launch"):
            command = parameters.get("command")
            if isinstance(command, str):
                bad = _unavailable_in_command(command)
                if bad:
                    return _reject(
                        ImportFailureKind.UNSUPPORTED,
                        "unsupported_setup_binary",
                        f"row {row_id} command references unavailable executables: {', '.join(sorted(bad))}",
                    )
            elif isinstance(command, list) and command and isinstance(command[0], str):
                bad = _unavailable_in_command(" ".join(str(part) for part in command))
                if bad:
                    return _reject(
                        ImportFailureKind.UNSUPPORTED,
                        "unsupported_setup_binary",
                        f"row {row_id} command references unavailable executables: {', '.join(sorted(bad))}",
                    )

    setup_suffix = Path(setup_member).suffix.lower()
    setup_text = ""
    if setup_suffix == ".py":
        setup_text = setup_bytes.decode("utf-8", errors="replace")
        try:
            setup_tree = ast.parse(setup_text)
        except SyntaxError as error:
            return _reject(
                ImportFailureKind.SOURCE_DEFECT, "invalid_setup_script", f"row {row_id} setup syntax error: {error}"
            )
        missing = sorted(root for root in _imported_roots(setup_tree) if root not in ALLOWED_PYTHON_MODULES)
        if missing:
            return _reject(
                ImportFailureKind.UNSUPPORTED,
                "unsupported_setup_dependencies",
                f"row {row_id} setup imports modules not installed in the office image: {', '.join(missing)}",
            )
        unavailable = sorted(_unavailable_in_tree(setup_tree))
        if unavailable:
            return _reject(
                ImportFailureKind.UNSUPPORTED,
                "unsupported_setup_binary",
                f"row {row_id} setup references unavailable executables: {', '.join(unavailable)}",
            )
        blocking = sorted(_blocking_interactions(setup_tree))
        if blocking:
            return _reject(
                ImportFailureKind.UNSUPPORTED,
                "unsupported_setup_interaction",
                f"row {row_id} setup blocks on interactive work: {', '.join(blocking)}",
            )
    elif setup_suffix == ".sh":
        setup_text = setup_bytes.decode("utf-8", errors="replace")
        unavailable = sorted(_unavailable_in_command(setup_text))
        if unavailable:
            return _reject(
                ImportFailureKind.UNSUPPORTED,
                "unsupported_setup_binary",
                f"row {row_id} setup references unavailable executables: {', '.join(unavailable)}",
            )
    elif setup_suffix not in {".xlsx", ".docx", ".pptx"}:
        return _reject(
            ImportFailureKind.UNSUPPORTED, "unsupported_setup_layout", f"row {row_id} has unsupported setup suffix"
        )

    reward_text = reward_bytes.decode("utf-8", errors="replace")
    reward_meta = _reward_metadata(reward_text)
    if isinstance(reward_meta, ImportRejection):
        return reward_meta

    static_hints = _static_document_paths(setup_text)[:5]
    open_path = open_paths[0] if len(open_paths) == 1 else None
    if open_path is not None:
        open_path_obj = PurePosixPath(open_path)
        if not open_path_obj.is_absolute() or ".." in open_path_obj.parts:
            open_path = None

    staged_dir = f"{SETUP_ROOT}/{row_id}"
    staged_file_relative = f"{staged_dir}/{Path(setup_member).name}"
    setup_command = f"bash /{staged_dir}/setup.sh"
    setup_script = _setup_script(
        app_type=app_type,
        config=config,
        staged_guest=f"/{staged_file_relative}",
        open_path=open_path,
        static_hints=static_hints,
    )
    if isinstance(setup_script, ImportRejection):
        return setup_script

    environment = EnvironmentRequirements(
        docker_image=CUA_DESKTOP_OFFICE_IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/home/user",
        network=NetworkPolicy.DENY,
        cpus=2,
        memory_mb=4096,
        storage_mb=10240,
        environment_variables=dict(ENVIRONMENT_VARIABLES),
        setup_commands=("/usr/local/bin/cua-desktop-session start", setup_command),
        tool_providers={
            "desktop": ProviderRequirement(
                action_interface=DESKTOP_INTERFACE,
                initial_state={"display": ":0", "width": 1024, "height": 768},
            )
        },
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/cua_grade.py"),
        cwd="/home/user",
        placement=AgentMachine(),
        answer_path=None,
        timeout=300,
    )
    resources = ResourceGroups(
        worker=(
            inline_resource(staged_file_relative, setup_bytes),
            inline_resource(f"{staged_dir}/setup.sh", setup_script.encode("utf-8")),
        ),
        verifier=(
            inline_resource("reward.py", reward_bytes),
            inline_resource("cua_grade.py", CUA_GRADE_SCRIPT.lstrip().encode("utf-8")),
            inline_resource(
                "meta.json",
                json.dumps(
                    {
                        "mode": reward_meta.mode,
                        "arg_name": reward_meta.arg_name,
                        "arg_kind": reward_meta.arg_kind,
                        "arg_optional": reward_meta.arg_optional,
                        "app_type": app_type,
                        "preferred_suffixes": list(APP_SUFFIXES[app_type]),
                        "all_suffixes": sorted(DOCUMENT_SUFFIXES),
                        "task_id": row_id,
                    },
                    sort_keys=True,
                ).encode("utf-8"),
            ),
        ),
    )
    return TaskSpec(
        id=f"xlangai_cua_gym:{row_id}",
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=environment,
        interaction_tools=DESKTOP_TOOLS,
        tool_bindings={},
        source=Source(dataset=REPO, revision=REVISION, row=row_id, importer_revision=IMPORTER_REVISION),
        resources=resources,
        grader=grader,
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        labels={"interaction_mode": "desktop", "app_type": app_type},
    )


@cache
def _download_archive() -> dict[str, dict[str, bytes]]:
    local = Path(hf_hub_download(REPO, ARCHIVE_PATH, repo_type="dataset", revision=REVISION))
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"{ARCHIVE_PATH} has SHA-256 {digest}, expected {ARCHIVE_SHA256}")
    files: dict[str, dict[str, bytes]] = {}
    with local.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as decoded:
        with tarfile.open(fileobj=decoded, mode="r|") as container:
            for member in container:
                if not member.isfile() or member.size > 12_000_000:
                    continue
                name = member.name.removeprefix("./")
                if "/" not in name:
                    continue
                task_id, relative = name.split("/", 1)
                if relative not in {"task.json", "reward.py"} and not relative.endswith(
                    (".py", ".sh", ".xlsx", ".docx", ".pptx")
                ):
                    continue
                stream = container.extractfile(member)
                if stream is None:
                    continue
                files.setdefault(task_id, {})[relative] = stream.read()
    return files


def _read_primary_rows(file: StoragePath, _context: ConversionContext):
    """Read rows from the metadata parquet and skip the companion task archive."""
    if not str(file).endswith(".parquet"):
        return
    with file.open("rb") as stream:
        yield from pq.read_table(stream).to_pylist()


def convert_cua_gym_row(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one upstream CUA-Gym row using its pinned archive bundle."""
    return convert_row_with_files(row, _download_archive())


def license_receipt() -> LicenseReceipt:
    """CC-BY-4.0 from the pinned upstream dataset card."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=[
                    "license: cc-by-4.0",
                    "This release contains the full public CUA-Gym task set after the necessary data review.",
                ],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


NOTES = (
    "Office families (LibreOffice Calc/Writer/Impress and PDF) of xlangai/CUA-Gym at the "
    f"pinned upstream revision {REVISION}: 10,910 upstream train rows; 6,750 office-app rows are "
    "lowered onto the shared digest-pinned cua-desktop-office image (:0 Xvfb/dbus/openbox session, "
    "offline wheelhouse), with each task's native setup staged under /setup_files/<task_id>/ and its "
    "native Python reward wrapped on the agent machine. Other app families (VS Code, GIMP, VLC, "
    "multi-apps, mock web) use other environments and are rejected by this converter. Upstream card "
    "declares cc-by-4.0."
)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.XLANGAI,
                upstream_dataset=DATASET,
                upstream_name="xlangai/CUA-Gym",
                build_path="Upstream xlangai/CUA-Gym task bundles lowered to the shared cua-desktop-office image",
                family="computer-use",
                tags=(
                    "agentic",
                    "multi-turn",
                    "rlvr",
                    "computer-use",
                    "vision",
                    "desktop",
                    "office",
                    "license:cc-by-4.0",
                ),
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                license_receipt=license_receipt(),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "One digest-pinned cua-desktop-office image at the normalized 2 CPU / 4096 MiB / "
                    "10240 MiB task shape; the grader runs on the agent machine"
                ),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="xlangai-cua-gym",
                version=VERSION,
                source=HfSource(
                    REPO, REVISION, (TASKS_PARQUET, ARCHIVE_PATH), SourceFormat.PARQUET, read=_read_primary_rows
                ),
                convert=convert_cua_gym_row,
                intended_use=IntendedUse.TRAIN,
                resource_budget_bytes=8_000_000,
            ),
            pipeline=process_rows,
        )
    ]
