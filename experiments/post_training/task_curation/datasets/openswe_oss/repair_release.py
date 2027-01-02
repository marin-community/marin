# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove /etc/resolv.conf writes from the pinned OpenSWE-OSS native Dockerfiles.

BuildKit mounts a provider-managed resolver at /etc/resolv.conf, so native RUN
steps that overwrite or append to that file fail with exit 2 before the image
starts. The 2026-12-15 release has ten such rows (eight distinct patterns, each
copied into environment/native/Dockerfile and environment/repository/native.Dockerfile).
This repair removes only the resolver-writing shell segments, keeps the APT
mirror rewrites and package installs that shared those RUN steps, updates the
native Dockerfile hash recorded in environment/Dockerfile and task.toml, and
reseals each affected row.
"""

import argparse
import base64
import hashlib
import json
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from taskcompendium.models import TaskSpec

SOURCE_SHA256 = "d488ca24d5545056b79586228e320a7663e61b0c9b37ae32c81c781a66a5d5ab"
TASKS_FILENAME = "tasks.parquet"

NATIVE_RESOURCES = ("environment/native/Dockerfile", "environment/repository/native.Dockerfile")
REPOSITORY_NATIVE = "environment/repository/native.Dockerfile"
ENVIRONMENT_DOCKERFILE = "environment/Dockerfile"
TASK_TOML = "task.toml"

_RESOLV_CONF = "/etc/resolv.conf"
_RESOLV_WRITE_MARKERS = (
    re.compile(r">>?\s*/etc/resolv\.conf(?:\s|$)"),
    re.compile(r"\btee\s+(?:-a\s+)?(?:['\"]?)/etc/resolv\.conf(?:\s|$)"),
    re.compile(r"\b(?:sed\s+-i|cp|mv)\b[^;&|]*/etc/resolv\.conf(?:\s|$)"),
)
_NATIVE_HASH_TOML = re.compile(r'(native_dockerfile_sha256\s*=\s*["\'])([0-9a-f]{64})(["\'])')
_NATIVE_HASH_LABEL = re.compile(r'(atlas\.openswe\.native-dockerfile=")([0-9a-f]{64})(")')
_BENIGN_ECHO = re.compile(r"^echo\s+(['\"]).*?\1$", re.DOTALL)


@dataclass(frozen=True)
class RepairSummary:
    rows: int
    changed_rows: int
    removed_resolv_writes: int


def writes_resolv_conf(segment: str) -> bool:
    """Whether one shell command segment writes or modifies /etc/resolv.conf."""
    if _RESOLV_CONF not in segment:
        return False
    return any(pattern.search(segment) for pattern in _RESOLV_WRITE_MARKERS)


def split_shell_segments(command: str) -> list[str]:
    """Split a RUN command on unquoted && boundaries."""
    segments: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    escaped = False
    index = 0
    while index < len(command):
        char = command[index]
        if escaped:
            buffer.append(char)
            escaped = False
            index += 1
            continue
        if char == "\\" and quote != "'":
            buffer.append(char)
            escaped = True
            index += 1
            continue
        if quote is not None:
            buffer.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            buffer.append(char)
            index += 1
            continue
        if command.startswith("&&", index):
            segments.append("".join(buffer).strip())
            buffer = []
            index += 2
            continue
        buffer.append(char)
        index += 1
    segments.append("".join(buffer).strip())
    return segments


def _logical_run_command(block_lines: list[str]) -> tuple[str, str, str]:
    """Return the indentation, line ending, and joined shell command of one RUN block."""
    first = block_lines[0]
    match = re.match(r"^(\s*)RUN\s+", first, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Not a RUN instruction: {first!r}")
    indent = match.group(1)
    line_ending = "\r\n" if first.endswith("\r\n") else "\n"
    body: list[str] = []
    for index, raw in enumerate(block_lines):
        line = raw.rstrip("\r\n")
        if index == 0:
            line = line[match.end() :]
        stripped = line.strip()
        if stripped.endswith("\\"):
            stripped = stripped[:-1].rstrip()
        if stripped:
            body.append(stripped)
    return indent, line_ending, " ".join(body)


def _block_has_line_ending(block_text: str) -> bool:
    return block_text.endswith(("\n", "\r\n"))


def _format_run(indent: str, line_ending: str, segments: list[str], had_trailing_newline: bool) -> str:
    pieces = [f"{indent}RUN {segments[0]}"]
    for segment in segments[1:]:
        pieces[-1] += " && \\"
        pieces.append(f"{indent}    {segment}")
    text = line_ending.join(pieces)
    if had_trailing_newline:
        text += line_ending
    return text


def repair_native_dockerfile(text: str) -> tuple[str, int]:
    """Remove resolver-writing segments from RUN instructions, returning the text and removed count."""
    lines = text.splitlines(keepends=True)
    repaired: list[str] = []
    removed_writes = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        if re.match(r"^\s*RUN\s+", line, flags=re.IGNORECASE) is None:
            repaired.append(line)
            index += 1
            continue
        end = index
        while lines[end].rstrip("\r\n").rstrip().endswith("\\") and end + 1 < len(lines):
            end += 1
        block_lines = lines[index : end + 1]
        block_text = "".join(block_lines)
        if _RESOLV_CONF not in block_text or not any(
            writes_resolv_conf(segment) for segment in split_shell_segments(_logical_run_command(block_lines)[2])
        ):
            repaired.append(block_text)
            index = end + 1
            continue
        indent, line_ending, command = _logical_run_command(block_lines)
        segments = split_shell_segments(command)
        kept: list[str] = []
        removed_here = 0
        for segment in segments:
            if writes_resolv_conf(segment):
                removed_here += 1
                continue
            if segment:
                kept.append(segment)
        if not kept or all(_BENIGN_ECHO.fullmatch(segment) for segment in kept):
            kept = []
        removed_writes += removed_here
        if kept:
            repaired.append(_format_run(indent, line_ending, kept, _block_has_line_ending(block_text)))
        else:
            # Drop the contiguous comment banner that described only the removed DNS RUN.
            while repaired and repaired[-1].lstrip().startswith("#"):
                repaired.pop()
        index = end + 1
    return "".join(repaired), removed_writes


def _decode_resource(resource: dict) -> bytes:
    source = resource["source"]
    if source.get("kind") != "inline_file":
        raise ValueError(f"Unexpected resource source kind for {resource['path']}: {source.get('kind')}")
    return base64.b64decode(source["content_base64"], validate=True)


def _set_resource_bytes(resource: dict, content: bytes) -> None:
    resource["source"] = {**resource["source"], "content_base64": base64.b64encode(content).decode()}


def _replace_single(pattern: re.Pattern[str], text: str, replacement: str, *, path: str) -> str:
    updated, count = pattern.subn(lambda match: f"{match.group(1)}{replacement}{match.group(3)}", text)
    if count != 1:
        raise ValueError(f"Expected one native Dockerfile hash reference in {path}, found {count}")
    return updated


def _repair_row_with_count(row: dict) -> tuple[dict, int]:
    encoded = row["task_spec"]
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch at {row['path']}")
    task = json.loads(encoded)
    verifier = (task.get("resources") or {}).get("verifier") or []
    by_path = {resource["path"]: resource for resource in verifier}
    if not any(path in by_path for path in NATIVE_RESOURCES):
        return row, 0

    repairs: dict[str, tuple[bytes, int]] = {}
    for path in NATIVE_RESOURCES:
        resource = by_path.get(path)
        if resource is None:
            continue
        original = _decode_resource(resource)
        repaired_text, removed = repair_native_dockerfile(original.decode("utf-8"))
        if removed:
            repairs[path] = (repaired_text.encode("utf-8"), removed)
    if not repairs:
        return row, 0
    if len(repairs) != 2 or repairs[NATIVE_RESOURCES[0]][1] != repairs[NATIVE_RESOURCES[1]][1]:
        counts = {path: count for path, (_, count) in repairs.items()}
        raise ValueError(f"Native Dockerfile copies disagree in repair at {row['path']}: {counts}")

    old_hash = hashlib.sha256(_decode_resource(by_path[REPOSITORY_NATIVE])).hexdigest()
    for path, (repaired_bytes, _) in repairs.items():
        _set_resource_bytes(by_path[path], repaired_bytes)
    new_hash = hashlib.sha256(repairs[REPOSITORY_NATIVE][0]).hexdigest()

    task_toml = by_path.get(TASK_TOML)
    environment_dockerfile = by_path.get(ENVIRONMENT_DOCKERFILE)
    if task_toml is None or environment_dockerfile is None:
        raise ValueError(f"Missing native hash metadata resources at {row['path']}")
    task_toml_text = _decode_resource(task_toml).decode("utf-8")
    match = _NATIVE_HASH_TOML.search(task_toml_text)
    if match is None or match.group(2) != old_hash:
        raise ValueError(f"task.toml does not pin the native Dockerfile digest at {row['path']}")
    _set_resource_bytes(
        task_toml,
        _replace_single(_NATIVE_HASH_TOML, task_toml_text, new_hash, path=TASK_TOML).encode("utf-8"),
    )
    environment_text = _decode_resource(environment_dockerfile).decode("utf-8")
    match = _NATIVE_HASH_LABEL.search(environment_text)
    if match is None or match.group(2) != old_hash:
        raise ValueError(f"environment/Dockerfile does not pin the native Dockerfile digest at {row['path']}")
    _set_resource_bytes(
        environment_dockerfile,
        _replace_single(_NATIVE_HASH_LABEL, environment_text, new_hash, path=ENVIRONMENT_DOCKERFILE).encode("utf-8"),
    )

    for resource in verifier:
        if resource["path"] in {*NATIVE_RESOURCES, ENVIRONMENT_DOCKERFILE, TASK_TOML}:
            continue
        if old_hash.encode() in _decode_resource(resource):
            raise ValueError(f"Unhandled native Dockerfile hash reference in {resource['path']} at {row['path']}")

    repaired_text = json.dumps(task, ensure_ascii=False)
    TaskSpec.model_validate_json(repaired_text)
    return {
        **row,
        "task_spec": repaired_text,
        "task_sha256": hashlib.sha256(repaired_text.encode()).hexdigest(),
    }, repairs[REPOSITORY_NATIVE][1]


def repair_row(row: dict) -> dict:
    """Repair one sealed release row; unaffected rows are returned untouched."""
    return _repair_row_with_count(row)[0]


def repair_rows(rows: Iterator[dict]) -> tuple[list[dict], int, int]:
    """Repair a batch, returning the rows and change counts."""
    repaired: list[dict] = []
    changed_rows = 0
    removed_writes = 0
    for row in rows:
        updated, removed = _repair_row_with_count(row)
        if updated is not row:
            changed_rows += 1
            removed_writes += removed
        repaired.append(updated)
    return repaired, changed_rows, removed_writes


def repair_release(source: Path, destination: Path, *, batch_size: int = 64) -> RepairSummary:
    """Write the repaired Parquet release and refuse to overwrite an existing file."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the pinned 2026-12-15 OpenSWE-OSS tasks.parquet")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing release file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet_file = pq.ParquetFile(source)
    schema = parquet_file.schema_arrow
    tmp_path: Path | None = None
    rows = 0
    changed_rows = 0
    removed_resolv_writes = 0
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
        with pq.ParquetWriter(tmp_path, schema) as writer:
            for batch in parquet_file.iter_batches(batch_size=batch_size):
                repaired, changed, removed = repair_rows(iter(batch.to_pylist()))
                rows += len(repaired)
                changed_rows += changed
                removed_resolv_writes += removed
                if repaired:
                    writer.write_table(pa.Table.from_pylist(repaired, schema=schema))
        os.link(tmp_path, destination)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return RepairSummary(rows=rows, changed_rows=changed_rows, removed_resolv_writes=removed_resolv_writes)


def publish_release(destination: Path, repo: str, message: str, *, token: str | None = None) -> str:
    """Publish the repaired tasks.parquet to a private dataset repository and return its revision."""
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(destination),
        path_in_repo=TASKS_FILENAME,
        repo_id=repo,
        repo_type="dataset",
        commit_message=message,
    )
    return str(api.repo_info(repo, repo_type="dataset").sha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the pinned 2026-12-15 tasks.parquet")
    parser.add_argument("destination", type=Path, help="Output path for the repaired tasks.parquet")
    args = parser.parse_args()
    summary = repair_release(args.source, args.destination)
    print(json.dumps(asdict(summary), indent=2))


if __name__ == "__main__":
    main()
