# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Trace file-content recovery from shell tool calls and trace inspection output."""

# Optional document-generation libraries are imported lazily inside the render helpers.
# ruff: noqa: PLC0415

from __future__ import annotations

import base64
import json
import posixpath
import re
import shlex
from dataclasses import dataclass, field


@dataclass
class Op:
    kind: str  # literal, read, unknown, silent
    text: str = ""
    path: str = ""
    read_kind: str = ""
    start: int | None = None
    end: int | None = None


@dataclass
class RecoveredFiles:
    text: dict[str, str] = field(default_factory=dict)
    binary: dict[str, bytes] = field(default_factory=dict)
    line_ranges: dict[str, dict[int, str]] = field(default_factory=dict)
    line_totals: dict[str, int] = field(default_factory=dict)
    partial: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)
    line_eof: set[str] = field(default_factory=set)


def _split_top_level(command: str) -> list[str]:
    """Split a shell command on top-level &&, ;, newlines. Skip heredoc bodies."""
    command = command.replace("\r\n", "\n")
    segments: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(command)
    quote: str | None = None
    paren = 0
    heredoc_delim: str | None = None
    while i < n:
        ch = command[i]
        if heredoc_delim is not None:
            # consume until a line equal to delimiter
            line_end = command.find("\n", i)
            line = command[i:] if line_end < 0 else command[i:line_end]
            if line.strip() == heredoc_delim:
                heredoc_delim = None
                segments.append("".join(buf).strip())
                buf = []
                if line_end < 0:
                    break
                i = line_end + 1
                continue
            if line_end < 0:
                break
            i = line_end + 1
            continue
        if quote:
            buf.append(ch)
            if ch == quote and (i == 0 or command[i - 1] != "\\"):
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            paren += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")" and paren:
            paren -= 1
            buf.append(ch)
            i += 1
            continue
        if paren:
            buf.append(ch)
            i += 1
            continue
        if command.startswith("<<", i):
            # heredoc: record delimiter; current segment is a write, mark it later
            m = re.match(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", command[i:])
            if m:
                heredoc_delim = m.group(2)
                buf.append(command[i : i + m.end()])
                i += m.end()
                # skip rest of current line immediately; body starts next line
                line_end = command.find("\n", i)
                if line_end < 0:
                    break
                buf.append("\n")
                i = line_end + 1
                continue
        if command.startswith("&&", i) or command.startswith("||", i):
            segments.append("".join(buf).strip())
            buf = []
            i += 2
            continue
        if ch in ";\n":
            segments.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        segments.append("".join(buf).strip())
    return [s for s in segments if s]


def _printf_format(fmt: str) -> str:
    try:
        fmt = fmt.encode("utf-8").decode("unicode_escape")
    except Exception:
        pass
    return fmt


def _parse_literal(argv: list[str]) -> Op | None:
    if not argv:
        return None
    name = argv[0]
    if name == "echo":
        args = [a for a in argv[1:] if a not in ("-n", "-e", "-E")]
        text = " ".join(args) + "\n"
        if not text.strip():
            return Op("silent")
        return Op("literal", text=text)
    if name == "printf":
        if len(argv) >= 2:
            fmt = _printf_format(argv[1])
            # simple %s substitution
            rest = argv[2:]
            for value in rest:
                fmt = fmt.replace("%s", value, 1)
            if not fmt.strip():
                return Op("silent")
            return Op("literal", text=fmt)
    return None


def _join_path(cwd: str, path: str) -> str:
    path = path.strip().strip("'\"")
    if path.startswith("/"):
        return posixpath.normpath(path)
    return posixpath.normpath(posixpath.join(cwd or "/", path))


def _parse_segment(seg: str, cwd: str, default_cwd: str) -> tuple[list[Op], str]:
    """Parse one shell segment into emission ops; return (ops, new_cwd)."""
    # redirection write / heredoc write: not a read
    is_write = bool(re.search(r"(?<![0-9&])>\s*[^\s&]", seg) or re.search(r"\btee\b", seg))
    try:
        argv = shlex.split(seg, comments=False, posix=True)
    except ValueError:
        return [Op("unknown")], cwd
    # Drop shell redirection tokens and their targets from argv for read parsing.
    cleaned: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if re.match(r"^\d*(?:>>?|<<?|<>|>&|<&)$", tok):
            i += 2
            continue
        if re.match(r"^\d*(?:>>?|<<?|<>|>&|<&).+", tok):
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    argv = cleaned
    # A few common pipelines preserve an initial line range (`cat file | head -N`).
    if "|" in argv:
        pipe = argv.index("|")
        left, right = argv[:pipe], argv[pipe + 1 :]
        if left and left[0] == "cat" and right and right[0] == "head":
            files = [a for a in left[1:] if not a.startswith("-")]
            count = 10
            i = 1
            while i < len(right):
                tok = right[i]
                if tok == "-n" and i + 1 < len(right):
                    count = int(re.sub(r"[^0-9]", "", right[i + 1]) or 10)
                    break
                if re.match(r"^-\d+$", tok):
                    count = int(tok[1:])
                    break
                i += 1
            if len(files) == 1:
                return [
                    Op("read", path=_join_path(cwd or default_cwd, files[0]), read_kind="head", start=1, end=count)
                ], cwd
        return [Op("unknown")], cwd
    if not argv:
        return [], cwd
    # strip leading env assignments
    idx = 0
    while idx < len(argv) and "=" in argv[idx] and not argv[idx].startswith("-"):
        idx += 1
    argv = argv[idx:]
    if not argv:
        return [], cwd
    name = argv[0]
    if name == "cd":
        if len(argv) > 1 and not argv[1].startswith("-"):
            cwd = _join_path(cwd or default_cwd, argv[1])
        return [Op("silent")], cwd
    if name in ("export", "mkdir", "rm", "mv", "cp", "touch", "chmod", "true", "set", "ulimit", "sleep"):
        return [Op("silent")], cwd
    if name == "ls":
        return [Op("ls")], cwd
    lit = _parse_literal(argv)
    if lit:
        return [lit], cwd
    if is_write:
        return [Op("silent")], cwd
    if name == "cat":
        files = [a for a in argv[1:] if not a.startswith("-")]
        if files:
            return [Op("read", path=_join_path(cwd or default_cwd, f), read_kind="cat") for f in files], cwd
        return [Op("unknown")], cwd
    if name in ("sed", "gsed"):
        # sed -n '1,240p' path
        exprs = []
        files = []
        i = 1
        while i < len(argv):
            a = argv[i]
            if a == "-n" or a == "-E" or a == "-r":
                i += 1
                continue
            if a == "-e" and i + 1 < len(argv):
                exprs.append(argv[i + 1])
                i += 2
                continue
            if a.startswith("-"):
                i += 1
                continue
            if not exprs:
                exprs.append(a)
            else:
                files.append(a)
            i += 1
        ops = []
        for expr in exprs:
            m = re.match(r"^(\d+)(?:,(\d+))?p$", expr.replace(" ", ""))
            if m and files:
                start = int(m.group(1))
                end = int(m.group(2) or m.group(1))
                for f in files:
                    ops.append(
                        Op(
                            "read",
                            path=_join_path(cwd or default_cwd, f),
                            read_kind="sed",
                            start=start,
                            end=end,
                        )
                    )
            else:
                ops = [Op("unknown")]
                break
        return ops or [Op("unknown")], cwd
    if name == "head":
        # head -n N path | head -N path | head -5 path
        count = 10
        files = []
        i = 1
        while i < len(argv):
            a = argv[i]
            if a == "-n" and i + 1 < len(argv):
                count = int(re.sub(r"[^0-9]", "", argv[i + 1]) or 10)
                i += 2
                continue
            if re.match(r"^-\d+$", a):
                count = int(a[1:])
                i += 1
                continue
            if a.startswith("-"):
                i += 1
                continue
            files.append(a)
            i += 1
        if files:
            return [
                Op("read", path=_join_path(cwd or default_cwd, f), read_kind="head", start=1, end=count) for f in files
            ], cwd
        return [Op("unknown")], cwd
    if name == "xxd":
        files = []
        i = 1
        while i < len(argv):
            a = argv[i]
            if a in ("-l", "-s", "-c", "-g", "-o", "-n"):
                i += 2
                continue
            if a.startswith("-"):
                i += 1
                continue
            files.append(a)
            i += 1
        if files:
            opts = [a for a in argv[1:] if a.startswith("-")]
            if any(opt in ("-l", "-s", "-c", "-o", "-n") for opt in opts):
                return [Op("unknown")], cwd
            return [Op("read", path=_join_path(cwd or default_cwd, files[0]), read_kind="xxd")], cwd
        return [Op("unknown")], cwd
    if name in ("wc",):
        # parse wc -l path [path...]
        files = [a for a in argv[1:] if not a.startswith("-")]
        if files:
            return [Op("wc", path=files[0], read_kind="wc")], cwd
        return [Op("unknown")], cwd
    return [Op("unknown")], cwd


def _assign_pending(
    pending: list[tuple[int, Op]], span: str, sizes: dict[str, int], assigned: dict[int, str]
) -> int | None:
    """Assign a known span to pending reads; return bytes consumed if size-based."""
    if not pending:
        return 0
    if len(pending) == 1:
        assigned[pending[0][0]] = span
        return None
    pos = 0
    for index, (op_index, op) in enumerate(pending):
        if index == len(pending) - 1:
            if op.kind != "read":
                return None
            if op.read_kind == "cat":
                size = sizes.get(op.path)
                if size is not None and len(span) - pos > size:
                    assigned[op_index] = span[pos : pos + size]
                    return pos + size
            assigned[op_index] = span[pos:]
            return len(span)
        if op.kind != "read" or op.read_kind != "cat":
            return None
        size = sizes.get(op.path)
        if size is None:
            return None
        assigned[op_index] = span[pos : pos + size]
        pos += size
    return pos


def _consume_known(
    pending: list[tuple[int, Op]], output: str, pos: int, sizes: dict[str, int], assigned: dict[int, str]
) -> int:
    """Consume leading cat reads with known sizes at the current output position."""
    cur = pos
    for op_index, op in pending:
        if op.kind != "read" or op.read_kind != "cat":
            return pos
        size = sizes.get(op.path)
        if size is None or cur + size > len(output):
            return pos
        assigned[op_index] = output[cur : cur + size]
        cur += size
    return cur


def _find_with_pending(items: list[Op], output: str, sizes: dict[str, int]) -> dict[int, str]:
    """Assign spans of shell output to read ops using literal markers in order."""
    assigned: dict[int, str] = {}
    pos = 0
    pending: list[tuple[int, Op]] = []
    pending_unknown = False
    for idx, op in enumerate(items):
        if op.kind == "literal":
            marker = op.text.replace("\\n", "\n").replace("\\t", "\t")
            if marker:
                at = output.find(marker, pos)
                if at >= 0:
                    span = output[pos:at]
                    if pending and not pending_unknown:
                        _assign_pending(pending, span, sizes, assigned)
                    pending = []
                    pending_unknown = False
                    pos = at + len(marker)
                else:
                    pending.append((idx, op))
                    pending_unknown = True
            continue
        if op.kind == "silent":
            continue
        if op.kind == "ls":
            if pending and not pending_unknown:
                new_pos = _consume_known(pending, output, pos, sizes, assigned)
                if new_pos > pos:
                    pos = new_pos
                pending = []
            # Consume contiguous ls -l style lines (total, headers, permission rows) emitted before a read.
            while pos < len(output):
                line_end = output.find("\n", pos)
                if line_end < 0:
                    line_end = len(output)
                line = output[pos:line_end].rstrip("\r")
                if (
                    line.startswith("total ")
                    or re.match(r"^[-dlrwxstST]{10}[@+.]?\s+\d+", line)
                    or line.endswith(":")
                    or not line.strip()
                ):
                    pos = line_end + 1 if line_end < len(output) else line_end
                    continue
                break
            pending = []
            pending_unknown = False
            continue
        if op.kind == "unknown":
            if pending and not pending_unknown:
                new_pos = _consume_known(pending, output, pos, sizes, assigned)
                if new_pos > pos:
                    pos = new_pos
            pending = []
            pending_unknown = True
            continue
        if op.kind == "read":
            pending.append((idx, op))
    if pending and not pending_unknown:
        span = output[pos:]
        consumed = _assign_pending(pending, span, sizes, assigned)
        if consumed is not None:
            pos += consumed
    elif pending and pending_unknown:
        _consume_known(pending, output, pos, sizes, assigned)
    return assigned


def _collect_sizes(command: str, output: str, default_cwd: str, sizes: dict[str, int]) -> None:
    """Parse `ls -la DIR...` output into absolute path -> byte size for initial workspace files."""
    try:
        argv = shlex.split(command, comments=False, posix=True)
    except ValueError:
        return
    if not argv or argv[0] not in ("ls",) or not any(a.startswith("-") and "l" in a for a in argv[1:]):
        return
    args = [a for a in argv[1:] if not a.startswith("-")]
    dirs = [a for a in args if not re.search(r"\.[A-Za-z0-9]+$", a)] or args
    if not dirs:
        dirs = [default_cwd]
    resolved_dirs = [_join_path(default_cwd, d) for d in dirs]
    # Split output by "<dir>:" headers when present
    segments: list[tuple[str, str]] = []
    lines = output.splitlines()
    current_dir = resolved_dirs[0]
    current_lines: list[str] = []
    found_header = False
    for line in lines:
        stripped = line.strip()
        header_match = None
        for d in resolved_dirs:
            if stripped == d + ":":
                header_match = d
                break
        if header_match:
            if current_lines:
                segments.append((current_dir, "\n".join(current_lines)))
            current_dir = header_match
            current_lines = []
            found_header = True
            continue
        current_lines.append(line)
    if current_lines:
        segments.append((current_dir, "\n".join(current_lines)))
    if len(dirs) == 1:
        segments = [(resolved_dirs[0], output)]
    elif not found_header:
        segments = [(resolved_dirs[0], output)] if len(dirs) == 1 else []
    for directory, text in segments:
        for line in text.splitlines():
            m = re.match(r"^-[rwxstST-]{9}[@+.]?\s+\d+\s+\S+\s+\S+\s+(\d+)\s+\S+\s+\S+\s+\S+\s+(.+)$", line)
            if not m:
                continue
            size = int(m.group(1))
            name = m.group(2).strip()
            if name in (".", "..") or " -> " in name:
                continue
            sizes[_join_path(directory, name)] = size


def _parse_xxd(span: str) -> bytes | None:
    out = bytearray()
    expected_offset = 0
    saw = False
    for line in span.splitlines():
        m = re.match(r"^([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2,4}\s*)+)", line)
        if not m:
            if not line.strip():
                continue
            return None
        offset = int(m.group(1), 16)
        if offset != expected_offset:
            return None
        hexpart = re.sub(r"\s+", "", m.group(2))
        if len(hexpart) % 2:
            return None
        try:
            raw = bytearray.fromhex(hexpart)
        except ValueError:
            return None
        out.extend(raw)
        expected_offset += len(raw)
        saw = True
    return bytes(out) if saw else None


def _strip_escapes(text: str) -> str:
    text = text.replace("\\n", "\n").replace("\\t", "\t")
    return text


def _loop_cwd(prefix: str, default_cwd: str) -> str:
    cwd = default_cwd
    for seg in _split_top_level(prefix):
        try:
            argv = shlex.split(seg, comments=False, posix=True)
        except ValueError:
            continue
        if argv and argv[0] == "cd" and len(argv) > 1:
            cwd = _join_path(cwd, argv[1])
    return cwd


def _extract_loops(command: str, output: str, default_cwd: str, files: RecoveredFiles) -> None:
    """Recover files printed by `for VAR in ...; do echo MARKER; cat "$VAR"; done` loops."""
    for match in re.finditer(r"\bfor\s+(\w+)\s+in\s+[^;\n]+;\s*do\s+(.*?)\bdone\b", command, re.DOTALL):
        var, body = match.group(1), match.group(2)
        # find echo/printf marker that includes the loop variable
        marker_template = None
        for part in re.split(r"\s*;\s*|\n", body):
            try:
                argv = shlex.split(part, comments=False, posix=True)
            except ValueError:
                continue
            if not argv:
                continue
            if argv[0] in ("echo", "printf") and len(argv) >= 2:
                candidate = (
                    " ".join(a for a in argv[1:] if a not in ("-n", "-e", "-E")) if argv[0] == "echo" else argv[1]
                )
                if "$" + var in candidate or "${" + var + "}" in candidate:
                    marker_template = _strip_escapes(candidate)
                    break
        if not marker_template:
            continue
        # reader in body
        read_kind = None
        if re.search(r"(?<![\w-])cat\s+[\"']?\$?\{?" + re.escape(var) + r"\}?[\"']?", body):
            read_kind = "cat"
        elif re.search(r"(?<![\w-])xxd\b[^\n;]*\$?\{?" + re.escape(var) + r"\}?", body):
            read_kind = "xxd"
        if not read_kind:
            continue
        cwd = _loop_cwd(command[: match.start()], default_cwd)
        # Build regex for marker, capturing the variable path.
        pieces = re.split(r"\$\{" + re.escape(var) + r"\}|\$" + re.escape(var) + r"\b", marker_template)
        if len(pieces) < 2:
            continue
        pattern = re.escape(pieces[0]) + r"(.+?)" + "".join(re.escape(p) for p in pieces[1:]) + r"(?=\n|$)"
        hits = list(re.finditer(pattern, output))
        if not hits:
            continue
        for idx, hit in enumerate(hits):
            raw_path = hit.group(1).strip()
            if not raw_path or "*" in raw_path or raw_path.endswith("/"):
                continue
            path = _join_path(cwd, raw_path)
            start = hit.end()
            if start < len(output) and output[start] == "\n":
                start += 1
            end = hits[idx + 1].start() if idx + 1 < len(hits) else len(output)
            content = output[start:end]
            content = content.rstrip("\n") + "\n"
            size = files.sizes.get(path)
            if read_kind == "cat":
                if size is not None and len(content) >= size:
                    # cat's exact bytes, dropping an extra separator newline after the file
                    prefix = content[:size]
                    if prefix.endswith("\n") or not content[size:].strip():
                        content = prefix
                if path not in files.text and path not in files.binary and content.strip() not in ("", "(no output)"):
                    files.text[path] = content
                    files.sources[path] = "cat_loop"
            else:
                raw = _parse_xxd(content)
                if raw is not None and path not in files.text and path not in files.binary:
                    files.binary[path] = raw
                    files.sources[path] = "xxd_loop"


def recover_from_calls(calls: list[tuple[str, dict, str]], default_cwd: str = "/app") -> RecoveredFiles:
    """calls: list of (tool_name, args, output) in earliest-first order."""
    files = RecoveredFiles()
    # line coverage assembled after all reads
    for name, args, output in calls:
        if name == "read":
            path = args.get("path") or args.get("file_path") or ""
            if path and output and path not in files.text and path not in files.binary:
                content = output if output.endswith("\n") else output + "\n"
                if "(truncated)" in output[-200:] or "..." in output[-100:]:
                    files.partial[path] = content
                else:
                    files.text[_join_path(default_cwd, str(path))] = content
                    files.sources[_join_path(default_cwd, str(path))] = "read"
            continue
        if name != "bash":
            continue
        command = str(args.get("command") or "")
        if not command:
            continue
        _collect_sizes(command, output, default_cwd, files.sizes)
        _extract_loops(command, output, default_cwd, files)
        # Mask for-loops so their body fragments do not masquerade as ordinary commands.
        masked = re.sub(r"\bfor\s+\w+\s+in\s+[^;\n]+;\s*do\s+.*?\bdone\b", " __loop__ ", command, flags=re.DOTALL)
        segments = _split_top_level(masked)
        cwd = default_cwd
        items: list[Op] = []
        for seg in segments:
            _collect_sizes(seg, output, cwd or default_cwd, files.sizes)
        for seg in segments:
            ops, cwd = _parse_segment(seg, cwd, default_cwd)
            items.extend(ops)
        # handle wc: parse line numbers and output (parse across contiguous wc+read? simple regex on whole output)
        for m in re.finditer(r"^\s*(\d+)\s+(\S+)\s*$", output, re.MULTILINE):
            total = int(m.group(1))
            p = _join_path(cwd or default_cwd, m.group(2))
            files.line_totals.setdefault(p, total)
        assigned = _find_with_pending(items, output, files.sizes)
        for idx, span in assigned.items():
            op = items[idx]
            content = span
            if op.read_kind == "cat":
                stripped = content.strip()
                if (
                    stripped
                    and stripped != "(no output)"
                    and not stripped.startswith(("cat: ", "head: ", "sed: ", "xxd: "))
                    and op.path not in files.text
                    and op.path not in files.binary
                ):
                    files.text[op.path] = content
                    files.sources[op.path] = "cat"
            elif op.read_kind == "read":
                if op.path not in files.text and op.path not in files.binary:
                    files.text[op.path] = content
                    files.sources[op.path] = "read_tool"
            elif op.read_kind in ("sed", "head") and op.start is not None and op.end is not None:
                lines = content.splitlines()
                capacity = op.end - op.start + 1
                if len(lines) < capacity:
                    files.line_eof.add(op.path)
                for offset, line in enumerate(lines[:capacity]):
                    files.line_ranges.setdefault(op.path, {})[op.start + offset] = line
                files.sources[op.path] = op.read_kind
            elif op.read_kind == "xxd":
                raw = _parse_xxd(content)
                if raw is not None and op.path not in files.text and op.path not in files.binary:
                    files.binary[op.path] = raw
                    files.sources[op.path] = "xxd"
    # assemble sed line ranges when full coverage known or contiguous from 1
    for path, lines in files.line_ranges.items():
        if path in files.text or path in files.binary:
            continue
        total = files.line_totals.get(path)
        max_line = max(lines) if lines else 0
        if total is not None:
            if len(lines) >= total and all(n in lines for n in range(1, total + 1)):
                files.text[path] = "\n".join(lines[n] for n in range(1, total + 1)) + "\n"
                files.sources[path] = "sed"
            else:
                files.partial[path] = "\n".join(lines[n] for n in sorted(lines)) + "\n"
        else:
            if all(n in lines for n in range(1, max_line + 1)):
                candidate = "\n".join(lines[n] for n in range(1, max_line + 1)) + "\n"
                size = files.sizes.get(path)
                if (size is not None and abs(len(candidate.encode()) - size) <= 1) or path in files.line_eof:
                    files.text[path] = candidate
                    files.sources[path] = "line_full"
                else:
                    files.partial[path] = candidate
    return files


def calls_for_rows(rows: list[dict]) -> list[tuple[str, dict, str]]:
    calls = []
    # trace rows first, then window/summary
    ordered = sorted(rows, key=lambda r: (0 if r.get("record_type") == "trace" else 1))
    seen = set()
    for row in ordered:
        messages = row.get("messages") or []
        outputs = {
            str(m.get("tool_call_id")): str(m.get("content") or "")
            for m in messages
            if isinstance(m, dict) and m.get("role") == "tool"
        }
        for m in messages:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for c in m.get("tool_calls") or []:
                cid = str(c.get("id") or "")
                if cid and cid in seen:
                    continue
                if cid:
                    seen.add(cid)
                fn = c.get("function") or {}
                name = str(fn.get("name") or "").lower()
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                calls.append((name, args, outputs.get(cid, "")))
    return calls


def _looks_like_write_command(command: str) -> bool:
    """True when a bash command modifies the workspace (so later commands are solution work)."""
    if re.search(r"(?<![0-9&])>\s*[^\s&]", command):
        return True
    if re.search(r"\btee\b", command):
        return True
    if re.search(r"\.write_text\(|\.write_bytes\(|open\([^\n]*['\"]w", command):
        return True
    if re.search(r"\b(mkdir\s+-p\s+)?/(?:app|home/user)/(?:work|outputs?)\b", command):
        return True
    return False


def modifying_call_index(calls: list[tuple[str, dict, str]]) -> int | None:
    for idx, (name, args, _out) in enumerate(calls):
        if name in ("write", "edit", "create", "apply_patch"):
            return idx
        if name == "bash":
            command = str(args.get("command") or "")
            if _looks_like_write_command(command):
                return idx
    return None


def _find_listing_paths(calls: list[tuple[str, dict, str]], default_cwd: str, end: int) -> set[str]:
    paths: set[str] = set()
    for name, args, output in calls[:end]:
        if name != "bash" or not output:
            continue
        command = str(args.get("command") or "")
        if "find " not in command or "-type f" not in command:
            continue
        cwd = default_cwd
        root = default_cwd
        for seg in _split_top_level(command):
            try:
                argv = shlex.split(seg, comments=False, posix=True)
            except ValueError:
                continue
            if not argv:
                continue
            if argv[0] == "cd" and len(argv) > 1:
                cwd = _join_path(cwd, argv[1])
            if argv[0] == "find" and len(argv) > 1 and not argv[1].startswith("-"):
                root = _join_path(cwd, argv[1])
        for line in output.splitlines():
            line = line.strip()
            if not line or line.startswith("total ") or re.match(r"^[-dlrwx]{10}", line) or line.endswith(":"):
                continue
            if line.startswith("/"):
                p = posixpath.normpath(line)
            else:
                p = posixpath.normpath(posixpath.join(root, line))
            if p.startswith("/"):
                paths.add(p)
    return paths


def _decode_payload(path: str, content: str | bytes) -> str:
    if isinstance(content, bytes):
        return "base64:" + base64.b64encode(content).decode("ascii")
    return content


def recover_task_files(
    calls: list[tuple[str, dict, str]],
    split: str,
    default_cwd: str | None = None,
) -> tuple[RecoveredFiles, dict[str, str]]:
    """Recover initial workspace files (text or base64 payloads) for one task from its trace calls."""
    default_cwd = default_cwd or ("/home/user" if split == "gdpval" else "/app")
    cutoff = modifying_call_index(calls)
    early_end = cutoff if cutoff is not None and cutoff > 0 else min(len(calls), 8)
    full = recover_from_calls(calls, default_cwd)
    early = recover_from_calls(calls[:early_end], default_cwd)
    initial_paths = set(early.text) | set(early.binary) | set(early.sizes)
    initial_paths |= _find_listing_paths(calls, default_cwd, early_end)
    excluded_prefixes = (
        "/tmp/",
        "/root/",
        "/proc/",
        "/sys/",
        "/dev/",
        "/home/user/work/",
        "/home/user/outputs/",
        "/app/work/",
        "/app/out/",
        "/app/output/",
        "/app/outputs/",
        "/app/runs/",
        "/app/results/",
        "/app/.git/",
        "/home/user/.git/",
    )
    if split == "swebench_science":
        excluded_prefixes += ("/app/source/",)

    def allowed(path: str) -> bool:
        if not path.startswith("/"):
            return False
        if any(path.startswith(prefix) for prefix in excluded_prefixes):
            return False
        if "/__pycache__/" in path or "/.git/" in path:
            return False
        if initial_paths:
            return path in initial_paths
        return True

    files: dict[str, str] = {}
    kept = RecoveredFiles(text={}, binary={}, partial=full.partial, sources=full.sources, sizes=full.sizes)
    for path, content in full.text.items():
        if allowed(path):
            files[path] = content
            kept.text[path] = content
    for path, content in full.binary.items():
        if allowed(path):
            files[path] = _decode_payload(path, content)
            kept.binary[path] = content
    for path, content in full.partial.items():
        # Small line previews from a whole-file head/sed command are often complete small files.
        if allowed(path) and len(content.encode()) <= 2048 and full.sources.get(path) in ("head", "sed"):
            files[path] = content
            kept.text.setdefault(path, content)
            kept.sources.setdefault(path, "partial_small")
    return kept, files


def gdpval_input_paths(task_text: str) -> list[str]:
    paths = re.findall(r"(?m)^\s*-\s+(/home/user/[^\n]+?)\s*$", task_text)
    out: list[str] = []
    for path in paths:
        path = path.strip().strip("`").rstrip(".,;:")
        if path not in out:
            out.append(path)
    return out


def _docx_from_text(text: str) -> bytes:
    import ast
    import io

    import docx

    document = docx.Document()
    lines = text.splitlines()
    paragraph_re = re.compile(r"^\s*\d+\s+'([^']*)'\s+(.+)$")
    table_header_re = re.compile(r"^\s*={2,}\s*TABLE\s+(\d+)[^\n]*?(\d+)\s*x\s*(\d+)", re.IGNORECASE)
    raw_lines: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.strip():
            idx += 1
            continue
        m = paragraph_re.match(line)
        if m:
            try:
                value = ast.literal_eval(m.group(2).strip())
                if isinstance(value, str):
                    document.add_paragraph(value)
                    idx += 1
                    continue
            except Exception:
                pass
        th = table_header_re.match(line)
        if th:
            rows = int(th.group(2))
            cols = int(th.group(3))
            idx += 1
            table_rows: list[list[str]] = []
            while idx < len(lines) and len(table_rows) < rows:
                if not lines[idx].strip():
                    idx += 1
                    continue
                if re.match(r"^\s*={2,}\s*TABLE\s+", lines[idx], re.IGNORECASE):
                    break
                cells = [c.strip() for c in lines[idx].split(" | ")]
                if len(cells) == 1 and cols > 1:
                    parts = lines[idx].split(None, cols - 1)
                    if len(parts) == cols:
                        cells = parts
                table_rows.append(cells[:cols])
                idx += 1
            table = document.add_table(rows=len(table_rows), cols=cols)
            for r_i, cells in enumerate(table_rows):
                for c_i in range(cols):
                    table.cell(r_i, c_i).text = cells[c_i] if c_i < len(cells) else ""
            continue
        raw_lines.append(line)
        idx += 1
    if raw_lines:
        # Keep raw trace content too (sheet dumps, notes) as readable paragraphs.
        for line in raw_lines:
            document.add_paragraph(line[:2000])
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def _pdf_from_text(text: str) -> bytes:
    import io

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    # Keep only page text when the trace used explicit page markers.
    page_match = re.search(r"(?m)^(?:---|---)?\s*PAGE\s+\d+\s*(?:---|===)?\s*$", text)
    if page_match:
        text = text[page_match.start() :]
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    _, height = letter
    margin = 40
    font_size = 8
    line_height = font_size + 2
    y = height - margin
    for line in text.splitlines():
        safe = line.encode("latin-1", errors="replace").decode("latin-1").replace("\x00", "")
        # wrap long lines by characters (approximate)
        chunks = [safe[i : i + 115] for i in range(0, len(safe), 115)] or [""]
        for chunk in chunks:
            if y < margin + line_height:
                c.showPage()
                y = height - margin
            c.setFont("Helvetica", font_size)
            c.drawString(margin, y, chunk)
            y -= line_height
    c.save()
    return buf.getvalue()


def _xlsx_from_text(text: str) -> bytes:
    import io

    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Trace Extract"
    row = 1
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(" | ")] if " | " in line else [line]
        for col, value in enumerate(cells, 1):
            ws.cell(row=row, column=col, value=value[:32000])
        row += 1
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _pptx_from_text(text: str) -> bytes:
    import io

    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    lines = text.splitlines() or [""]
    chunk: list[str] = []
    chunks: list[list[str]] = []
    size = 0
    for line in lines:
        if size + len(line) > 3500 and chunk:
            chunks.append(chunk)
            chunk = []
            size = 0
        chunk.append(line)
        size += len(line)
    if chunk:
        chunks.append(chunk)
    for page in chunks:
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        box = slide.shapes.add_textbox(Inches(0.4), Inches(0.4), Inches(9.2), Inches(6.7))
        frame = box.text_frame
        frame.word_wrap = True
        for idx, line in enumerate(page):
            para = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
            para.text = line[:1000]
            for run in para.runs:
                run.font.size = Pt(8)
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _render_doc(name: str, text: str) -> bytes:
    suffix = posixpath.splitext(name)[1].lower()
    if suffix == ".docx":
        return _docx_from_text(text)
    if suffix == ".pdf":
        return _pdf_from_text(text)
    if suffix in (".xlsx", ".xlsm"):
        return _xlsx_from_text(text)
    if suffix in (".pptx", ".pptm"):
        return _pptx_from_text(text)
    return text.encode("utf-8")


def recover_gdpval_inputs(
    calls: list[tuple[str, dict, str]],
    task_text: str,
) -> tuple[dict[str, str], dict[str, int]]:
    """Build readable input documents for a GDPval task from the trace's file-inspection outputs."""
    paths = gdpval_input_paths(task_text)
    cutoff = modifying_call_index(calls)
    end = cutoff if cutoff is not None and cutoff > 0 else len(calls)
    inspection = calls[:end]
    outputs_by_name: dict[str, list[str]] = {}
    all_outputs: list[str] = []
    seen_outputs: set[str] = set()
    for name, args, output in inspection:
        if name != "bash" or not output or len(output) < 120:
            continue
        command = str(args.get("command") or "")
        if command.strip().startswith(("ls ", "cd /home/user && ls")) and "python" not in command:
            continue
        if output not in seen_outputs:
            seen_outputs.add(output)
            all_outputs.append(output)
        for path in paths:
            base = posixpath.basename(path)
            if base and (base in command or base in output):
                outputs_by_name.setdefault(path, []).append(output)
    files: dict[str, str] = {}
    stats: dict[str, int] = {}
    for path in paths:
        chunks = outputs_by_name.get(path)
        if not chunks and len(paths) == 1:
            chunks = all_outputs
        if not chunks and all_outputs:
            chunks = all_outputs
        text = "\n\n".join(chunk for chunk in dict.fromkeys(chunks or []))
        if not text:
            text = f"(trace inspection output for {posixpath.basename(path)} was unavailable)\n"
        if len(text) > 250_000:
            text = text[:250_000] + "\n[truncated]\n"
        data = _render_doc(path, text)
        files[path] = "base64:" + base64.b64encode(data).decode("ascii")
        stats[path] = len(data)
    return files, stats
