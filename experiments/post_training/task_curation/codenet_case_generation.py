# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Oracle-driven hidden-case generation for the pinned codenet-python-v4 population.

The exclusion claim: only 3 hidden cases per task; the oracle exists — regenerate
20+ cases per task by fuzzing inputs through the oracle. This driver is Stage A
of the ruled campaign (DESIGN-hidden-case-regeneration.md, coordinator ruling
2026-12-01 msg ff0b7b4a): per task it decodes the pinned oracle, mutates the
existing cases' inputs under a token-shape-preserving engine with structural
self-consistency and output-diversity gates, validates every candidate through
the oracle (the verifier's own timeout, byte-identical on a second run), and
seals a content-addressed shard manifest the Stage B repair binds by digest.
The oracle is the generator: no model calls anywhere in the loop.
"""

import argparse
import base64
import hashlib
import json
import random
import re
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

TARGET_CASES = 24
CASE_FLOOR = 20
SAME_OUTPUT_CAP = 3
ORACLE_TIMEOUT_SEC = 30.0
ROW_TIME_BUDGET_SEC = 180.0
"""The oracle wall-clock one task may consume before its shortfall is recorded."""
ORACLE_MEMORY_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
"""Each oracle run's address-space cap: a mutated input must never let a pinned
solution allocate the pod out from under the shard (the cgroup OOM kills the
whole task, not just the subprocess)."""
_ORACLE_B64 = re.compile(r"printf '%s' '([A-Za-z0-9+/=]+)'")
_COUNT_TOKEN = re.compile(r"^(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class RowCases:
    path: str
    cases: tuple[tuple[str, str], ...]
    shortfall: int
    note: str | None = None


def oracle_program(solve_sh: str) -> str | None:
    """The pinned oracle's python program, decoded from the golden's embedded payload."""
    match = _ORACLE_B64.search(solve_sh)
    if match is None:
        return None
    try:
        return base64.b64decode(match.group(1)).decode()
    except (ValueError, UnicodeDecodeError):
        return None


def _tokens(line: str) -> list[str]:
    return line.split()


def _classify(token: str) -> str:
    if _COUNT_TOKEN.match(token):
        return "int"
    try:
        float(token)
        return "float"
    except ValueError:
        return "word"


def _count_header_positions(lines: list[list[str]]) -> set[tuple[int, int]]:
    """Positions whose token functions as a count header the seed's structure confirms.

    A single-token first line whose value equals a structural count of the rest of
    the input (the remaining line count, the next line's token count, or the total
    line count) is a count header: value mutations never touch it, so the mutated
    input keeps the seed's declared shape.
    """
    positions: set[tuple[int, int]] = set()
    if len(lines) < 2:
        return positions
    first = lines[0]
    if len(first) == 1 and _COUNT_TOKEN.match(first[0]):
        value = int(first[0])
        rest = lines[1:]
        counts = {len(rest)}
        if rest:
            counts.add(len(rest[0]))
        counts.add(sum(len(line) for line in rest))
        if value in counts:
            positions.add((0, 0))
    return positions


def structural_check(candidate: str, seed: str) -> bool:
    """The mutated input keeps the seed's declared shape: line count, per-line token
    counts, and every count header's value."""
    candidate_lines = [_tokens(line) for line in candidate.strip("\n").split("\n")]
    seed_lines = [_tokens(line) for line in seed.strip("\n").split("\n")]
    if len(candidate_lines) != len(seed_lines):
        return False
    for candidate_row, seed_row in zip(candidate_lines, seed_lines, strict=True):
        if len(candidate_row) != len(seed_row):
            return False
    for line, position in _count_header_positions(seed_lines):
        if candidate_lines[line][position] != seed_lines[line][position]:
            return False
    return True


def mutate(seed: str, rng: random.Random) -> str:
    """One value-preserving-shape mutation of a seed input."""
    lines = [_tokens(line) for line in seed.strip("\n").split("\n")]
    frozen = _count_header_positions(lines)
    observed: dict[tuple[int, int, int], int] = {}
    for line_index, line in enumerate(lines):
        for token_index, token in enumerate(line):
            if (line_index, token_index) in frozen or _classify(token) != "int":
                continue
            observed[(line_index, token_index)] = int(token)
    if observed:
        high = max(observed.values())
        low = min(observed.values())
    else:
        high = low = 0
    out_lines = []
    for line_index, line in enumerate(lines):
        out_tokens = []
        for token_index, token in enumerate(line):
            if (line_index, token_index) in frozen or (line_index, token_index) not in observed:
                out_tokens.append(token)
                continue
            roll = rng.random()
            if roll < 0.15:
                value = 1
            elif roll < 0.3:
                value = high
            elif roll < 0.75:
                value = rng.randint(max(1, low), max(1, high))
            else:
                value = max(1, high * 2)
            out_tokens.append(str(value))
        out_lines.append(" ".join(out_tokens))
    return "\n".join(out_lines) + "\n"


def run_oracle(program: str, stdin: str, timeout: float) -> str | None:
    """The oracle's stdout for one candidate input, or None when it fails the gate."""

    def cap_memory() -> None:
        # Linux (the in-region runner) honors RLIMIT_AS; macOS reservations exceed any
        # cap we would set, so the dev boxes run uncapped and rely on the timeout.
        if sys.platform != "linux":
            return
        resource.setrlimit(resource.RLIMIT_AS, (ORACLE_MEMORY_LIMIT_BYTES, ORACLE_MEMORY_LIMIT_BYTES))

    try:
        first = subprocess.run(
            ["python3", "-c", program],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=cap_memory,
        )
    except (subprocess.TimeoutExpired, MemoryError, ValueError):
        return None
    if first.returncode != 0 or not first.stdout:
        return None
    try:
        second = subprocess.run(
            ["python3", "-c", program],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=cap_memory,
        )
    except (subprocess.TimeoutExpired, MemoryError, ValueError):
        return None
    if second.returncode != 0 or second.stdout != first.stdout:
        return None
    return first.stdout


def generate_row(
    path: str,
    seeds: list[str],
    program: str,
    rng: random.Random,
    target: int = TARGET_CASES,
    floor: int = CASE_FLOOR,
    timeout: float = ORACLE_TIMEOUT_SEC,
    time_budget: float = ROW_TIME_BUDGET_SEC,
) -> RowCases:
    """The regenerated case set for one task, with its measured shortfall."""
    started = time.monotonic()

    def out_of_budget() -> bool:
        return time.monotonic() - started > time_budget

    cases: dict[str, str] = {}
    output_counts: dict[str, int] = {}
    trivial = 0
    for seed in seeds:
        if out_of_budget():
            break
        output = run_oracle(program, seed, timeout)
        if output is not None:
            cases[seed] = output
            output_counts[output] = output_counts.get(output, 0) + 1
    attempts = 0
    stagnation = 0
    while len(cases) < target and attempts < 400 and stagnation < 60 and not out_of_budget():
        attempts += 1
        seed = rng.choice(seeds)
        candidate = mutate(seed, rng)
        if not structural_check(candidate, seed) or candidate in cases:
            stagnation += 1
            continue
        output = run_oracle(program, candidate, timeout)
        if output is None:
            stagnation += 1
            continue
        if output_counts.get(output, 0) >= SAME_OUTPUT_CAP:
            trivial += 1
            stagnation += 1
            continue
        cases[candidate] = output
        output_counts[output] = output_counts.get(output, 0) + 1
        stagnation = 0
    ordered = sorted(cases.items())
    shortfall = max(0, floor - len(ordered))
    note = None
    if shortfall:
        distinct = len(output_counts)
        reason = "time budget exhausted" if out_of_budget() else f"{attempts} attempts"
        note = f"shortfall: {len(ordered)} cases, {distinct} distinct outputs, {trivial} degenerate-rejected ({reason})"
    elif len(output_counts) <= 2 and len(ordered) > 2:
        note = f"low diversity: {len(ordered)} cases, {len(output_counts)} distinct outputs"
    return RowCases(path=path, cases=tuple(ordered), shortfall=shortfall, note=note)


def case_digest(payload: str) -> str:
    return hashlib.sha256(payload.encode()).hexdigest()


def read_release_rows(release_repo: str, revision: str, indices: list[int] | None = None) -> list[dict]:
    """The release rows, optionally narrowed to one shard's indices before materializing."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    local = hf_hub_download(release_repo, "tasks.parquet", repo_type="dataset", revision=revision)
    table = pq.read_table(local)
    if indices is not None:
        table = table.take(indices)
    return table.to_pylist()


def shard_paths(total: int, shard_index: int, shard_count: int) -> list[int]:
    if shard_count <= 0 or shard_index >= shard_count:
        raise ValueError(f"shard {shard_index} of {shard_count} is out of range")
    return [index for index in range(total) if index % shard_count == shard_index]


def release_row_count(parquet_path: str) -> int:
    """The release parquet's row count, read from metadata alone."""
    return pq.read_metadata(parquet_path).num_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--release-repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output", required=True, help="The shard manifest's object-storage URI (JSONL).")
    parser.add_argument("--seed-salt", default="codenet-case-regeneration-v1")
    parser.add_argument(
        "--row-budget",
        type=float,
        default=ROW_TIME_BUDGET_SEC,
        help="The oracle wall-clock one task may consume (the supplemental pass raises this).",
    )
    parser.add_argument(
        "--only-paths",
        default=None,
        help="A JSON array of row paths: restrict the shard to these rows (the supplemental pass's selection).",
    )
    args = parser.parse_args()

    configure_coreweave_s3()

    if "://" not in args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    StoragePath(args.output + ".started.json").write_bytes(
        json.dumps(
            {
                "source_id": args.source_id,
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "release_repo": args.release_repo,
                "revision": args.revision,
            },
            indent=1,
        ).encode()
    )
    if args.only_paths:
        wanted = set(json.loads(StoragePath(args.only_paths).read_bytes()))
        rows = [row for row in read_release_rows(args.release_repo, args.revision) if row["path"] in wanted]
    else:
        rows = read_release_rows(args.release_repo, args.revision)
    indices = shard_paths(len(rows), args.shard_index, args.shard_count)
    rows = [rows[index] for index in indices]
    chunk: list[str] = []
    summary = {"generated_rows": 0, "shortfall_rows": 0, "ungeneratable_rows": 0, "rows": len(rows), "chunks": 0}
    ungeneratable: dict[str, str] = {}

    def flush_chunk() -> None:
        if not chunk:
            return
        body = "\n".join(chunk) + "\n"
        StoragePath(f"{args.output}.chunk-{summary['chunks']:04d}.jsonl").write_bytes(body.encode())
        summary["chunks"] += 1
        chunk.clear()

    try:
        for row in rows:
            path = row["path"]
            spec = json.loads(row["task_spec"])
            resources = spec.get("resources") or {}
            verifier = resources.get("verifier") or []
            inputs = sorted(
                item["path"]
                for item in verifier
                if isinstance(item, dict) and str(item.get("path", "")).startswith("tests/inputs/input_")
            )

            def content(items: list[dict], wanted: str) -> str | None:
                for item in items:
                    if item.get("path") == wanted:
                        payload = (item.get("source") or {}).get("content_base64")
                        if payload is None:
                            return None
                        return base64.b64decode(payload).decode(errors="replace")
                return None

            solve_sh = content(resources.get("oracle") or [], "solution/solve.sh")
            program = oracle_program(solve_sh) if solve_sh else None
            seeds = []
            if program is not None:
                for input_path in inputs:
                    seed = content(verifier, input_path)
                    if seed is not None and seed.strip():
                        seeds.append(seed)
            if program is None:
                ungeneratable[path] = "oracle payload did not decode"
                summary["ungeneratable_rows"] += 1
                continue
            if not seeds:
                ungeneratable[path] = "no seed cases"
                summary["ungeneratable_rows"] += 1
                continue
            rng = random.Random(f"{args.seed_salt}:{path}")
            result = generate_row(path, seeds, program, rng, time_budget=args.row_budget)
            record = {
                "path": path,
                "cases": [
                    {"input_sha256": case_digest(stdin), "output_sha256": case_digest(stdout)}
                    for stdin, stdout in result.cases
                ],
                "inputs": [stdin for stdin, _ in result.cases],
                "outputs": [stdout for _, stdout in result.cases],
                "shortfall": result.shortfall,
                "note": result.note,
            }
            summary["generated_rows"] += 1
            if result.shortfall:
                summary["shortfall_rows"] += 1
            chunk.append(json.dumps(record))
            if len(chunk) >= 25:
                flush_chunk()
    finally:
        flush_chunk()
    header = {
        "source_id": args.source_id,
        "release_repo": args.release_repo,
        "revision": args.revision,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "seed_salt": args.seed_salt,
        "target_cases": TARGET_CASES,
        "case_floor": CASE_FLOOR,
        "ungeneratable": ungeneratable,
        **summary,
    }
    StoragePath(args.output + ".header.json").write_bytes(json.dumps(header, indent=1).encode())
    print(json.dumps({"artifact_uri": args.output, **{k: v for k, v in summary.items() if k != "rows"}}, indent=1))


if __name__ == "__main__":
    main()
