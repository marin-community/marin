#!/usr/bin/env python3
"""Measure the RustEvo2 and Pascal-dialect releases in-region.

Reports the pinned files' schemas, row counts, toolchain and dialect histograms, the rows the
declared converter rejects, and the licence evidence digests. Everything runs inside the Iris job;
the Mac only reads this file.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from huggingface_hub import hf_hub_download

RUST_REPO = "SYSUSELab/RustEvo2"
RUST_REVISION = "e59b4dd19553fda93aeb1a34caacd1abf052e030"
PASCAL_REPO = "Tankoha/pascal-dialects-sft-v1"
PASCAL_REVISION = "b3628a1a4b9ee630581154002a87e62d6d3f4d11"

TOOLCHAINS = tuple(f"1.{minor}.0" for minor in range(71, 85))
CRATE_PINS = {
    ("bitflags", "2.4.0"),
    ("chrono", "0.4.30"),
    ("flate2", "1.0.26"),
    ("flate2", "1.0.27"),
    ("hyper", "0.14.25"),
    ("hyper", "1.5.1"),
    ("libc", "0.2.147"),
    ("libc", "0.2.167"),
    ("libc", "0.2.168"),
    ("log", "0.4.18"),
    ("nom", "7.1.2"),
    ("nom", "7.1.3"),
    ("rand", "0.8.4"),
    ("rand_core", "0.6.2"),
    ("rand_core", "0.6.4"),
    ("redox_syscall", "0.4.0"),
    ("rustix", "0.38.13"),
    ("rustix", "0.38.14"),
    ("rustix", "0.38.15"),
    ("rustix", "0.38.41"),
    ("rustix", "0.38.42"),
    ("rustls", "0.21.6"),
    ("rustls", "0.21.7"),
    ("textwrap", "0.15.1"),
    ("textwrap", "0.15.2"),
    ("textwrap", "0.16.0"),
    ("time", "0.3.28"),
    ("time", "0.3.29"),
    ("tokio", "1.30.0"),
    ("tokio", "1.32.0"),
    ("tokio", "1.43.0"),
}
DIALECT_MODES = {"objfpc", "fpc-delphi", "delphi"}
CODE_BLOCK = re.compile(r"```(?:pascal|delphi|pas|pp)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def fetch(repo: str, revision: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, revision=revision, repo_type="dataset")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as reader:
        while chunk := reader.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def measure_rust() -> dict:
    tasks_path = fetch(RUST_REPO, RUST_REVISION, "Dataset/RustEvo^2.json")
    apis_path = fetch(RUST_REPO, RUST_REVISION, "Dataset/APIDocs.json")
    rows = json.loads(open(tasks_path, encoding="utf-8").read())
    apis = json.loads(open(apis_path, encoding="utf-8").read())
    toolchains: Counter[str] = Counter()
    crates: Counter[str] = Counter()
    unpinned: Counter[str] = Counter()
    empty_tests = 0
    missing_fields: Counter[str] = Counter()
    wrapped = 0
    bare = 0
    change_types: Counter[str] = Counter()
    api_missing: Counter[str] = Counter()
    empty_test_idx: list[int] = []
    for row, api in zip(rows, apis, strict=False):
        for field in ("task_idx", "query", "function_signature", "code", "test_program"):
            value = row.get(field)
            if (field == "task_idx" and not isinstance(value, int)) or (
                field != "task_idx" and not (isinstance(value, str) and value.strip())
            ):
                missing_fields[field] += 1
        if not str(row.get("test_program") or "").strip():
            empty_tests += 1
            empty_test_idx.append(row.get("task_idx"))
        if "#[cfg(test)]" in str(row.get("test_program") or ""):
            wrapped += 1
        else:
            bare += 1
        change_types[str(api.get("change_type") or "")] += 1
        for field in ("crate", "name", "to_version", "from_version", "signature"):
            if not api.get(field):
                api_missing[field] += 1
        crate = api.get("crate")
        if isinstance(crate, str) and crate:
            pin = (crate, str(api.get("to_version") or ""))
            crates[f"{pin[0]} {pin[1]}"] += 1
            if pin not in CRATE_PINS:
                unpinned[f"{pin[0]} {pin[1]}"] += 1
        else:
            version = str(api.get("to_version") or "")
            toolchains[version] += 1
    versions_with_rows = sorted(toolchains)
    return {
        "rows": len(rows),
        "apis": len(apis),
        "row_keys": sorted(rows[0]) if rows else [],
        "api_keys": sorted(apis[0]) if apis else [],
        "standard_rows": sum(toolchains.values()),
        "crate_rows": sum(crates.values()),
        "toolchains": dict(sorted(toolchains.items())),
        "toolchains_needed": [version for version in TOOLCHAINS if toolchains.get(version)] or versions_with_rows,
        "unused_toolchains": [version for version in TOOLCHAINS if not toolchains.get(version)],
        "crates": dict(sorted(crates.items())),
        "crate_pins_not_vendored": dict(sorted(unpinned.items())),
        "missing_fields": dict(missing_fields),
        "empty_test_programs": empty_tests,
        "empty_test_task_idx": empty_test_idx[:20],
        "test_program_has_cfg_test": wrapped,
        "test_program_bare": bare,
        "change_types": dict(sorted(change_types.items())),
        "api_fields_missing": dict(api_missing),
        "readme_sha256": sha256_file(fetch(RUST_REPO, RUST_REVISION, "README.md")),
        "sample_row": {key: (value[:200] if isinstance(value, str) else value) for key, value in rows[0].items()},
        "sample_api": {key: (value[:300] if isinstance(value, str) else value) for key, value in apis[0].items()},
    }


def measure_pascal() -> dict:
    result: dict[str, object] = {}
    totals: Counter[str] = Counter()
    for split, filename in (("train", "data/v1.2/train.jsonl"), ("valid", "data/v1.2/valid.jsonl")):
        path = fetch(PASCAL_REPO, PASCAL_REVISION, filename)
        rows = 0
        dialects: Counter[str] = Counter()
        verified: Counter[str] = Counter()
        task_types: Counter[str] = Counter()
        classes: Counter[str] = Counter()
        keys: set[str] = set()
        missing: Counter[str] = Counter()
        no_blocks = 0
        sample = None
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            keys.update(row)
            if sample is None:
                sample = {
                    key: (value[:400] if isinstance(value, str) else value) for key, value in row.items()
                }
            dialects[str(row.get("dialect"))] += 1
            verified[str(row.get("verify"))] += 1
            task_types[str(row.get("task_type"))] += 1
            classes[str(row.get("class"))] += 1
            for field in ("id", "prompt", "answer", "expected_stdout"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    missing[field] += 1
            if not CODE_BLOCK.findall(str(row.get("answer") or "")):
                no_blocks += 1
        result[split] = {
            "rows": rows,
            "keys": sorted(keys),
            "dialects": dict(sorted(dialects.items())),
            "verify": dict(sorted(verified.items())),
            "task_types": dict(sorted(task_types.items(), key=lambda item: -item[1])),
            "classes": dict(sorted(classes.items())),
            "missing_fields": dict(missing),
            "answers_without_fenced_program": no_blocks,
            "supported_rows": sum(count for dialect, count in dialects.items() if dialect in DIALECT_MODES),
            "unsupported_rows": sum(count for dialect, count in dialects.items() if dialect not in DIALECT_MODES),
            "sample_row": sample,
        }
        totals.update(dialects)
    result["dialects_total"] = dict(sorted(totals.items()))
    result["readme_sha256"] = sha256_file(fetch(PASCAL_REPO, PASCAL_REVISION, "README.md"))
    result["license_sha256"] = sha256_file(fetch(PASCAL_REPO, PASCAL_REVISION, "LICENSE"))
    return result


def main() -> None:
    print(json.dumps({"rust": measure_rust(), "pascal": measure_pascal()}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
