# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit legacy TaskTrove C++ test packages for the fixtures and dependencies their tests need.

The legacy Stack C++ and Nemotron C++ cohorts ship a test translation unit and the instruction, and
the repository that the test was lifted from is not part of the package. A quoted include therefore
resolves only when the archive ships it or the instruction asks the solver to create it. This module
records every include that resolves to neither, the test framework each package uses and whether its
recipe installs that framework, and whether the test itself contains reference code.

Usage:

    python -m experiments.post_training.task_curation.datasets.tasktrove.cpp_package_audit \
        --config laion__exp_rpt_stack-cpp-v4 --config DCAgent__exp_rpt_nemotron-cpp --receipt-uri s3://…
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.language_census import archive_files

TASKTROVE_REPO = "open-thoughts/TaskTrove"
TASKTROVE_REVISION = "02923004846e4e73862c20962f823a6d05100e7a"
CPP_SUFFIXES = (".cpp", ".cc", ".cxx")
QUOTED_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
ANGLE_INCLUDE = re.compile(r"^\s*#\s*include\s+<([^>]+)>", re.MULTILINE)
APP_PATH = re.compile(r"(/app/[A-Za-z0-9_./+-]+)")
FRAMEWORKS = {
    "gtest": ("gtest/", "gmock/"),
    "doctest": ("doctest/",),
    "catch2": ("catch2/",),
    "boost_test": ("boost/test/",),
}
INSTALL_MARKERS = {
    "gtest": ("googletest", "gtest", "libgtest"),
    "doctest": ("doctest",),
    "catch2": ("catch2", "catch"),
    "boost_test": ("boost",),
}
SOLUTION_INCLUDE = re.compile(r'^\s*#\s*include\s+"solution', re.MULTILINE)
CLASS_HEADER = re.compile(r"\b(?:class|struct)\s+(\w+)[^;{]*\{")
REQUESTED_CLASS = re.compile(r"\b(?:class|struct)\s+`?(\w{3,})`?|`(\w{3,})`\s+(?:class|struct)")


@dataclass(frozen=True)
class PackageAudit:
    """One archive's fixture and verifier findings."""

    task_id: str
    frameworks: tuple[str, ...]
    uninstalled_frameworks: tuple[str, ...]
    missing_includes: tuple[str, ...]
    created_paths: tuple[str, ...]
    reference_in_tests: bool
    has_oracle: bool
    test_sources: int


@dataclass
class AuditReport:
    """Aggregate counts over one or more legacy C++ configs."""

    configs: tuple[str, ...]
    audits: list[PackageAudit] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[dict]] = field(default_factory=dict)

    def add(self, audit: PackageAudit) -> None:
        self.audits.append(audit)
        self.counts["tasks"] += 1
        self.counts["with_test_source"] += int(audit.test_sources > 0)
        self.counts["has_oracle"] += int(audit.has_oracle)
        self.counts["reference_in_tests"] += int(audit.reference_in_tests)
        for framework in audit.frameworks:
            self.counts[f"framework:{framework}"] += 1
        for framework in audit.uninstalled_frameworks:
            self.counts[f"framework_missing:{framework}"] += 1
            if len(self.examples.setdefault("uninstalled_frameworks", [])) < 20:
                self.examples["uninstalled_frameworks"].append({"task_id": audit.task_id, "framework": framework})
        if audit.missing_includes:
            self.counts["missing_fixtures"] += 1
            if len(self.examples.setdefault("missing_fixtures", [])) < 40:
                self.examples["missing_fixtures"].append(
                    {
                        "task_id": audit.task_id,
                        "missing": list(audit.missing_includes[:8]),
                        "created": list(audit.created_paths[:6]),
                    }
                )
        else:
            self.counts["all_includes_resolved"] += 1

    def receipt(self) -> dict:
        return {"configs": list(self.configs), "counts": dict(self.counts), "examples": self.examples}


def created_paths(instruction: str) -> set[str]:
    """The ``/app`` files an instruction asks the solver to create, relative to ``/app``."""
    return {path.removeprefix("/app/").rstrip(".") for path in APP_PATH.findall(instruction)}


def shipped_paths(files: Mapping[str, bytes]) -> set[str]:
    """The archive-relative paths the package ships outside its test directory."""
    paths = set()
    for name in files:
        if name.startswith(("setup_files/", "environment/")):
            paths.add(name.split("/", 1)[1])
    return paths


def test_frameworks(test_text: str) -> set[str]:
    """The test frameworks a translation unit's includes name."""
    includes = set(ANGLE_INCLUDE.findall(test_text)) | set(QUOTED_INCLUDE.findall(test_text))
    return {
        name
        for name, markers in FRAMEWORKS.items()
        if any(include.startswith(marker) for include in includes for marker in markers)
    }


def installed_frameworks(dockerfile: str) -> set[str]:
    """The test frameworks a package's recipe installs."""
    lowered = dockerfile.lower()
    return {name for name, markers in INSTALL_MARKERS.items() if any(marker in lowered for marker in markers)}


def missing_includes(test_text: str, created: set[str], shipped: set[str]) -> tuple[str, ...]:
    """Quoted includes that resolve neither to a solver-created file nor to a shipped file."""
    missing = []
    created_names = {path.rsplit("/", 1)[-1] for path in created}
    shipped_names = {path.rsplit("/", 1)[-1] for path in shipped}
    for include in QUOTED_INCLUDE.findall(test_text):
        base = include.rsplit("/", 1)[-1]
        if include in created or base in created_names or include in shipped or base in shipped_names:
            continue
        missing.append(include)
    return tuple(sorted(set(missing)))


def requested_class_names(instruction: str) -> set[str]:
    """The classes and structs an instruction asks the solver to implement."""
    return {first or second for first, second in REQUESTED_CLASS.findall(instruction)}


def contains_reference_code(instruction: str, test_text: str) -> bool:
    """Whether a test defines a class the task asks the solver to implement."""
    if SOLUTION_INCLUDE.search(test_text):
        return True
    requested = requested_class_names(instruction)
    return any(match.group(1) in requested for match in CLASS_HEADER.finditer(test_text))


def audit_package(task_id: str, files: Mapping[str, bytes]) -> PackageAudit:
    """Audit one archive's C++ test translation units against the files it ships."""
    instruction = files.get("instruction.md", b"").decode("utf-8", "replace")
    created = created_paths(instruction)
    shipped = shipped_paths(files)
    dockerfile = files.get("environment/Dockerfile", b"").decode("utf-8", "replace")
    tests = {
        name: blob.decode("utf-8", "replace")
        for name, blob in files.items()
        if name.startswith("tests/") and name.endswith(CPP_SUFFIXES)
    }
    frameworks: set[str] = set()
    missing: set[str] = set()
    reference = False
    for text in tests.values():
        frameworks |= test_frameworks(text)
        missing |= set(missing_includes(text, created, shipped))
        reference = reference or contains_reference_code(instruction, text)
    installed = installed_frameworks(dockerfile)
    return PackageAudit(
        task_id=task_id,
        frameworks=tuple(sorted(frameworks)),
        uninstalled_frameworks=tuple(sorted(frameworks - installed)),
        missing_includes=tuple(sorted(missing)),
        created_paths=tuple(sorted(created)),
        reference_in_tests=reference,
        has_oracle=any(name.startswith("solution/") for name in files),
        test_sources=len(tests),
    )


def audit_config(config: str, report: AuditReport) -> None:
    """Audit every task in one pinned TaskTrove config."""
    local = hf_hub_download(
        repo_id=TASKTROVE_REPO, filename=f"{config}/tasks.parquet", revision=TASKTROVE_REVISION, repo_type="dataset"
    )
    index = 0
    for batch in pq.ParquetFile(local).iter_batches(batch_size=64, columns=["task_binary"]):
        for row in batch.to_pylist():
            identifier = str(row.get("id") or row.get("path") or index)
            report.add(audit_package(identifier, archive_files(row["task_binary"])))
            index += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", action="append", required=True, help="TaskTrove config to audit; repeat for several cohorts"
    )
    parser.add_argument("--receipt-uri", default=None, type=str)
    args = parser.parse_args()
    report = AuditReport(configs=tuple(args.config))
    for config in args.config:
        audit_config(config, report)
    document = report.receipt()
    print(json.dumps({"counts": document["counts"], "examples": document["examples"]}, indent=1, sort_keys=True))
    if args.receipt_uri:
        StoragePath(args.receipt_uri).write_bytes(json.dumps(document, indent=1).encode(), auto_mkdir=True)


if __name__ == "__main__":
    main()
