# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the MEnvData-SWE cohort document from the audit, overlap and image-lock artifacts.

Two modes share one serialization:

- ``--build`` runs in region: it reads the pinned file, the contributor archive's candidate ids and
  the three artifacts (`audit/licenses.json`, `overlap/overlap.json`, `images/images.json`), writes
  the cohort document to the artifact root, and prints it one record per line.
- ``--assemble LOG`` rebuilds the identical document from those printed lines, so the committed file
  is a faithful copy of what the in-region job produced rather than a hand-merged document.
"""

import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import requests
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

# The pin is declared twice on purpose: this script produces the cohort file that
# `datasets/menvdata_swe.py` loads at import, so importing the declaration here would be circular.
REPO = "ernie-research/MEnvData-SWE"
REVISION = "edfaa7bf15ada849c3bd63f55a5e3ab9e85359c2"
DATA_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/swe-images.jsonl"
ZIP_URL = "https://github.com/user-attachments/files/37028260/MEnvData-SWE-cohorts.zip"
OUT_ROOT = "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1"
COHORT_ENTRY = re.compile(r"^MEnvData-SWE-cohorts/cohorts/menvdata_swe_(?P<language>[a-z+]+)_cohort\.json$")
FOLDER_LANGUAGE = {
    "c": "C",
    "cpp": "C++",
    "go": "Go",
    "java": "Java",
    "javascript": "JavaScript",
    "php": "PHP",
    "python": "Python",
    "ruby": "Ruby",
    "rust": "Rust",
    "typescript": "TypeScript",
}
CONTRIBUTOR = "@HEYWEIREN"
ARCHIVE = "https://github.com/user-attachments/files/37028260/MEnvData-SWE-cohorts.zip"
DATASETS = Path(__file__).resolve().parents[2] / "datasets"
RECORD_KINDS = frozenset(
    {"META", "CANDIDATE", "RECEIPT", "BAN", "LICENSE_EXCLUDED", "OVERLAP_SOURCE", "DUPLICATE", "UNAVAILABLE"}
)
LOG_PREFIX = re.compile(r"^\[[^\]]*\] task=[^|]*\| ?")


def _download(url: str) -> bytes:
    response = requests.get(url, timeout=600)
    response.raise_for_status()
    return response.content


def read_candidates() -> dict[str, list[str]]:
    """Candidate instance ids per language, from the contributor archive's cohort files."""
    languages: dict[str, list[str]] = {}
    with zipfile.ZipFile(io.BytesIO(_download(ZIP_URL))) as archive:
        for info in archive.infolist():
            match = COHORT_ENTRY.match(info.filename)
            if match is None:
                continue
            document = json.loads(archive.read(info).decode("utf-8"))
            languages[FOLDER_LANGUAGE[match.group("language")]] = list(document["instance_ids"])
    return languages


def read_pinned() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Instance id to repository, base commit and image reference, from the pinned file."""
    repositories: dict[str, str] = {}
    commits: dict[str, str] = {}
    images: dict[str, str] = {}
    payload = _download(DATA_URL)
    with io.BytesIO(payload) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            instance = str(row.get("instance_id"))
            repositories[instance] = str(row.get("repo"))
            commits[instance] = str(row.get("base_commit"))
            declared = str(row.get("image_name"))
            images[instance] = declared if "/" in declared else f"mcatwj/{declared}"
    return repositories, commits, images


def _record(line: str) -> str:
    """The payload of one printed record, with the harness prefix removed."""
    match = LOG_PREFIX.match(line)
    return line[match.end() :] if match else line


def serialize(document: dict) -> list[str]:
    """The cohort document as one record per line, so a log round trip is lossless."""
    lines = [
        "META "
        + json.dumps(
            {key: document[key] for key in ("upstream", "revision", "contributor_handle", "contributor_archive")},
            sort_keys=True,
        )
    ]
    for language, ids in sorted(document["candidate_instance_ids"].items()):
        for instance in ids:
            lines.append(f"CANDIDATE {language} {instance}")
    for key, record in sorted(document["retained_repository_receipts"].items()):
        lines.append("RECEIPT " + json.dumps({"key": key, **record}, sort_keys=True))
    for key, record in sorted(document["banned_repositories"].items()):
        lines.append("BAN " + json.dumps({"key": key, **record}, sort_keys=True))
    for instance in document["banned_instance_ids"]:
        lines.append(f"LICENSE_EXCLUDED {instance}")
    for source, record in sorted(document["overlap_sources"].items()):
        lines.append("OVERLAP_SOURCE " + json.dumps({"source": source, **record}, sort_keys=True))
    for instance in document["overlap_instance_ids"]:
        lines.append(f"DUPLICATE {instance}")
    for instance in document["unavailable_instance_ids"]:
        lines.append(f"UNAVAILABLE {instance}")
    return lines


def assemble(lines: list[str]) -> dict:
    """The cohort document from its printed records, rejecting anything it does not recognise."""
    document: dict = {
        "candidate_instance_ids": defaultdict(set),
        "retained_repository_receipts": {},
        "banned_repositories": {},
        "banned_instance_ids": set(),
        "overlap_sources": {},
        "overlap_instance_ids": set(),
        "unavailable_instance_ids": set(),
    }
    seen: Counter = Counter()
    skipped = 0
    for raw in lines:
        line = _record(raw).strip()
        if not line:
            continue
        kind, _, rest = line.partition(" ")
        if kind not in RECORD_KINDS:
            skipped += 1
            continue
        seen[kind] += 1
        if kind == "META":
            document.update(json.loads(rest))
        elif kind == "CANDIDATE":
            language, instance = rest.split(" ", 1)
            document["candidate_instance_ids"][language].add(instance)
        elif kind == "RECEIPT":
            record = json.loads(rest)
            key = record.pop("key")
            document["retained_repository_receipts"][key] = record
        elif kind == "BAN":
            record = json.loads(rest)
            key = record.pop("key")
            document["banned_repositories"][key] = record
        elif kind == "LICENSE_EXCLUDED":
            document["banned_instance_ids"].add(rest)
        elif kind == "OVERLAP_SOURCE":
            record = json.loads(rest)
            document["overlap_sources"][record.pop("source")] = record
        elif kind == "DUPLICATE":
            document["overlap_instance_ids"].add(rest)
        elif kind == "UNAVAILABLE":
            document["unavailable_instance_ids"].add(rest)
        else:
            raise AssertionError(kind)
    document["candidate_instance_ids"] = {
        language: sorted(ids) for language, ids in sorted(document["candidate_instance_ids"].items())
    }
    document["banned_instance_ids"] = sorted(document["banned_instance_ids"])
    document["overlap_instance_ids"] = sorted(document["overlap_instance_ids"])
    document["unavailable_instance_ids"] = sorted(document["unavailable_instance_ids"])
    print("RECORD_KINDS", dict(sorted(seen.items())), "SKIPPED_LINES", skipped, file=sys.stderr)
    return document


def _file_of(evidence_url: str) -> str:
    """The licence file's name; its URL is the repository commit path plus this name."""
    return evidence_url.rsplit("/", 1)[-1] if evidence_url else ""


def build() -> dict:
    """The cohort document, from the pinned file and the three in-region artifacts."""
    configure_coreweave_s3()
    candidates = read_candidates()
    repositories, commits, image_names = read_pinned()
    licenses = json.loads(StoragePath(f"{OUT_ROOT}/audit/licenses.json").read_bytes())
    overlap = json.loads(StoragePath(f"{OUT_ROOT}/overlap/overlap.json").read_bytes())
    images = json.loads((DATASETS / "menvdata_swe_images.json").read_text())

    receipts = licenses["repositories"]
    banned_keys = {key for key, record in receipts.items() if record["verdict"] == "banned"}
    banned_repositories = {
        key: {
            "license_id": receipts[key]["license_id"] or "missing",
            "reason": receipts[key]["reason"],
            "file": _file_of(receipts[key]["evidence_url"]),
            "sha256": receipts[key]["sha256"],
            "quote": receipts[key]["quote"],
        }
        for key in sorted(banned_keys)
    }
    retained_receipts = {
        key: {
            "license_id": record["license_id"],
            "file": _file_of(record["evidence_url"]),
        }
        for key, record in sorted(receipts.items())
        if record["verdict"] == "retained"
    }
    candidate_ids = {instance for ids in candidates.values() for instance in ids}
    banned_instances = sorted(
        instance
        for instance, repo in repositories.items()
        if instance in candidate_ids and f"{repo}@{commits[instance]}" in banned_keys
    )
    overlapped = {instance for ids in overlap["excluded_instance_ids"].values() for instance in ids}
    overlap_ids = sorted(overlapped & candidate_ids)
    missing_refs = set(images.get("missing", []))
    unavailable = sorted(
        instance
        for instance, reference in image_names.items()
        if instance in candidate_ids and reference in missing_refs
    )
    return {
        "upstream": REPO,
        "revision": REVISION,
        "contributor_handle": CONTRIBUTOR,
        "contributor_archive": ARCHIVE,
        "candidate_instance_ids": {language: sorted(ids) for language, ids in sorted(candidates.items())},
        "retained_repository_receipts": dict(sorted(retained_receipts.items())),
        "banned_repositories": dict(sorted(banned_repositories.items())),
        "banned_instance_ids": banned_instances,
        "overlap_sources": {
            source: {
                "revision": record.get("revision"),
                "identities": record.get("identities"),
                "overlapping_identities": record.get("overlapping_identities"),
                "excluded_instances": record.get("excluded_instances"),
            }
            for source, record in overlap["comparisons"].items()
            if "error" not in record
        },
        "overlap_instance_ids": overlap_ids,
        "unavailable_instance_ids": unavailable,
    }


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--assemble":
        log = Path(sys.argv[2]).read_text()
        document = assemble(log.splitlines())
        Path(sys.argv[3]).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
        return
    document = build()
    StoragePath(f"{OUT_ROOT}/cohort.json").write_bytes(json.dumps(document, indent=1, sort_keys=True).encode())
    for line in serialize(document):
        print(line)


if __name__ == "__main__":
    main()
