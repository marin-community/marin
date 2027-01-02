# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit every MEnvData-SWE repository at its pinned base_commit and write the licence receipts.

Runs inside an Iris CPU job on the marin cluster. Reads the pinned dataset file and the contributor
archive's candidate ids itself, fetches each repository's licence at the row's own commit, classifies
it, and writes one receipt per repository commit. Bans are copyleft, source-available, share-alike,
non-commercial and unestablished or missing licences.

Marin's canonical `finestore.rl.licenses` policy decides whether an id is permissive, and this audit
adds the ingestion brief's stricter bans on top: share-alike data licences are on Marin's allowed
list for data but are banned here, and an id the canonical list does not know is banned rather than
reviewed. The receipt records the ids the file states, so a later pass can re-decide.
"""

import hashlib
import io
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import StrEnum

import requests
from finestore.rl.licenses import ALLOWED_LICENSES
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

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
LICENSE_FILES = (
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "LICENSE.rst",
    "LICENSE.rdoc",
    "LICENSE-MIT",
    "LICENSE-MIT.md",
    "LICENSE-MIT.txt",
    "LICENSE-APACHE",
    "LICENSE-2.0.txt",
    "APACHE-LICENSE-2.0.txt",
    "MIT-LICENSE",
    "MIT-LICENSE.md",
    "MIT-LICENSE.txt",
    "COPYING",
    "COPYING.md",
    "COPYING.txt",
    "COPYRIGHT",
    "COPYRIGHT.txt",
    "UNLICENSE",
    "LICENCE",
    "LICENCE.md",
    "LICENCE.txt",
    "License",
    "License.md",
    "License.txt",
    "license",
    "license.md",
    "license.txt",
    "licence",
)
MANIFESTS = ("package.json", "Cargo.toml", "composer.json", "pyproject.toml", "setup.py", "setup.cfg")
MANIFEST_ALIASES = {
    "mit license": "MIT",
    "mit": "MIT",
    "apache license 2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "apache-2": "Apache-2.0",
    "bsd": "BSD-3-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-3": "BSD-3-Clause",
    "new bsd": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-2": "BSD-2-Clause",
    "simplified bsd": "BSD-2-Clause",
    "isc": "ISC",
    "unlicense": "Unlicense",
    "cc0-1.0": "CC0-1.0",
    "mpl-2.0": "MPL-2.0",
    "gpl-2.0": "GPL-2.0",
    "gpl-3.0": "GPL-3.0",
    "lgpl-2.1": "LGPL-2.1",
    "lgpl-3.0": "LGPL-3.0",
    "agpl-3.0": "AGPL-3.0",
    "epl-2.0": "EPL-2.0",
    "epl-1.0": "EPL-1.0",
    "php-3.01": "PHP-3.01",
    "mulanpsl-2.0": "MulanPSL-2.0",
    "wtfpl": "WTFPL",
    "zlib": "Zlib",
    "bsl-1.0": "BSL-1.0",
    "ncsa": "NCSA",
    "postgresql": "PostgreSQL",
}
COPYLEFT_PREFIXES = ("GPL", "LGPL", "AGPL", "MPL", "EPL", "CDDL", "OSL", "CPL", "EUPL", "IPL", "CPAL", "RPL")
SOURCE_AVAILABLE_TOKENS = ("BUSL", "SSPL", "ELASTIC-2", "COMMONS-CLAUSE", "DSAL", "RSAL", "POLYFORM")
SHARE_ALIKE_PREFIXES = ("CC-BY-SA",)
NON_COMMERCIAL_PREFIXES = ("CC-BY-NC",)
USER_AGENT = "marin-atlas-menvdata-license-audit"
CONCURRENCY = 4
FETCH_ATTEMPTS = 6
QUOTE_LIMIT = 200
MAX_LICENSE_BYTES = 200_000
HTTP_UNREADABLE = -1


class Verdict(StrEnum):
    RETAINED = "retained"
    BANNED = "banned"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class Finding:
    """One licence the file states, and where in the file it first appears."""

    spdx: str
    quote: str
    position: int


@dataclass(frozen=True)
class Receipt:
    """One repository commit's licence evidence and verdict."""

    repo: str
    base_commit: str
    verdict: Verdict
    reason: str
    license_ids: str | None
    evidence_url: str
    sha256: str
    quote: str
    findings: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.repo}@{self.base_commit}"

    def to_record(self) -> dict:
        return {
            "license_id": self.license_ids,
            "verdict": str(self.verdict),
            "reason": self.reason,
            "evidence_url": self.evidence_url,
            "sha256": self.sha256,
            "quote": self.quote,
            "findings": list(self.findings),
        }


@dataclass
class Census:
    """What the pinned file and the candidate archive say about each instance."""

    language: Mapping[str, str] = field(default_factory=dict)
    repo: Mapping[str, str] = field(default_factory=dict)
    commit: Mapping[str, str] = field(default_factory=dict)


class ManifestUnreadable(Exception):
    """A package manifest that cannot be parsed, which is not the same as declaring no licence."""


def fetch(url: str, *, attempts: int = FETCH_ATTEMPTS) -> tuple[int, bytes]:
    """The URL's status and body, retrying transport failures and provider throttling."""
    delay = 1.0
    for _ in range(attempts):
        try:
            response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
            if response.status_code in (200, 404):
                return response.status_code, response.content
            if response.status_code not in (429, 500, 502, 503, 504):
                return response.status_code, response.content
        except requests.RequestException:
            pass
        time.sleep(delay)
        delay = min(delay * 2, 30.0)
    return HTTP_UNREADABLE, b""


def _quote_for(head: str, needle: str) -> str:
    for line in head.splitlines():
        if needle.lower() in line.lower() and line.strip():
            return line.strip()[:QUOTE_LIMIT]
    lines = head.strip().splitlines()
    return lines[0][:QUOTE_LIMIT] if lines else ""


def classify_text(text: str) -> list[Finding]:
    """Every licence a licence file's text states, with its position in the file.

    The position decides which licence the file leads with: a file that enumerates historical or
    bundled licences still names its own licence first.
    """
    head = text[:MAX_LICENSE_BYTES]
    lowered = head.lower()
    found: list[Finding] = []

    def add(spdx: str, needle: str) -> None:
        if any(existing.spdx == spdx for existing in found):
            return
        position = lowered.find(needle.lower())
        found.append(Finding(spdx, _quote_for(head, needle), position if position >= 0 else len(lowered)))

    for match in re.finditer(r"SPDX-License-Identifier:\s*([A-Za-z0-9.\-+ ]+)", head):
        for part in re.split(r"\s+(?:OR|AND)\s+|[/|]", match.group(1).strip()):
            if part.strip():
                add(part.strip(), "SPDX-License-Identifier")

    if "gnu affero general public license" in lowered:
        add("AGPL-3.0", "GNU AFFERO GENERAL PUBLIC LICENSE")
    if "gnu lesser general public license" in lowered:
        add("LGPL-2.1" if "version 2.1" in lowered else "LGPL-3.0", "GNU LESSER GENERAL PUBLIC LICENSE")
    if "gnu library general public license" in lowered:
        add("LGPL-2.0", "GNU LIBRARY GENERAL PUBLIC LICENSE")
    if "gnu general public license" in lowered:
        add("GPL-3.0" if "version 3" in lowered else "GPL-2.0", "GNU GENERAL PUBLIC LICENSE")
    if "mozilla public license" in lowered:
        add("MPL-2.0", "Mozilla Public License")
    if "eclipse public license" in lowered:
        add("EPL-2.0" if "2.0" in lowered else "EPL-1.0", "Eclipse Public License")
    if "business source license" in lowered:
        add("BUSL-1.1", "Business Source License")
    if "server side public license" in lowered:
        add("SSPL-1.0", "Server Side Public License")
    if "attribution-noncommercial" in lowered or "noncommercial" in lowered:
        add("CC-BY-NC-4.0", "NonCommercial")
    if "attribution-sharealike" in lowered:
        add("CC-BY-SA-4.0", "Attribution-ShareAlike")
    if "attribution 4.0 international" in lowered:
        add("CC-BY-4.0", "Attribution 4.0 International")
    if "creative commons attribution 4.0" in lowered:
        add("CC-BY-4.0", "Creative Commons Attribution 4.0")
    if "cc0 1.0" in lowered or "creative commons zero" in lowered:
        add("CC0-1.0", "CC0 1.0 Universal")
    if "apache license" in lowered and "version 2.0" in lowered:
        add("Apache-2.0", "Apache License")
    if "apache license" in lowered and "version 1.1" in lowered:
        add("Apache-1.1", "Apache License")
    if "apache software license" in lowered and "2.0" in lowered:
        add("Apache-2.0", "Apache Software License")
    if "boost software license" in lowered:
        add("BSL-1.0", "Boost Software License")
    if "mulan permissive software license" in lowered:
        add("MulanPSL-2.0", "Mulan Permissive Software License")
    if "university of illinois/ncsa" in lowered:
        add("NCSA", "University of Illinois/NCSA")
    if "php license" in lowered:
        add("PHP-3.01", "PHP License")
    if "do what the fuck you want" in lowered:
        add("WTFPL", "DO WHAT THE FUCK YOU WANT")
    if "permission is hereby granted, free of charge" in lowered and "the software is provided" in lowered:
        add("MIT", "Permission is hereby granted, free of charge")
    if "redistribution and use in source and binary forms" in lowered:
        if "neither the name" in lowered:
            add("BSD-3-Clause", "Redistribution and use in source and binary forms")
        else:
            add("BSD-2-Clause", "Redistribution and use in source and binary forms")
    if "permission to use, copy, modify, and/or distribute this software" in lowered:
        add("ISC", "Permission to use, copy, modify, and/or distribute this software")
    if "this is free and unencumbered software released into the public domain" in lowered:
        add("Unlicense", "free and unencumbered software released into the public domain")
    if "altered source versions must be plainly marked" in lowered:
        add("Zlib", "altered source versions must be plainly marked")
    return found


def declared_ids(path: str, text: str) -> list[str]:
    """Licence ids a package manifest declares, as written."""
    if path in ("package.json", "composer.json"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ManifestUnreadable(f"{path} is not valid JSON: {error}") from error
        value = data.get("license")
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [item for item in value if isinstance(item, str)]
        if isinstance(value, dict) and isinstance(value.get("type"), str):
            return [value["type"]]
        return [
            entry["type"] if isinstance(entry, dict) else entry
            for entry in data.get("licenses") or []
            if isinstance(entry, (str, dict))
        ]
    if path == "Cargo.toml":
        match = re.search(r"^\s*license\s*=\s*\"([^\"]+)\"", text, re.MULTILINE)
        return [match.group(1)] if match else []
    if path in ("pyproject.toml", "setup.cfg"):
        match = re.search(r"^\s*license\s*=\s*(?:\{[^}]*text\s*=\s*)?[\"']([^\"'}]+)[\"']", text, re.MULTILINE)
        return [match.group(1).strip()] if match else []
    if path == "setup.py":
        match = re.search(r"license\s*=\s*[\"']([^\"']+)[\"']", text)
        return [match.group(1)] if match else []
    return []


def manifest_findings(path: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for position, declared in enumerate(declared_ids(path, text)):
        for part in re.split(r"\s+(?:OR|AND)\s+|[()]", declared):
            part = part.strip()
            if not part or part.upper().startswith("SEE LICENSE"):
                continue
            normalised = part.lower().replace(" ", "-")
            spdx = MANIFEST_ALIASES.get(part.lower()) or MANIFEST_ALIASES.get(normalised) or part
            if any(existing.spdx == spdx for existing in findings):
                continue
            findings.append(Finding(spdx, f'{path}: license = "{part}"', position))
    return findings


def ban_reason(spdx: str) -> str | None:
    """The reason an id is banned, or None when Marin admits it and no stricter ban applies."""
    upper = spdx.upper().replace("_", "-")
    if any(upper.startswith(prefix) for prefix in SHARE_ALIKE_PREFIXES):
        return f"share-alike {spdx}"
    if any(upper.startswith(prefix) for prefix in NON_COMMERCIAL_PREFIXES):
        return f"non-commercial {spdx}"
    if any(upper.startswith(prefix) for prefix in SOURCE_AVAILABLE_TOKENS):
        return f"source-available {spdx}"
    if any(upper.startswith(prefix) for prefix in COPYLEFT_PREFIXES):
        return f"copyleft {spdx}"
    if upper in {license_id.upper() for license_id in ALLOWED_LICENSES}:
        return None
    return f"unestablished {spdx}"


def verdict_for(findings: Iterable[Finding]) -> tuple[Verdict, str, str | None]:
    """The verdict, ban reason and licence id a receipt reports, decided by the leading licence."""
    ordered = list(findings)
    if not ordered:
        return Verdict.BANNED, "missing: no license file or declared license", None
    primary = min(ordered, key=lambda finding: finding.position)
    license_ids = ", ".join(finding.spdx for finding in ordered)[:160]
    reason = ban_reason(primary.spdx)
    if reason is not None:
        return Verdict.BANNED, reason, license_ids
    return Verdict.RETAINED, "", license_ids


def audit_repo(repo: str, base_commit: str) -> Receipt:
    findings: list[Finding] = []
    evidence_url = ""
    sha256 = ""
    quote = ""
    unreadable = False
    for name in LICENSE_FILES:
        url = f"https://raw.githubusercontent.com/{repo}/{base_commit}/{name}"
        status, body = fetch(url)
        if status == HTTP_UNREADABLE:
            unreadable = True
            continue
        if status != 200 or not body.strip():
            continue
        head = body.decode("utf-8", "replace")
        findings = classify_text(head)
        evidence_url = url
        sha256 = hashlib.sha256(body).hexdigest()
        quote = min(findings, key=lambda finding: finding.position).quote if findings else ""
        break
    if not findings and not unreadable:
        for name in MANIFESTS:
            url = f"https://raw.githubusercontent.com/{repo}/{base_commit}/{name}"
            status, body = fetch(url)
            if status == HTTP_UNREADABLE:
                unreadable = True
                continue
            if status != 200:
                continue
            try:
                declared = manifest_findings(name, body.decode("utf-8", "replace"))
            except ManifestUnreadable as error:
                return Receipt(repo, base_commit, Verdict.UNREADABLE, str(error), None, url, "", "")
            if declared:
                findings = declared
                evidence_url = url
                sha256 = hashlib.sha256(body).hexdigest()
                quote = min(declared, key=lambda finding: finding.position).quote
                break
    if unreadable and not findings:
        return Receipt(
            repo,
            base_commit,
            Verdict.UNREADABLE,
            "the repository could not be read from its pinned commit",
            None,
            "",
            "",
            "",
        )
    verdict, reason, license_ids = verdict_for(findings)
    return Receipt(
        repo,
        base_commit,
        verdict,
        reason,
        license_ids,
        evidence_url,
        sha256,
        quote,
        tuple(finding.spdx for finding in findings),
    )


def read_candidate_languages() -> dict[str, str]:
    """Instance id to language, from the contributor archive's per-language cohort files.

    The archive is untrusted and only names the candidate ids; its converted tasks and its licence
    verdicts are never read.
    """
    response = requests.get(ZIP_URL, timeout=300)
    response.raise_for_status()
    languages: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for info in archive.infolist():
            match = COHORT_ENTRY.match(info.filename)
            if match is None:
                continue
            document = json.loads(archive.read(info).decode("utf-8"))
            ids = document["instance_ids"]
            print("ARCHIVE", info.filename, FOLDER_LANGUAGE[match.group("language")], len(ids), flush=True)
            for instance in ids:
                languages[instance] = FOLDER_LANGUAGE[match.group("language")]
    return languages


def read_census() -> Census:
    """Language, repository and base commit of every pinned row."""
    response = requests.get(DATA_URL, timeout=600)
    response.raise_for_status()
    census = Census()
    with io.BytesIO(response.content) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            instance = str(row.get("instance_id"))
            census.language[instance] = str(row.get("language"))
            census.repo[instance] = str(row.get("repo"))
            census.commit[instance] = str(row.get("base_commit"))
    return census


def audit_all(pairs: Iterable[tuple[str, str]]) -> dict[str, Receipt]:
    receipts: dict[str, Receipt] = {}
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {pool.submit(audit_repo, repo, commit): (repo, commit) for repo, commit in pairs}
        for done, future in enumerate(as_completed(futures), start=1):
            receipt = future.result()
            receipts[receipt.key] = receipt
            if done % 200 == 0:
                print("PROGRESS", done, len(futures), flush=True)
    return receipts


def per_language(candidates: Mapping[str, str], census: Census, receipts: Mapping[str, Receipt]) -> dict:
    """Every candidate's journey from its language to a licence verdict, per language."""
    counts: dict[str, Counter] = defaultdict(Counter)
    unreadable: dict[str, list[str]] = defaultdict(list)
    for instance, language in candidates.items():
        counts[language]["candidate"] += 1
        declared = census.language.get(instance)
        if declared is None:
            counts[language]["missing_from_pin"] += 1
            continue
        if declared.lower() != language.lower():
            counts[language]["language_mismatch"] += 1
            continue
        counts[language]["language_matched"] += 1
        repo, commit = census.repo.get(instance), census.commit.get(instance)
        receipt = receipts.get(f"{repo}@{commit}") if repo and commit else None
        if receipt is None:
            counts[language]["unattributed_repo"] += 1
            continue
        if receipt.verdict is Verdict.RETAINED:
            counts[language]["retained"] += 1
        elif receipt.verdict is Verdict.BANNED:
            counts[language]["license_excluded"] += 1
        else:
            counts[language]["unreadable"] += 1
            unreadable[receipt.key].append(instance)
    return {
        "per_language": {language: dict(count) for language, count in sorted(counts.items())},
        "unreadable": unreadable,
    }


def main() -> None:
    configure_coreweave_s3()
    candidates = read_candidate_languages()
    census = read_census()
    pairs = sorted({(census.repo[instance], census.commit[instance]) for instance in census.repo})
    print("REPO_COMMITS", len(pairs), "CANDIDATES", len(candidates), flush=True)
    receipts = audit_all(pairs)
    funnel = per_language(candidates, census, receipts)
    summary = {
        "repo_commits": len(receipts),
        "retained_repo_commits": sum(1 for r in receipts.values() if r.verdict is Verdict.RETAINED),
        "banned_repo_commits": sum(1 for r in receipts.values() if r.verdict is Verdict.BANNED),
        "unreadable_repo_commits": sum(1 for r in receipts.values() if r.verdict is Verdict.UNREADABLE),
        "per_language": funnel["per_language"],
        "unreadable": {key: len(ids) for key, ids in funnel["unreadable"].items()},
        "banned_license_counts": dict(
            Counter(
                (r.license_ids or "missing").split(",")[0] for r in receipts.values() if r.verdict is Verdict.BANNED
            ).most_common(20)
        ),
    }
    licenses = {
        "revision": REVISION,
        "audited_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repositories": {key: receipt.to_record() for key, receipt in sorted(receipts.items())},
    }
    StoragePath(f"{OUT_ROOT}/audit/licenses.json").write_bytes(json.dumps(licenses, indent=2, sort_keys=True).encode())
    print("SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("SUMMARY_END")
    for key, ids in sorted(funnel["unreadable"].items()):
        print("UNREADABLE", key, len(ids))


if __name__ == "__main__":
    main()
