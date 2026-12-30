# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit every MEnvData-SWE repository at its pinned base_commit and build the retained cohort.

Runs inside an Iris CPU job on the marin cluster. Reads the inspection artifact written by
`scratch/menvdata/inspect.py`, fetches each repository's license at the row's own base commit,
classifies it against Marin's canonical allowed set, and writes a per-repository receipt plus the
candidate/language/license funnel. Copyleft, source-available, share-alike, non-commercial and
unestablished or missing licenses are banned.
"""

import hashlib
import io
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from finestore.rl.licenses import ALLOWED_LICENSES

INSPECT_URI = "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1/inspect/detail.json"
ZIP_URL = "https://github.com/user-attachments/files/37028260/MEnvData-SWE-cohorts.zip"
COHORT_ENTRY = re.compile(r"^MEnvData-SWE-cohorts/cohorts/menvdata_swe_(?P<language>[a-z+]+)_cohort\.json$")
OUT_ROOT = "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1/audit"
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
MANIFESTS = (
    "package.json",
    "Cargo.toml",
    "composer.json",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
)
USER_AGENT = "marin-atlas-menvdata-license-audit"
CONCURRENCY = 4
QUOTE_LIMIT = 200
MAX_LICENSE_BYTES = 200_000

COPYLEFT_PREFIXES = ("GPL", "LGPL", "AGPL", "MPL", "EPL", "CDDL", "OSL", "CPL", "EUPL", "IPL", "CPAL", "RPL")
SOURCE_AVAILABLE_TOKENS = ("BUSL", "SSPL", "ELASTIC-2", "COMMONS-CLAUSE", "DSAL", "RSAL", "POLYFORM")
SHARE_ALIKE_PREFIXES = ("CC-BY-SA",)
NON_COMMERCIAL_PREFIXES = ("CC-BY-NC",)


def fetch(url: str, *, attempts: int = 6) -> tuple[int, bytes]:
    delay = 1.0
    for _ in range(attempts):
        try:
            response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
            if response.status_code in (200, 404):
                return response.status_code, response.content
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(delay)
                delay *= 2
                continue
            return response.status_code, response.content
        except requests.RequestException:
            time.sleep(delay)
            delay *= 2
    return 0, b""


def _quote_for(head: str, needle: str) -> str:
    for line in head.splitlines():
        if needle.lower() in line.lower() and line.strip():
            return line.strip()[:QUOTE_LIMIT]
    first = head.strip().splitlines()
    return first[0][:QUOTE_LIMIT] if first else ""


def classify_text(text: str) -> list[tuple[str, str, int]]:
    """SPDX id, quoted line and character position for every license a license file states.

    The position decides which license the file leads with: a file that enumerates historical or
    bundled licenses still names its own license first.
    """
    head = text[:MAX_LICENSE_BYTES]
    lowered = head.lower()
    found: list[tuple[str, str, int]] = []

    def add(spdx: str, needle: str) -> None:
        if all(existing != spdx for existing, _, _ in found):
            position = lowered.find(needle.lower())
            found.append((spdx, _quote_for(head, needle), position if position >= 0 else len(lowered)))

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


def _declared_ids(path: str, text: str) -> list[str]:
    """License ids a package manifest declares, as written, before normalization."""
    if path == "package.json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        ids: list[str] = []
        value = data.get("license")
        if isinstance(value, str):
            ids.append(value)
        elif isinstance(value, dict) and isinstance(value.get("type"), str):
            ids.append(value["type"])
        for entry in data.get("licenses") or []:
            if isinstance(entry, dict) and isinstance(entry.get("type"), str):
                ids.append(entry["type"])
            elif isinstance(entry, str):
                ids.append(entry)
        return ids
    if path == "Cargo.toml":
        match = re.search(r"^\s*license\s*=\s*\"([^\"]+)\"", text, re.MULTILINE)
        return [match.group(1)] if match else []
    if path == "composer.json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        value = data.get("license")
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [item for item in value if isinstance(item, str)]
        return []
    if path in ("pyproject.toml", "setup.cfg"):
        match = re.search(r"^\s*license\s*=\s*(?:\{[^}]*text\s*=\s*)?[\"']([^\"'}]+)[\"']", text, re.MULTILINE)
        return [match.group(1).strip()] if match else []
    if path == "setup.py":
        match = re.search(r"license\s*=\s*[\"']([^\"']+)[\"']", text)
        return [match.group(1)] if match else []
    return []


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


def manifest_findings(path: str, text: str) -> list[tuple[str, str, int]]:
    findings: list[tuple[str, str, int]] = []
    for position, declared in enumerate(_declared_ids(path, text)):
        for part in re.split(r"\s+(?:OR|AND)\s+|[()]", declared):
            part = part.strip()
            if not part or part.upper().startswith("SEE LICENSE"):
                continue
            candidate = part.lower().replace(" ", "-")
            spdx = MANIFEST_ALIASES.get(part.lower()) or MANIFEST_ALIASES.get(candidate) or part
            if all(existing != spdx for existing, _, _ in findings):
                findings.append((spdx, f'{path}: license = "{part}"', position))
    return findings


def _ban_reason(spdx: str) -> str | None:
    upper = spdx.upper().replace("_", "-")
    if upper in {license_id.upper() for license_id in ALLOWED_LICENSES}:
        return None
    if any(upper.startswith(prefix) for prefix in SOURCE_AVAILABLE_TOKENS):
        return f"source-available {spdx}"
    if any(upper.startswith(prefix) for prefix in SHARE_ALIKE_PREFIXES):
        return f"share-alike {spdx}"
    if any(upper.startswith(prefix) for prefix in NON_COMMERCIAL_PREFIXES):
        return f"non-commercial {spdx}"
    if any(upper.startswith(prefix) for prefix in COPYLEFT_PREFIXES):
        return f"copyleft {spdx}"
    return f"unestablished {spdx}"


def verdict_for(findings: list[tuple[str, str, int]]) -> tuple[str, str, str | None]:
    """Verdict from the license the file leads with, and the id the receipt reports.

    A file that also enumerates historical, vendored or bundled licenses records them beside the
    primary license, so a review can see them without the primary license deciding the verdict.
    """
    if not findings:
        return "banned", "missing: no license file or declared license", None
    primary, _, _ = min(findings, key=lambda item: item[2])
    license_id = ", ".join(spdx for spdx, _, _ in findings)[:160]
    reason = _ban_reason(primary)
    if reason is not None:
        return "banned", reason, license_id
    return "retained", "", license_id


def audit(repo: str, base_commit: str) -> dict:
    record = {
        "repo": repo,
        "base_commit": base_commit,
        "evidence_url": "",
        "sha256": "",
        "quote": "",
        "findings": [],
        "license_id": None,
        "verdict": "banned",
        "reason": "",
    }
    findings: list[tuple[str, str, int]] = []
    unreachable = False
    for name in LICENSE_FILES:
        url = f"https://raw.githubusercontent.com/{repo}/{base_commit}/{name}"
        status, body = fetch(url)
        if status == 200 and body.strip():
            head = body.decode("utf-8", "replace")
            findings = classify_text(head)
            record["evidence_url"] = url
            record["sha256"] = hashlib.sha256(body).hexdigest()
            record["quote"] = (
                min(findings, key=lambda item: item[2])[1] if findings else head.strip().splitlines()[0][:QUOTE_LIMIT]
            )
            break
        if status == 0:
            unreachable = True
    if not findings:
        for name in MANIFESTS:
            url = f"https://raw.githubusercontent.com/{repo}/{base_commit}/{name}"
            status, body = fetch(url)
            if status == 0:
                unreachable = True
            if status != 200:
                continue
            text = body.decode("utf-8", "replace")
            declared = manifest_findings(name, text)
            if declared:
                findings = declared
                record["evidence_url"] = url
                record["sha256"] = hashlib.sha256(body).hexdigest()
                record["quote"] = declared[0][1]
                break
    if unreachable and not findings:
        record["verdict"] = "unreachable"
        record["reason"] = "the repository could not be read from its pinned commit"
        record["license_id"] = None
        return record
    verdict, reason, license_id = verdict_for(findings)
    record["findings"] = [spdx for spdx, _, _ in findings]
    record["verdict"] = verdict
    record["reason"] = reason
    record["license_id"] = license_id
    return record


FOLDER_LANGUAGE = {
    "c": "C",
    "cpp": "C++",
    "c++": "C++",
    "go": "Go",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "php": "PHP",
    "python": "Python",
    "ruby": "Ruby",
    "rust": "Rust",
    "typescript": "TypeScript",
    "ts": "TypeScript",
}


def candidate_languages() -> tuple[dict[str, str], dict]:
    """Instance id to language, from the contributor archive's per-language cohort files.

    The archive is untrusted and only names the candidate ids; its converted tasks and license
    verdicts are never read.
    """
    response = requests.get(ZIP_URL, timeout=300)
    response.raise_for_status()
    languages: dict[str, str] = {}
    shape: dict = {"entries": [], "document_keys": {}, "per_file": {}}
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            shape["entries"].append(info.filename)
            match = COHORT_ENTRY.match(info.filename)
            if match is None:
                continue
            document = json.loads(archive.read(info).decode("utf-8"))
            shape["document_keys"][info.filename] = sorted(document.keys()) if isinstance(document, dict) else "list"
            if not isinstance(document, dict):
                continue
            ids = document.get("instance_ids") or []
            shape["per_file"][info.filename] = len(ids)
            for instance in ids:
                if isinstance(instance, str) and instance:
                    languages[instance] = FOLDER_LANGUAGE.get(match.group("language"), match.group("language"))
    return languages, shape


def main() -> None:
    from rigging.filesystem.s3_compat import configure_coreweave_s3
    from rigging.filesystem.storage_path import StoragePath

    configure_coreweave_s3()
    detail = json.loads(StoragePath(INSPECT_URI).read_bytes())
    candidate_lang, shape = candidate_languages()
    print("ARCHIVE_SHAPE", json.dumps(shape, sort_keys=True)[:4000])
    pairs = sorted({(str(repo), str(commit)) for repo, commit in detail["repo_commits"]})
    audits: dict[tuple[str, str], dict] = {}
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {pool.submit(audit, repo, commit): (repo, commit) for repo, commit in pairs}
        for done, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            audits[(record["repo"], record["base_commit"])] = record
            if done % 200 == 0:
                print("PROGRESS", done, len(pairs), flush=True)

    instance_languages = {str(key): str(value) for key, value in detail["instance_languages"].items()}
    instance_repos = {str(key): str(value) for key, value in detail["instance_repos"].items()}
    instance_commits = {str(key): str(value) for key, value in detail["instance_commits"].items()}

    per_language: dict[str, Counter] = defaultdict(Counter)
    retained: dict[str, list[str]] = defaultdict(list)
    banned_ids: dict[str, list[str]] = defaultdict(list)
    unreachable_ids: dict[str, list[str]] = defaultdict(list)
    excluded_reasons: Counter = Counter()
    for instance, language in candidate_lang.items():
        per_language[language]["candidate"] += 1
        declared = instance_languages.get(instance)
        if declared is None:
            per_language[language]["missing_from_pin"] += 1
            continue
        if declared.lower() != language.lower():
            per_language[language]["language_mismatch"] += 1
            continue
        per_language[language]["language_matched"] += 1
        repo = instance_repos.get(instance)
        commit = instance_commits.get(instance)
        record = audits.get((repo, commit)) if repo and commit else None
        if record is None:
            per_language[language]["unattributed_repo"] += 1
            continue
        if record["verdict"] == "banned":
            per_language[language]["license_excluded"] += 1
            excluded_reasons[
                record["reason"].split(" ")[0] + ":" + (record["license_id"] or "missing").split(",")[0]
            ] += 1
            banned_ids[f"{repo}@{commit}"].append(instance)
        elif record["verdict"] == "retained":
            per_language[language]["retained"] += 1
            retained[language].append(instance)
        else:
            per_language[language]["unreachable"] += 1
            unreachable_ids[f"{repo}@{commit}"].append(instance)

    banned_repos = {
        f"{record['repo']}@{record['base_commit']}": f"{record['license_id'] or 'missing'}: {record['reason']}"
        for record in audits.values()
        if record["verdict"] == "banned"
    }
    summary = {
        "candidates": len(candidate_lang),
        "archive_per_file": shape["per_file"],
        "repo_commits": len(audits),
        "retained_repo_commits": sum(1 for record in audits.values() if record["verdict"] == "retained"),
        "unreachable_repo_commits": sum(1 for record in audits.values() if record["verdict"] == "unreachable"),
        "banned_repo_commits": len(banned_repos),
        "per_language": {language: dict(counts) for language, counts in sorted(per_language.items())},
        "banned_license_counts": dict(
            Counter(
                (record["license_id"] or "missing").split(",")[0]
                for record in audits.values()
                if record["verdict"] == "banned"
            ).most_common(30)
        ),
        "excluded_row_reasons": dict(excluded_reasons.most_common(30)),
        "retained_total": sum(len(ids) for ids in retained.values()),
        "sample_banned": dict(list(banned_repos.items())[:10]),
    }

    licenses = {
        "revision": detail["revision"],
        "audited_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repositories": {
            f"{record['repo']}@{record['base_commit']}": {
                key: value for key, value in record.items() if key not in ("repo", "base_commit")
            }
            for _, record in sorted(audits.items())
        },
    }
    cohort = {
        "revision": detail["revision"],
        "retained_instance_ids": {language: sorted(ids) for language, ids in sorted(retained.items())},
        "banned_repositories": dict(sorted(banned_repos.items())),
        "banned_instance_ids": {key: sorted(ids) for key, ids in sorted(banned_ids.items())},
    }
    StoragePath(f"{OUT_ROOT}/licenses.json").write_bytes(json.dumps(licenses, indent=2, sort_keys=True).encode())
    StoragePath(f"{OUT_ROOT}/cohort.json").write_bytes(json.dumps(cohort, indent=2, sort_keys=True).encode())

    print("SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("SUMMARY_END")
    for language, ids in sorted(retained.items()):
        for instance in sorted(ids):
            print("ID", language, instance)
    for key, reason in sorted(banned_repos.items()):
        print("BAN", key, "|", reason)
    for key, ids in sorted(unreachable_ids.items()):
        print("UNREACHABLE", key, len(ids))
    for record in sorted(audits.values(), key=lambda item: (item["repo"], item["base_commit"])):
        if record["verdict"] == "retained":
            print(
                "KEEP",
                f"{record['repo']}@{record['base_commit']}",
                "|",
                record["license_id"],
                "|",
                record["sha256"][:16],
                "|",
                record["evidence_url"],
            )


if __name__ == "__main__":
    main()
