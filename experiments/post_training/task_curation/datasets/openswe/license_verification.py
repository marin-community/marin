# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-task base-commit licence verification over one OpenSWE source file's keep rows.

Ruling 2026-11-26 5:16 AM (coordinator): verify each mismatched repo's licence file bytes
at every distinct task base_commit against the pinned-commit file; identical bytes
covered; different or missing typed exclusions; never guess.

The pinned evidence is the repo-level sweep's recorded per-repo state (the located
licence-file paths and the pinned-commit sha256s). A multi-file repo compares the
sweep's canonical pick: root-level beats nested, then the canonical-name rank
(licence > licence.md > licence.txt > copying > other), path as the tiebreak — the
rule validated 308/308 against the openswe_oss verification artifact. The openswe_oss
verification ran over its own keep rows (21,137 covered / 2,927 changed / 314 missing
/ 1 unlocated); this module is the same verification for the sibling source file, and
the gap-filler for the never-landed original script.

A keep-only release stages from the verification: the covered upstream rows verbatim,
each carrying its licence partition evidence and the verification kind.
"""

import hashlib
import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.openswe.sources import (
    UPSTREAM_DATASET,
    UPSTREAM_REVISION,
)

LOGGER = logging.getLogger(__name__)

PARTITION_URI = (
    "s3://marin-us-east-02a/marin/rl-data/atlas/openswe-license-sweep/2026.11.18.1/openswe-task-partition.json"
)
SWEEP_RESULTS_URI = (
    "s3://marin-us-east-02a/marin/rl-data/atlas/openswe-license-sweep/2026.11.18.1/openswe-license-results.json"
)
UPSTREAM_PIN = f"{UPSTREAM_DATASET}@{UPSTREAM_REVISION}"

VERIFICATION_RULE = (
    "ruling 2026-11-26 5:16 AM (coordinator): verify each mismatched repo license file bytes at every "
    "distinct task base_commit against the pinned-commit file; identical bytes covered; different or "
    "missing typed exclusions; never guess"
)

COVERED = "covered"
LICENSE_CHANGED = "license_changed_at_base_commit"
LICENSE_MISSING = "license_missing_at_base_commit"
PINNED_UNLOCATED = "pinned_evidence_unlocated"

PARTITION_PINNED = "partition_pinned_evidence"
BYTE_IDENTICAL = "base_commit_byte_identical"

# The canonical-name rank the sweep's pick applies after the depth preference: an
# exact licence file beats its .md, then .txt, then COPYING, then anything else.
_NAME_PENALTY = {
    "license": 0,
    "licence": 0,
    "license.md": 1,
    "licence.md": 1,
    "license.txt": 2,
    "licence.txt": 2,
    "copying": 3,
    "copying.txt": 3,
}
_UNRANKED_PENALTY = 4


def pick_license_file(paths: list[str]) -> str:
    """The sweep's canonical comparison file for a repo: shallowest, best-ranked name, path tiebreak."""
    return sorted(
        paths,
        key=lambda path: (path.count("/"), _NAME_PENALTY.get(path.rsplit("/", 1)[-1].lower(), _UNRANKED_PENALTY), path),
    )[0]


@dataclass(frozen=True)
class SweepRepo:
    """One repo's pinned licence evidence from the repo-level sweep's results."""

    repo: str
    pinned_commit: str
    license_files: tuple[str, ...]
    pinned_sha256: dict[str, str]


def read_sweep_repos(results: dict) -> dict[str, SweepRepo]:
    """Parse the sweep results into per-repo pinned evidence, keyed by repo."""
    repos: dict[str, SweepRepo] = {}
    for repo, record in results["repos"].items():
        pinned = record["pinned_commit"]
        digests: dict[str, str] = {}
        for evidence in record.get("evidence", []):
            if evidence.get("kind") != "license_file":
                continue
            prefix = f"https://github.com/{repo}/blob/{pinned}/"
            if not evidence["url"].startswith(prefix):
                raise ValueError(f"sweep licence evidence URL does not match the pinned commit: {evidence['url']}")
            path = evidence["url"][len(prefix) :]
            digests[path] = evidence["sha256"]
        repos[repo] = SweepRepo(
            repo=repo,
            pinned_commit=pinned,
            license_files=tuple(record.get("license_files") or ()),
            pinned_sha256=digests,
        )
    return repos


def fetch_license_bytes(repo: str, commit: str, path: str) -> bytes | None:
    """Fetch the licence file bytes at one commit; None when the commit has no file there."""
    import requests  # noqa: PLC0415

    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=60)
        except requests.RequestException as error:
            if attempt == 2:
                raise ValueError(f"the licence fetch failed after retries: {url}: {error}") from error
            time.sleep(2**attempt)
            continue
        if response.status_code == 404:
            return None
        if response.status_code == 200:
            return response.content
        if attempt == 2:
            raise ValueError(f"the licence fetch failed: {url}: HTTP {response.status_code}")
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def verify_keep_rows(
    partition: dict,
    sweep: dict[str, SweepRepo],
    source_file: str,
    *,
    fetch: Callable[[str, str, str], bytes | None] = fetch_license_bytes,
) -> dict:
    """Verify one source file's keep rows into the verification artifact document.

    Rows whose base_commit is the sweep's pinned commit are covered by the partition's
    pinned evidence without any fetch. Every other row's repo compares its canonical
    licence file's bytes at the row's base commit against the pinned-commit digest:
    identical bytes covered, different bytes a licence change, a missing file a licence
    gap — typed exclusions either way. A repo the sweep never located is unlocated.
    """
    keep = [row for row in partition["keep"] if row["source_file"] == source_file]
    rows_by_repo: dict[str, list[dict]] = {}
    for row in keep:
        rows_by_repo.setdefault(row["repo"], []).append(row)

    rows_out: list[dict] = []
    repos_verified: set[str] = set()
    repos_unlocated: list[str] = []
    for repo in sorted(rows_by_repo):
        record = sweep.get(repo)
        pinned_commit = rows_by_repo[repo][0]["repo_pinned_commit"]
        if any(row["repo_pinned_commit"] != pinned_commit for row in rows_by_repo[repo]):
            raise ValueError(f"the partition pins {repo} at more than one commit")
        if record is None or not record.license_files:
            repos_unlocated.append(repo)
            for row in rows_by_repo[repo]:
                rows_out.append(_verification_row(row, PINNED_UNLOCATED, PINNED_UNLOCATED))
            continue
        if record.pinned_commit != pinned_commit:
            raise ValueError(
                f"the partition pins {repo} at {pinned_commit[:12]} but the sweep pinned "
                f"{record.pinned_commit[:12]}; the licence evidence is pinned to its commit"
            )
        path = pick_license_file(list(record.license_files))
        if path not in record.pinned_sha256:
            raise ValueError(f"the sweep records no pinned digest for {repo}:{path}")
        pinned_sha = record.pinned_sha256[path]
        for row in rows_by_repo[repo]:
            if row["base_commit"] == pinned_commit:
                rows_out.append(_verification_row(row, COVERED, PARTITION_PINNED))
                continue
            fetched = fetch(repo, row["base_commit"], path)
            base_sha = None if fetched is None else hashlib.sha256(fetched).hexdigest()
            if base_sha == pinned_sha:
                verdict = COVERED
            elif base_sha is None:
                verdict = LICENSE_MISSING
            else:
                verdict = LICENSE_CHANGED
            repos_verified.add(repo)
            rows_out.append(
                _verification_row(
                    row,
                    verdict,
                    {
                        "base_commit_sha256": base_sha,
                        "license_path": path,
                        "pinned_commit": pinned_commit,
                        "pinned_sha256": pinned_sha,
                    },
                )
            )

    totals = Counter(row["verdict"] for row in rows_out)
    return {
        "partition": PARTITION_URI,
        "repos_unlocated": repos_unlocated,
        "repos_verified": len(repos_verified),
        "rows": rows_out,
        "rule": VERIFICATION_RULE,
        "source_file": source_file,
        "totals": {
            "covered": totals[COVERED],
            "keep_rows": len(rows_out),
            "license_changed_at_base_commit": totals[LICENSE_CHANGED],
            "license_missing_at_base_commit": totals[LICENSE_MISSING],
            "pinned_evidence_unlocated": totals[PINNED_UNLOCATED],
        },
        "upstream_pin": UPSTREAM_PIN,
    }


def _verification_row(partition_row: dict, verdict: str, evidence) -> dict:
    return {
        "base_commit": partition_row["base_commit"],
        "evidence": evidence,
        "instance_id": partition_row["instance_id"],
        "repo": partition_row["repo"],
        "repo_pinned_commit": partition_row["repo_pinned_commit"],
        "verdict": verdict,
    }


def covered_instance_ids(verification: dict) -> set[str]:
    """The verified population: the rows the verification covered."""
    return {row["instance_id"] for row in verification["rows"] if row["verdict"] == COVERED}


def stage_keep_only_rows(
    verification: dict,
    partition: dict,
    source_file: str,
    upstream_rows: list[dict],
    output_root: Path,
) -> dict:
    """Stage the keep-only release rows: the covered upstream records verbatim.

    Each row carries its licence partition evidence (the partition row's fields) plus
    the verification kind and the base-commit digest when the verification fetched
    bytes. The upstream join is 1:1 on instance_id and fails closed on a gap or a
    duplicate: the licence verification binds exactly this population.
    """
    keep_rows = {row["instance_id"]: row for row in partition["keep"] if row["source_file"] == source_file}
    verdicts = {row["instance_id"]: row for row in verification["rows"]}
    covered = covered_instance_ids(verification)
    upstream_by_id: dict[str, dict] = {}
    for row in upstream_rows:
        instance_id = row["instance_id"]
        if instance_id in upstream_by_id:
            raise ValueError(f"the upstream source file repeats instance_id {instance_id}")
        upstream_by_id[instance_id] = row
    missing = sorted(covered - upstream_by_id.keys())
    if missing:
        raise ValueError(f"the upstream source file does not carry {len(missing)} covered rows: {missing[:5]}")

    output_root.mkdir(parents=True, exist_ok=True)
    staged = 0
    with (output_root / f"{source_file.removesuffix('.jsonl')}-keep-only.jsonl").open("w") as stream:
        for instance_id in sorted(covered):
            row = dict(upstream_by_id[instance_id])
            partition_row = keep_rows[instance_id]
            verdict_row = verdicts[instance_id]
            if verdict_row["verdict"] != COVERED:  # pragma: no cover - covered by construction
                raise ValueError(f"verification row {instance_id} is not covered")
            evidence = verdict_row["evidence"]
            fetched = isinstance(evidence, dict)
            row["license_partition"] = {
                "base_commit_sha256": evidence["base_commit_sha256"] if fetched else None,
                "repo_license_ids": partition_row["repo_license_ids"],
                "repo_pinned_commit": partition_row["repo_pinned_commit"],
                "repo_rule": partition_row["repo_rule"],
                "repo_verdict": partition_row["repo_verdict"],
                "verification": BYTE_IDENTICAL if fetched else PARTITION_PINNED,
            }
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            staged += 1

    totals = verification["totals"]
    manifest = {
        "admission_boundary": PARTITION_URI,
        "excluded_by_verification": {
            "license_changed_at_base_commit": totals["license_changed_at_base_commit"],
            "license_missing_at_base_commit": totals["license_missing_at_base_commit"],
            "pinned_evidence_unlocated": totals["pinned_evidence_unlocated"],
        },
        "rows": staged,
        "source_file": source_file,
        "upstream": {"dataset_id": UPSTREAM_DATASET, "revision": UPSTREAM_REVISION},
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def load_upstream_rows(source_file: str) -> list[dict]:
    """The pinned upstream source file's rows, from the pinned revision.

    Splits on raw newline bytes only: the problem statements carry Unicode line
    separators that str.splitlines would treat as record boundaries.
    """
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = hf_hub_download(UPSTREAM_DATASET, source_file, revision=UPSTREAM_REVISION, repo_type="dataset")
    return [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line.strip()]


def main() -> None:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-file", required=True, help="The upstream source file to verify (e.g. openswe_other.jsonl)."
    )
    parser.add_argument("--partition", default=PARTITION_URI, help="The keep/drop task partition URI.")
    parser.add_argument("--sweep-results", default=SWEEP_RESULTS_URI, help="The repo-level sweep results URI.")
    parser.add_argument("--output", required=True, type=Path, help="Write the verification artifact JSON here.")
    parser.add_argument("--stage-release-root", type=Path, help="Also stage the keep-only release rows here.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from rigging.filesystem.s3_compat import configure_coreweave_s3  # noqa: PLC0415

    configure_coreweave_s3()

    partition = json.loads(StoragePath(args.partition).read_text())
    sweep = read_sweep_repos(json.loads(StoragePath(args.sweep_results).read_text()))
    LOGGER.info("verifying %s keep rows over %d sweep repos", args.source_file, len(sweep))
    verification = verify_keep_rows(partition, sweep, args.source_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(verification, indent=1, sort_keys=True) + "\n")
    LOGGER.info("totals: %s", json.dumps(verification["totals"], sort_keys=True))
    if args.stage_release_root is not None:
        upstream = load_upstream_rows(args.source_file)
        manifest = stage_keep_only_rows(verification, partition, args.source_file, upstream, args.stage_release_root)
        LOGGER.info(
            "staged keep-only release: %s", json.dumps({k: manifest[k] for k in ("rows", "source_file")}, sort_keys=True)
        )


if __name__ == "__main__":
    raise SystemExit(main())
