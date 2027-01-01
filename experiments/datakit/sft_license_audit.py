# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the pinned dataset licence of every Datakit SFT source, in region.

For every source ``all_sft_sources()`` declares, resolve the repository its own
conversion step reads first, read that repository's card metadata at the pin
(following a rename to its canonical repository), and score the declared licence
through the canonical ``finestore.rl.licenses`` verdict. The run records a
per-source row (pin, declared licence, licence name, verdict, teacher lineage
parsed from the registry name) and writes the whole audit to the scratch prefix,
so the registry change that follows cites pinned evidence instead of a remembered
claim.

Run beside the source bucket on ``cw-us-east-02a``.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from finestore.rl.licenses import LicenseVerdict, license_verdict
from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from marin.datakit.download.massive import HF_REVISION as MASSIVE_REVISION
from marin.datakit.sft_sources import SFT_REGISTRATIONS, all_sft_sources, primary_source_pin
from rigging.filesystem.storage_path import StoragePath

DEFAULT_OUT = "s3://marin-us-east-02a/marin/scratch/atlas-manager/sft-251-backfill/20261229/sft-license-audit.json"
ROW_PREFIX = "AUDIT-ROW "
SUMMARY_PREFIX = "AUDIT-SUMMARY "

# Sources whose download is a plain URL rather than a pinned Hub row dataset: the licence
# is the upstream dataset's own card, read at the pinned provenance revision because the
# pipeline pins both the tarball version and the Hub card commit.
UPSTREAM_ORIGINS: dict[str, tuple[str, str | None]] = {
    "massive_function_calling": ("AmazonScience/massive", MASSIVE_REVISION),
}

# The generating model each registry family's traces came from, parsed from the
# source name. A family without an entry declares no teacher.
TEACHER_FAMILIES: dict[str, str] = {
    "penfever-traces/glm52-terminus2": "zai-org/GLM-5.2",
    "penfever-traces/minimax-m27-131k": "MiniMaxAI/MiniMax-M2.7",
    "penfever-traces/qwen35-122b-32k": "Qwen/Qwen3.5-122B",
    "penfever-traces/qwen35-122b-131k-opencode": "Qwen/Qwen3.5-122B",
    "open_swe_traces/v1_0/openhands/minimax_m25": "MiniMaxAI/MiniMax-M2.5",
    "open_swe_traces/v1_0/openhands/qwen35_122b": "Qwen/Qwen3.5-122B",
    "open_swe_traces/v1_0/sweagent/minimax_m25": "MiniMaxAI/MiniMax-M2.5",
    "open_swe_traces/v1_0/sweagent/qwen35_122b": "Qwen/Qwen3.5-122B",
    "open_swe_traces/v1_1/minisweagent/qwen36_27b": "Qwen/Qwen3.6-27B",
    "open_swe_traces/v1_1/openhands/deepseek_v4_flash": "deepseek-ai/DeepSeek-V4-Flash",
    "open_swe_traces/v1_1/openhands/qwen36_27b": "Qwen/Qwen3.6-27B",
    "open_swe_traces/v1_1/sweagent/qwen36_27b": "Qwen/Qwen3.6-27B",
    "open_swe_traces/v1_2/minisweagent/qwen38_27b": "Qwen/Qwen3.8-27B",
    "agenttrove-glm53-compactions": "zai-org/GLM-5.3",
    "wildchat-glm53-format-completions": "zai-org/GLM-5.3",
    "glm-5.2-kernelgym-rollouts": "zai-org/GLM-5.2",
    "openthoughts4-code-glm-5.2-n4": "zai-org/GLM-5.2",
    "gpt-oss-rollouts": "openai/gpt-oss-20b",
    "davinci-dev/env-native": "GAIR/daVinci-Dev",
}


def teacher_family(source: str) -> str:
    """The registry family a source belongs to, which names the model that generated it."""
    for family in sorted(TEACHER_FAMILIES, key=len, reverse=True):
        if source == family or source.startswith(f"{family}/"):
            return family
    return ""


def card_license(info: Any) -> str | None:
    """The licence the pinned dataset card declares, lowercased as the policy's card ids are."""
    card = info.card_data or {}
    declared = card.get("license")
    if isinstance(declared, list):
        declared = declared[0] if declared else None
    if not isinstance(declared, str) or not declared.strip():
        return None
    return declared.strip().lower()


def card_license_name(info: Any) -> str | None:
    """The free-text licence name a card pairs with ``license: other`` (for example ``pending-legal-review``)."""
    card = info.card_data or {}
    name = card.get("license_name")
    return name.strip() if isinstance(name, str) and name.strip() else None


def source_pin(source: str) -> tuple[str, str | None] | None:
    """The pinned dataset a source's licence is read from, when it has one."""
    if source in UPSTREAM_ORIGINS:
        return UPSTREAM_ORIGINS[source]
    return primary_source_pin(source)


LICENSE_MENTION = re.compile(
    r"^(.*\b(licen[cs]e|licensed|apache|mit\b|creative commons|cc[- ]by|openmdw|odc[- ]by)\b.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def card_body_license(api: HfApi, repository: str, revision: str | None) -> str | None:
    """The first line of the pinned card's body that states terms, when the YAML frontmatter states none.

    A repository with no README has no body to read. Any other failure (auth, network, a
    revision that moved) propagates, so the audit records an unreadable card instead of
    reading it as a card that states no terms.
    """
    try:
        path = api.hf_hub_download(repository, "README.md", repo_type="dataset", revision=revision)
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    text = Path(path).read_text(encoding="utf-8", errors="replace")[:4000]
    body = text.split("---", 2)[-1] if text.startswith("---") else text
    match = LICENSE_MENTION.search(body)
    if match is None:
        return None
    return " ".join(match.group(1).split())[:240]


def audit_source(api: HfApi, source: str) -> dict[str, Any]:
    """One source's pinned dataset licence, its verdict and the teacher its family names."""
    pin = source_pin(source)
    family = teacher_family(source)
    row: dict[str, Any] = {
        "registry_source": source,
        "registered": source in SFT_REGISTRATIONS,
        "repository": pin[0] if pin else None,
        "revision": pin[1] if pin else None,
        "canonical_repository": None,
        "declared_license": None,
        "license_name": None,
        "verdict": None,
        "evidence_url": None,
        "gated": None,
        "card_body_license": None,
        "teacher_model": TEACHER_FAMILIES.get(family) if family else None,
        "error": None,
    }
    if pin is None:
        row["error"] = "no single pinned repository"
        return row
    repository, revision = pin
    try:
        info = api.dataset_info(repository, revision=revision, files_metadata=False)
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
        return row
    canonical = str(getattr(info, "id", repository))
    row["canonical_repository"] = canonical
    if canonical != repository:
        # The pinned name redirects to a renamed repository; the licence is the canonical card's.
        try:
            info = api.dataset_info(canonical, revision=revision, files_metadata=False)
        except Exception as error:
            row["error"] = f"canonical read failed: {type(error).__name__}: {error}"
            return row
    declared = card_license(info)
    row["declared_license"] = declared
    row["license_name"] = card_license_name(info)
    row["gated"] = bool(getattr(info, "gated", False))
    row["evidence_url"] = (
        f"https://huggingface.co/datasets/{canonical}"
        if revision is None
        else f"https://huggingface.co/datasets/{canonical}/blob/{revision}/README.md"
    )
    if declared is None:
        try:
            row["card_body_license"] = card_body_license(api, canonical, revision)
        except Exception as error:
            row["error"] = f"card body read failed: {type(error).__name__}: {error}"
            return row
        row["verdict"] = LicenseVerdict.NEEDS_REVIEW.value
    else:
        row["verdict"] = license_verdict((declared,)).value
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--probe", nargs="*", help="Repositories to print the head of their pinned card for.")
    args = parser.parse_args(argv)

    api = HfApi()
    if args.probe:
        for spec in args.probe:
            repository, _, revision = spec.partition("@")
            info = api.dataset_info(repository, revision=revision or None, files_metadata=False)
            print(SUMMARY_PREFIX + json.dumps({"repository": repository, "card_data": info.card_data}, default=str))
            try:
                path = api.hf_hub_download(repository, "README.md", repo_type="dataset", revision=revision)
                text = Path(path).read_text(encoding="utf-8", errors="replace")[:1200]
                print(SUMMARY_PREFIX + json.dumps({"repository": repository, "readme_head": text}))
            except Exception as error:
                print(SUMMARY_PREFIX + json.dumps({"repository": repository, "readme_error": str(error)}))
        return 0
    sources = sorted(all_sft_sources())
    rows = [audit_source(api, source) for source in sources]
    for row in rows:
        print(ROW_PREFIX + json.dumps(row, sort_keys=True), flush=True)

    summary = {
        "sources": len(rows),
        "verdicts": dict(Counter(str(row["verdict"]) for row in rows)),
        "declared_licenses": dict(Counter(str(row["declared_license"]) for row in rows)),
        "card_body_mentions": dict(
            Counter(
                "none" if row["card_body_license"] is None else "license-line"
                for row in rows
                if row["declared_license"] is None and row["error"] is None
            )
        ),
        "errors": {row["registry_source"]: row["error"] for row in rows if row["error"]},
        "teachers": dict(Counter(row["teacher_model"] for row in rows if row["teacher_model"])),
    }
    print(SUMMARY_PREFIX + json.dumps(summary, sort_keys=True), flush=True)

    destination = StoragePath(args.out)
    destination.parent.mkdirs()
    destination.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, sort_keys=True) + "\n")
    print(SUMMARY_PREFIX + args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
