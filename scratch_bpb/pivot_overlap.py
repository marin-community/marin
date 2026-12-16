# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Overlap between the pivot SFT training documents and the AgenticBPB dev sessions (scratch).

The pivot documents carry only an id and rendered text, so task identity is matched through the text: a dev session
overlaps when a pivot document names its repository (``owner/name``), names its instance id, or contains a
100-character passage of its issue statement (four passages spread over the statement are tried). Also reports the
pivot id families and whether the dev set's scaffold and teacher (OpenHands, DeepSeek) are named in the pivot
documents.

Usage: python -m scratch_bpb.pivot_overlap <dev traces.jsonl.gz> <pivot_train.jsonl> [more pivot jsonl ...]
"""

import collections
import gzip
import json
import re
import sys

PASSAGE_CHARS = 100
PASSAGES = 4
# The two task sources wrap the issue statement differently; the rest of the first user turn is scaffold boilerplate.
ISSUE_RE = re.compile(
    r"--- BEGIN ISSUE ---\n(.*?)\n--- END ISSUE ---|<issue_description>\n?(.*?)</issue_description>", re.S
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def main() -> None:
    dev_path, *pivot_paths = sys.argv[1:]
    with gzip.open(dev_path, "rt", encoding="utf-8") as handle:
        dev = [json.loads(line) for line in handle]

    families: collections.Counter[str] = collections.Counter()
    pivot_text = []
    for path in pivot_paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                families[row["id"].split("/")[0]] += 1
                pivot_text.append(normalize(row["text"]))
    corpus = "\n".join(pivot_text)
    print(f"pivot documents {len(pivot_text)}: {dict(families)}")
    for needle in ("openhands", "deepseek", "open-swe-traces", "scale-swe", "scaleswe", "swe-bench", "terminus"):
        print(f"  documents naming {needle!r}: {sum(needle in t for t in pivot_text)}")

    print(f"dev sessions {len(dev)}; task sources {dict(collections.Counter(r['task_source'] for r in dev))}")
    hits: dict[str, set[str]] = {"repo": set(), "instance_id": set(), "issue_passage": set()}
    for row in dev:
        if row["repo"].lower() in corpus:
            hits["repo"].add(row["id"])
        if row["instance_id"].lower() in corpus:
            hits["instance_id"].add(row["id"])
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        issue = ISSUE_RE.search(user)
        if issue is None:
            raise ValueError(f"no issue statement in {row['id']}")
        statement = normalize(issue.group(1) or issue.group(2))
        starts = sorted({(len(statement) - PASSAGE_CHARS) * k // (PASSAGES - 1) for k in range(PASSAGES)})
        passages = [statement[i : i + PASSAGE_CHARS] for i in starts if i >= 0]
        if any(p in corpus for p in passages if len(p) == PASSAGE_CHARS):
            hits["issue_passage"].add(row["id"])
    for kind, ids in hits.items():
        print(f"dev sessions overlapping by {kind}: {len(ids)}")
    repos = sorted({r["repo"] for r in dev if r["id"] in hits["repo"]})
    print(f"overlapping repositories ({len(repos)}): {repos[:40]}")
    overlapping = sorted(set().union(*hits.values()))
    print(json.dumps({"overlapping_sessions": overlapping}))


if __name__ == "__main__":
    main()
