# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explain why one penfever rollout partition converts to no chat rows.

The conversion for the opencode cohort needs `prompt_token_ids` and a protocol-parseable
conversation. This prints, for the first rows of a pinned download, the fields the
conversion reads and the verdict each step gives, so a partition that yields nothing says
why instead of failing at `normalized-chat`.
"""

import argparse
import json
from collections import Counter

from marin.datakit.download.penfever_rollouts import (
    PENFEVER_ROLLOUTS,
    _opencode_conversation,
    opencode_protocol_messages,
)
from rigging.filesystem.storage_path import StoragePath
from zephyr.readers import load_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", required=True, help="Download directory of the partition")
    parser.add_argument("--rows", type=int, default=50)
    args = parser.parse_args(argv)
    files = sorted((StoragePath(args.download) / "**/*").glob(), key=str)
    print(json.dumps({"files": [str(path) for path in files][:5]}), flush=True)
    dataset = next(rolling for rolling in PENFEVER_ROLLOUTS if rolling.marin_name.endswith("exp_rpt_multifile"))
    verdicts: Counter[str] = Counter()
    samples = []
    seen = 0
    for path in files:
        if not str(path).endswith((".jsonl", ".parquet")):
            continue
        for row in load_file(str(path)):
            seen += 1
            keys = sorted(row)
            has_prompt = bool(row.get("prompt_token_ids") and row["prompt_token_ids"][0])
            verdicts[f"prompt_token_ids={'yes' if has_prompt else 'no'}"] += 1
            recovered = _opencode_conversation(row)
            verdicts[f"recovered={'yes' if recovered else 'no'}"] += 1
            if recovered is not None:
                converted = opencode_protocol_messages(recovered[0], recovered[1])
                verdicts[f"protocol={'yes' if converted else 'no'}"] += 1
            if len(samples) < 3:
                samples.append(
                    {
                        "keys": keys[:20],
                        "conversation_roles": [m.get("role") for m in row.get("conversations") or []][:6],
                        "has_prompt_token_ids": has_prompt,
                        "prompt_token_count": len(row.get("prompt_token_ids") or []),
                    }
                )
            if seen >= args.rows:
                break
        if seen >= args.rows:
            break
    print(json.dumps({"rows": seen, "verdicts": dict(verdicts), "samples": samples}, indent=1), flush=True)
    print(json.dumps({"dataset": dataset.marin_name}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
