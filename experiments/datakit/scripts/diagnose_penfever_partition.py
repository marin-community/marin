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

from marin.datakit.download.opencode import opencode_protocol_messages
from marin.datakit.download.penfever_rollouts import (
    PENFEVER_ROLLOUTS,
    THINK_TOKENS_BY_COHORT,
    _opencode_conversation,
    row_to_chat_doc,
)
from marin.datakit.download.rollout_transforms import openai_chat_document
from marin.datakit.download.terminus import TerminusParseMode, terminus_protocol_messages
from marin.datakit.sft_registration import download_row_files
from rigging.filesystem.storage_path import StoragePath
from zephyr.readers import load_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", required=True, help="Download directory of the partition")
    parser.add_argument("--rows", type=int, default=50)
    args = parser.parse_args(argv)
    files = download_row_files(StoragePath(args.download))
    print(json.dumps({"files": [str(path) for path in files][:5]}), flush=True)
    dataset = next(rolling for rolling in PENFEVER_ROLLOUTS if rolling.marin_name.endswith("exp_rpt_multifile"))
    verdicts: Counter[str] = Counter()
    samples = []
    seen = 0
    for path in files:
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
            terminus = terminus_protocol_messages(
                row.get("conversations") or [],
                THINK_TOKENS_BY_COHORT.get(dataset.cohort_name),
                mode=TerminusParseMode.STRICT,
            )
            verdicts[f"terminus={'yes' if terminus else 'no'}"] += 1
            try:
                converted = row_to_chat_doc(dataset)(row)
                verdicts[f"conversion={'yes' if converted else 'no'}"] += 1
            except BaseException as error:
                verdicts[f"conversion=raised ({type(error).__name__})"] += 1
            try:
                openai_chat_document(row.get("conversations") or [], dataset.hf_dataset_id)
                verdicts["openai_document=yes"] += 1
            except BaseException as error:
                verdicts[f"openai_document=no ({type(error).__name__})"] += 1
                if len(samples) < 3:
                    samples.append({"openai_error": f"{type(error).__name__}: {error}"[:300]})
            if len(samples) < 6:
                samples.append(
                    {
                        "message_shapes": [
                            {
                                "role": message.get("role"),
                                "content_type": type(message.get("content")).__name__,
                                "content_head": str(message.get("content"))[:120],
                            }
                            for message in (row.get("conversations") or [])[:3]
                        ]
                    }
                )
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
