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

from marin.datakit.chat_normalize import _normalize_chat_record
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
from marin.datakit.sft_sources import all_sft_sources
from rigging.filesystem.storage_path import StoragePath
from zephyr.readers import load_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", help="Download directory of one partition")
    parser.add_argument("--sources", nargs="*", help="Registry sources to measure; resolves each download itself")
    parser.add_argument("--rows", type=int, default=50)
    parser.add_argument("--dump-first", action="store_true", help="Print the first row verbatim")
    args = parser.parse_args(argv)
    if args.sources:
        for name in args.sources:
            source = all_sft_sources()[name]
            download = _download_step(source)
            _measure(name, download.output_path, args.rows, args.dump_first)
        return 0
    _measure("partition", args.download, args.rows, args.dump_first)
    return 0


def _download_step(source):
    """The raw download a source's chain reads, which is not its first chat step."""
    pending = [source.chat_normalized]
    seen: set[int] = set()
    while pending:
        step = pending.pop()
        if id(step) in seen:
            continue
        seen.add(id(step))
        if step.hash_attrs.get("hf_dataset_id"):
            return step
        pending.extend(step.deps)
    raise ValueError(f"{source.name} declares no pinned download")


def _document_shape(document: dict) -> dict:
    """The fields of one converted record normalization judges, with bounded text."""
    shaped = []
    for message in document.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        else:
            text = str(content or "")
        shaped.append(
            {
                "role": message.get("role"),
                "channel": message.get("channel"),
                "recipient": message.get("recipient"),
                "text_length": len(text),
                "text_head": text[:120],
            }
        )
    return {
        "keys": sorted(document),
        "chat_template_kwargs": str(document.get("chat_template_kwargs"))[:400],
        "messages": shaped,
    }


def _measure(label: str, download: str, rows: int, dump_first: bool = False) -> None:
    dumped = [0]
    files = download_row_files(StoragePath(download))
    print(json.dumps({"files": [str(path) for path in files][:5]}), flush=True)
    dataset = next(
        (rolling for rolling in PENFEVER_ROLLOUTS if rolling.marin_name == label),
        next(rolling for rolling in PENFEVER_ROLLOUTS if rolling.marin_name.endswith("exp_rpt_multifile")),
    )
    verdicts: Counter[str] = Counter()
    samples = []
    refused: list[dict] = []
    seen = 0
    for path in files:
        for row in load_file(str(path)):
            if dumped[0] == 0 and dump_first:
                dumped[0] = 1
                print(json.dumps({"first_row": json.loads(json.dumps(row, default=str))})[:4000], flush=True)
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
                for document in converted:
                    try:
                        _normalize_chat_record(document, "messages", "id")
                        verdicts["normalize=yes"] += 1
                    except BaseException as error:
                        verdicts["normalize=no"] += 1
                        if len(refused) < 3:
                            refused.append(
                                {
                                    "row": seen,
                                    "error": f"{type(error).__name__}: {error}"[:400],
                                    "document": _document_shape(document),
                                }
                            )
            except BaseException as error:
                verdicts[f"conversion=raised ({type(error).__name__})"] += 1
            try:
                openai_chat_document(row.get("conversations") or [], dataset.hf_dataset_id)
                verdicts["openai_document=yes"] += 1
            except BaseException as error:
                verdicts[f"openai_document=no ({type(error).__name__})"] += 1
                if len(samples) < 3:
                    samples.append({"openai_error": f"{type(error).__name__}: {error}"[:300]})
            if len(samples) < 4:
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
            if seen >= rows:
                break
        if seen >= rows:
            break
    print(
        json.dumps(
            {
                "source": dataset.marin_name,
                "rows": seen,
                "verdicts": dict(verdicts),
                "kept_fraction": round(verdicts.get("conversion=yes", 0) / seen, 3) if seen else None,
                "refused": refused,
                "samples": samples[:2],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
