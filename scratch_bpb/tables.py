# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn per-token bits (score_vllm / validate_baseline output) into per-session and per-span tables (scratch).

Per session: bits and UTF-8 bytes of the harness's nested spans (model output, tool calls, tool-call arguments), and
the argument bits and bytes split into copied and novel bytes (see spans.py). Per argument span: the same split.
The harness's metrics are ratios of sums over sessions: bpb_tool_args = args bits / args bytes, bpb = output bits /
output bytes, bpb_tool_call likewise, bpb_reply = (output - tool call) bits / bytes.

Usage: python -m scratch_bpb.tables <sessions.jsonl.gz> <bits dir> <out dir> --tokenizer <dir or repo> [...]
    Each bits file is matched to the first --tokenizer whose token ids equal the ids stored with the bits.
"""

import argparse
import io
import json
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd

from scratch_bpb import check_spans, spans


def load_bits(path: str) -> dict:
    with fsspec.open(path, "rb") as handle:
        stored = np.load(io.BytesIO(handle.read()), allow_pickle=False)
    return {
        "ids": stored["ids"],
        "bits": stored["bits"].astype(np.float64),
        "offsets": stored["offsets"],
        "session_ids": stored["session_ids"].tolist(),
        "meta": json.loads(str(stored["meta"])),
    }


def session_tables(
    sessions: list[spans.Session], labelled: list[spans.Labels], stored: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-session and per-argument-span tables for one model."""
    index = {s.id: i for i, s in enumerate(sessions)}
    session_rows, span_rows = [], []
    for k, sid in enumerate(stored["session_ids"]):
        x = labelled[index[sid]]
        bits = stored["bits"][stored["offsets"][k] : stored["offsets"][k + 1]]
        ok = ~np.isnan(bits)
        args = ok & (x.flags & spans.TOOL_ARGS > 0)
        copy = args & (x.flags & spans.COPY > 0)
        span_bits = np.bincount(x.span[args], weights=bits[args], minlength=len(x.span_bytes))
        span_copy_bits = np.bincount(x.span[copy], weights=bits[copy], minlength=len(x.span_bytes))
        session_rows.append(
            {
                "session": sid,
                "tokens": len(bits),
                "scored_tokens": int(ok.sum()),
                "bits_output": bits[ok & (x.flags & spans.OUTPUT > 0)].sum(),
                "bytes_output": x.bytes_output,
                "bits_tool_call": bits[ok & (x.flags & spans.TOOL_CALL > 0)].sum(),
                "bytes_tool_call": x.bytes_tool_call,
                "bits_args": bits[args].sum(),
                "bytes_args": int(x.span_bytes.sum()),
                "bits_args_copy": bits[copy].sum(),
                "bytes_args_copy": int(x.span_copy_bytes.sum()),
                "bits_all": bits[ok].sum(),
                "bytes_all": x.bytes_all,
            }
        )
        span_rows.append(
            pd.DataFrame(
                {
                    "session": sid,
                    "span": np.arange(len(x.span_bytes)),
                    "bytes": x.span_bytes,
                    "copy_bytes": x.span_copy_bytes,
                    "bits": span_bits,
                    "copy_bits": span_copy_bits,
                }
            )
        )
    return pd.DataFrame(session_rows), pd.concat(span_rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions")
    parser.add_argument("bits_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--tokenizer", action="append", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    sessions = spans.read_sessions(args.sessions)
    index = {s.id: i for i, s in enumerate(sessions)}
    labelled = {source: check_spans.label_all(source, sessions, args.workers) for source in args.tokenizer}
    out = Path(args.out_dir)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    (out / "spans").mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.bits_dir).glob("*.npz")):
        stored = load_bits(str(path))
        order = [index[sid] for sid in stored["session_ids"]]
        match = [
            source
            for source, labels in labelled.items()
            if np.array_equal(np.concatenate([labels[i].ids for i in order]), stored["ids"])
        ]
        if not match:
            print(f"{path.stem}: stored token ids match none of the tokenizers; skipped")
            continue
        per_session, per_span = session_tables(sessions, labelled[match[0]], stored)
        per_session.to_csv(out / "sessions" / f"{path.stem}.csv", index=False)
        per_span.to_csv(out / "spans" / f"{path.stem}.csv.gz", index=False)
        total = per_session.sum(numeric_only=True)
        print(
            f"{path.stem}: {len(per_session)} sessions  bpb_tool_args {total.bits_args / total.bytes_args:.5f}  "
            f"bpb {total.bits_output / total.bytes_output:.5f}  tokenizer {match[0]}"
        )


if __name__ == "__main__":
    main()
