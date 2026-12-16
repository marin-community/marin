# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split each model's argument bits into digit and non-digit tokens (scratch).

A scored argument token is a digit token when its text contains an ASCII digit; its bytes are its own UTF-8 length.
Writes <tables dir>/digits/<label>.csv with per-session bits and bytes of both classes.

Usage: python -m scratch_bpb.digit_split <sessions.jsonl.gz> <bits dir> <tables dir> --tokenizer <dir or repo>
           [--match <label regex>]
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scratch_bpb import spans, tables


def session_masks(tokenizer, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Token ids, argument mask, digit mask and UTF-8 byte length per token of one session."""
    x = spans.labels(tokenizer, text)
    offsets = np.asarray(tokenizer.encode(text, add_special_tokens=False).offsets, np.int64).reshape(-1, 2)
    codes = np.frombuffer(text.encode("utf-32-le"), np.uint32)
    byte_at = np.concatenate([[0], np.cumsum(1 + (codes > 0x7F) + (codes > 0x7FF) + (codes > 0xFFFF))])
    digits_before = np.concatenate([[0], np.cumsum((codes >= ord("0")) & (codes <= ord("9")))])
    digit = digits_before[offsets[:, 1]] > digits_before[offsets[:, 0]]
    return x.ids, x.flags & spans.TOOL_ARGS > 0, digit, byte_at[offsets[:, 1]] - byte_at[offsets[:, 0]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions")
    parser.add_argument("bits", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--match", default=".")
    args = parser.parse_args()

    sessions = spans.read_sessions(args.sessions)
    index = {s.id: i for i, s in enumerate(sessions)}
    tokenizer = spans.load_tokenizer(args.tokenizer)
    masks = [session_masks(tokenizer, s.text) for s in sessions]
    out = args.tables / "digits"
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.bits.glob("*.npz")):
        if not re.search(args.match, path.stem):
            continue
        stored = tables.load_bits(str(path))
        order = [index[sid] for sid in stored["session_ids"]]
        if not np.array_equal(np.concatenate([masks[i][0] for i in order]), stored["ids"]):
            print(f"{path.stem}: token ids differ from this tokenizer; skipped")
            continue
        rows = []
        for k, i in enumerate(order):
            _, arguments, digit, size = masks[i]
            bits = stored["bits"][stored["offsets"][k] : stored["offsets"][k + 1]]
            scored = arguments & ~np.isnan(bits)
            rows.append(
                {
                    "session": sessions[i].id,
                    "bits_args_digit": bits[scored & digit].sum(),
                    "bytes_args_digit": int(size[scored & digit].sum()),
                    "bits_args_nondigit": bits[scored & ~digit].sum(),
                    "bytes_args_nondigit": int(size[scored & ~digit].sum()),
                }
            )
        frame = pd.DataFrame(rows)
        frame.to_csv(out / f"{path.stem}.csv", index=False)
        total = frame.sum(numeric_only=True)
        print(
            f"{path.stem}: digit {total.bits_args_digit / total.bytes_args_digit:.4f} "
            f"({total.bytes_args_digit:.0f} bytes)  non-digit "
            f"{total.bits_args_nondigit / total.bytes_args_nondigit:.4f} ({total.bytes_args_nondigit:.0f} bytes)"
        )


if __name__ == "__main__":
    main()
