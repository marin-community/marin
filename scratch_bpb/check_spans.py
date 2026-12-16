# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the dev build and the token labels against the harness's published corpus numbers (scratch).

Prints sessions, UTF-8 bytes, tokens, scored argument bytes and the copy share (harness docs: 495 sessions,
65,555,631 bytes, 16,191,950 default-BPE tokens, 6,968,299 argument bytes, 63.3% copied), the number of roundtrip
failures, and, on the first --decode-check sessions, whether tokenizer offsets give the same masks as the harness's
incremental ``decode_offsets``.

Usage: python -m scratch_bpb.check_spans <sessions.jsonl.gz> <tokenizer dir or hf repo> [--decode-check N]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scratch_bpb import repo, spans


class DecodeModel:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def detokenize(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def _labels(args: tuple[str, str]) -> spans.Labels:
    source, text = args
    return spans.labels(_tokenizer(source), text)


_CACHE: dict = {}


def _tokenizer(source: str):
    if source not in _CACHE:
        _CACHE[source] = spans.load_tokenizer(source)
    return _CACHE[source]


def label_all(source: str, sessions: list[spans.Session], workers: int) -> list[spans.Labels]:
    repo.checkout()  # once, before the workers inherit SWE_PRETRAIN_DIR
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_labels, [(source, s.text) for s in sessions], chunksize=4))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions")
    parser.add_argument("tokenizer")
    parser.add_argument("--decode-check", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    sessions = spans.read_sessions(args.sessions)
    labelled = label_all(args.tokenizer, sessions, args.workers)
    arg_bytes = sum(int(x.span_bytes.sum()) for x in labelled)
    copy_bytes = sum(int(x.span_copy_bytes.sum()) for x in labelled)
    lengths = np.array([len(x.ids) for x in labelled])
    print(f"sessions {len(sessions)}  bytes {sum(x.bytes_all for x in labelled)}  tokens {lengths.sum()}")
    print(f"argument bytes {arg_bytes}  copied {copy_bytes} ({copy_bytes / arg_bytes:.4f})")
    bos = spans.bos_id(_tokenizer(args.tokenizer))
    print(
        f"roundtrip failures {sum(not x.roundtrip for x in labelled)}  BOS id {bos}  first token BOS "
        f"{all(x.ids[0] == bos for x in labelled)}"
    )
    print(
        f"tokens per session: max {lengths.max()}  over 65535: {(lengths > 65535).sum()}  "
        f"over 32767: {(lengths > 32767).sum()}"
    )

    score = repo.score_module()
    tokenizer = _tokenizer(args.tokenizer)
    order = np.argsort(lengths)[: args.decode_check]
    for i in order:
        text, mine = sessions[i].text, labelled[i]
        offsets = score.decode_offsets(DecodeModel(tokenizer), list(mine.ids), text)
        out = score.assistant_spans(text)
        calls = score.tool_call_spans(text, out)
        arg_spans = score.tool_args_spans(text, calls)
        output = score.model_output_mask(text, offsets, out)
        call = output & score.model_output_mask(text, offsets, calls)
        arguments = call & score.model_output_mask(text, offsets, arg_spans)
        same = (
            np.array_equal(output, mine.flags & spans.OUTPUT > 0)
            and np.array_equal(call, mine.flags & spans.TOOL_CALL > 0)
            and np.array_equal(arguments, mine.flags & spans.TOOL_ARGS > 0)
        )
        print(f"decode_offsets masks equal tokenizer-offset masks on {sessions[i].id} ({len(mine.ids)} tokens): {same}")


if __name__ == "__main__":
    main()
