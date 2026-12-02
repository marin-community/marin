"""Decode a few corrupted examples with the real SFT tokenizer and measure the corruption rate.

Usage: python verify_corruption.py <tokenizer dir> <leak jsonl>
"""

import json
import sys

import numpy as np
from levanter.data.text.number_corruption import DigitTokenTable, corrupt_numbers
from levanter.tokenizers import load_tokenizer

tok = load_tokenizer(sys.argv[1])
table = DigitTokenTable.from_decoded([tok.decode([i]) for i in range(tok.vocab_size)])
docs = [json.loads(line)["text"] for line, _ in zip(open(sys.argv[2]), range(400), strict=False)]
chat = "<|start_header_id|>user<|end_header_id|>\n\nWhat is 1234 + 5678? Order #20261201 costs $45.99.<|eot_id|>"
docs = [chat] + docs
for p in (0.25, 0.5, 0.75, 1.0):
    runs = changed = digit_tokens = nondigit_changed = 0
    for i, text in enumerate(docs):
        ids = np.array(tok.encode(text, add_special_tokens=False))
        out = corrupt_numbers(ids, table, p, np.random.default_rng([0, i]))
        is_digit = table.digit_length[ids] > 0
        nondigit_changed += int((out[~is_digit] != ids[~is_digit]).sum())
        digit_tokens += int(is_digit.sum())
        starts = np.flatnonzero(is_digit & ~np.concatenate([[False], is_digit[:-1]]))
        ends = np.flatnonzero(is_digit & ~np.concatenate([is_digit[1:], [False]])) + 1
        runs += len(starts)
        changed += sum(bool((out[s:e] != ids[s:e]).any()) for s, e in zip(starts, ends, strict=True))
        if i == 0:
            print(f"p={p}: {tok.decode(out.tolist())!r}")
    print(f"p={p}: {changed}/{runs} numbers changed ({changed / runs:.3f}); non-digit tokens changed: {nondigit_changed}")
sample = np.array(tok.encode(docs[1][:700], add_special_tokens=False))
print("p=0.5 sample:\n", tok.decode(corrupt_numbers(sample, table, 0.5, np.random.default_rng(7)).tolist()))
