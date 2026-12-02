"""Show how the SFT tokenizer splits numbers and count its pure-digit tokens."""

import sys

from levanter.tokenizers import load_tokenizer

tok = load_tokenizer(sys.argv[1])
for text in ["x = 1234567, y=3.14159, 2026-12-01, a_10 and 007 (12) $45,000"]:
    ids = tok.encode(text, add_special_tokens=False)
    print([tok.decode([i]) for i in ids])
counts = {1: 0, 2: 0, 3: 0}
other = 0
for i in range(tok.vocab_size):
    s = tok.decode([i])
    if s.isascii() and s.isdigit():
        if len(s) in counts:
            counts[len(s)] += 1
        else:
            other += 1
print("pure-digit tokens by length", counts, "longer", other, "vocab", tok.vocab_size)
