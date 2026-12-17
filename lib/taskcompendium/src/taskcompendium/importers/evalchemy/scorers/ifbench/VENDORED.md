# Canonical instruction checkers

Source: Marin 623134de90723e7f189036da005067f36817b6e7, vendor/evalchemy/eval/chat_benchmarks/IFBench (Allen Institute for AI, 2025). Original Apache-2.0 notices are retained.

Changes: package imports are relative; import-time NLTK downloads and package-directory writes are removed. The checkers otherwise match allenai/IFBench 36e538d, except that `custom:csv_quotes` fails an empty field instead of raising, `format:no_bullets_bullets` skips blank lines, `format:emoji` ignores list numbers that start a line of text, `custom:mcq_count_length` accepts a `Question` label without a number at a line start and ignores leading whitespace, `format:sub-bullets` needs at least one line that starts with `*` but not `**` and a line that starts with `-` under each such line (allenai/IFBench#48), `format:quotes` skips an apostrophe between two letters or digits (allenai/IFBench#53), and `sentence:increment` does not count a token without a letter or digit as a word (allenai/IFBench#60). The dataset declares pinned checker packages and NLTK data in its grading environment. Missing data raises an error; grading never downloads it.

Original source SHA-256:

- `instructions.py`: `fe169405312396cb843aa7dda755d160553a4510f47dc186b812dd471da76302`
- `instructions_util.py`: `b7d60e07bbb2c56e42ee1a4a1b2f7281ced6c7af3af2719d2dca322afd3c20b8`
- `instructions_registry.py`: `58a4797496ee0d8279d4e3837575123fc3052465f2b7c9a4b3fbc01d88343aed`
