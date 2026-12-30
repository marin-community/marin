# PDBThink regression examples

These three examples come from the corrected v1.5.0 release at
[`timodonnell/pdbthink-rl`, revision `7724388831f4fdeaa8b1f77a626c2ea6dfc1fd74`](https://huggingface.co/datasets/timodonnell/pdbthink-rl/tree/7724388831f4fdeaa8b1f77a626c2ea6dfc1fd74).
They exercise admission, exact chat, private grading resources and the native scorer
without network access. The full dataset remains on the Hub.

| Example | Split | Regression coverage |
| --- | --- | --- |
| G01 | train | Numerical tolerance, empty answers and completion status |
| S06 | validation | Complete versus partial residue sets |
| T01 | test | Direction of gained and lost contacts |

S06 and T01 are the shortest examples of their families in their respective splits.
Their coordinate blocks are needed to retain real source prompts.

`rows.json` records the published task IDs, prompt hashes and archive hashes.
Each example directory contains its differing files; `common/` holds files shared
by all three examples, including the original verifier. The fixtures use the
repository's normal formatting. Reference answers and gold values are unchanged.
The upstream Apache-2.0 licence applies to these files.

The test loader reconstructs `prompt.json` and `instruction.md` from the separate
system and user text, removing the system text file's final newline to match the
published message. It repacks task and solution archives with the shared archive
fixture helper and computes each test archive's checksum. The published archive
hashes remain in `rows.json` as provenance; the published prompt hashes still verify
the exact displayed text.
