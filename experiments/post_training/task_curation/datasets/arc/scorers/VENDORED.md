# Vendored ARC scorer

One NVARC scorer grades the TaskTrove ARC tasks and the Nemotron Ultra NVARC rows. A task ships these files to `/tests` at the same
relative paths, together with the package markers, `aime/utils.py` and `answer_extraction.py` from
[`../../nemotron_ultra/scorers/`](../../nemotron_ultra/scorers/VENDORED.md), which `nvarc.py` imports.

| File | Upstream | Note |
| --- | --- | --- |
| `skyrl_gym/envs/nemotron_ultra/nvarc.py` | [`nemotron_ultra/nvarc.py`](https://github.com/marin-community/MarinSkyRL/blob/d8b6e8c163def3660e9d3072c1c174226a1709fa/skyrl-gym/skyrl_gym/envs/nemotron_ultra/nvarc.py) at MarinSkyRL `d8b6e8c163def3660e9d3072c1c174226a1709fa` | Patched so transductive answers accept the first Markdown code fence and rectangular JSON arrays, in addition to the upstream whitespace and compact-row forms. Uses `verifyit.modes.extract.unwrap_fence` from the grader packages. |
| `skyrl_gym/envs/nemotron_ultra/sandbox.py` | [`nemotron_ultra/sandbox.py`](https://github.com/marin-community/MarinSkyRL/blob/d8b6e8c163def3660e9d3072c1c174226a1709fa/skyrl-gym/skyrl_gym/envs/nemotron_ultra/sandbox.py) at the same revision | Unchanged. `nvarc.py` imports its output limit. |
| `local_sandbox.py` | none | Runs the transform with `python -c` under a timeout, captures its exit code, and keeps bounded stdout and the end of stderr. |

`arc_grade.py` deletes `/tests/config.json` before running the transform through `LocalSandbox`, keeping the expected
grid out of the transform's inputs. The wrapper serializes NumPy arrays and numeric scalars, and the scorer requires
an exact match of a rectangular integer grid from a successful run. Inductive grading writes the extraction,
execution, grid validation, and exact-match flags to stderr with the transform's stderr tail.

License: both upstream files keep NVIDIA's `SPDX-License-Identifier: Apache-2.0` headers. The MarinSkyRL
repository is Apache-2.0.
