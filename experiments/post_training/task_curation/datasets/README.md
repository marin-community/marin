# Dataset declarations

Every RL dataset is one `RlDataSource` declared here, and every declaring module
exports `sources()`, which [sources.py](../sources.py) collects into the catalog.
Each source combines source information, its typed `config` and one optional
pipeline callable. The callable owns ingestion and stages. The reusable
`process_rows` callable accepts `CurationRecipe` for pinned row conversion,
optional review and grader controls. See the [reference](../../../../docs/references/task-curation.md#declarations)
for declaration fields and artifact outputs.

## Adding a dataset

1. Add an `RlDataSource` to the closest family module for runnable sources; for
   inventory-only entries use [unconverted.py](unconverted.py) when the conversion is
   unfinished or excluded, or [campaign_releases.py](campaign_releases.py) when the
   entry records an externally published campaign release whose admission lives in the
   release itself and must not be re-converted.
   Set the upstream identity, origin, family and tags in [`SourceInfo`](../source.py).
   The identity determines the stable ID and display title. Leave `count=None`
   until the pinned input population has been counted.
2. For a runnable source, supply `config` and a callable accepting the source
   and `PipelineOptions`. To use the common row processor, set
   `config=CurationRecipe(...)` and `pipeline=process_rows`;
   [skyrl/math.py](skyrl/math.py) is an example. Reuse
   `taskcompendium.convert` helpers where they fit. Inventory-only sources use
   `info.dataset=SourceReference(...)` and no pipeline. Use the `excluded` tag
   when the entry is deprecated or excluded from use.
3. If adding a module, import it and include its `sources()` results in
   [all_sources()](../sources.py). Add a behavioral conversion test in the family
   test module, and run it with [test_catalog.py](../tests/test_catalog.py).
4. Run a SAMPLE or FULL campaign to publish the updated inventory. Any campaign
   includes all source declarations; select the new source to also curate and
   assess it. Inspect its records through `finestore.rl.curation.CurationCatalog`.
   Commit the Python declarations. Update the dashboard with the
   [Atlas loader](../../../../docs/references/rl-data-atlas.md#updating-atlas).

See [offline parquet counts](../README.md#declaring-a-dataset) for count regeneration.

## Script graders

If the grader needs a script, put it next to the module as `<name>_grade.py`;
vendor an upstream scorer under `<family>/scorers/`. Build the grader with `grade_script`,
`shipped_files` and `script_package` from
`taskcompendium.convert.script_grader`, which ship the script, the scorer
files and the row's `config.json` in the task's verifier resources. Set
`grader=GRADER_PACKAGES` from [environments.py](environments.py), the
packages every grade script in the catalog imports, and use
`required_grader_environment(context)` as its environment. A script that
needs more declares its own `Environment` (see
[environment.py](../environment.py)), such as `COMPILER_GRADER_PACKAGES`,
which adds a C++ toolchain. The pinned requirements live in
[environments.py](environments.py), grouped by the scorers that need them; the
build compiles them to a hash lock. For a new buildable environment, follow the
[registration instruction](../images/README.md#building).

A rubric and controls can come later: without a rubric rows are kept
unreviewed, and without controls sandbox-graded rows other than judge-graded
ones stay out of `final/`.

## Families

| Module | Sources |
| --- | --- |
| [skyrl/math.py](skyrl/math.py) | MarinSkyRL math and numeric-answer sets, graded in process. |
| [skyrl/code.py](skyrl/code.py) | APPS, Eurus-2 code, verifiable coding problems and Gretel text-to-SQL, graded by `apps_grade.py`, `lcb_grade.py` and `sql_grade.py`. |
| [skyrl/ifeval.py](skyrl/ifeval.py) | Nemotron IF and RLVR IFEval, graded by `nemotron_if_grade.py` with verifyit; the only control is an empty reply, since the sources publish no passing replies. RLVR IFEval source version 5 counts the asked letter in either case, since its prompts name a letter, counts paragraphs between `* * *` or `***` dividers, since its prompts write `* * *`, expects a repeat-prompt reply to begin with the request alone, as the prompt's instruction sentence asks, and rejects response-language rows because its grader has no reliable language detector. |
| [skyrl/mcq.py](skyrl/mcq.py) | GPQA and OpenScience multiple choice. |
| [skyrl/preference.py](skyrl/preference.py) | HH-RLHF and KTO preference components; no runnable grader. |
| [nemotron_ultra/components.py](nemotron_ultra/components.py) | Nemotron RL Ultra blends: one `COMPONENTS` table over the mopd, rlvr1 and rlvr2 blends. [graders.py](nemotron_ultra/graders.py) converts the rows; a graded component ships a `*_grade.py` script with the vendored NeMo Gym scorer it calls, except the math components, which the verifyit math comparator grades in process. |
| [lean/proofs.py](lean/proofs.py) | ProofNet-Verified, graded by `lean_grade.py`: the reply's proof of a frozen statement is compiled with the grader image's Lean and Mathlib, and Prime Intellect's checker replays it in the kernel, accepting only the frozen statement with the standard axioms. `check_statements.py` validates every contract with the grader's reference check. |
| [lean/numina.py](lean/numina.py) | NuminaMath-LEAN rows with a human statement and proof, as training tasks graded by `lean_grade.py`; each row's own proof is its golden control. `eval_overlap.py` finds the rows that restate a frozen Lean eval problem and writes `eval_overlap.json`, which the converter excludes. `check_statements.py --write-replies` writes `numina_replies.json`, which the recipe fetches by URL and SHA-256: the converter drops the tasks whose hypotheses `grind` shows to contradict each other, and labels every other task `lean.fixed_reply` with whether one fixed reply that tries fifteen tactics proves it. `numina_statement_flags.json` holds two LLM judges' verdicts on the statements: the converter drops the vacuous ones and those whose hypotheses give the answer away, and labels those it found weaker than the problem or different from it `lean.statement_flag`. |
| [arc/arc.py](arc/arc.py) | TaskTrove ARC-AGI tasks and the Ultra NVARC components' converter, graded by the vendored NVARC scorer through `arc_grade.py`. |
| [reasoning_gym/tasks.py](reasoning_gym/tasks.py) | TaskTrove Reasoning Gym tasks and generated entries from the pinned `reasoning_gym` wheel. The tasks ask for one answer in the puzzle's required format. The generated and Nemotron Ultra script graders accept a single enclosing code fence and recover an A::B final state from the last line when the preceding text contains no competing state. Generated rows retain a recorded wrong-answer control. |
| [structure_closure.py](structure_closure.py) | Snowball v0.1 structural train and development-validation splits. Assistant text prefills use the serving model's tokenizer; verifyit grades the first completed outer region in process. |
| [protocol_probes.py](protocol_probes.py) | Generated evaluation tasks for agent protocols (answer file, tool execution, URL loading). Each answer is a nonce, so the exact-match reward is the protocol result. |
| [thoughtcrime.py](thoughtcrime.py) | Evaluation prefixes mined from Marin pi trajectories, one per benchmark task, before a reply that closed its reasoning span twice or opened a second span; one-turn tool-calling tasks that verifyit's `reasoning_markup` mode grades in process. |
| [taskforge.py](taskforge.py) | Taskforge releases, one row per serialized TaskSpec that Taskforge authored and accepted. The converter keeps each contract and binds the row identity. The golden control replays the task's `solution/` files: the solve script writes the submission of a file- or state-graded task, and a reply-graded task replies with its recorded `solution/answer.txt`. A task with no `solution/` files replies with the expected answer stored in its verifyit grader, such as the number a math task expects. The converter rejects tasks that need a machine but declare no environment, tasks whose `solution/` files cannot produce a graded submission, tasks with no golden control, and tasks graded by an LLM judge. |
| [nemo_tool_calls.py](nemo_tool_calls.py) | Evaluation-only next actions from the pinned NeMo conversational tool-use source; verifyit matches function names and strict JSON arguments in process. |
| [tasktrove/code.py](tasktrove/code.py) | TaskTrove competitive programming (Code Contests, Codeforces, Nemotron competitive coding, TACO), graded by stdio cases with `COMPILER_GRADER_PACKAGES`. |
| [tasktrove/python_tests.py](tasktrove/python_tests.py) | TaskTrove Python unit-test sources as one table, graded by pytest. |
| [tasktrove/nl2bash.py](tasktrove/nl2bash.py) | TaskTrove shell tasks, graded by an output checker. |
| [tasktrove/repositories.py](tasktrove/repositories.py) | TaskTrove SWE repositories; no agent image covers their per-task repositories. |
| [tasktrove/structured_outputs.py](tasktrove/structured_outputs.py), [tasktrove/instruction_following.py](tasktrove/instruction_following.py) | Structured format and grounding checks; instruction-following constraints. |
| [tasktrove/math.py](tasktrove/math.py) | TaskTrove math, graded by verifyit's `math` mode in the grader sandbox; source scorer parity is not guaranteed. |
| [tasktrove/judged.py](tasktrove/judged.py), [tasktrove/qa.py](tasktrove/qa.py) | Judged responses and open QA (verifyit judge, admitted without controls), and knowledge MCQA. |
| [tasktrove/calendar.py](tasktrove/calendar.py), [tasktrove/multichallenge.py](tasktrove/multichallenge.py), [tasktrove/puzzles.py](tasktrove/puzzles.py) | Calendar scheduling (the archive's checker), multi-turn challenges (verifyit judge) and puzzles. |

## BixBench Instruction-Following Fixes

[BixBench Instruction-Following Fixes](https://huggingface.co/datasets/timodonnell/bixbench-instruction-following-fixes/tree/2c3f0114edf9a5d4bae9bc00bc720f24137211dd)
contains synthetic tasks targeting missing answer-file submissions and related
tool-use and stopping problems observed in Mochi's BixBench traces. It contains
no BixBench benchmark examples. Improvement on BixBench after RL has not been measured.

The [converter](bixbench_instruction_following_fixes.py) registers three separately
selectable sources: `bixbench-instruction-following-fixes-train`,
`bixbench-instruction-following-fixes-calibration`, and
`bixbench-instruction-following-fixes-evaluation`. Calibration and evaluation are
held out from training. Each source reads its own pinned Parquet file and rejects
rows labeled for another split. Conversion preserves the published instructions,
worker files, tools, output paths and private graders, binds the row identity and
provenance, and installs the reference program only as a private oracle resource.
The golden control runs that program and submits its output files to the grader.

The [experiment record](https://github.com/timodonnell/post-training-data-experiments/blob/682a74a15d2823848b1f04c7c6d2b2bceb127406/experiments/2026-12-03-bixbench-description-diversity/README.md)
contains generation provenance, validation and reproduction commands. Splits have
disjoint seeds and input files but share six computational templates. Small answer
spaces and fixed paths limit diversity; reward does not penalize continued looping
after the correct artifact is saved.

Run conversion locally with the normal QUICK path:

```bash
uv run python -m experiments.post_training.task_curation.driver \
  --source bixbench-instruction-following-fixes-train --mode quick \
  --cache-dir /tmp/bixbench-instruction-following-fixes-cache \
  --output-root /tmp/bixbench-instruction-following-fixes-train-quick --run
```

Use the corresponding source name for held-out conversion. QUICK produces
conversion evidence; reviewed training admission through SAMPLE/FULL remains
pending. See the [curation workflow](../../../../docs/references/task-curation.md)
for review, grader controls and publication.

## Judge-graded sources

TaskTrove judged, open-QA and MultiChallenge declarations use VerifyIT judges
and have no controls. Reviewed runs record skipped verification and can admit
kept rows. See the [verification reference](../../../../docs/references/task-curation.md#graders-and-controls)
when adding a control to a judge-graded source.

## Sources without conversion recipes

[unconverted.py](unconverted.py) retains excluded sources and available releases
whose TaskSpec conversions are unfinished. [campaign_releases.py](campaign_releases.py)
declares externally published campaign releases kept as data pointers: their admission,
split and qualification evidence lives in the pinned release itself, so a conversion
recipe would invent a second provenance. Set `SourceInfo.independent_qc` so the
Atlas presents the release's own verdict, method, counts and pinned evidence URL.
These entries remain visible in the
Atlas and are omitted from campaign execution. Add a recipe when a source's
conversion is implemented, retaining its stable source ID.
