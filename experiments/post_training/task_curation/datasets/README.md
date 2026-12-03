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

## RL data for BixBench artifact-completion failures

[RL data for BixBench artifact-completion failures](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/tree/8c031fe9f495fd251b2f25c83a8c04c0f6163542)
is registered in `pending_measurement_sources()` for the Atlas on
`atlas-env-audit`. It has three separately selectable sources: `train` (5,000,
TRAIN), `calibration` (6, EVAL), and `evaluation` (60, EVAL). The
[converter](taskforge_artifact_completion.py) reads only each split's pinned
Parquet file and rejects rows labeled for another split. It preserves instructions,
worker files, tools, output paths and private graders, adopts Atlas's task ID and
pinned row provenance, and installs the published reference program only as a private
oracle resource. Neither `case_json` nor its answers enter the policy workspace.

These synthetic tasks target missing answer-file submissions and related tool-use
and stopping problems observed in Mochi's BixBench traces. They contain no BixBench
benchmark examples. Improvement on BixBench after RL has not been measured.
The published repository ID, source IDs and data revision retain their original
`taskforge-artifact-completion` identity so existing runs remain reproducible.

DeepSeek V4.1 Flash authored six generators through Taskforge's staged SDK. The
5,000-task expansion reused their seeded generation programs without more model
calls. The [experiment record](https://github.com/timodonnell/post-training-data-experiments/blob/1c954337f53da067fab00fc41207c80d381515ac/experiments/2026-12-02-taskforge-artifact-completion/README.md)
describes the proposals, generation and validation. Each of the 5,066 tasks passed
its reference program in Docker and rejected six invalid-answer checker inputs
(30,396 calls). Missing-file and chat-only/wrong-path controls share the same
absent-file input. Scripted full-rollout controls cover 12 training and 6 calibration
tasks; these do not measure model accuracy. DeepSeek V4.1 Flash saved the correct
artifact and stopped cleanly on 60/60 evaluation tasks. No model accuracy was
measured on train. Splits have disjoint seeds and generated input files but share
templates. Small answer spaces and fixed paths limit diversity, and reward does not penalize continued
looping after the correct artifact is saved.

To reproduce conversion locally, generate the exact-pin license receipt and run
the normal QUICK path. These commands also require read access to the Atlas
catalog's referenced storage artifacts:

```bash
uv run python -m experiments.post_training.task_curation.license_check \
  'https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion@8c031fe9f495fd251b2f25c83a8c04c0f6163542' \
  --source-id 'timodonnell:taskforge-artifact-completion/train' \
  --output /tmp/taskforge-license-check.json \
  --receipts-output /tmp/taskforge-license-receipts.json
uv run python -m experiments.post_training.task_curation.driver \
  --source taskforge-artifact-completion-train --mode quick \
  --license-receipts /tmp/taskforge-license-receipts.json \
  --output-root /tmp/taskforge-train-quick --run
```

Use the corresponding split name in both commands for held-out conversion.
QUICK produces conversion evidence. An admitted training release still requires
shared license-receipt publication, execution measurements for the agent and grader,
deduplication and text-overlap receipts, reference-solution filtering of all tasks,
and Atlas content review, as described in the
[curation workflow](../../../../docs/references/task-curation.md).
The source supplies its original reference program for filtering and a rubric for
content review. External validation is recorded separately and does not certify Atlas
admission. These entries appear in the Pending intake view after the normal
Atlas publication workflow; they do not enter the default training selection.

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
