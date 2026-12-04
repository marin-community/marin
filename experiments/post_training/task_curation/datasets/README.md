# Dataset declarations

Every RL dataset is one `RlDataSource` declared here, and every declaring module
exports `sources()`, which [sources.py](../sources.py) collects into the catalog.
Each source combines source information, its typed `config` and one registered
pipeline callable. The callable owns ingestion and stages. The reusable
`process_rows` callable accepts `CurationRecipe` for pinned row conversion,
optional review and grader controls. See the [reference](../../../../docs/references/task-curation.md#declarations)
for declaration fields and artifact outputs.

## Adding a dataset

1. Add an `RlDataSource` to the closest family module. Declare the upstream
   `SourceOrigin`, `upstream_dataset`, `upstream_name` and any subset or variant;
   put the internal conversion path in `build_path`. IDs and titles are generated
   from those fields. Preserve historical aliases when changing metadata. Leave
   `count=None` until a complete pinned population establishes its count.
2. Supply both `config` and a pipeline accepting the source and `PipelineOptions`.
   The common row converter uses `CurationRecipe` and `process_rows`;
   [skyrl/math.py](skyrl/math.py) is an example. A source importing a qualified
   pinned release uses the registered importer in
   [campaign_releases.py](campaign_releases.py). Reuse `taskcompendium.convert`
   helpers. Excluded or deprecated sources retain their converter and history;
   an inventory-only declaration cannot replace conversion.
3. Import a new module and include its `sources()` results in
   [all_sources()](../sources.py). Register the mandatory exact-input census,
   deduplication and lexical evidence through the
   [receipt procedure](../../../../docs/references/task-curation.md#updating-pinned-registry-receipts).
   Add a behavioral conversion test in the family test module.
4. Use QUICK for conversion diagnostics and SAMPLE or FULL for qualification and
   content QA. Oracle filtering covers every oracle-bearing task in both modes,
   with exclusions and the final retained population recorded separately from QC.
   Follow the [curation reference](../../../../docs/references/task-curation.md)
   for admission gates and inspect records through `CurationCatalog`. Commit the
   declarations and verified receipt references, then use the
   [Atlas loader](../../../../docs/references/rl-data-atlas.md#updating-atlas)
   for an authorized catalog update.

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
| [browsecomp/](browsecomp/README.md) | Evaluation-only BrowseComp-Plus task-directory preparation with the pinned offline BM25 retrieval protocol; admission remains pending exact-pin receipts. |
| [terminalworld/tasks.py](terminalworld/tasks.py) | Full native Harbor population as TRAIN under the user decision of 2026-11-22. Upstream `test` naming is retained; standard TRAIN decontamination applies. Verified and sample are subsets. |
| [ifbench/tasks.py](ifbench/tasks.py) | Explicit IFBench training split with the original pinned IFEvalG scorer and hidden constraint bundles. No released oracle; final-pin lexical, SAMPLE and admission receipts remain pending. |
| [cascade/tasks.py](cascade/tasks.py) | Cascade-2 TRAIN subsets with original NeMo MCQA, structured-output and configured symbolic math grading. Unsupported IF, workplace and SWE runtime contracts retain typed rejections. Pending final-pin qualification. |
| [skyrl/math.py](skyrl/math.py) | MarinSkyRL math and numeric-answer sets, graded in process. |
| [skyrl/code.py](skyrl/code.py) | APPS, Eurus-2 code, verifiable coding problems and Gretel text-to-SQL, graded by `apps_grade.py`, `lcb_grade.py` and `sql_grade.py`. |
| [skyrl/ifeval.py](skyrl/ifeval.py) | Nemotron IF and RLVR IFEval, graded by `nemotron_if_grade.py` with verifyit; the only control is an empty reply, since the sources publish no passing replies. RLVR IFEval source version 3 rejects response-language rows because its grader has no reliable language detector. |
| [skyrl/mcq.py](skyrl/mcq.py) | GPQA and OpenScience multiple choice. |
| [skyrl/preference.py](skyrl/preference.py) | HH-RLHF and KTO preference components; no runnable grader. |
| [nemotron_ultra/components.py](nemotron_ultra/components.py) | Nemotron RL Ultra blends: one `COMPONENTS` table over the mopd, rlvr1 and rlvr2 blends. [graders.py](nemotron_ultra/graders.py) converts the rows; a graded component ships a `*_grade.py` script with the vendored NeMo Gym scorer it calls, except the math components, which the verifyit math comparator grades in process. |
| [lean/proofs.py](lean/proofs.py) | ProofNet-Verified, graded by `lean_grade.py`: the reply's proof of a frozen statement is compiled with the grader image's Lean and Mathlib, and Prime Intellect's checker replays it in the kernel, accepting only the frozen statement with the standard axioms. `check_statements.py` validates every contract with the grader's reference check. |
| [lean/numina.py](lean/numina.py) | NuminaMath-LEAN rows with a human statement and proof, as training tasks graded by `lean_grade.py`; each row's own proof is its golden control. `eval_overlap.py` finds the rows that restate a frozen Lean eval problem and writes `eval_overlap.json`, which the converter excludes. `check_statements.py --write-replies` writes `numina_replies.json`, which the recipe fetches by URL and SHA-256: the converter drops the tasks whose hypotheses `grind` shows to contradict each other, and labels every other task `lean.fixed_reply` with whether one fixed reply that tries fifteen tactics proves it. `numina_statement_flags.json` holds two LLM judges' verdicts on the statements: the converter drops the vacuous ones and those whose hypotheses give the answer away, and labels those it found weaker than the problem or different from it `lean.statement_flag`. |
| [arc/arc.py](arc/arc.py) | TaskTrove ARC-AGI tasks and the Ultra NVARC components' converter, graded by the vendored NVARC scorer through `arc_grade.py`. |
| [reasoning_gym/tasks.py](reasoning_gym/tasks.py) | TaskTrove Reasoning Gym tasks, and entries generated from the pinned `reasoning_gym` wheel, which `reasoning_gym_grade.py` regenerates with the grader packages before scoring. Verifyit repairs five pinned scorers that give full reward to fixed incorrect replies. Generated rows retain a recorded wrong-answer control. |
| [structure_closure.py](structure_closure.py) | Snowball v0.1 structural train and development-validation splits. Assistant text prefills use the serving model's tokenizer; verifyit grades the first completed outer region in process. |
| [protocol_probes.py](protocol_probes.py) | Generated evaluation tasks for agent protocols (answer file, tool execution, URL loading). Each answer is a nonce, so the exact-match reward is the protocol result. |
| [thoughtcrime.py](thoughtcrime.py) | Evaluation prefixes mined from Marin pi trajectories, one per benchmark task, before a reply that closed its reasoning span twice or opened a second span; one-turn tool-calling tasks that verifyit's `reasoning_markup` mode grades in process. |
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

[RL data for BixBench artifact-completion failures](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/tree/2c3f0114edf9a5d4bae9bc00bc720f24137211dd)
is registered in `pending_measurement_sources()` for the Atlas on
`atlas-env-audit`. It has three separately selectable sources: `train` (5,000,
TRAIN), `calibration` (6, EVAL), and `evaluation` (60, EVAL). The
[converter](taskforge_artifact_completion.py) reads only each split's pinned
Parquet file and rejects rows labeled for another split. It preserves instructions,
worker files, tools, output paths and private graders, adopts Atlas's task ID and
pinned row provenance, and installs the published reference program only as a private
oracle resource. Neither `case_json` nor its answers enter the policy workspace.

These synthetic tasks target missing answer-file submissions and related tool-use
and stopping problems observed in the Mochi step-400407 coding model's
[BixBench traces](https://applets.marina.oa.dev/a/0f466733-5be0-4230-ac6d-4c3830896049/v/8/)
(Marina login required). They contain no BixBench benchmark examples. Improvement
on BixBench after RL has not been measured.
The repository and Atlas source IDs retain their `taskforge-artifact-completion`
identity. This revision replaces the original training descriptions; the original
release remains available at `8c031fe9f495fd251b2f25c83a8c04c0f6163542`.

DeepSeek V4.1 Flash authored six generators through Taskforge's staged SDK. The
families cover existing-result delivery, filtered aggregation, script recovery,
stale outputs, quoted paths and optional diagnostics. The
5,000-task expansion reused their seeded generation programs. DeepSeek then wrote
new descriptions for all 5,000 training tasks, and GLM 5.3 independently reviewed
each rewrite. Normalizing paths and numbers now leaves 5,000 distinct descriptions,
up from six, with 4,711 distinct first-12-word openings. All executable requirements
remain identical; the calibration and evaluation files are byte-identical to the
original release. The [experiment record](https://github.com/timodonnell/post-training-data-experiments/blob/682a74a15d2823848b1f04c7c6d2b2bceb127406/experiments/2026-12-03-bixbench-description-diversity/README.md)
contains the prompts, model provenance, validation and reproduction commands.

The original 5,066 tasks passed their reference programs in Docker and rejected
six invalid-answer checker inputs each (30,396 calls). That evidence is reused
for the unchanged executable components. For all 5,000 rewrites, separate Python
calculations from fixture files matched the expected answers, and executable-contract
identity checks passed. Scripted full-rollout
controls cover 12 original training and 6 calibration tasks, separately from model
accuracy. DeepSeek saved the correct artifact and stopped cleanly on a fixed,
balanced sample of 60/60 rewritten training tasks. It used fresh solver contexts,
but also authored the descriptions. No model has solved the full rewritten set.
The unchanged evaluation split retains DeepSeek's 60/60 artifact and clean-stop
result. Splits have disjoint seeds and input files but share six computational
templates. Small answer spaces and fixed paths limit problem diversity, and reward
does not penalize continued looping after the correct artifact is saved.

To reproduce conversion locally, generate the exact-pin license receipt and run
the normal QUICK path. These commands also require read access to the Atlas
catalog's referenced storage artifacts:

```bash
uv run python -m experiments.post_training.task_curation.license_check \
  'https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion@2c3f0114edf9a5d4bae9bc00bc720f24137211dd' \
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

The judged, open-QA and MultiChallenge sources grade with verifyit's judge mode.
Verification cannot run their graders yet: the grader packages have no judge client
(`openai`), and grading machines deny network access, so a sandboxed judge cannot
reach an endpoint. Their verification stage is therefore empty: no task is sampled,
`verify/report.json` records `skipped` with reason `judge grader; no control path
yet`, and kept rows are admitted to `final/`. Choosing where the judge runs and how
it receives the endpoint and credentials is follow-up work.

## Native Harbor inspection releases

`native_harbor.py` preserves original Harbor task files, their permission bits and timestamps,
including separately shipped solution archives. The TaskSpec keeps all execution and verifier
files private and delegates grading to the native Harbor Trial. The original `task.toml` retains
its resource shape, network policy, setup timeout and grading boundary. This path does not lower
workspace state into a file-capture contract or substitute an actor environment.

`native_quick.py` runs the full-population QUICK pipeline over a named entry in
`retired-inventory-only.json`, publishes a private `open-athena` TaskCompendium release, and
reads the upload back to verify file hashes. For example, inside a production-priority CPU Iris
job with a three-day timeout:

```bash
uv run --with-editable './lib/taskcompendium[pipeline]' python -m \
  experiments.post_training.task_curation.native_quick \
  --source 'TaskTrove:DCAgent__exp_rpt_nemotron-cpp' \
  --root /tmp/native-quick-UNIQUE_VERSION \
  --evidence-root s3://marin-us-east-02a/marin/rl-data/atlas-disposition/UNIQUE_VERSION/results
```

Choose a fresh output version. Hub inputs must first be acquired with `harbor_hub.py`; pass the
completed acquisition root with `--hub-input`. The reader uses only its frozen selected task
references. Archive links that inline TaskCompendium files cannot represent, missing environments,
and grading-boundary mismatches remain mechanical exclusions. Quality warnings never exclude a
package from this QUICK conversion.

`native_releases.py` registers executed private releases from their ledger records. Its callable
imports them through QUICK, verifies every serialized TaskSpec hash, and writes a normalized view
without a `final/` view. These inspection releases require separate SAMPLE/FULL qualification,
full-population oracle filtering when solutions exist, and an exact-pin lexical-decontamination
receipt before admission. The backend capability pass supplies actor-only Daytona measurements,
fingerprints, examples and decontamination evidence.

Entries that cannot preserve an executable contract remain retired with a per-entry reason in the
ledger. Their old artifacts and review history stay archived.
