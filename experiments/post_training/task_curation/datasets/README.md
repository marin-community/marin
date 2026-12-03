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
   Set `SourceInfo`'s stable `id`, display `title`, `origin`, family and tags.
   Leave `count=None` unless the pinned input population has been counted.
   Keep an existing ID when updating a source so its Atlas reviews remain linked.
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
| [skyrl/ifeval.py](skyrl/ifeval.py) | Nemotron IF and RLVR IFEval, graded by `nemotron_if_grade.py` with verifyit; the only control is an empty reply, since the sources publish no passing replies. RLVR IFEval source version 3 rejects response-language rows because its grader has no reliable language detector. |
| [skyrl/mcq.py](skyrl/mcq.py) | GPQA and OpenScience multiple choice. |
| [skyrl/preference.py](skyrl/preference.py) | HH-RLHF and KTO preference components; no runnable grader. |
| [nemotron_ultra/components.py](nemotron_ultra/components.py) | Nemotron RL Ultra blends: one `COMPONENTS` table over the mopd, rlvr1 and rlvr2 blends. [graders.py](nemotron_ultra/graders.py) converts the rows; a graded component ships a `*_grade.py` script with the vendored NeMo Gym scorer it calls, except the math components, which the verifyit math comparator grades in process. |
| [lean/proofs.py](lean/proofs.py) | ProofNet-Verified, graded by `lean_grade.py`: the reply's proof of a frozen statement is compiled with the grader image's Lean and Mathlib, and Prime Intellect's checker replays it in the kernel, accepting only the frozen statement with the standard axioms. `check_statements.py` validates every contract with the grader's reference check. |
| [lean/numina.py](lean/numina.py) | NuminaMath-LEAN rows with a human statement and proof, as training tasks graded by `lean_grade.py`; each row's own proof is its golden control. `eval_overlap.py` finds the rows that restate a frozen Lean eval problem and writes `eval_overlap.json`, which the converter excludes. |
| [arc/arc.py](arc/arc.py) | TaskTrove ARC-AGI tasks and the Ultra NVARC components' converter, graded by the vendored NVARC scorer through `arc_grade.py`. |
| [reasoning_gym/tasks.py](reasoning_gym/tasks.py) | TaskTrove Reasoning Gym tasks, and entries generated from the pinned `reasoning_gym` wheel, which `reasoning_gym_grade.py` regenerates with the grader packages before scoring. Verifyit repairs five pinned scorers that give full reward to fixed incorrect replies. Generated rows retain a recorded wrong-answer control. |
| [structure_closure.py](structure_closure.py) | Snowball v0.1 structural train and development-validation splits. Assistant text prefills use the serving model's tokenizer; verifyit grades the first completed outer region in process. |
| [taskforge_artifact_completion.py](taskforge_artifact_completion.py) | Published artifact-completion environments: 5,000 training, 6 held-out calibration and 60 held-out evaluation tasks. Inventory entries retain external QC while Atlas admission is pending; see the [release details](#taskforge-artifact-completion). |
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

## Taskforge artifact completion

The [published release](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/tree/8c031fe9f495fd251b2f25c83a8c04c0f6163542)
contains six seeded task families for saving a computed answer to a required file.
DeepSeek V4.1 Flash authored the generators through Taskforge's staged SDK;
the expansion to 5,000 training instances reused those generators without further
model calls. The [experiment README](https://github.com/timodonnell/post-training-data-experiments/blob/7b2d8222de8fb7c1a8590c56012af70066eb23e9/experiments/2026-12-02-taskforge-artifact-completion/README.md)
records the proposals, generation and validation procedure, and model comparison.

Three source entries keep `train` (5,000, training use), `calibration` (6, evaluation
use), and `evaluation` (60, evaluation use) separate. Load only `data/train.parquet`
or `taskspec/train.jsonl` for training. The release contains canonical TaskSpecs
with private script graders and a digest-pinned Python image. Its `case_json`
column, verifier resources and reference programs contain answers; they must not
be exposed to the policy. The splits have disjoint seeds and visible fixtures
but share the same generators. Fixed paths and small answer spaces limit diversity.
Reward measures the artifact; clean termination is a separate metric.

The [release manifest](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/blob/8c031fe9f495fd251b2f25c83a8c04c0f6163542/release.json)
records 5,066 passing Docker reference programs and 30,396 rejected invalid-answer
checks. Those checks are direct checker calls, not complete agent episodes.
The [training integration record](https://huggingface.co/datasets/timodonnell/taskforge-artifact-completion/blob/8c031fe9f495fd251b2f25c83a8c04c0f6163542/metadata/training-integration.json)
adds 48 scripted agent episodes on 12 training tasks: 12 reference solutions pass
and 36 chat-only, wrong-path or literal-tool-markup submissions fail the private
verifier. DeepSeek's
60/60 success rate applies only to the held-out evaluation split; no model accuracy
has been measured on the 5,000 training tasks.

These entries can publish now as **Inventory** with external QC and no Atlas
admission or Atlas-run sampled quality assessment. Merging the declarations does
not update the live catalog: a normal curation campaign and the
[Atlas loader](../../../../docs/references/rl-data-atlas.md#updating-atlas) publish
them without requiring task import. Until an ingestion attempt publishes measured
counts, the catalog count stays empty; release counts remain in the notes and QC.

Admission for training selection requires a separate import. The existing
[prebuilt-cohort importer](../prebuilt.py) expects `tasks.parquet` containing each
TaskSpec wrapped with agent and verifier machine settings (CPU, memory, storage
and GPU requirements). This release instead stores TaskSpecs directly in
`data/{split}.parquet`. Either republish split-specific prebuilt cohorts or extend
the importer to read these files; also replace its hard-coded training use so the
held-out splits retain evaluation use. The import must validate every task's
schema and environment, provide the runtime machine settings, and record an
admission manifest tied to the imported revision. The upstream execution checks
are supporting qualification evidence, not that Marin admission record.

## Judge-graded sources

The judged, open-QA and MultiChallenge sources grade with verifyit's judge mode.
Verification cannot run their graders yet: the grader packages have no judge client
(`openai`), and grading machines deny network access, so a sandboxed judge cannot
reach an endpoint. Their verification stage is therefore empty: no task is sampled,
`verify/report.json` records `skipped` with reason `judge grader; no control path
yet`, and kept rows are admitted to `final/`. Choosing where the judge runs and how
it receives the endpoint and credentials is follow-up work.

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
