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

## Grader placement and prompt hygiene

Place every task at the lowest-overhead tier that preserves the source's grading
contract. Do not inherit a container or script grader from an upstream archive
(for example, a Dockerfile that only writes `/app/answer.txt`) when the task is
pure text or lightweight Python.

1. **In-process `VerifyitGrader` (`placement=None`, no `grader=` on `CurationRecipe`).**
   Use for any mode in `verifyit.candidate.IN_PROCESS_MODES` (see
   [TaskCompendium graders](../../../../lib/taskcompendium/README.md#what-is-a-grader)),
   including `McqExtraction.FINAL_CHOICE` and `IfevalAggregation.FRACTION`. Do not
   wrap an in-process mode in a `ScriptGrader` or attach `GraderMachine` /
   `GRADER_PACKAGES`. If a small, general option on a `verifyit` spec eliminates
   a custom script cleanly, extend `lib/verifyit` instead.
2. **Host-side `VerifyitGrader(mode="judge")` (`placement=None`, no `grader=` on `CurationRecipe`).**
   `JudgeSpec` runs on the host through `JudgeConnection`, including deterministic
   pre-checks (`exact_gate`, `constraints`). Never attach `GraderMachine` or
   `GRADER_PACKAGES` to a pure `JudgeSpec` recipe.
3. **ShellSim `ScriptGrader` (`CommandSemantics.SHELL_SIMULATOR` + `PackageSpec(pypi_packages=(...))`).**
   Prefer over Docker or `packages_lock` for script graders that need only
   POSIX shell builtins, Python stdlib, and ShellSim WASI catalog wheels (and
   avoid WASI-unsupported primitives such as `fork`, `signal.alarm`,
   `resource.setrlimit`, native compilers, and raw sockets). Pass
   `PackageSpec(pypi_packages=())` for CPython alone or list named WASI wheels;
   bare `PackageSpec()` creates a shell-only machine without `python3` (see
   [Shellbox](../../../../lib/shellbox/README.md)). Non-in-process
   `VerifyitGrader` modes (such as `stdio` or `pytest`) still use Tier 4 until
   runtime staging ships `verifyit` onto ShellSim machines.
4. **Dedicated `GraderMachine` (`packages_lock` or built `Environment`).**
   Use only when grading needs native Linux processes, compiled toolchains, or
   packages outside ShellSim (see [task-curation environments](../images/README.md)).
   Never attach `GRADER_PACKAGES` to a conversation task's agent environment.
5. **`AgentMachine`.**
   Reserve for stateful workspace or repository tasks whose verifier must run
   inside the agent's mutated filesystem.

When lowering tasks to direct replies:

- Strip sandbox delivery artifacts (`/app/answer.txt`, `/app/response.txt`,
  heredocs, terminal-agent footers) and record every rewrite with
  `rewritten_task` / `NormalizationChange`.
- Match `answer_format` to the prompt and grader (see
  [Answer formats](../../../../lib/taskcompendium/README.md#answer-formats));
  use `StatedFormat` when the prompt already dictates the output format so no
  conflicting instruction is appended.
- Fail closed with typed `source_defect(...)` / `unsupported(...)` rejections
  instead of silent fallbacks, keep private answers and scripts in verifier or
  oracle resources rather than `context.events`, and use static `Reply` controls
  (`reference_reply`, `answer_reply`) for in-process graders instead of
  `OracleCommand` scripts.

## Script graders

If the grader needs a script, put it next to the module as `<name>_grade.py`;
vendor an upstream scorer under `<family>/scorers/`. Build the grader with `grade_script`,
`shipped_files` and `script_package` from
`taskcompendium.convert.script_grader`, which ship the script, the scorer
files and the row's `config.json` in the task's verifier resources.

- **Tier 3 (ShellSim):** leave `CurationRecipe(grader=None)` (`CurationRecipe.grader`
  accepts only `Environment`, not `PackageSpec`) and pass
  `EnvironmentRequirements(command_semantics=CommandSemantics.SHELL_SIMULATOR, package_spec=PackageSpec(pypi_packages=(...)))`
  as `environment` to `script_package` (or directly in `GraderMachine(environment=...)`).
- **Tier 4 (native Linux):** set `grader=GRADER_PACKAGES` from
  [environments.py](environments.py) and pass `required_grader_environment(context)`
  as `environment`. A script that needs more declares its own `Environment` (see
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
| [skyrl/ifeval.py](skyrl/ifeval.py) | Nemotron IF and RLVR IFEval, graded by `nemotron_if_grade.py` with verifyit; the only control is an empty reply, since the sources publish no passing replies. RLVR IFEval source version 6 declares `StatedFormat`, since each prompt states the constraint its grader checks; it counts the asked letter in either case, since its prompts name a letter, counts paragraphs between `* * *` or `***` dividers, since its prompts write `* * *`, expects a repeat-prompt reply to begin with the request alone, as the prompt's instruction sentence asks, rejects response-language rows because its grader has no reliable language detector, and rejects keyword-frequency and placeholder rows whose count is above the largest the IFBench training split ([ifbench.py](ifbench.py)) draws for the same instruction, since the easiest reply that passes a large count repeats the keyword or the placeholder. |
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
| [bixbench_instruction_following_fixes.py](bixbench_instruction_following_fixes.py) | Synthetic file-delivery tasks targeting failures observed in Mochi-SFT's BixBench traces, with separate training and held-out splits. |
| [pdbthink_rl.py](pdbthink_rl.py) | Tool-free protein coordinate questions designed to improve performance at the PDBThink benchmark |
| [nemo_tool_calls.py](nemo_tool_calls.py) | Evaluation-only next actions from the pinned NeMo conversational tool-use source; verifyit matches function names and strict JSON arguments in process. |
| [harbor_cohorts.py](harbor_cohorts.py) | Harbor packages from the FWeindel validated-task releases (FACET v2 and v3, FineEnvs v2 and v3), PDBThink's coordinate training split, laion's RTS-1K and the Zhongzhi1228 Recursive-Task-Synthesis release it derives from, lowered by `taskcompendium.importers.harbor` with each package's own tests. The synthesis release shards its 37,484 packages into repository tars, which `harbor_packages.staged_tar_package_rows` reads as one package per task directory; its Dockerfile `RUN` and `COPY` steps replay at task start over a digest-pinned shared base image on the normalized machine shape. Scale-SWE-Verified rows become the package its harness describes: a per-task repository image, the parent commit's state and the released test ids. |
| [fineenvs_harbor.py](fineenvs_harbor.py) | FineEnvs' released Harbor repositories: MiMo-V2.6-RL code, music, terminal and webdev packages lowered from their digest-pinned images with the release's setup replayed as the sandbox setup and their own verifiers, plus the general (MCP outside Compose) and fineproof (host judge credential) packages, which the importer defers with their reasons. Repo2RLEnv's CLI-Gym, code-instruct and commit-runtime generations lower the same way, with commit-runtime's Compose anti-contamination host pins rewritten as an environment setup step. |
| [fineenvs_smoldata.py](fineenvs_smoldata.py) | 5,000 SmolDataEnvs data-analysis questions, each staged from its public Hugging Face bucket by `fineenvs_smoldata_pull.py` and scored by the release's pinned `grader.py` through `fineenvs_smoldata_grade.py`. |
| [tasktrove/code.py](tasktrove/code.py) | TaskTrove competitive programming (Code Contests, Codeforces, Nemotron competitive coding, TACO), graded by stdio cases with `COMPILER_GRADER_PACKAGES`. |
| [tasktrove/python_tests.py](tasktrove/python_tests.py) | TaskTrove Python unit-test sources as one table, graded by pytest. |
| [tasktrove/nl2bash.py](tasktrove/nl2bash.py) | TaskTrove shell tasks, graded by an output checker. |
| [tasktrove/repositories.py](tasktrove/repositories.py) | TaskTrove SWE repositories; no agent image covers their per-task repositories. |
| [tasktrove/structured_outputs.py](tasktrove/structured_outputs.py), [tasktrove/instruction_following.py](tasktrove/instruction_following.py) | Structured format and grounding checks; instruction-following constraints; citation answers that must cite each required document part in an accepted marker form. |
| [tasktrove/math.py](tasktrove/math.py) | TaskTrove math, graded by verifyit's `math` mode in the grader sandbox; source scorer parity is not guaranteed. |
| [tasktrove/judged.py](tasktrove/judged.py), [tasktrove/qa.py](tasktrove/qa.py) | Judged responses and open QA (verifyit judge, admitted without controls), and knowledge MCQA. |
| [tasktrove/calendar.py](tasktrove/calendar.py), [tasktrove/multichallenge/sources.py](tasktrove/multichallenge/sources.py), [tasktrove/puzzles.py](tasktrove/puzzles.py) | Calendar scheduling (the archive's checker), multi-turn challenges (verifyit judge) and puzzles. |
| [ultradata_rl_2609.py](ultradata_rl_2609.py) | openbmb/UltraData-RL-2609 Math and Knowledge configs: the source prompt and its reference answer, with the verifyit math comparator grading Math and the standard reference judge returning the verdict for Knowledge. Both are private-always, because the card forbids reposting or re-hosting its artifacts without written permission. |
| [lc_ordinality/tasks.py](lc_ordinality/tasks.py) | The cleared `marin-logbooks#195` long-context ordinal binding release as two populations: the 8,000-row training split and the 600-row held-out evaluation split. Each row's own accepted answers bind a verifyit `ExactSpec`, graded in process; the golden control is the row's answer and the empty reply scores zero. |
| [chip_sim/](chip_sim/) | Chip-synthesis sources, each in its own subdirectory: riscv-formal's RV32I instruction models, Ibex's vendored SECDED assertion bundles, the EPFL combinational circuits and OpenABC-D's initial netlists. Formal tasks are graded by an SBY proof in the `chip-synthesis` image; synthesis tasks by an ABC equivalence check plus a required LUT-6 size or depth improvement. |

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
A superseded upstream pin stays beside the family that owns its replacement release,
as [tasktrove/multichallenge/sources.py](tasktrove/multichallenge/sources.py) does.
These entries remain visible in the
Atlas and are omitted from campaign execution. Add a recipe when a source's
conversion is implemented, retaining its stable source ID.
