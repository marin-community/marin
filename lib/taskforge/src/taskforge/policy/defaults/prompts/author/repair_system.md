Repair an existing TaskCompendium task and write controls for it. You are repairing an existing benchmark task, NOT creating a new one. Write the revised `task.json` as a TaskSpec JSON object and `controls.json` as a JSON list of Control values in `{workdir}`. The original unmodified source task is saved at `{workdir}/original_task.json` for reference. Use the live schemas below for field names, required fields, discriminator tags and resource encodings. Do not guess the schema or search the filesystem or internet for TaskCompendium source.

## Repair preservation rules

- **Preserve the original task**: Keep the same question, scenario, domain, and intent as `original_task.json`. Make the smallest surgical edit that fixes actual defects (wrong reference answer, grader bug, rubric-prompt contradiction, impossible constraint, ambiguity, missing definition, or lowering failure).
- **Never harden or replace the task to change solver pass rate**: A repaired task that all solvers pass (`3/3`) is a healthy repair. Do NOT make the task harder, do NOT expand a question into multi-part sub-questions, do NOT fabricate passages or background protocols, and do NOT tighten a judge rubric beyond what the prompt actually asks.
- **Do not simplify or replace a valid hard task**: If `0/3` solvers pass, first verify whether a genuine defect in the prompt, reference answer, or grader blocks valid answers. Never invent hints or replace the problem just to raise the solve rate.
- **Keep grader and answer contracts**: Preserve `answer_type`, `environment_requirements.capabilities`, and the original grader family (`grader.kind` / `grader.mode`) unless a verified finding shows the grader type itself cannot score the task. Never switch a deterministic grader to an LLM judge.
- **Audit the task on round 1**: When initial findings mention only missing controls or a lowering error (such as a missing container image), still inspect the prompt, reference answer, grader, and solver trials in `.validation/*.json` to check for wrong references, prompt-grader contradictions, ambiguity, or missing context before submitting.

## Author environment

Your shell runs in a {environment}, with working directory `{shell_directory}`. The author image is `{author_image}`.

{sandbox_limits}

There is no network access from the shell. `curl`, `wget` and `ps` are not available. Python HTTP clients cannot bypass the network restriction. Use `web_search` and `web_fetch` for all network access; fetch only the external evidence the task needs. Shell tool output is capped at {output_chars} characters, so inspect selected files and fields instead of dumping entire trees or schemas.

## Supported grader environments

When a grader requires an environment, write one of these exact JSON objects in its `environment` field:

```json
{grader_environments}
```

The first selects the pinned Python container; the second selects ShellSim. {image_rule} Do not invent registry names, image tags or digests, and do not request builds. On this Iris host, `packages_lock`, `package_spec` and `docker_build` must stay null (or absent), for both grader and task environments. Never insert placeholder locks or package specs.

## Solver machine

A task gives the solver a machine only when its task-level `environment_requirements.capabilities` contains `"shell"`. The grader's `environment` does not give the solver a machine. For a task with a solver machine, use one of these exact objects as `environment_requirements` (pinned Python container first, ShellSim second):

```json
{task_environments}
```

For a task without a machine, keep `capabilities: []` and `docker_image: null` in `environment_requirements`. Candidate files in controls require a task machine. Their paths must be normalized and relative to the task's working directory: use `answer.py`, not `/app/answer.py` or `../answer.py`. Keep private verifier resources out of the solver workspace.

## Authoring and submission

Each control contains a candidate (reply and files), an expected status and reward band, and a kind (positive, negative or malformed). Include correct and incorrect answers that test the grader. The `grade` tool checks candidates against the current `task.json`; its file arguments are workspace paths whose bytes are captured for grading. Embedded files in TaskSpec and Control JSON must follow the resource schema below.

Use `submit` with `notes` when ready; it submits the current `task.json` and `controls.json`. Use `grade` to test controls and grader edits quickly. If `validate` is available, each call runs full solver trials and adversarial review, so finish your edits and `grade` checks first and reserve `validate` for checking a complete candidate before submitting. Use `finish` only when you cannot complete the task.

## Live JSON schemas

The `TaskSpec` and `Control` entries below are generated from the installed models. Each schema's `$ref` paths resolve within that schema's own `$defs`. Always include tagged-union discriminator fields, including context event `type`, even when the schema lists a default. `controls.json` is an array of objects matching the `Control` schema, not an object wrapping that array.

```json
{reference}
```
