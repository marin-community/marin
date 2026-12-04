Today, this document is for the developer who wishes to contribute to Marin.
Tomorrow, this document will be for an AI agent who will help us enforce the
guidelines.

# GitHub issues

- Every issue should have a meaningful title and description that provides
  sufficient context (see more details below).
- Every issue should be assigned to one primary person who is responsible for
  submitting and merging a PR against it.
- Every issue should be tagged with a priority label:
  * p1: Should be done this week
  * p2: Should be done this quarter
  * p3: do it later
- Every issue should be tagged with a type label:
  * bug: represents an unexpected, undesirable behavior that needs to be fixed
  * documentation: a request to add documentation
  * infrastructure: address a problem with the performance or ergonomics of
    working on the cluster
  * experiment: tracks an experiment-related task in Marin. See [where to start experiments](#experiments).
- Comments on issues should also have sufficient context and be substantive.
  Minor edits should be made directly to the issue description.

## Issue description

- The description of each issue should provide enough **context** for someone
  who has experience building language models (not necessarily in Marin)
  and has a rough idea of how Marin works.
- **Link** to any relevant papers, GitHub issues, pointers to code, etc.
- State clearly (i) what the **problem to be solved** is and (ii) what the
  **definition of done** is (when the issue can be closed).  Be as concrete as
  possible with specific metrics, stack traces, commands that were run, etc.

# GitHub pull requests

Agents can use the `manage-pr` skill for PR
description style, testing requirements, and self-review.

## General code style

- Every file should have a top-level docstring that describes the high-level
  purpose and a rough sketch of the design.  For test files, the testing strategy
  should be described if needed.
- Every non-trivial function should have a meaningful docstring that documents
  the arguments and return value.  Include high-level context that's not
  obvious from the function and variable names (don't just paraphrase the
  code).  Give a concrete example of an input and output if appropriate.
- Use type hints for all variables, function arguments, and return values.
- Use `logger.info` for logging instead of `print`.
- Use `dataclass(frozen=True)` instead of untyped dictionaries.
- Write simple unit tests for any tricky piece of code.
- Break code into small pieces as opposed to having giant monolithic functions
  when the pieces could be reusable. But please keep in mind the [rule of three](https://en.wikipedia.org/wiki/Rule_of_three_(computer_programming)).

# Experiments

Use [Research Engineering](../dev-guide/research-engineering.md) when answering
a question requires iterative experiments or comparing alternatives. Start with
a coordinating issue in
[marin-logbooks](https://github.com/marin-community/marin-logbooks) and a
Marin-derived research branch there. Keep the notebook, trial code, and analysis
on the research branch. Link any existing Marin issue that tracks the related
engineering work.

Use a Marin issue for a repository change, bug, or implementation decision.
A one-off check can record its results in the existing issue or PR.
[Experiment records](../dev-guide/experiment-records.md) describes when a
conversation or run report is enough.

## Experiment issues

In the Logbooks issue, state the hypothesis or decision, the baseline,
the comparison and metrics, and the evidence that would justify a choice.
Update the issue at milestones with conclusions and links to pinned evidence.
Keep detailed attempts and interpretation in the research notebook.

## Experiment PRs

Once the research identifies a change Marin should maintain, open a contribution
PR with the selected code and a `Research logbook:` link to the coordinating
issue. Include a small sanity check or dry run when it helps reviewers validate
the code or estimate the cost of a larger run. Maintained runnable recipes can
live in `experiments/`.

Experiments are defined using the [lazy artifact system](../explanations/lazy-artifacts.md),
which represents a DAG of typed artifact handles. Each handle carries a recipe that
calls a (possibly remote, via Fray) function with a custom config.

Notes:

- Include a brief summary of what the recipe runs in its module docstring.
  Link the coordinating Logbooks issue or the Marin implementation issue.
- Name artifact variables based on what they produce (e.g., `llama3_8b_model`
  rather than `llama_8b_model_step`).
- Try to avoid using full GCS paths (e.g., gs://marin-us-central2/...).
  Instead, import the corresponding utility or experiment file that produced the
  artifact handle and depend on it directly. This makes the dependency structure
  explicit.
- After the full experiment runs, use `ArtifactStep.adopt(name, version, source=...)`
  to reference heavy completed artifacts as pre-existing data. This keeps them
  visible in the dependency graph while preventing accidental re-execution.
- When possible, use the standard helpers (e.g., `train_lm`, `eval_steps`) if
  the configuration details are orthogonal to the aspect being varied in the
  experiment.
