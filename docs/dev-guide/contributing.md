# Contributing to Marin

We welcome contributions that add missing features or fix serious issues. If you
are unsure whether a change is wanted, open an issue or ask in the
[Marin Discord](https://discord.gg/J9CTk7pqcM) before sending a PR. We are
unlikely to merge typo fixes, stylistic rewrites, or speculative refactors that
are not tied to an issue.

If you are new to Marin, ask for code review in the `#code-review` channel of
the [Marin Discord](https://discord.gg/J9CTk7pqcM). If you are unable to join
the Discord, tag a Marin maintainer in the issue or pull request.

## Propose an evaluation

[Submit a benchmark](https://github.com/marin-community/marin/issues/new?template=submit-eval.yml)
or ask your agent to use `submit-eval`. You can propose a benchmark without
implementing it. See [how review works](../tutorials/add-evaluation.md#propose-a-benchmark).

## AI-generated contributions

We use coding agents ourselves and accept contributions made with them. We do
not accept drive-by PRs that an agent produced in one shot.

The rule of thumb: if your agent can do it in one shot, so can ours, so please
do not burden us with the PR. A throwaway agent-generated change costs us more to
review than it cost you to file. If you do contribute agent-assisted work, hold
it to the same bar as the rest of this guide: confirm the change is needed, that
it is correct, and that you can explain why it matters.

## Setup

Complete the [installation guide](../tutorials/installation.md), then install
the development dependencies and the Git hook that runs `infra/pre-commit.py`:

```bash
uv sync --package marin-core --group dev
make setup_pre_commit
```

### Linting

The Git hook configured above runs `./infra/pre-commit.py` before each commit so that the repo-standard lint/format checks pass.
You can also run them manually with `./infra/pre-commit.py --all-files --fix` or via `make lint`.

### Testing

Run a narrow test while editing, then run all safe tests affected by the branch
and working tree:

```bash
uv run pytest <relevant test paths>
uv run --no-project infra/ci/run_tests.py
```

`pyproject.toml` already excludes the slow, integration, data-integration,
live-cluster, Docker, and manual markers by default. Do not pass `-m 'not slow'`:
`-m` replaces the whole default expression, so it re-selects the cluster and
Docker tests it looks like it is narrowing.

The root and standalone Levanter pytest configurations load
`infra.ci.pytest_timeout_guard` from the checkout through their configured Python
paths. The guard dumps thread state and starts a delayed hard-kill timer when a
signal-based timeout cannot stop a test; an import failure is a test-environment
error, not a product-test failure.

### Opening a pull request

Before opening a pull request:

1. Run `./infra/pre-commit.py --all-files --fix`.
2. Run `uv run --no-project infra/ci/run_tests.py`.
3. If your change adds, removes, renames, or rewires docs pages or docs-owned links, run `uv run python infra/check_docs_source_links.py`.
4. If your change is docs-heavy, run `uv run mkdocs build --strict`.
5. If your change adds or rewrites substantial prose, do a final prose-only review using [the writing guide](writing-style/index.md). Remove generic significance framing, stock AI-writing templates, and polished filler that does not add information.
6. Follow [the PR writing guide](writing-style/pull-requests.md) for the PR title and body. The body becomes the squash-merge commit message. It says what the PR changed and why, distinguishes prior from post-PR behavior, and retains the evidence and caveats a future reader needs.
7. If the work came from an issue, end the PR body with `Fixes #NNNN` or `Part of #NNNN`.
8. After pushing, verify the relevant GitHub CI checks pass before considering the PR ready for review.

## Guidelines

Please see the [guidelines](../explanations/guidelines.md) for principles and practices for Marin.
