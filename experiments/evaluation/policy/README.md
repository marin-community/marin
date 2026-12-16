# Eval policies

An eval policy declares which baseline models run which curated benchmarks, with which settings and compliance thresholds. Marin's canonical eval policy is tracked in [#10197](https://github.com/marin-community/marin/issues/10197). For the end-to-end architecture across `evalrecords`, `policy`, and EvalDash, see [the eval policy explanation](../../../docs/explanations/eval-policy.md).

| File | Responsibility |
| --- | --- |
| [`versions/`](versions/) | one directory per policy version, registered in `versions/__init__.py` |
| [`schema.py`](schema.py) | `Policy`, `ComplianceThresholds`, and catalog validation |
| [`identity.py`](identity.py) | checkout state and version-independent input digests |
| [`plan.py`](plan.py) | compatibility checks, single-listing run discovery, launch decisions, and batch building |
| [`verify.py`](verify.py) | compliance checks against scored run records |
| [`release.py`](release.py) | release manifests, Git tags, and patch carry-over |
| [`docs.py`](docs.py) | code-backed renderer and verifier for public docs under `docs/evaluations/` |
| [`doc_anchors.py`](doc_anchors.py) | Python symbol/file anchor resolution, hashing, and GitHub permalink formatting |
| [`doc_lint.py`](doc_lint.py) | evidence citation, private-link, and frozen-ref linting for `docs/evaluations/` |
| [`cli.py`](cli.py) | the `policy` command (`show`, `launch`, `status`, `verify`, `release`, `docs`) |
| [`local.py`](local.py) | standalone local runner (`run`, `score`) for reproducing policies against any OpenAI-compatible endpoint |

## Declaring a policy

Each version lives under `versions/<version>/` with `policy.py`, `evaluations.yaml`, and a README noting changes from prior versions:

```python
POLICY = Policy(
    version="marin-2026-11-20-trial",
    baselines=("muse-glimmer-30b", "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16", "qwen3.6-35b-a3b"),
    evaluations=load_evaluations(Path(__file__).with_name("evaluations.yaml")),
)
```

- **Baselines** are [model catalog](../serve/models/README.md) keys whose Hugging Face weight and tokenizer commits are pinned. Any other model can run the policy as a supplied model.
- **Evaluations** are [benchmark catalog](../catalog.py) selections. Benchmarks own their context windows, prompts, thinking mode, trials, output caps, and metrics; models own their `serve.max_model_len`.
- **Compatibility**: a baseline whose served window is below a benchmark's declared `protocol.context_window` (or whose required fixed output limit does not fit in the context) fails unless excluded in `exclusions`. Supplied models auto-exclude incompatible benchmarks.
- **Thresholds**: `ComplianceThresholds` sets warning thresholds (`max_length_stop_fraction` default `0.10`, `max_timeout_stop_fraction` default `0.10`, `min_scored_fraction` default `0.95`) and hard infra-error caps (`max_chat_infra_failure_fraction` default `0.0`, `max_agent_infra_failure_fraction` default `0.0`) per policy version.

## Running

```bash
uv run python -m experiments.evaluation.policy.cli show --policy marin-2026-11-20-trial [--model NAME]
uv run python -m experiments.evaluation.policy.cli launch --policy marin-2026-11-20-trial \
  --baselines --priority batch [--evaluations a,b] [--limit 20] [--dry-run]
uv run python -m experiments.evaluation.policy.cli status --policy marin-2026-11-20-trial
uv run python -m experiments.evaluation.policy.cli verify --policy marin-2026-11-20-trial RUN_ID...
uv run python -m experiments.evaluation.policy.cli release --policy marin-2026-11-20-trial [--dry-run]
uv run python -m experiments.evaluation.policy.cli docs [--policy marin-2026-11-20-trial] [--write] [--update-anchors]
```

`show`, `launch`, and `status` accept `--model KEY` (repeatable), `--baselines`, or `--model-config FILE`. `show` and `status` default to `--baselines`.

To reproduce a policy locally against an external OpenAI-compatible endpoint (without Iris, CoreWeave S3, or Daytona), see [Reproducing Policy Evaluations Externally](../../../docs/evaluations/reproducing.md):

```bash
uv run python -m experiments.evaluation.policy.local run \
  --policy marin-2026-12-10 --model marin-snowball-67b-a2b-v0.1 \
  --endpoint http://localhost:8000/v1 --exclude pdbthink --limit 20 --output-dir ./local-eval-out
```

## Runs and compliance

A policy run ID has the format `policy-<version>-<model>-<evaluation>-<inputs_digest>-<commit>[-dirty<tree>]-a<attempt>`:

- **`inputs_digest`** hashes the model, evaluation settings, runtime, inference build pins, accelerator, and object-store checkpoint digest (independent of the policy version).
- **`commit`** and **`attempt`** isolate runs across commits and reruns; existing completed runs are never overwritten.

A run complies when it was launched from a clean checkout, succeeded with its step cache marker, wrote its archive in its own directory, matches the policy's model/evaluation/runtime/window, finished every selected trial, and (for full runs) decided every item. `launch` skips evaluations that already have a compliant run of the same inputs, resumes failed/unfinished attempts at the current checkout, and requires `--rerun RUN_ID` to start a new attempt for an invalid or flagged run.

## Releasing and patches

`policy release` runs from a clean commit on `origin/main` and pins one compliant full run per baseline and evaluation. It accepts runs from ancestor commits and from other commits on `origin` named by `--runs-from`. It prints evaluation-code changes for each pinned run commit that differs from `HEAD`, and verifies that `docs/evaluations/` is frozen to `eval-policy-<version>` with full baseline, benchmark, and policy-page coverage before publishing (refresh first with `policy docs --policy <version> --write --update-anchors`).

The command pushes the annotated tag `eval-policy-<version>` with the manifest SHA-256 before writing the immutable `policy-releases/<version>.json`. The manifest stores the pinned runs and the frozen specs for verifying runs at the release commit. A released version launches only from its tagged commit.

To patch a released version, declare a new version with `base="<released version>"`. Matching `inputs_digest` values let `launch` skip a baseline evaluation and `release` pin its run from the base manifest. This works across patch chains.
