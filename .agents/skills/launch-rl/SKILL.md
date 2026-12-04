---
name: launch-rl
description: Define, validate, submit, or restart a Marin SkyRL experiment through its artifact main. Use for RL launch files, SkyRLRolePlan or SkyRLTopology changes, MarinSkyRL configuration, RL smoke tests, and requests to launch or relaunch RL on Iris.
---

# Launch RL

Use the experiment's artifact graph as the launch interface. For the configuration model, role
arithmetic, and ownership boundaries, read [RL launching](../../../docs/references/rl-launching.md).
For a Snowball RL preset run through `rl`, including train-long, use `run-rl` instead.

## Define the experiment

- Define a Click `main` that constructs and returns the requested terminal `ArtifactStep` handles.
- Decorate it with `@rl_build_options`. Do not add another submission path to an experiment.
- Put artifact identity and a fully explicit `SkyRLRolePlan` in `SkyRLSpec`. Put cluster placement
  in `IrisSkyRLExecution`.
- Render role geometry from the plan. Do not repeat DP, TP, PP, EP, engine count, placement, or
  batch sizes as independent literals or Hydra overrides.
- Express models and data as artifact dependencies. Pin tokenizer and source revisions; do not depend
  on an ambient checkpoint path or whatever happens to be on a worker.
- Keep the generated `SkyRLLaunchConfig` YAML as the only Marin-to-MarinSkyRL boundary. Extend that
  config instead of adding request envelopes or internal per-field command-line flags.
- Size GB200/GB300 NVL72 allocations for Kueue rack placement.
  - When every role (policy and each inference engine) fits in `<= 16` nodes (`<= 64` GPUs), set
    `role_topology=RoleTopologyMode.NVLINK_DOMAIN` so each role group binds to one NVLink domain.
  - When any role exceeds `16` nodes, leave `role_topology=None` for `nvlink.domain.sliced` placement.
    A total of `N` nodes must split evenly across `ceil(N / 16)` racks with 10–16 nodes per rack.
    Valid totals are `20, 22, 24, 26, 28, 30, 32` for two racks, `33, 36, 39, 42, 45, 48`
    for three, and `52, 56, 60, 64` for four. If the total is off-grid, add an inference engine
    to reach a valid total, for example from `24 + 20 = 44` to `24 + 24 = 48`.

## Validate before launch

Run the main without `--run` first, using an immutable calendar version for a real experiment:

```bash
uv run python -m experiments.<module> --version YYYY.MM.DD <selection-options>
```

Treat a preflight failure as a recipe error. Fix the source config or role plan instead of weakening
the validator. Check the Marin revision, physical allocation, role geometry, entrypoint,
batch sizes, artifact identities, output paths, and terminal stage.

Use a fresh RL artifact version after runtime changes. The temporary checkpoint
root follows the artifact name and version, so reusing a version can make `resume_mode=latest` load
private Torch or distributed state written by the old runtime. Reuse an RL version across runtime changes
only when checkpoint compatibility has been established explicitly or resume points at a fresh
checkpoint root.

Before a large launch, run a smoke through the same strategy, artifact handoffs, and role geometry.
Confirm the runtime contains the required backend fixes and that host resources, credentials,
context budget, checkpoint/export policy, and W&B identity are explicit. On CoreWeave Iris, prefer
OpenBao `--secret-ref` (for example launching under `iris job run --secret-behavior isolate --secret-ref ...`,
which child RL jobs inherit server-side — see `lib/iris/docs/secrets.md#openbao-secret-references`),
with local `RIGGING_SECRETS_DIR` as fallback for direct workstation launches.

## Submit and observe

Launch through the same main:

```bash
uv run python -m experiments.<module> --version YYYY.MM.DD <selection-options> --run
```

Choose the terminal stage explicitly when a main offers one. For example, use `--stage rl` when the
request is only to train; a default evaluation stage may add downstream GPU work.

When the experiment has a GitHub issue, add `--tracking-gh-issue marin-community/marin#<issue>` so
Iris attributes the run's compute to it. The coordinator is tagged `rl` unless `--tracking-category`
names another category, and `--description` attaches a note of up to 1,000 characters.

For a live submission or inspection, use `use-iris`. Record the coordinator ID, child job ID,
artifact version, Marin provenance, and topology in the task's durable surface. Verify all expected
tasks join, the configured model-loading path is active, optimizer steps advance, and terminal
checkpoint/export metadata exists before calling the smoke successful.

## Diagnose preflight gaps

If a failure was deterministic from the artifact inputs, add a construction-time check with a
behavior-focused regression test. Diagnose service outages, hardware faults, and data-dependent
failures operationally. Cancel or resubmit only with current-thread authorization; a retry uses a
fresh artifact version when the runtime changed.
