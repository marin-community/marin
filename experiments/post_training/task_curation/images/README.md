# Task-curation environments

A declaration states what its machines need as an `Environment`
([`../environment.py`](../environment.py)): pinned Python `requirements`, `apt`
packages, `files` placed at absolute paths from pinned archives, `env`
variables, a checked-in `dockerfile` fragment that installs a toolchain, or a
digest-pinned `image` used as-is. [`build.py`](build.py) resolves every environment that does not name an
image, and the pipeline places each one:

- an `image` runs in a sandbox of that image;
- a `dockerfile` fragment, or `apt` packages outside `WORKER_IMAGE_APT` (the
  `task` stage of `lib/iris/Dockerfile`), runs in a sandbox of an image built
  for the environment;
- every other environment runs in the Zephyr worker, in a uv environment built
  from its lock ([local grader runtime](../../../../lib/taskcompendium/src/taskcompendium/runtime/local.py)).

Agent environments name their image. The backend that runs the task's sandbox
pulls it, and the backends differ in what they can authenticate:

- Daytona builds a sandbox snapshot from the image, and the training account holds
  registry credentials for `cr.hf.co`, so a task image in a private
  `cr.hf.co/open-athena` container repository is pullable there. The sealed
  SWE-rebench cohort pins its base images that way
  ([`../datasets/swe_rebench_v2/sealed.py`](../datasets/swe_rebench_v2/sealed.py)).
- An Iris worker sandbox pulls task images without registry credentials
  ([`../../../../lib/iris/src/iris/cluster/backends/k8s/tasks.py`](../../../../lib/iris/src/iris/cluster/backends/k8s/tasks.py)),
  so an image an Iris worker runs must be publicly pullable.

New agent images therefore use the public
`ghcr.io/marin-community/rollout-images` package when an Iris worker or another
anonymous consumer pulls them, and a private `cr.hf.co/open-athena` repository
only when the Daytona account is the sole consumer. A digest copied between
repositories with `crane copy` keeps its reference's `sha256`.

## The grader packages

`GRADER_PACKAGES` in [`../datasets/environments.py`](../datasets/environments.py)
is the environment every grade script in the catalog imports:

- its `requirements`, grouped by the scorers that need them: the scientific
  stack, the math, schema, instruction-following and Reasoning Gym scorer
  dependencies, `pytest` with `pytest-json-report` and `hypothesis`, packages
  used by Stack Overflow Python-test tasks, and `verifiable-instructions` at a
  pinned commit;
- the NLTK `punkt_tab` English tokenizer, placed at
  `/srv/nltk_data/tokenizers/punkt_tab/english` from a pinned `nltk_data`
  archive, with `NLTK_DATA=/srv/nltk_data` in `env`. NLTK's default directory,
  `/usr/local/share/nltk_data`, is read-only inside the worker sandbox.

`COMPILER_GRADER_PACKAGES` adds `build-essential` for the TaskTrove
competitive-programming graders, which compile C++ submissions. The worker image
installs `build-essential`, so both run in the worker.

`LEAN_GRADER_PACKAGES` adds the fragment
[`../datasets/nemotron_ultra/lean.Dockerfile`](../datasets/nemotron_ultra/lean.Dockerfile),
which installs elan under `/opt/elan`, the pinned Lean 4 toolchain and a Mathlib
project at `/lean4/my_project` with its prebuilt oleans, laid out like the NeMo
Skills sandbox. It runs in a built image; the Nemotron Ultra Lean grader
compiles proofs there through
[`../datasets/nemotron_ultra/scorers/local_lean_sandbox.py`](../datasets/nemotron_ultra/scorers/local_lean_sandbox.py).

`LEAN_KERNEL_GRADER_PACKAGES` adds the fragment
[`../datasets/lean/lean.Dockerfile`](../datasets/lean/lean.Dockerfile), which installs elan, Lean, Mathlib with its
prebuilt oleans under `/opt/lean/mathlib`, and Prime Intellect's `lean-export` and
`lean-verify` under `/opt/lean/verify`, each pinned by checksum or commit. The Lean proof grader
[`../datasets/lean/lean_grade.py`](../datasets/lean/lean_grade.py) runs `lean` directly with the `LEAN_PATH` the
build records, so grading needs neither the network nor Lake.

`CURRICULUM_EASY_GRADER_PACKAGES` extends the `requirements` with the packages
the curriculum-easy (TaskTrove) hidden tests import: torch, tensorflow, pyarrow,
boto3, vcrpy, shapely and pytest-asyncio. Only
`tasktrove-curriculum_easy` uses it, and it runs in the Zephyr worker like
`GRADER_PACKAGES`. Its `exclude_newer_package` mapping allows the patched PyArrow
wheel while preserving the shared upload-date cutoff for every other package.

A `dockerfile` fragment is self-contained: it downloads what it installs inside
its own `RUN` steps, so the build context carries only the lock, the placed
files and the generated Dockerfile. Its lines follow the apt and files steps and
precede the lock sync, so toolchain layers stay cached while the lock changes. A fragment may use only `ARG`, `ENV`
and `RUN` (`FRAGMENT_INSTRUCTIONS` in [`../environment.py`](../environment.py));
the declaration refuses `FROM`, `USER`, `WORKDIR`, `SHELL`, `COPY`, `ADD`,
`ENTRYPOINT`, `CMD` and the rest, because they would replace the base, break the
generated package steps, or change the grader container. `ENV` persists into the
image on purpose: it is how a fragment puts its toolchain on `PATH`.

Each requirement is an exact `name==version` pin or a `name @ https://...`
URL that names a commit; the build compiles them to a hash lock, so there is no
checked-in lock to regenerate. Each `files` entry names an https archive (zip or
tar) by URL and SHA-256 and the member, a file or directory inside it, to place
at the absolute path. The path is the same in a built image and in the worker,
where bubblewrap binds the file read-only, so it cannot lie under the host system
directories (`/usr`, `/etc`, `/opt` and the rest). `env` sets variables for the
grader in both placements.

Every built environment also puts `verifyit` from this repository on the
grader's import path, because verifyit graders import it. Scorer code is not
installed. A family vendors upstream scorers under `datasets/<family>/scorers/`,
and its converter packages the files into each task. Bump the recipe version
when converter or bundled scorer code changes.

## Chip-design and simulator families

The chip-design and scientific-simulator environments are declared in
[`../datasets/environments.py`](../datasets/environments.py) and
registered in `BUILDABLE_ENVIRONMENTS`, so `--identity` accepts their prefixes like any other
buildable environment.

## Building

```bash
uv run python -m experiments.post_training.task_curation.images \
  (--all | --identity IDENTITY_PREFIX ...) [--repository ghcr.io/marin-community/rollout-images]
```

Register a new buildable grader environment in `BUILDABLE_ENVIRONMENTS` in
[`datasets/environments.py`](../datasets/environments.py), and use that same
declaration in the dataset's config. Prebuilt images need no registration.

`--all` builds every registered environment; `--identity` selects
registered environments by a prefix of their identity, as printed by
`MissingEnvironmentArtifact`. Run the build with the `MARIN_PREFIX` the
campaign uses; it writes the artifacts there. For a local build with a CoreWeave prefix, use
[temporary S3 access](../../../../docs/ops/coreweave-user-migration.md#3-local-coreweave-s3-access-fsutil-and-scripts).

An environment's identity is the SHA-256 of its `requirements`, `apt`, `files`
(each path with its archive's URL, SHA-256 and member), `env`, the `dockerfile`
fragment's bytes, the recipe's `uv` upload-date cutoff and any package-specific
overrides, Python 3.12, the platform `linux/amd64`, the digest-pinned base image,
the path, mode and content digest of every `verifyit` file (skipping `__pycache__`),
and its placement. The repository is not part of the identity. The build:

1. refuses a `dockerfile` or `verifyit` file that git does not track, and an
   executable `verifyit` file, because a workspace bundle has neither and would
   compute another identity;
2. compiles `requirements` with `uv pip compile --generate-hashes
   --exclude-newer <cutoff> --python-version 3.12 --python-platform
   x86_64-unknown-linux-gnu`. The cutoff defaults to `EXCLUDE_NEWER`. Each
   `exclude_newer_package` entry adds `--exclude-newer-package=<package>=<date>`
   for that package alone. The build also downloads each `files` archive, verifies
   its SHA-256 and extracts the member under `files/<path>` in the build context;
3. for an environment placed in a built image, generates a Dockerfile from the
   pinned `iris-task` base that runs `apt-get install` of `apt`, `COPY files/ /`,
   one `ENV` line per `env` entry, the `dockerfile` fragment's lines and `uv pip
   sync --system --require-hashes`
   of the lock, and copies `verifyit`; it pushes
   `<repository>:task-curation-env-<identity[:16]>` for linux/amd64 without
   provenance attestations and resolves the pushed digest with `docker buildx
   imagetools inspect`, which needs `docker buildx` and a `docker login` for the
   repository's registry;
4. writes the artifact `images/env-<identity[:16]>`, which stores the lock as
   `requirements.lock`, `files.tar` (the placed tree, paths relative to `/`)
   when the environment places files, and `environment.json` (the sorted placed
   paths, the SHA-256 of `files.tar` and the `env`) when it declares either, and
   records the identity and any built image digest. A worker builds its environment from the lock URL
   alone, reading the manifest and files beside it.

A second run with an unchanged declaration finds the artifact and starts no
build. Planning a source whose environment has no artifact for its current
identity raises `MissingEnvironmentArtifact` with the build command. The
environment's identity and built image digest enter every such source's
artifact identity.

New builds use the public `rollout-images` package, shared with evaluation
rollout images, because the launcher and its Iris workers pull them anonymously.
Existing digest references remain valid in their original packages, including a
prebuilt task image that a Daytona sandbox pulls from a private
`cr.hf.co/open-athena` repository. Built images are separate from the Zephyr
worker image, which carries the grading code that starts each grader machine.

## Publishing digest-pinned grader images via CI

Named recipes in `IMAGE_RECIPES` (`images/__main__.py`, such as
`eval-mini-grader`, `cua-desktop-office`, and `cua-desktop-full`) can be built,
secret-scanned, and pushed to GHCR through GitHub Actions without writing
`MARIN_PREFIX` artifacts:

```bash
gh workflow run ops-grader-images.yaml -f recipe=eval-mini-grader
gh workflow run ops-grader-images.yaml -f recipe=cua-desktop-office
gh workflow run ops-grader-images.yaml -f recipe=cua-desktop-full
```

The CUA desktop recipes live in
[`cua_desktop/recipes.py`](cua_desktop/recipes.py) and run their size,
import, and desktop-session validation gates in the publish path before any
image reaches GHCR.

The job summary prints the immutable digest reference to pin in
`Environment(image=...)`. The `chip-synthesis` buildable environment is also a
named recipe, so CI can build and size the chip-synthesis image and its digest
can be pinned where a task needs a stable image.
