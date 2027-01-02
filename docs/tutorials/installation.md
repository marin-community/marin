# Getting Started with Marin

In this tutorial, you will install Marin on your local machine.

## Prerequisites

Before you begin, ensure you have the following installed:

- Python 3.12 or higher
- uv (Python package manager)
- Git
- Rust toolchain via [rustup](https://rustup.rs) (only needed for source builds of Rust crates; see Rust Crates section below)
    - Recommended: `rustup toolchain install 1.91.0 && rustup default 1.91.0` (matches the Docker pin)
    - If you hit an `edition2024` error from Cargo (e.g., when building Arrow), use nightly: `rustup default nightly`
- On macOS, install additional build tools for SentencePiece: ```brew install cmake pkg-config coreutils```

In addition, you might find it useful to have the following accounts:
- [GitHub](https://github.com) for submitting pull requests
- [Weights & Biases](https://wandb.ai) for experiment tracking
- [Hugging Face](https://huggingface.co) for accessing gated models/tokenizers (such as [Meta's Llama 3.1 8B model](https://huggingface.co/meta-llama/Llama-3.1-8B))

This document focuses on basic setup and usage of Marin.
If you're on a GPU, see [Local GPU Setup](local-gpu.md) for a GPU-specific walkthrough for getting started.
Running on shared TPU/GPU capacity is handled by [Iris](https://github.com/marin-community/marin/blob/main/lib/iris/OPS.md); Marin's live TPU pool is reachable via `uv run iris --cluster=marin job run ...`.

## Installation

1. Clone the repository (~10s):
   ```bash
   git clone https://github.com/marin-community/marin.git
   cd marin
   ```

2. Create and activate a virtual environment (~0s):
   ```bash
   uv venv --python 3.12
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install the package and dependencies (5-10m, mostly building packages from source):

    Use `uv sync` to install dependencies and the local Marin package (editable) in one step:
   ```bash
   # Resolve and install dependencies + local package (editable)
   uv sync
   ```

    The default workspace supports Native Llama and Grug without Haliax.
    For named models, adapters, DPO or Hugging Face conversion, use
    `uv sync --extra named` and `uv run --extra named python ...`.
    Use `--extra serve` for Levanter serving. A full `uv sync --all-packages`
    installs every workspace member, including Haliax.

4. Choose a local directory for artifacts. For example, `export MARIN_PREFIX=local_store`
   puts training checkpoints under `local_store/checkpoints/`. See
   [Understanding `MARIN_PREFIX`](../explanations/marin-prefix.md).

### Credentials for Iris jobs

On CoreWeave Kubernetes clusters, store job credentials in OpenBao and reference
them with `--secret-ref` instead of forwarding local plaintext files. Tasks
fetch secrets directly from OpenBao at startup into `/run/rigging/secrets/<NAME>`
without persisting plaintext values in Iris job state. See
[OpenBao secret references](https://github.com/marin-community/marin/blob/main/lib/iris/docs/secrets.md#openbao-secret-references)
for team groups, inheritance rules, and access boundaries.

#### OpenBao secret references (recommended for CoreWeave Iris jobs)

Store personal credentials once under `secret/tasks/users/<your-email>/<name>`
using `iris secret` (`iris secret login` uses the `bao` CLI via `brew install openbao`;
`put`, `list`, and `delete` talk directly to OpenBao over HTTPS):

```bash
uv run iris --cluster=marin secret login
uv run iris --cluster=marin secret put hf HF_TOKEN         # prompts (hidden) for the HF_TOKEN value
uv run iris --cluster=marin secret put wandb WANDB_API_KEY # prompts (hidden) for the WANDB_API_KEY value
# Or supply values non-interactively (inline KEY=VALUE is rejected to keep values out of shell history):
uv run iris --cluster=marin secret put wandb --from-file WANDB_API_KEY=/path/to/wandb-key
pbpaste | uv run iris --cluster=marin secret put hf --stdin HF_TOKEN
uv run iris --cluster=marin secret list --keys
```

The first positional argument (`hf`, `wandb`) is the OpenBao entry name; the
remaining key names (`HF_TOKEN`, `WANDB_API_KEY`) are the keys stored inside
that entry.

Pass `--secret-ref` when submitting jobs (neither `bao` nor `BAO_TOKEN` is
needed on the submitting machine). Include `--secret-behavior isolate` so local
environment variables or mounted secret files are not forwarded as plaintext
alongside your OpenBao references:

```bash
uv run iris --cluster=marin job run --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/hf \
  --secret-ref secret/tasks/teams/research/wandb \
  -- python app.py
```

- **How `--secret-ref` maps to key names in Python**: each `--secret-ref` names
  an OpenBao KV entry holding one or more `KEY -> value` pairs (run
  `uv run iris --cluster=marin secret list --keys` to inspect them). At pod
  startup, Iris expands `users/me/...` to your email and unpacks every key from
  every referenced entry into `/run/rigging/secrets/<KEY>` (later refs win on
  duplicate keys). Task code always reads the flat **key name**—never the vault
  path—so `require_secret("WANDB_API_KEY")` works unchanged whether
  `WANDB_API_KEY` came from `secret/tasks/users/me/wandb`,
  `secret/tasks/teams/research/wandb`, or local `$RIGGING_SECRETS_DIR`.
  `HF_TOKEN` is also wired automatically to `HF_TOKEN_PATH`, and CoreWeave S3
  credentials are injected automatically.
- In Python, pass `EnvironmentSpec(secret_behavior=SecretBehavior.ISOLATE, secret_refs=("secret/tasks/users/me/hf",))`.
- For inference serving, pass explicit refs because inference isolates worker
  environments from ambient parent secrets:
  `marin-serve --secret-ref secret/tasks/users/me/hf ...`.
- Ordinary child jobs inherit `secret_refs` server-side automatically unless
  `SecretBehavior.ISOLATE` is set.

| What needs access | Where to store the credential |
| --- | --- |
| W&B experiment tracking | Store `WANDB_API_KEY` ([W&B API key](https://wandb.ai/authorize)) in OpenBao at `secret/tasks/users/<your-email>/wandb` (or reference `secret/tasks/teams/research/wandb`). For local or non-Kubernetes runs, put it in `$RIGGING_SECRETS_DIR/WANDB_API_KEY`. |
| Gated Hugging Face models or datasets | Store `HF_TOKEN` ([Hugging Face token](https://huggingface.co/settings/tokens)) in OpenBao at `secret/tasks/users/<your-email>/hf`. For local or non-Kubernetes runs, put it in `$RIGGING_SECRETS_DIR/HF_TOKEN`. |
| One job, such as a Together judge | Store under its own OpenBao path (for example `secret/tasks/users/<your-email>/together`) and pass `--secret-ref`. For local/non-Kubernetes runs or sandboxes, keep a private file outside `$RIGGING_SECRETS_DIR` and pass `--secret`. |
| GitHub access from a job | Use a fine-grained personal access token or a GitHub App token. Iris rejects classic GitHub personal access tokens in both environment variables and secrets. |
| GitHub, GCP or Iris login on your workstation | Keep these logins in each tool's own credential store. Use `gh auth login`, `gcloud auth application-default login`, or `uv run iris --cluster=marin login`. |
| CoreWeave S3 | The Marin hub issues temporary storage credentials to ordinary jobs. For workstation access, follow the [local CoreWeave S3 instructions](../ops/coreweave-user-migration.md#3-local-coreweave-s3-access-fsutil-and-scripts). |

#### Local runs and non-Kubernetes clusters (`RIGGING_SECRETS_DIR` / `--secret`)

For local runs, non-Kubernetes/legacy backends, sandboxes, or standalone
workstation launchers that read local Rigging secrets, keep one file per shared
credential in a private directory outside the checkout. Name each file after the
credential and put only its value inside. Forwarding local `RIGGING_SECRETS_DIR`
files, `HF_TOKEN`/`WANDB_API_KEY` env vars, or `--secret` into Iris jobs requires
setting `IRIS_ENABLE_INSECURE_SECRET=1` in the submitting environment (unless
`--secret-behavior isolate` is set with no plaintext secrets).

Add this line to your shell startup file (for example, `~/.zshrc` for zsh).
Running it at a prompt sets the path for the current session only.

```bash
export RIGGING_SECRETS_DIR="$HOME/.config/marin/job-secrets"
```

Open a new terminal so the setting takes effect. Then create the directory and
copy the keys your jobs use into it.

```bash
install -d -m 700 "$RIGGING_SECRETS_DIR"
install -m 600 /path/to/wandb-key "$RIGGING_SECRETS_DIR/WANDB_API_KEY"
install -m 600 /path/to/hf-token "$RIGGING_SECRETS_DIR/HF_TOKEN"
```

To save a key directly from a provider's website, run this in Bash and paste the key
at the prompt. Bash hides the input and keeps the value out of shell history.

```bash
(umask 077; read -rs -p 'W&B API key: ' key && printf '%s' "$key" > "$RIGGING_SECRETS_DIR/WANDB_API_KEY")
```

Local Hugging Face tools can read the same token file. Set
`export HF_TOKEN_PATH="$RIGGING_SECRETS_DIR/HF_TOKEN"` before running them.

To pass a single local file to one job (including sandbox jobs, which always
require explicit secrets), set `IRIS_ENABLE_INSECURE_SECRET=1` and use
`--secret NAME file:/path`:

```bash
IRIS_ENABLE_INSECURE_SECRET=1 uv run iris --cluster=marin job run --secret-behavior isolate \
  --secret TOGETHER_API_KEY file:/path/to/key -- test -s /run/rigging/secrets/TOGETHER_API_KEY
```

In Python, use `rigging.secrets.require_secret("TOGETHER_API_KEY")` to read the key.
Use `-e` or the checkout's gitignored `.marin.yaml` for settings such as project names.

```yaml
env:
  WANDB_ENTITY: your-entity
  WANDB_PROJECT: marin
```

Leave `MARIN_PREFIX` out of `.marin.yaml`. The cluster sets it for every task
to a bucket in the same region as the worker running the task; a value in the
file overrides that and can send output across regions. See
[Understanding `MARIN_PREFIX`](../explanations/marin-prefix.md).

## Hardware-specific Setup

Marin runs on multiple types of hardware (CPU, GPU, TPU).

!!! info "Install `marin` for different accelerators"

    Marin requires different JAX installations depending on your hardware accelerator. These installation options are defined in our `pyproject.toml` file and will install the appropriate JAX version for your hardware.

    === "CPU"
        ```bash
        # Install CPU-specific dependencies (local package included)
        uv sync --all-packages --extra=cpu
        ```

    === "GPU"
         If you are working on GPUs you'll need to set up your system first by installing the appropriate CUDA version. In Marin, we default to 12.9.0:
         ```bash
         wget https://developer.download.nvidia.com/compute/cuda/12.9.0/local_installers/cuda_12.9.0_575.51.03_linux.run
         sudo sh cuda_12.9.0_575.51.03_linux.run
         ```
         Now we'll need to install cuDNN, instructions from [NVIDIA docs](https://developer.nvidia.com/cudnn-downloads?target_os=Linux&target_arch=x86_64&Distribution=Ubuntu&target_version=24.04&target_type=deb_local), via following:
         ```bash
         wget https://developer.download.nvidia.com/compute/cudnn/9.10.0/local_installers/cudnn-local-repo-ubuntu2404-9.10.0_1.0-1_amd64.deb
         sudo dpkg -i cudnn-local-repo-ubuntu2404-9.10.0_1.0-1_amd64.deb
         sudo cp /var/cudnn-local-repo-ubuntu2404-9.10.0/cudnn-*-keyring.gpg /usr/share/keyrings/
         sudo apt-get update
         sudo apt-get -y install cudnn
         sudo apt-get -y install cudnn-cuda-12
         ```
         Once system is setup you can verify it via:
         ```bash
         nvcc --version
         ```
         Finally install Python deps for GPU setup:

         ```bash
         # Install GPU-specific dependencies (local package included)
         uv sync --all-packages --extra=gpu
         ```

    === "TPU"

        ```bash
        # Install TPU-specific dependencies
        uv sync --all-packages --extra=tpu
        ```

## Rust Crates (dupekit)

Marin includes Rust-backed packages (`marin-dupekit-native`,
`marin-finelog-server`) that are installed as **pre-built wheels** by default —
no Rust toolchain needed. `uv sync` fetches the wheels from PyPI automatically.

To switch to **source builds** (requires Cargo), use the Makefile targets:

```bash
# Check current mode and Cargo availability
make rust-status

# Switch to dev mode: modifies pyproject.toml to build from source (requires Cargo)
make rust-dev

# Switch back to user mode: reverts pyproject.toml to pre-built wheels (no Cargo needed)
make rust-user
```

!!! warning
    `make rust-dev` adds local path sources for the native packages to the root
    `pyproject.toml` and to `lib/dupekit/pyproject.toml` / `lib/finelog/pyproject.toml`.
    **Do not commit those files while in dev mode** — CI will reject them.
    Run `make rust-user` before committing.

## Trying it Out

To check that your installation worked, you can go to the [First Experiment](first-experiment.md) tutorial, where
you train a tiny language model on TinyStories on your CPU.  For a sneak preview, simply run:

```bash
wandb offline  # Disable WandB logging
uv run python experiments/tutorials/train_tiny_model.py \
  --device cpu --dataset tinystories --version dev --run
```

`--version` is required and `--run` builds the graph; without `--run` the script prints the
plan and exits.

This will:

1. Download and tokenize the TinyStories dataset to `${MARIN_PREFIX}/`
2. Train a tiny language model
3. Save the model checkpoint to `${MARIN_PREFIX}/`

## Next Steps

Now that you have Marin set up and running, you can either continue with the
next hands-on tutorial or read more about how Marin is designed for building
language models.

1. Follow our [First Experiment](first-experiment.md) tutorial to run a training experiment.
2. Read our [Language Modeling Pipeline](../explanations/lm-pipeline.md) to understand Marin's approach to language models.
3. Read [Lazy artifacts](../explanations/lazy-artifacts.md) to understand Marin's execution model.
