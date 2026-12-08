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
   uv sync --all-packages
   ```

4. Choose a local directory for artifacts. For example, `export MARIN_PREFIX=local_store`
   puts training checkpoints under `local_store/checkpoints/`. See
   [Understanding `MARIN_PREFIX`](../explanations/marin-prefix.md).

### Credentials for Iris jobs

Iris forwards `WANDB_API_KEY` and `HF_TOKEN` to ordinary jobs as secret files.
For each key, Rigging reads the named file first. If the file is absent, it
uses the value from the environment where you submit the job.

If you keep these keys in a private `.env` file, load it when you submit.
For example, this job checks that it received your Hugging Face token.

```bash
uv run --env-file .env iris --cluster=marin job run -- test -s /run/rigging/secrets/HF_TOKEN
```

If your shell already exports the keys, plain `uv run iris` picks them up.
For file-based setup, keep shared credentials in a private directory outside
the checkout. Iris forwards every named file there to ordinary jobs, including
child jobs. Each filename is the secret name. Its contents are the value.

| What needs access | Where to store the credential |
| --- | --- |
| W&B experiment tracking | Put your [W&B API key](https://wandb.ai/authorize) in `WANDB_API_KEY`. |
| Gated Hugging Face models or datasets | Put a [Hugging Face token](https://huggingface.co/settings/tokens) with the required repository access in `HF_TOKEN`. |
| One job, such as a Together judge | Keep its key in a private file outside the shared directory. Pass the file with `--secret` when you submit the job. |
| GitHub access from a job | Use a fine-grained personal access token or a GitHub App token. Iris rejects classic GitHub personal access tokens in both environment variables and secrets. |
| GitHub, GCP or Iris login on your workstation | Keep these logins in each tool's own credential store. Use `gh auth login`, `gcloud auth application-default login`, or `uv run iris --cluster=marin login`. |
| CoreWeave S3 | The Marin hub issues temporary storage credentials to ordinary jobs. For workstation access, follow the [local CoreWeave S3 instructions](../ops/coreweave-user-migration.md#3-local-coreweave-s3-access-fsutil-and-scripts). |

To use the shared directory, add this line to your shell startup file (for example, `~/.zshrc` for zsh).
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

### Pass a secret to one job

`--secret NAME file:/path` reads a file on the submitting machine. Iris mounts it
read-only at `/run/rigging/secrets/NAME` in the job. Add `--secret-behavior isolate`
to send only the application credentials you specify. Sandbox jobs always require
explicit secrets. This command checks that the job received the key without printing it.

```bash
uv run iris --cluster=marin job run --secret-behavior isolate \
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
