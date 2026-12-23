# paperbench-base: the shared CPU sandbox for PaperBench-style (Code-Dev) replication tasks.
# Ubuntu 24.04 like PaperBench's agent container, but no GPU and no network at run time (user 2026-12-04: offline,
# CPU only, code may run for correctness checks under a tight per-command CPU cap; no real training).
# A task image adds only /home/paper (paper.md, paper.pdf, addendum.md, blacklist.txt).
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Etc/UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git openssh-client rsync \
        tmux vim nano less tree file procps psmisc lsof iproute2 \
        unzip zip xz-utils bzip2 zstd patch diffutils bc gawk jq sqlite3 ripgrep \
        build-essential make cmake pkg-config gdb libssl-dev zlib1g-dev libffi-dev \
        python3 python3-pip python3-venv python3-dev python-is-python3 \
        poppler-utils libgl1 libglib2.0-0 time xxd bsdextrautils \
    && rm -rf /var/lib/apt/lists/*

# CPU PyTorch first (its own index), then the common ML stack that replication code imports.
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        numpy scipy pandas scikit-learn scikit-image matplotlib seaborn tqdm pyyaml einops rich \
        transformers datasets accelerate peft trl tokenizers sentencepiece safetensors evaluate \
        diffusers timm open_clip_torch torchmetrics lightning hydra-core omegaconf \
        "jax[cpu]" flax optax chex \
        gymnasium "gymnasium[mujoco]" stable-baselines3 \
        torch_geometric networkx sympy statsmodels xgboost lightgbm faiss-cpu \
        opencv-python-headless pillow nltk sacrebleu rouge-score \
        tensorboard wandb pytest uv

# Per-command CPU cap. Every non-interactive bash (the agent's tool calls) sources BASH_ENV; the cap applies to the
# command and everything it starts, background jobs included. 300 CPU-seconds is enough to import libraries and
# check code on tiny inputs, not to train models.
COPY limits.sh /etc/paperbench/limits.sh
ENV BASH_ENV=/etc/paperbench/limits.sh

RUN mkdir -p /home/paper /home/submission
WORKDIR /home
