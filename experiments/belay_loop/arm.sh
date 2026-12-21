#!/bin/bash
# Research-loop entry point for the Belay speedrun arms (node bs).
#   bash experiments/belay_loop/arm.sh gpu pair --variant softcap --seed 0   (one 8xH100 host)
#   bash experiments/belay_loop/arm.sh tpu ladder --rung d512 ... --grad-accum 4 (one TPU host, q0160)
#   bash experiments/belay_loop/arm.sh cpu check                              (CPU host)
# As experiments/grug/muon_mup_tpu/loop_arm.sh: Iris's default setup syncs the workspace without accelerator
# extras, so a GPU arm adds the GPU extra and stages the CUDA toolchain the way Iris does for GPU jobs; the
# campaign's CoreWeave keys reach the job as files and are exported for tensorstore.
set -euo pipefail
MODE="$1"; shift
VENV="${IRIS_VENV:-}"
if [ -z "$VENV" ]; then VENV="$(python3 -c 'import sys; print(sys.prefix)')"; fi
export UV_PROJECT_ENVIRONMENT="$VENV"
echo "[belay_loop/arm.sh] mode=$MODE venv=$VENV cwd=$PWD host=$(hostname)"
if [ "$MODE" = "gpu" ]; then
  if ! command -v uv >/dev/null 2>&1; then python3 -m pip install -q uv; fi
  uv sync --frozen --inexact --link-mode copy --python 3.12 --all-packages --no-dev --extra gpu
  "$VENV/bin/python" -c "from iris.cluster.setup_scripts import cuda_toolchain_setup_script as s; print(s())" > /tmp/loop-cuda-setup.sh
  IRIS_VENV="$VENV" IRIS_WORKDIR="$PWD" bash /tmp/loop-cuda-setup.sh
fi
export PATH="$VENV/bin:$PATH"
# GB200 checkpoints: TensorStore copies staged buffers instead of referencing them (g2's copy_source fix; large
# referenced writes came back zeroed on GB200). Ported into this branch's levanter for bs2.
if [ "$MODE" = "gpu" ] && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -q GB200; then
  export LEVANTER_TS_COPY_SOURCE=1
  if [ -n "${RADIAL_ADAMW_DECAY:-}" ]; then
    export PYTHONHASHSEED=0 JAX_COMPILATION_CACHE_DIR="/tmp/ra-cache-$LOOP_RUN_ID"
    export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
  fi
  echo "[belay_loop/arm.sh] GB200 host: LEVANTER_TS_COPY_SOURCE=1"
fi
SECRETS=/run/rigging/secrets
if [ ! -r "${AWS_SHARED_CREDENTIALS_FILE:-}" ]; then
for name in CW_KEY_ID CW_KEY_SECRET; do
  if [ -z "${!name:-}" ] && [ -f "$SECRETS/$name" ]; then export "$name=$(tr -d '\n' < "$SECRETS/$name")"; fi
done
if [ -z "${AWS_ACCESS_KEY_ID:-}" ] && [ -n "${CW_KEY_ID:-}" ]; then
  export AWS_ACCESS_KEY_ID="$CW_KEY_ID" AWS_SECRET_ACCESS_KEY="$CW_KEY_SECRET"
fi
fi
present=""
for v in CW_KEY_ID AWS_ACCESS_KEY_ID AWS_ENDPOINT_URL WANDB_API_KEY WANDB_ENTITY WANDB_PROJECT LOOP_GCS_DIR; do
  if [ -n "${!v:-}" ]; then present="$present $v"; fi
done
echo "[belay_loop/arm.sh] variables set (names only):$present"
# q0160: `tpu` runs on a TPU host. The pool's own sync installs levanter[tpu]; the campaign's CoreWeave keys come as
# Iris secrets (the pool's s3_endpoint), and the data caches and the store are on CoreWeave object storage.
if { [ "$MODE" = "gpu" ] || [ "$MODE" = "tpu" ]; } && [ -z "${AWS_ACCESS_KEY_ID:-}" ] && [ ! -r "${AWS_SHARED_CREDENTIALS_FILE:-}" ]; then
  echo "[belay_loop/arm.sh] no S3 keys for tensorstore (env or $SECRETS); refusing to train" >&2
  exit 2
fi
# node lbe: ARM_MODULE runs another read module (default: the speedrun arm).
# r2253: bare pytest writes no result.json, so ARM_MODULE=pytest goes through the wrapper that writes it.
if [ "${ARM_MODULE:-}" = "pytest" ]; then ARM_MODULE=experiments.belay_loop.pytest_arm; fi
exec "$VENV/bin/python" -m "${ARM_MODULE:-experiments.belay_loop.speedrun_arm}" "$@"
