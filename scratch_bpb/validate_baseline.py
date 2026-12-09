# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce a released swe-pretrain checkpoint's dev AgenticBPB and dump its per-token bits (scratch).

Runs on one GPU. First the harness's own scorer (``python -m swe_pretrain.models score``, plain-PyTorch attention)
scores the checkpoint on our dev build; its result is compared with the published number. Then the same model's
per-token bits (``swe_pretrain.bpb.token_bits``) are written in the layout of ``score_vllm``, so the local labelling and
aggregation code can be checked against the harness's aggregate on identical bits.

Usage: python -m scratch_bpb.validate_baseline --ckpt wchai/swe-pretrain-baseline-22.8m --label baseline_22.8m \
    --sessions s3://.../dev/sessions.jsonl.gz --out s3://.../agentic-bpb
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile

import fsspec
import numpy as np
import torch
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_bpb import repo, score_vllm, spans

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--sessions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    configure_coreweave_s3()

    harness = repo.checkout()
    work = tempfile.mkdtemp(prefix="bpb-validate-")
    local_sessions = os.path.join(work, "sessions.jsonl.gz")
    with fsspec.open(args.sessions, "rb") as source, open(local_sessions, "wb") as target:
        target.write(source.read())

    official_path = os.path.join(work, "official.json")
    command = [
        sys.executable,
        "-m",
        "swe_pretrain.models",
        "score",
        "--ckpt",
        args.ckpt,
        "--sessions",
        local_sessions,
        "--out",
        official_path,
        "--gpus",
        "1",
        "--no-fast-kernels",
    ]
    if args.limit:
        command += ["--limit", str(args.limit)]
    subprocess.run(command, check=True, cwd=work, env={**os.environ, "PYTHONPATH": harness})
    with open(official_path) as handle:
        official = json.load(handle)
    logger.info("harness result: %s", json.dumps({k: v for k, v in official.items() if k != "causal"}))

    os.environ["SWE_PRETRAIN_NO_FAST_KERNELS"] = "1"
    models = repo.models_module()
    bpb = repo.bpb_module()
    device = torch.device("cuda", 0)
    model = models.load(args.ckpt, device=device)
    sessions = spans.read_sessions(local_sessions, args.limit)
    ids, bits = [], {}
    for i, session in enumerate(sessions):
        tokens = list(model.tokenize(session.text))
        ids.append(np.asarray(tokens, np.int32))
        bits[i] = bpb.token_bits(model, tokens, device)
    meta = {
        "label": args.label,
        "checkpoint": args.ckpt,
        "context": int(model.context),
        "harness_commit": repo.PINNED_COMMIT,
        "harness_result": {k: v for k, v in official.items() if k != "causal"},
    }
    score_vllm.save_npz(
        f"{args.out}/bits/{args.label}.npz",
        ids=np.concatenate(ids),
        meta=np.array(json.dumps(meta)),
        **score_vllm.pack([s.id for s in sessions], bits),
    )
    logger.info("wrote %s/bits/%s.npz", args.out, args.label)


if __name__ == "__main__":
    main()
