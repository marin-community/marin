# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture real vLLM continuations for a systems workload. Bigram overlap is not a task evaluation."""

import asyncio
import hashlib
import io
import json
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from rigging.filesystem.storage_path import StoragePath
from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.utils.advantage_estimators import compute_rloo_n_outcome_advantage

from experiments.post_training.mochi_levanter.replay_online import (
    CAPTURE_GROUPS,
    CAPTURE_REWARD,
    CAPTURE_TEMPERATURE,
    CONTEXT_LENGTH,
    RESPONSE_LENGTH,
    SAMPLES_PER_GROUP,
    LongDocument,
    generated_replay,
)
from experiments.post_training.mochi_levanter.sync_benchmark_process import native_environment

# The SkyRL process cannot import the JAX model. These bounds match the Mochi HF export.
_VOCAB_SIZE = 128_256
_ROUTE_SHAPE = (48, 8)
_EXPERTS = 384


def read_long_prompts(learner_python: str, *, count: int, start: int = 0) -> list[LongDocument]:
    """Keep JAX and Levanter confined to a CPU subprocess while reading indexed Harrier windows."""
    env = native_environment(learner_python, device="")
    env["JAX_PLATFORMS"] = "cpu"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "harrier.npz"
        subprocess.run(
            [
                learner_python,
                "-m",
                "experiments.post_training.mochi_levanter.replay_long",
                "--output",
                str(path),
                "--count",
                str(count),
                "--start",
                str(start),
            ],
            env=env,
            check=True,
        )
        with np.load(path, allow_pickle=False) as archive:
            return [
                LongDocument(str(cell), int(index), tokens)
                for cell, index, tokens in zip(archive["cells"], archive["indices"], archive["tokens"], strict=True)
            ]


def _bigrams(tokens: np.ndarray) -> Counter:
    return Counter(pairwise(tokens.tolist()))


def _token_ids(values: np.ndarray) -> np.ndarray:
    if not np.issubdtype(values.dtype, np.integer) or values.min() < 0 or values.max() >= _VOCAB_SIZE:
        raise ValueError("Expected token IDs within the Mochi vocabulary")
    return values.astype(np.int32, copy=False)


def _credit(documents: Sequence[LongDocument], responses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reward clipped bigram overlap with the true suffix and let SkyRL assign group credit."""
    groups = np.repeat(np.arange(len(documents)), SAMPLES_PER_GROUP)
    references = [_bigrams(doc.reference) for doc in documents]
    rewards = np.array(
        [
            (_bigrams(row) & references[group]).total() / (len(row) - 1)
            for group, row in zip(groups, responses, strict=True)
        ],
        dtype=np.float32,
    )
    token_rewards = torch.zeros(responses.shape, dtype=torch.float32)
    token_rewards[:, -1] = torch.from_numpy(rewards)
    advantages, _ = compute_rloo_n_outcome_advantage(
        token_rewards,
        torch.ones_like(token_rewards),
        index=groups,
        group_advantage_invariant=GroupAdvantageInvariant.minimum_baseline_eligible(
            physical_group_size=SAMPLES_PER_GROUP, minimum_group_size=SAMPLES_PER_GROUP
        ),
    )
    if not advantages.any():
        raise ValueError("The sampled continuations yielded no RLOO-N signal")
    return rewards, advantages.numpy()


def _capture_bytes(documents: Sequence[LongDocument], output: dict, metadata: dict) -> bytes:
    responses = _token_ids(np.asarray(output["response_ids"]))
    if responses.shape != (CAPTURE_GROUPS * SAMPLES_PER_GROUP, RESPONSE_LENGTH):
        raise ValueError("Expected complete 16,384-token vLLM continuations")
    rewards, advantages = _credit(documents, responses)
    prompts = [doc.prompt for doc in documents for _ in range(SAMPLES_PER_GROUP)]
    batch = generated_replay(
        prompts, output, advantages=advantages, learner_step=metadata["policy_step"], max_staleness_steps=0
    )
    fields = {}
    if bool(metadata["top_k"]) != (batch.rows[0].score_topk_indices is not None):
        raise ValueError("Captured scores disagree with the requested top-K width")
    del batch
    if metadata["top_k"]:
        ids = _token_ids(np.asarray(output["student_topk_indices"]))
        scores = np.asarray(output["behavior_topk_logprobs"], dtype=np.float32)
        if ids.shape != (*responses.shape, metadata["top_k"]) or scores.shape != ids.shape:
            raise ValueError("vLLM returned misaligned selected-token scores")
        if not np.isfinite(scores).all() or any((np.diff(np.sort(row, axis=-1), axis=-1) == 0).any() for row in ids):
            raise ValueError("Score centering requires finite scores on distinct candidate IDs")
        fields.update(student_topk_indices=ids, behavior_topk_logprobs=scores)
    routes = np.stack(output["routed_experts"])
    if (
        routes.shape[2:] != _ROUTE_SHAPE
        or not np.issubdtype(routes.dtype, np.integer)
        or routes.min() < 0
        or routes.max() >= _EXPERTS
        or any((np.diff(np.sort(row, axis=-1), axis=-1) == 0).any() for row in routes)
    ):
        raise ValueError("Expected Mochi 48-layer top-8 replay routes")
    scores = np.asarray(output["response_logprobs"], dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("vLLM returned invalid chosen scores")
    with io.BytesIO() as stream:
        np.savez(
            stream,
            metadata=json.dumps(metadata, sort_keys=True),
            documents=_token_ids(np.stack([doc.tokens for doc in documents])),
            response_ids=responses,
            response_logprobs=scores,
            response_policy_steps=np.asarray(output["response_policy_steps"], dtype=np.int32),
            routed_experts=routes.astype(np.uint16, copy=False),
            rewards=rewards,
            advantages=advantages,
            **fields,
        )
        return stream.getvalue()


async def capture_long_replay(
    client, *, learner_python: str, archive_path: str, policy_step: int, export_id: str, start: int = 0, top_k: int = 0
) -> dict:
    """Generate two groups of eight fixed-length responses under one installed policy."""
    path = StoragePath(archive_path)
    if path.exists():
        raise FileExistsError(archive_path)
    documents = await asyncio.to_thread(read_long_prompts, learner_python, count=CAPTURE_GROUPS, start=start)
    if len(documents) != CAPTURE_GROUPS or np.array_equal(documents[0].prompt, documents[1].prompt):
        raise ValueError("Capture requires two distinct long prompts")
    prompts = [doc.prompt.tolist() for doc in documents for _ in range(SAMPLES_PER_GROUP)]
    started = time.perf_counter()
    output = await client.generate(
        {
            "prompt_token_ids": prompts,
            "sampling_params": {
                "max_tokens": RESPONSE_LENGTH,
                "ignore_eos": True,
                "stop_token_ids": [],
                "temperature": CAPTURE_TEMPERATURE,
                "top_p": 1.0,
                "logprobs": top_k,
            },
        }
    )
    elapsed = time.perf_counter() - started
    metadata = {
        "export_id": export_id,
        "policy_step": policy_step,
        "top_k": top_k,
        "temperature": CAPTURE_TEMPERATURE,
        "reward": CAPTURE_REWARD,
        "samples_per_group": SAMPLES_PER_GROUP,
        "documents": [{"cell": doc.cell, "index": doc.index} for doc in documents],
    }
    raw = await asyncio.to_thread(_capture_bytes, documents, output, metadata)
    await asyncio.to_thread(path.write_bytes, raw)
    return {
        **metadata,
        "archive_path": archive_path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "rows": len(prompts),
        "tokens": len(prompts) * CONTEXT_LENGTH,
        "response_tokens": len(prompts) * RESPONSE_LENGTH,
        "generation_seconds": elapsed,
    }
