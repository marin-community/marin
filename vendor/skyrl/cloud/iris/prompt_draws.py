# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay which training rows the prompt loader offers, step by step, without generating rollouts.

Selection tooling outside this runtime (``experiments/post_training/task_curation/mix_simulation.py``)
runs this module to see what a sampling policy feeds training. It drives the real ``PromptLoader``
with the same prompt order the trainer builds: per-family seeded passes under
``groups_per_family``, one seeded pass over all rows otherwise, or ``DomainWeightedOrder`` for
``data.sampling.kind=domain_weighted``. A row stays live from its draw until its batch trains, and
with ``full_batch`` up to ``max_staleness_steps`` later batches are leased before that, so the
replay treats a row as live for ``max_staleness_steps + 1`` batches.

The replay leaves out what depends on rollouts: stale regenerations, quarantine and dynamic
sampling. It reads one JSON request from the file named by its argument and prints ``{"draws": [[row, ...], ...]}``, one list
of dataset row indices per training step.
"""

import collections
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import datasets
from skyrl_train.config.rollout_validation import FAMILY_COLUMN, SPARE_PROMPTS_PER_POOL, validate_family_pools
from skyrl_train.domain_sampling import ROUTE_COLUMN, DomainWeightedOrder
from skyrl_train.rollouts.loader import PromptLoader, PromptOrder, SeededPasses

FAMILY_QUOTA = "family_quota"
UNIFORM = "uniform"
DOMAIN_WEIGHTED = "domain_weighted"
# The loader's quarantine logic never fires in a replay, so any positive limit is equivalent.
_UNUSED_UNUSABLE_LIMIT = 1


class _RowDataset:
    """The training rows as the loader sees them: a uid per row index, as ``PromptDataset.uid`` assigns."""

    def __init__(self, num_rows: int):
        self._num_rows = num_rows

    def __len__(self) -> int:
        return self._num_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"uid": str(index)}

    def uid(self, index: int) -> str:
        return str(index)

    def label(self, index: int) -> str:
        return str(index)

    def collate_fn(self, items: list[Any]) -> list[dict]:
        return items


def replay_draws(request: Mapping[str, Any]) -> list[list[int]]:
    """Return the row indices offered for each of ``request["steps"]`` training steps."""
    families: Sequence[str] = request["families"]
    policy = request["policy"]
    kind = policy["kind"]
    batch_size = int(policy["batch_size"])
    staleness = int(policy["max_staleness_steps"])
    seed = int(policy["seed"])
    dataset = _RowDataset(len(families))
    passes = SeededPasses(len(families), seed=seed, shuffle=bool(policy["shuffle"]))
    groups: dict[str, int] = {}
    order: PromptOrder = passes
    family_map: dict[str, str] = {}
    if kind == FAMILY_QUOTA:
        groups = {family: int(count) for family, count in policy["groups_per_family"].items()}
        if sum(groups.values()) != batch_size:
            raise ValueError(f"groups_per_family sums to {sum(groups.values())}, not batch_size {batch_size}")
        validate_family_pools(groups, collections.Counter(families), staleness)
        family_map = {str(index): family for index, family in enumerate(families)}
    elif kind == DOMAIN_WEIGHTED:
        frame = datasets.Dataset.from_dict({ROUTE_COLUMN: list(families)})
        order = DomainWeightedOrder(frame, policy["weights"], seed=seed, window_size=batch_size)
    elif kind != UNIFORM:
        raise ValueError(f"unknown sampling policy kind: {kind}")
    loader = PromptLoader(
        dataset,
        order,
        batch_size=batch_size,
        minimum_pool_size=(staleness + 1) * batch_size + SPARE_PROMPTS_PER_POOL,
        max_stale_retries=0,
        max_unusable_groups=_UNUSED_UNUSABLE_LIMIT,
        families=family_map,
    )
    window: collections.deque[list[str]] = collections.deque(maxlen=staleness + 1)
    draws: list[list[int]] = []
    for _ in range(int(request["steps"])):
        live = {uid for batch in window for uid in batch}
        batch: list[str] = []
        slots = [family for family, count in groups.items() for _ in range(count)] or [None] * batch_size
        for family in slots:
            prompt = loader.next_prompt(live, family)
            if prompt is None:
                raise RuntimeError(f"the loader has no prompt for family {family!r}; the pool is too small")
            if family is not None and prompt[FAMILY_COLUMN] != family:
                raise RuntimeError(f"the loader offered family {prompt[FAMILY_COLUMN]!r} for a {family!r} lease")
            live.add(prompt["uid"])
            batch.append(prompt["uid"])
        window.append(batch)
        draws.append([int(uid) for uid in batch])
    return draws


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as stream:
        request = json.load(stream)
    json.dump({"draws": replay_draws(request)}, sys.stdout)


if __name__ == "__main__":
    main()
