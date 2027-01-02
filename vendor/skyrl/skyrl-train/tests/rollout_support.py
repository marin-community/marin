# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prompt and rollout buffer helpers for SkyRL tests."""

from skyrl_train.dynamic_sampling import GroupSelectionResult
from skyrl_train.group_admission import AdmissionRejection
from skyrl_train.rollouts.buffer import GroupRewards, PayloadReference, RolloutBuffer, RolloutLease, RolloutVerdict
from skyrl_train.telemetry import GeneratedWork


class Prompts:
    def __init__(self, num_rows: int):
        self.num_rows = num_rows

    def __len__(self) -> int:
        return self.num_rows

    def __getitem__(self, index: int) -> int:
        return index

    def uid(self, index: int) -> str:
        return str(index)

    def label(self, index: int) -> str:
        return f"task-{index}"

    def collate_fn(self, items: list[int]) -> list[dict]:
        return [{"uid": str(item)} for item in items]


async def commit_group(
    buffer: RolloutBuffer, lease: RolloutLease, *, rejected: bool = False, family: str | None = None
) -> None:
    verdict = RolloutVerdict(
        lease.lease_id,
        (AdmissionRejection.FULLY_MASKED,) if rejected else (),
        None if rejected else GroupSelectionResult.KEEP,
        None if rejected else GroupRewards((0.0, 1.0), (0.0, 1.0), True),
        GeneratedWork(2, 2, 20),
    )
    payload = PayloadReference(None if rejected else lease.lease_id)
    prompt = {"uid": lease.lease_id}
    if (prompt_family := family or lease.family) is not None:
        prompt["family"] = prompt_family
    await buffer.commit(lease.lease_id, prompt, verdict, payload)
