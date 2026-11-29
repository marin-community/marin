# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile complete image allocation against its immutable publication snapshot."""

from iris.client import IrisClient
from iris.resources.state import JobState

from experiments.post_training.task_curation.atlas_recovery.manifest import BUILD_ROOT
from experiments.post_training.task_curation.atlas_recovery.metering import RuntimeAllocation, read_metering
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import RuntimePublished


def verify_runtime_allocation(receipt: RuntimePublished, allocation: RuntimeAllocation) -> None:
    for snapshot, current in (
        (receipt.root_metering, allocation.root),
        (receipt.build_metering, allocation.build),
        (receipt.push_metering, allocation.push),
    ):
        if snapshot.job_name != current.job_name:
            raise ValueError("complete image allocation differs from its sealed job identity")
        observed = current.attempts[0]
        for prior in snapshot.attempts:
            if (
                prior.attempt_uid != observed.attempt_uid
                or prior.started_at != observed.started_at
                or prior.cpu_millicores != observed.cpu_millicores
                or prior.observed_at > observed.observed_at
                or (prior.finished_at is not None and prior.finished_at != observed.finished_at)
            ):
                raise ValueError("complete image allocation changed a previously sealed native observation")


def read_runtime_allocation(client: IrisClient, receipt: RuntimePublished) -> RuntimeAllocation:
    expected = {BUILD_ROOT, receipt.build_job_id, receipt.push_job_id}
    statuses = client.list_jobs(prefix=BUILD_ROOT)
    if (
        len(expected) != 3
        or {str(job.job_id) for job in statuses} != expected
        or any(job.state != JobState.SUCCEEDED for job in statuses)
    ):
        raise ValueError("fresh image preparation lacks its exact three successful native jobs")
    allocation = RuntimeAllocation(
        root=read_metering(client, job_name=BUILD_ROOT, cpu_millicores=1000),
        build=read_metering(client, job_name=receipt.build_job_id, cpu_millicores=2000),
        push=read_metering(client, job_name=receipt.push_job_id, cpu_millicores=2000),
    )
    verify_runtime_allocation(receipt, allocation)
    return allocation
