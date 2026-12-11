# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The finelog client and tables shared across the controller's components.

Built once, before the task backend and autoscaler, so the finelog ``Table``
handles those components write to are constructor arguments rather than
post-construction injections. The stack owns the optional in-process log server
(started in tests and local mode when no external server is configured) so the
controller can tear everything down through a single :meth:`LogStack.close`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finelog.client import LogClient
from finelog.client.log_client import Table
from finelog.deploy.config import INTRA_CLUSTER_CIDRS, CidrAuthLayer, auth_policy_json
from finelog.embedded import require_embedded_server
from rigging.auth import BearerTokenInjector, TokenProvider

from iris.cluster.controller.observability_rows import ObservabilityRowTables
from iris.cluster.platforms.types import resolve_external_host
from iris.cluster.stats.tables import (
    CONTROLLER_JOB_CONFIG_NAMESPACE,
    CONTROLLER_JOB_CONFIG_STORAGE_POLICY,
    CONTROLLER_JOB_NAMESPACE,
    CONTROLLER_JOB_STORAGE_POLICY,
    CONTROLLER_TASK_ATTEMPT_NAMESPACE,
    CONTROLLER_TASK_ATTEMPT_STORAGE_POLICY,
    CONTROLLER_TASK_NAMESPACE,
    CONTROLLER_TASK_STORAGE_POLICY,
    PROFILE_NAMESPACE,
    PROVISIONING_NAMESPACE,
    TASK_EVENT_NAMESPACE,
    TASK_EVENT_STORAGE_POLICY,
    TASK_STATE_NAMESPACE,
    TASK_STATS_NAMESPACE,
    WORKER_STATS_NAMESPACE,
    IrisJob,
    IrisJobConfig,
    IrisProfile,
    IrisProvisioning,
    IrisTask,
    IrisTaskAttempt,
    IrisTaskStat,
    IrisTaskState,
    IrisWorkerStat,
    TaskEventRow,
)

logger = logging.getLogger(__name__)


@dataclass
class LogStack:
    """A finelog ``LogClient`` plus the tables the controller's components write to.

    ``token_provider`` supplies the controller's Finelog bearer token, which
    ``client`` sends on each RPC. Other controller writers to this server use the
    same provider. ``server`` holds the in-process ``finelog_server`` when one was
    started for this stack (tests and local mode); it is ``None`` when connecting
    to an externally-hosted server.
    """

    client: LogClient
    address: str
    token_provider: TokenProvider | None
    task_stats_table: Table
    task_event_table: Table
    profile_table: Table
    provisioning_table: Table
    # iris.worker rows are emitted by worker-daemon clusters.
    worker_stats_table: Table
    # iris.task_state rows from the controller's periodic per-root-job aggregate.
    task_state_table: Table
    # iris.controller_db__*: durable copies of the controller DB's jobs, job_config, tasks and task_attempts.
    job_table: Table
    job_config_table: Table
    task_table: Table
    task_attempt_table: Table
    server: Any = None

    def observability_row_tables(self, cluster: str) -> ObservabilityRowTables:
        """The ``iris.controller_db__*`` tables, writing ``cluster`` on every row."""
        return ObservabilityRowTables(
            cluster=cluster,
            job_table=self.job_table,
            job_config_table=self.job_config_table,
            task_table=self.task_table,
            task_attempt_table=self.task_attempt_table,
        )

    def close(self) -> None:
        self.client.close()
        if self.server is not None:
            self.server.stop()


def build_log_stack(
    *,
    log_service_address: str,
    local_log_dir: Path,
    host: str,
    token_provider: TokenProvider | None,
) -> LogStack:
    """Connect to the log service (starting an in-process server if needed) and resolve tables.

    When ``log_service_address`` is empty, start a bundled native ``finelog_server``
    under ``local_log_dir`` and connect to it; otherwise connect to the externally
    hosted server. ``token_provider``, when set, is attached as a bearer token so the
    log server accepts controller-originated PushLogs/FetchLogs.
    """
    server = None
    address = log_service_address
    if not address:
        # The embedded fallback is a real network endpoint: this controller and its
        # workers reach it over the pod network (a non-loopback in-cluster address),
        # and a port-forward reaches it over loopback. finelog is default-deny and an
        # unset policy trusts loopback only, so without a cidr layer it would reject
        # every non-loopback in-cluster client. Trust the private network + loopback,
        # the same posture a real finelog deploy uses.
        auth_policy = auth_policy_json((CidrAuthLayer(cidrs=INTRA_CLUSTER_CIDRS),))
        server = require_embedded_server()(log_dir=str(local_log_dir), host=host, auth_policy=auth_policy)
        address = f"http://{resolve_external_host(host)}:{server.port}"
        logger.info("Local log server ready at %s (log_dir=%s)", address, local_log_dir)

    interceptors = (BearerTokenInjector(token_provider, "authorization"),) if token_provider else ()
    client = LogClient.connect(address, interceptors=interceptors)
    return LogStack(
        client=client,
        address=address,
        token_provider=token_provider,
        task_stats_table=client.get_table(TASK_STATS_NAMESPACE, IrisTaskStat),
        task_event_table=client.get_table(TASK_EVENT_NAMESPACE, TaskEventRow, storage_policy=TASK_EVENT_STORAGE_POLICY),
        profile_table=client.get_table(PROFILE_NAMESPACE, IrisProfile),
        provisioning_table=client.get_table(PROVISIONING_NAMESPACE, IrisProvisioning),
        worker_stats_table=client.get_table(WORKER_STATS_NAMESPACE, IrisWorkerStat),
        task_state_table=client.get_table(TASK_STATE_NAMESPACE, IrisTaskState),
        job_table=client.get_table(CONTROLLER_JOB_NAMESPACE, IrisJob, storage_policy=CONTROLLER_JOB_STORAGE_POLICY),
        job_config_table=client.get_table(
            CONTROLLER_JOB_CONFIG_NAMESPACE, IrisJobConfig, storage_policy=CONTROLLER_JOB_CONFIG_STORAGE_POLICY
        ),
        task_table=client.get_table(CONTROLLER_TASK_NAMESPACE, IrisTask, storage_policy=CONTROLLER_TASK_STORAGE_POLICY),
        task_attempt_table=client.get_table(
            CONTROLLER_TASK_ATTEMPT_NAMESPACE, IrisTaskAttempt, storage_policy=CONTROLLER_TASK_ATTEMPT_STORAGE_POLICY
        ),
        server=server,
    )
