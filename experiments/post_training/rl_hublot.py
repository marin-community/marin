# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve an RL attempt's Hublot from its coordinator task."""

import logging
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from finestore.rl.run_records import run_records_root
from iris.cluster.client.job_info import get_job_info
from rigging.tunnel import terminate_process_group

logger = logging.getLogger(__name__)


@contextmanager
def running_hublot(export_root: str, run_id: str, attempt_id: str, *, multiple: bool = False) -> Iterator[None]:
    """Run the sidecar beside native work inside an Iris coordinator."""
    process = None
    if get_job_info() is not None:
        command = [
            sys.executable,
            "-m",
            "infra.marina.apps.hublot.backend.sidecar",
            "--archive",
            run_records_root(export_root),
            "--run-id",
            run_id,
            "--attempt-id",
            attempt_id,
        ]
        if multiple:
            command.extend(("--endpoint", f"hublot-{attempt_id}"))
        try:
            process = subprocess.Popen(command, start_new_session=True)
        except OSError:
            logger.warning("Could not start Hublot for %s", attempt_id, exc_info=True)
    try:
        yield
    finally:
        if process is not None:
            status = process.poll()
            if status is not None:
                logger.warning("Hublot exited with status %s for %s", status, attempt_id)
            else:
                try:
                    terminate_process_group(process)
                except OSError:
                    logger.warning("Could not stop Hublot for %s", attempt_id, exc_info=True)
