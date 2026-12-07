# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import pytest

# Journeys under apps/*/journeys use the kernel and browser fixtures.
pytest_plugins = ["marina.journey_plugin"]


@pytest.fixture
def local_status_assets(monkeypatch):
    """Package synthetic status assets without querying the live source estate."""
    original_run = subprocess.run

    def run(args, **kwargs):
        if args[1:3] != ["-m", "experiments.post_training.task_curation.source_status"]:
            return original_run(args, **kwargs)
        Path(args[args.index("--output") + 1]).write_text('{"consumer_inputs": {}, "reason_explanations": {}}\n')
        Path(args[args.index("--consumer-output") + 1]).write_text(
            'CONSUMER_RUNTIME_COMMIT = "fixture"\nCONSUMER_INPUTS = "{}"\n'
        )
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)
