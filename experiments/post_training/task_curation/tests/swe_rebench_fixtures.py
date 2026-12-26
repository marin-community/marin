# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixture values shared by the SWE-rebench V2.1 release tests."""

import shlex

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import GITHUB_REPO_PREFIX

PROJECT_NAME = "vaskoz/dailycodingproblem-go"
PROJECT_URL = f"{GITHUB_REPO_PREFIX}{PROJECT_NAME}"
BASE = "c75c744ad55327777ab60d4eb2f44abeea91207a"
"""The solver base commit the lowered checkout must resolve to."""


def legacy_setup_command(base: str = BASE, url: str = PROJECT_URL) -> str:
    """The release's pre-repair solver setup: one full clone/reset block that ``repair_release`` rewrites."""
    original = (
        f"cd / && rm -rf /testbed && mkdir -p /testbed\n"
        f"git clone -o origin {url} /testbed\n"
        f"chmod -R 777 /testbed\ncd /testbed\n"
        f"git reset --hard {base}\ngit remote remove origin"
    )
    return shlex.join(["bash", "-c", "set -eu\n" + original + '\ncontrol_python=""\nprintf \'%s\' "done"'])
