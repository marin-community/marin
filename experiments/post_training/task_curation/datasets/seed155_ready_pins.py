# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ready #155 repaired seed-rollout datasets imported at their pinned canonical TaskSpec releases.

Each source imports a private open-athena release built from the approved rollout manifests or the
full upstream training split under the module's repair commit. License receipts quote the license
declaration recorded on the pinned release card.
"""

from functools import partial

from experiments.post_training.task_curation.datasets.seed155_pin_release import REPAIR_COMMIT, release
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.24.2"
RESOLVED_AT = "2026-12-25T05:05:00+00:00"
BUILD_PATH = "Pinned repaired #155 rollout TaskSpec release"

CLI_GYM_REPO = "open-athena/seed155-cli-gym-repair-2fb25f65"
CLI_GYM_REVISION = "60b5274236787387c1904ad30fa43224d2dd6260"
FINANCE_TOOL_CALLING_REPO = "open-athena/seed155-nvidia-nemotron-rl-finance-tool-calling-v1-repair-2fb25f65"
FINANCE_TOOL_CALLING_REVISION = "fd5e1978a2d8fdafa49719207cb97562eb6db579"
PROGRAMGYM_REPO = "open-athena/seed155-programgym-programgym-1648"
PROGRAMGYM_REVISION = "3023ac5b2c13d7045c6fe75def94b017dacf5971"

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
    append_repair_commit=False,
)


def sources() -> list[RlDataSource]:
    return [
        _release(
            "LiberCoders:CLI-Gym",
            SourceOrigin.LIBERCODERS,
            "CLI-Gym",
            None,
            None,
            "LiberCoders/CLI-Gym",
            "terminal",
            ("agentic", "terminal"),
            (
                "Repaired #155 agentic TaskSpecs for CLI-Gym: 1,655 distinct eligible keys from the approved"
                " v59/v58 manifests, 0 excluded keys; repair commit"
                f" {REPAIR_COMMIT}. Upstream pin"
                " ['LiberCoders/CLI-Gym@552945c5aaf07d9715549a798c98ee13bb5b7f06']."
                f" Private canonical release {CLI_GYM_REPO}@{CLI_GYM_REVISION}."
            ),
            CLI_GYM_REPO,
            CLI_GYM_REVISION,
            1655,
            "e5678e9e5433e7826c99231faa960627e9300772f9a582c645d21f67182df930",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-RL-Finance-Tool-Calling-v1",
            None,
            None,
            "nvidia/Nemotron-RL-Finance-Tool-Calling-v1",
            "finance",
            ("agentic", "finance", "tool-use"),
            (
                "Repaired #155 agentic TaskSpecs for nvidia/Nemotron-RL-Finance-Tool-Calling-v1, the full"
                " upstream training split and replacement for the excluded Agentic-Finance cohort: 90,307"
                " distinct eligible keys, 0 dropped; repair commit"
                f" {REPAIR_COMMIT}. Upstream pin"
                " ['nvidia/Nemotron-RL-Finance-Tool-Calling-v1@1df6491d013a39359d94eeaccf993f4f31cdb742']."
                f" Private canonical release {FINANCE_TOOL_CALLING_REPO}@{FINANCE_TOOL_CALLING_REVISION}."
            ),
            FINANCE_TOOL_CALLING_REPO,
            FINANCE_TOOL_CALLING_REVISION,
            90307,
            "ebedf9ea9b8b48e753a0bccc510cb960ace68035c133dffb4a5f039fdf957861",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
        ),
        _release(
            "ProgramGym:programgym-1648",
            SourceOrigin.PROGRAMGYM,
            "programgym-1648",
            None,
            None,
            "ProgramGym/programgym-1648",
            "terminal",
            ("agentic", "terminal"),
            (
                "Approved #155 seed rollout task bindings converted to canonical TaskSpecs for"
                " ProgramGym/programgym-1648: 8 distinct eligible keys from the approved v59/v58 manifests,"
                " 0 excluded keys; proof hold lifted after #155 closed 8/8 with 32 Hublot-confirmed grades;"
                f" repair commit {REPAIR_COMMIT}. Upstream pin"
                " ['ProgramGym/programgym-1648@f5316a06083461745124f8e12b290b4733356402']. Private canonical"
                f" release {PROGRAMGYM_REPO}@{PROGRAMGYM_REVISION}."
            ),
            PROGRAMGYM_REPO,
            PROGRAMGYM_REVISION,
            8,
            "ddc48382f1266016c8b652c046095e36cf8ce28d85b8d4c132a1240fb5af6e61",
            ["mit"],
            "Upstream source license: mit",
        ),
    ]
