# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ready #155 repaired seed-rollout datasets imported at their pinned canonical TaskSpec releases.

Each source imports a private open-athena release built from the approved rollout manifests or the
full upstream training split under the #155 repair commit. License receipts quote the license
declaration recorded on the pinned release card.
"""

from functools import partial

from experiments.post_training.task_curation.datasets.seed155_pin_release import release
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.24.2"
REPIN_RELEASE_VERSION = "2026.12.25.2"
RESOLVED_AT = "2026-12-25T05:05:00+00:00"
BUILD_PATH = "Pinned repaired #155 rollout TaskSpec release"

CLI_GYM_REPO = "open-athena/seed155-cli-gym-repair-2fb25f65"
CLI_GYM_REVISION = "0e6494f16758511a5399747e9294b87cb437b0e6"
CLI_GYM_UPSTREAM_URL = (
    "https://huggingface.co/datasets/LiberCoders/CLI-Gym/tree/552945c5aaf07d9715549a798c98ee13bb5b7f06"
)
FINANCE_TOOL_CALLING_REPO = "open-athena/seed155-nvidia-nemotron-rl-finance-tool-calling-v1-repair-2fb25f65"
FINANCE_TOOL_CALLING_REVISION = "fd5e1978a2d8fdafa49719207cb97562eb6db579"
FINANCE_TOOL_CALLING_UPSTREAM_URL = (
    "https://huggingface.co/datasets/nvidia/Nemotron-RL-Finance-Tool-Calling-v1/tree/"
    "1df6491d013a39359d94eeaccf993f4f31cdb742"
)
PROGRAMGYM_REPO = "open-athena/seed155-programgym-programgym-1648"
PROGRAMGYM_REVISION = "e3e6e8101e71031054cd9fef4581cae621ff1d7b"
PROGRAMGYM_UPSTREAM_URL = (
    "https://huggingface.co/datasets/ProgramGym/programgym-1648/tree/f5316a06083461745124f8e12b290b4733356402"
)

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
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
                " v59/v58 manifests, 0 excluded keys. Upstream pin"
                " ['LiberCoders/CLI-Gym@552945c5aaf07d9715549a798c98ee13bb5b7f06']."
                f" Private canonical release {CLI_GYM_REPO}@{CLI_GYM_REVISION}."
            ),
            CLI_GYM_REPO,
            CLI_GYM_REVISION,
            1655,
            "e5678e9e5433e7826c99231faa960627e9300772f9a582c645d21f67182df930",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            release_version=REPIN_RELEASE_VERSION,
            upstream_url=CLI_GYM_UPSTREAM_URL,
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
                " distinct eligible keys, 0 dropped. Upstream pin"
                " ['nvidia/Nemotron-RL-Finance-Tool-Calling-v1@1df6491d013a39359d94eeaccf993f4f31cdb742']."
                f" Private canonical release {FINANCE_TOOL_CALLING_REPO}@{FINANCE_TOOL_CALLING_REVISION}."
            ),
            FINANCE_TOOL_CALLING_REPO,
            FINANCE_TOOL_CALLING_REVISION,
            90307,
            "ebedf9ea9b8b48e753a0bccc510cb960ace68035c133dffb4a5f039fdf957861",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
            upstream_url=FINANCE_TOOL_CALLING_UPSTREAM_URL,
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
                " ProgramGym/programgym-1648: the four native workspace cases proven by #155 across all"
                " eight teachers, from the approved v59/v58 manifests; proof hold lifted after #155 closed"
                " 8/8 with 32 Hublot-confirmed grades. Upstream pin"
                " ['ProgramGym/programgym-1648@f5316a06083461745124f8e12b290b4733356402']. Private canonical"
                f" release {PROGRAMGYM_REPO}@{PROGRAMGYM_REVISION}."
            ),
            PROGRAMGYM_REPO,
            PROGRAMGYM_REVISION,
            4,
            "b8cb21ee1095e499748f334a2a50b11de2bf97fda99258c37f78bf3a6cef25ce",
            ["mit"],
            "Upstream source license: mit",
            release_version=REPIN_RELEASE_VERSION,
            upstream_url=PROGRAMGYM_UPSTREAM_URL,
        ),
    ]
