# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ready #155 datasets at their full upstream sizes.

CLI-Gym and Nemotron-RL-Finance-Tool-Calling are prebuilt canonical TaskSpec releases at their full
upstream training splits. ProgramGym-1648 is a CurationRecipe that lowers all 1,648 pinned upstream
Harbor task packages with the importer's own environment, verifier and reward semantics, rewritten to
run offline (``programgym``).
"""

from functools import partial

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.harbor_cohorts import REGISTRY_HOSTS
from experiments.post_training.task_curation.datasets.programgym import convert as convert_programgym
from experiments.post_training.task_curation.datasets.seed155_pin_release import (
    PRODUCER_REF,
    REPAIR_COMMIT,
    license_receipt,
    release,
)
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_VERSION = "2026.12.24.2"
REPIN_RELEASE_VERSION = "2026.12.25.2"
PROGRAMGYM_VERSION = "2026.12.31.1"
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
PROGRAMGYM_REPO = "ProgramGym/programgym-1648"
PROGRAMGYM_REVISION = "f5316a06083461745124f8e12b290b4733356402"
PROGRAMGYM_README_SHA256 = "621b0e522ae0e0f1aad936b84eea03cdc70642e7e283823c6616f6a0cb75f8b5"

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
)


def _programgym() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        config=CurationRecipe(
            name="programgym-programgym-1648",
            source=HarborRepoSource(PROGRAMGYM_REPO, PROGRAMGYM_REVISION, read=package_rows),
            convert=convert_programgym,
            version=PROGRAMGYM_VERSION,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.PROGRAMGYM,
            upstream_dataset="programgym-1648",
            upstream_name="ProgramGym/programgym-1648",
            build_path="Harbor packages lowered from the pinned upstream repository",
            family="terminal",
            tags=("agentic", "terminal"),
            task_format=TaskFormat.HARBOR,
            upstream_url=huggingface_dataset_url(PROGRAMGYM_REPO, PROGRAMGYM_REVISION),
            license_receipt=license_receipt(
                "ProgramGym:programgym-1648",
                PROGRAMGYM_REPO,
                PROGRAMGYM_REVISION,
                PROGRAMGYM_README_SHA256,
                ["mit"],
                "license: mit",
                resolved_at=RESOLVED_AT,
            ),
            notes=(
                "Full upstream release of ProgramGym/programgym-1648: all 1,648 pinned Harbor task packages"
                " are lowered with the Harbor importer's own instruction, environment, tests and timeouts."
                " The packages' agent allowlist names only the model endpoints ProgramGym's own in-sandbox"
                " agent loop calls, and their Compose build arguments restate the Dockerfiles' own mirror"
                " defaults, so conversion rewrites the agent and environment network declarations to"
                " no-network: the agent works offline from the shipped binary and the separate verifier"
                " grades offline from its own tests image. The four-case #155 manifest selection is"
                " recorded as provenance only, not the population"
                f" cap. Repair commit {REPAIR_COMMIT}; producer {PRODUCER_REF}."
            ),
        ),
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
                "Repaired #155 agentic TaskSpecs for CLI-Gym: full upstream training split, 1,655 distinct"
                " eligible keys, 0 dropped. Upstream pin"
                " ['LiberCoders/CLI-Gym@552945c5aaf07d9715549a798c98ee13bb5b7f06']."
                f" Private canonical release {CLI_GYM_REPO}@{CLI_GYM_REVISION}."
            ),
            CLI_GYM_REPO,
            CLI_GYM_REVISION,
            1655,
            "e5678e9e5433e7826c99231faa960627e9300772f9a582c645d21f67182df930",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=1655,
            manifest_subset_rows=1655,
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
            upstream_rows=90307,
            manifest_subset_rows=20000,
            upstream_url=FINANCE_TOOL_CALLING_UPSTREAM_URL,
        ),
        _programgym(),
    ]
