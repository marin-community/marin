# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout Lean and math datasets at their pinned full-size releases.

Each source imports the private open-athena release built from the full upstream source population
under the #155 repair commit. License receipts quote the license line on the pinned release card,
recorded from the upstream source's license declaration. The #155 manifest subset sizes are kept
as provenance only and are not the declared population caps.
"""

from functools import partial

from experiments.post_training.task_curation.datasets.seed155_pin_release import ReductionReason, release
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.25.1"
RESOLVED_AT = "2026-12-25T18:00:00+00:00"
BUILD_PATH = "Pinned repaired seed-rollout TaskSpec release"

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
)


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _release(
            "ByteDance-Seed:BeyondAIME@fuzzed",
            SourceOrigin.BYTEDANCE_SEED,
            "BeyondAIME",
            None,
            "fuzzed",
            "ByteDance-Seed/BeyondAIME (fuzzed)",
            "math-answer",
            ("agentic", "math", "fuzzed"),
            (
                "Full generated decontaminated fuzzed variant of ByteDance-Seed/BeyondAIME: 56 tasks from the"
                " fuzzed corpus, 0 dropped. Upstream pin"
                " ['ByteDance-Seed/BeyondAIME@c705198ae1043810b1e1693bd879250b51a7a523+fuzzed:"
                "rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
                " Private canonical release"
                " open-athena/seed155-bytedance-seed-beyondaime-fuzzed@b345a5d03f1795ffc5563e1623f8c5fd9cb5669f."
            ),
            "open-athena/seed155-bytedance-seed-beyondaime-fuzzed",
            "b345a5d03f1795ffc5563e1623f8c5fd9cb5669f",
            56,
            "49c72a863da04cae85f23cb8323bbe9b77a456384f83c35a719f5c7c23c6fd64",
            ["cc0-1.0"],
            "Upstream source license: cc0-1.0",
            upstream_rows=56,
            manifest_subset_rows=56,
        ),
        _release(
            "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired",
            SourceOrigin.PRINCETON_PLI,
            "Goedel-Prover-V3-train",
            "v3-repaired",
            None,
            "Goedel v3",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Full upstream training trajectories of PrincetonPLI/Goedel-Prover-V3-train repaired with the"
                " #155 Lean workspace transform: 3367 published tasks from 7,426 upstream train"
                " rows; unrepairable trajectories are recorded in the receipt. Upstream pin"
                " ['PrincetonPLI/Goedel-Prover-V3-train@2205e193110016515f81a5a799e2526910159add']. Private"
                " canonical release open-athena/seed155-goedel-v3@a3a0ce15908a510b2808055741a5657320836507."
            ),
            "open-athena/seed155-goedel-v3",
            "a3a0ce15908a510b2808055741a5657320836507",
            3367,
            "d8b3a98ccd24740cf58c00d4fe12bad6bc0b1b270f030f6a27ff726096f84f9a",
            ["cc-by-sa-4.0"],
            "license: cc-by-sa-4.0",
            upstream_rows=7426,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=209,
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_completion",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_completion",
            None,
            "GoedelLM:RL_dataset_V2/lean4_completion",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Full upstream lean4_completion subset of Goedel-LM/RL_dataset_V2 converted to canonical"
                " TaskSpecs with the #155 Lean workspace repair: 49,994 upstream rows, 49,880 published tasks;"
                " 77 failed-contract rows, 31 user-excluded keys and 6 leak markers dropped. Upstream pin"
                " ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release"
                " open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion@f934e82ea281439ae65b11b584aab44a2ed3dce0."
            ),
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion",
            "f934e82ea281439ae65b11b584aab44a2ed3dce0",
            49880,
            "9173387dd77c2369efdf5613ddc31c2b47c2502123842fa56a7698b38cd43584",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=49994,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=19969,
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_revision",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_revision",
            None,
            "GoedelLM:RL_dataset_V2/lean4_revision",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Full upstream lean4_revision subset of Goedel-LM/RL_dataset_V2 converted to canonical TaskSpecs"
                " with the #155 Lean workspace repair: 48,638 upstream rows, 48,509 published tasks; 96"
                " failed-contract rows, 29 user-excluded keys and 4 leak markers dropped. Upstream pin"
                " ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release"
                " open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision@a2204d916749ef46d65df5b0638915c9035fc873."
            ),
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision",
            "a2204d916749ef46d65df5b0638915c9035fc873",
            48509,
            "0f33461d3d08f8f56e1600a850db59423a5571703bf45d7054e12d44e9f28b05",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=48638,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=19971,
        ),
        _release(
            "Tiger-lab:WebInstruct-verified",
            SourceOrigin.TIGER_LAB,
            "WebInstruct-verified",
            None,
            None,
            "TIGER-Lab/WebInstruct-verified",
            "instruction-following",
            ("agentic", "math", "instruction-following"),
            (
                "Full upstream training population (train + train_legacy) of TIGER-Lab/WebInstruct-verified"
                " converted to canonical TaskSpecs with the #155 repair: 460,569 upstream rows, 460,549"
                " published tasks; 18 missing-question/answer rows and 2 restricted prompts dropped; test 1,000"
                " held out. Upstream pin"
                " ['TIGER-Lab/WebInstruct-verified@3e8a350b3a935d68fe70bdf379692500abc9ff51']. Private canonical"
                " release"
                " open-athena/seed155-tiger-lab-webinstruct-verified@d55c58d06c0cc11b3a6a7ed3736261abb684665b."
            ),
            "open-athena/seed155-tiger-lab-webinstruct-verified",
            "d55c58d06c0cc11b3a6a7ed3736261abb684665b",
            460549,
            "478c86f4d74a1c9ef3d4ee0f3cea24f6ba490c4fff10017efe40961a55207972",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=460569,
            filter_reason=ReductionReason.CONTENT_FILTER,
            manifest_subset_rows=19881,
        ),
        _release(
            "marcusm117:ProofNet-Verified@fuzzed",
            SourceOrigin.MARCUSM117,
            "ProofNet-Verified",
            None,
            "fuzzed",
            "marcusm117:ProofNet-Verified (fuzzed)",
            "math-proof",
            ("agentic", "lean", "theorem-proving", "fuzzed"),
            (
                "Full generated decontaminated fuzzed variant of marcusm117/ProofNet-Verified: 69 tasks from the"
                " fuzzed corpus, 0 dropped; original 367-row eval is not the source. Upstream pin"
                " ['marcusm117/ProofNet-Verified@08d4c516eb92d2c1442612a1e5afd5d25d86f4e4+fuzzed:"
                "rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
                " Private canonical release"
                " open-athena/seed155-marcusm117-proofnet-verified-fuzzed@8d6acf38418b5ad6473fa09c41b5cb5e6af02213."
            ),
            "open-athena/seed155-marcusm117-proofnet-verified-fuzzed",
            "8d6acf38418b5ad6473fa09c41b5cb5e6af02213",
            69,
            "aff1be81cf267db22309c56ddb082a3fd040ef0b35f8fb40073ddcb8df8813c2",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=69,
            manifest_subset_rows=69,
        ),
        _release(
            "project-numina:Kimina-Prover-Promptset",
            SourceOrigin.PROJECT_NUMINA,
            "Kimina-Prover-Promptset",
            None,
            None,
            "project-numina/Kimina-Prover-Promptset",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Full upstream training split of project-numina/Kimina-Prover-Promptset converted to canonical"
                " TaskSpecs with the #155 Lean workspace repair: 24,418 upstream rows, 24,244 published tasks;"
                " 174 rows without a freezable Lean contract dropped. Upstream pin"
                " ['project-numina/Kimina-Prover-Promptset@3009c548d90160d0f5e963d72238610c6732f812']. Private"
                " canonical release"
                " open-athena/seed155-project-numina-kimina-prover-promptset@3c4cf22790bbe4432dbbe5966c861e3f61eef2c1."
            ),
            "open-athena/seed155-project-numina-kimina-prover-promptset",
            "3c4cf22790bbe4432dbbe5966c861e3f61eef2c1",
            24244,
            "d6ee0930cb875c65f71327ab53c736d5ba0b05eb181cc1b1317c85c62dd0be0b",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=24418,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=19789,
        ),
    ]
