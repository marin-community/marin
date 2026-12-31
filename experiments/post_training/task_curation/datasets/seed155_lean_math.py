# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout Lean and math datasets at their pinned full-size releases.

Each source imports the private open-athena release built from the full upstream source population
under the #155 repair commit. License receipts quote the license line on the pinned release card,
recorded from the upstream source's license declaration. The #155 manifest subset sizes are kept
as provenance only and are not the declared population caps.
"""

from functools import partial

from experiments.post_training.task_curation.datasets.lean import proofnet_fuzzed_defects
from experiments.post_training.task_curation.datasets.seed155_pin_release import ReductionReason, release
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.25.2"
RESOLVED_AT = "2026-12-26T00:45:00+00:00"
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
                " #155 Lean workspace transform and whole-file namespace-aware Main.lean extraction: 1,040"
                " deduplicated distinct-theorem tasks from 7,426 upstream train rows (1,204 distinct upstream"
                " theorem keys). Recovered 207 distinct theorems from the missing_main_lean (206) and"
                " non_initial_segment (131, overlap 130) buckets; 783/784 recovered contracts passed Lean"
                " `sorry` type-checking in the pinned Lean image (1 duplicate-statement contract dropped"
                " fail-closed). Existing duplicate theorem statements collapsed from 3,241 published rows to"
                " 833 distinct theorems (2,404 duplicate existing rows and 4 pre-existing QC-BAD variant rows"
                " removed), plus the 207 recovered distinct theorems = 1,040. Remaining recovery-bucket rows"
                " withheld/dropped: 492 excluded_key rows, 34 no_lean_contract rows, 188 rows without a"
                " recoverable Lean contract, and 6 QC BAD rows (plus the original 163 excluded_key and 33"
                " no_lean_contract drops). Upstream pin"
                " ['PrincetonPLI/Goedel-Prover-V3-train@2205e193110016515f81a5a799e2526910159add']. Private"
                " canonical release open-athena/seed155-goedel-v3@05977ddb5c486a4c4f62e01be14852a51afe85a9."
            ),
            "open-athena/seed155-goedel-v3",
            "05977ddb5c486a4c4f62e01be14852a51afe85a9",
            1040,
            "78a75df169281fa401fcc255bb647355ddae4e2af2de56dd414da15102eeeb87",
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
                " TaskSpecs with the #155 Lean workspace repair: 49,994 upstream rows, 49,869 published tasks;"
                " 77 failed-contract rows, 31 user-excluded keys, 6 leak markers and 11 Atlas QC BAD rows dropped."
                " Upstream pin"
                " ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release"
                " open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion@f9ce2a352d9a8fe40106870f9167ae2df36a856a."
            ),
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion",
            "f9ce2a352d9a8fe40106870f9167ae2df36a856a",
            49869,
            "5693926117ef607cb43381658d6d7bbb873d632bf801c1f8d9b506b46e448ba5",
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
                " with the #155 Lean workspace repair: 48,638 upstream rows, 48,496 published tasks; 96"
                " failed-contract rows, 29 user-excluded keys, 4 leak markers, 4 #155 excluded-content rows and"
                " 9 Atlas QC BAD rows dropped. Upstream pin"
                " ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release"
                " open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision@ee81e28b184e7f8e89718c101252861421c4404e."
            ),
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision",
            "ee81e28b184e7f8e89718c101252861421c4404e",
            48496,
            "5e776dd70d42a49cffd651cab2835707727e1cee68b950ee74382140e38c40a8",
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
                " converted to canonical TaskSpecs with the #155 repair: 460,569 upstream rows, 460,532"
                " published tasks; 18 missing-question/answer rows, 2 restricted prompts and 17 Atlas QC BAD rows"
                " dropped; test 1,000"
                " held out. Upstream pin"
                " ['TIGER-Lab/WebInstruct-verified@3e8a350b3a935d68fe70bdf379692500abc9ff51']. Private canonical"
                " release"
                " open-athena/seed155-tiger-lab-webinstruct-verified@633663c7002c289c72bfff232b110856fb48f108."
            ),
            "open-athena/seed155-tiger-lab-webinstruct-verified",
            "633663c7002c289c72bfff232b110856fb48f108",
            460532,
            "dd307f3a6fa012bb6d64b4590a6a2c111443fb1f3252d3ee3bd2925da0503521",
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
                " fuzzed corpus, 67 published; 2 compile-verified source defects dropped. Upstream pin"
                " ['marcusm117/ProofNet-Verified@08d4c516eb92d2c1442612a1e5afd5d25d86f4e4+fuzzed:"
                "rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
                " Private canonical release"
                " open-athena/seed155-marcusm117-proofnet-verified-fuzzed@8d6acf38418b5ad6473fa09c41b5cb5e6af02213."
            ),
            "open-athena/seed155-marcusm117-proofnet-verified-fuzzed",
            "8d6acf38418b5ad6473fa09c41b5cb5e6af02213",
            69 - len(proofnet_fuzzed_defects.DEFECTS),
            "aff1be81cf267db22309c56ddb082a3fd040ef0b35f8fb40073ddcb8df8813c2",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=69,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=69,
            defect_keys=proofnet_fuzzed_defects.DEFECTS,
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
                " TaskSpecs with the #155 Lean workspace repair: 24,418 upstream rows, 24,149 published tasks;"
                " 174 rows without a freezable Lean contract and 95 rows matching #155 excluded Kimina keys dropped."
                " Upstream pin"
                " ['project-numina/Kimina-Prover-Promptset@3009c548d90160d0f5e963d72238610c6732f812']. Private"
                " canonical release"
                " open-athena/seed155-project-numina-kimina-prover-promptset@ffe8c036cd6a831c3787d0816ba844ab75fe6f17."
            ),
            "open-athena/seed155-project-numina-kimina-prover-promptset",
            "ffe8c036cd6a831c3787d0816ba844ab75fe6f17",
            24149,
            "363534c4caa90e7a65dac5e0c57d7612422e89d3a2528a1e71ae75d5516ddd56",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=24418,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=19789,
        ),
    ]
