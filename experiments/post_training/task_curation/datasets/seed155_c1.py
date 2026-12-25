# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Chat TaskSpec releases imported at pinned private open-athena versions.

Each source imports a private release built from the approved chat manifest's
distinct task keys under the canonical TaskSpec schema. License receipts quote the
license line on the pinned release card.
"""

from functools import partial

from experiments.post_training.task_curation.datasets.seed155_pin_release import REPAIR_COMMIT, release
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.25.1"
RESOLVED_AT = "2026-12-25T12:30:00+00:00"
BUILD_PATH = "Pinned #155 Batch C1 TaskSpec release"

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
)


def _repo(slug: str) -> str:
    return f"open-athena/seed155-{slug}-repair-{REPAIR_COMMIT[:8]}"


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _release(
            "Nvidia:Nemotron-Math-Proofs-v3-RL",
            SourceOrigin.NVIDIA,
            "Nemotron-Math-Proofs-v3-RL",
            None,
            None,
            "nvidia/Nemotron-Math-Proofs-v3-RL",
            "math-proof",
            ("rlvr", "single-turn", "math", "proof"),
            (
                "Natural-language mathematical proof tasks for nvidia/Nemotron-Math-Proofs-v3-RL: 9,597"
                " approved keys from the #155 chat v69 manifest with verifyit judge graders. The measured 77.7%"
                " length-stop rate is a teacher-budget issue, not an Atlas admission blocker. Upstream pin"
                " ['nvidia/Nemotron-Math-Proofs-v3-RL@b42e1606f73a60afc1f53352ec1d2545ba8b492b']."
            ),
            _repo("nvidia-nemotron-math-proofs-v3-rl"),
            "a9f3c99ba790b0a6b5aa1a3379faba388907ddc0",
            9597,
            "905e1203405f0c77bab3e7100870abe890b387638692f3bbf1f72b4f7b5267fc",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
        ),
        _release(
            "wanglab:bioreason-pro-rl-reasoning-data",
            SourceOrigin.WANGLAB,
            "bioreason-pro-rl-reasoning-data",
            None,
            None,
            "wanglab/bioreason-pro-rl-reasoning-data",
            "biology-reasoning",
            ("rlvr", "single-turn", "biology", "protein", "judge"),
            (
                "Biology reasoning tasks for wanglab/bioreason-pro-rl-reasoning-data: 9,197 approved keys from"
                " the #155 chat v69 manifest, with the 36 empty-go_ids NoGrader rows omitted and 9,161"
                " grader-covered tasks published with verifyit judge reference graders. Upstream pin"
                " ['wanglab/bioreason-pro-rl-reasoning-data@4afefce8a57f1c4af696bd3c02f8a7cf911d6626']."
            ),
            _repo("wanglab-bioreason-pro-rl-reasoning-data"),
            "d6912ed3cba6136f187db690a23f42592950e809",
            9161,
            "7441ed6a27a67c6b2b21d180718133808416ba1d3e45a4048b22982fdb258df8",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "ByteDance-Seed:DiscoX@fuzzed",
            SourceOrigin.BYTEDANCE_SEED,
            "DiscoX",
            None,
            "fuzzed",
            "ByteDance-Seed/DiscoX (fuzzed)",
            "translation",
            ("rlvr", "single-turn", "translation", "fuzzed", "judge"),
            (
                "Fuzzed discourse-level professional translation tasks for ByteDance-Seed/DiscoX (fuzzed):"
                " 259 published tasks from the 260-key #155 chat v69 queue (one prompt withheld by the export"
                " screen), with verifyit judge checklist graders. Upstream pin"
                " ['ByteDance-Seed/DiscoX@f6d3d51d0c37ed9052ff65e78bf6cd55b815c2aa+fuzzed:"
                "rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
            ),
            _repo("bytedance-seed-discox-fuzzed"),
            "4c3cb10b945b23e1cd39cfb78814097a2137de5d",
            259,
            "24458ee22e80f50c10c80349a57364b1a2dcccff38be6a0a432a184cd5ff5fe4",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
        ),
        _release(
            "abachaa:MEDEC@fuzzed",
            SourceOrigin.ABACHAA,
            "MEDEC",
            None,
            "fuzzed",
            "abachaa/MEDEC (fuzzed)",
            "medical-error-detection",
            ("rlvr", "single-turn", "medical", "fuzzed", "judge"),
            (
                "Fuzzed clinical medical-error-detection vignettes for abachaa/MEDEC (fuzzed): 28 approved"
                " tasks from the #155 chat v69 queue with verifyit judge checklist graders. Upstream pin"
                " ['abachaa/MEDEC@e9173f861b39706946b6a127394992c00535b1e3'] (CC-BY-4.0)."
            ),
            _repo("abachaa-medec-fuzzed"),
            "cbdc83f33ca85b36a9a399cb8a52ffecd65248da",
            28,
            "e06cee9a77d12dc9f4298450720df98bf38f35946950f690fc296ce0cde41383",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
        ),
    ]
