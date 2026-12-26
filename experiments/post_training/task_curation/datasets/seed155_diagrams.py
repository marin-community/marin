# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout datasets imported at their pinned canonical TaskSpec releases.

Each source imports the private open-athena release built from the approved rollout manifests'
distinct eligible keys under the #155 repair commit. License receipts quote the
license line on the pinned release card, recorded from the upstream source's license declaration.
"""

from functools import partial

from experiments.post_training.task_curation.datasets.seed155_pin_release import release
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.26.1"
RESOLVED_AT = "2026-12-26T16:00:00+00:00"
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
            "Praha-Labs:tikz-qwen4-datikz-422k",
            SourceOrigin.PRAHA_LABS,
            "tikz-qwen4-datikz-422k",
            None,
            None,
            "Praha-Labs/tikz-qwen4-datikz-422k",
            "diagram-rendering",
            ("agentic", "tikz", "latex"),
            (
                "Full upstream training split of Praha-Labs/tikz-qwen4-datikz-422k converted to canonical"
                " TaskSpecs with the #155 repair: 401,992 upstream rows, 401,543 published tasks, 449"
                " dropped (33 Atlas QC BAD rows and screen hits, 416 references the source's LaTeX"
                " toolchain cannot compile). Upstream pin"
                " ['Praha-Labs/tikz-qwen4-datikz-422k@e28d09cbdd717dfc0cb3e7b219135132fd446bf3']. Private"
                " canonical release"
                "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k-repaired-20261226-v1@b0a263348d5f18019e4479995c121ce0005064e5."
                " The LaTeX/TikZ grader compiles an authored preamble as written and scores 0.0 with a"
                " reason instead of exiting nonzero."
            ),
            "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k-repaired-20261226-v1",
            "b0a263348d5f18019e4479995c121ce0005064e5",
            401543,
            "d058b7fbcd51334b696dfbe5fd93a5ff110603ac35ee29c774c3b97cf21d3eb6",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "alea-institute:alea-web-svg",
            SourceOrigin.ALEA_INSTITUTE,
            "alea-web-svg",
            None,
            None,
            "alea-institute/alea-web-svg",
            "svg-rendering",
            ("agentic", "svg", "geometry"),
            (
                "Repaired seed-rollout agentic TaskSpecs for alea-institute/alea-web-svg: 20,000 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['alea-institute/alea-web-svg@f09291b2fc865ffaab910faa1ca96d64dbd18d4d']. Private canonical"
                "release"
                "open-athena/seed155-alea-institute-alea-web-svg@f9f05e4767f9c739c46c93817576874e8694e7e1."
            ),
            "open-athena/seed155-alea-institute-alea-web-svg",
            "f9f05e4767f9c739c46c93817576874e8694e7e1",
            20000,
            "c428fc7ab691afd086f3b59b76f9c6ac0a9d1b08ec1719efca61b3dfba6afb5b",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "ccore:ThreeJS-3D-Scenes-v2",
            SourceOrigin.CCORE,
            "ThreeJS-3D-Scenes-v2",
            None,
            None,
            "ccore/ThreeJS-3D-Scenes-v2",
            "threejs",
            ("agentic", "threejs", "web"),
            (
                "Repaired seed-rollout agentic TaskSpecs for ccore/ThreeJS-3D-Scenes-v2: 5,000 distinct eligible"
                "keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['370b2cf95727666a3ac570f7fdb3f63f4552d382']. Private canonical release"
                "open-athena/seed155-ccore-threejs-3d-scenes-v2@02874d7a5f313879e6c76ad0880eb0ec38146cee."
            ),
            "open-athena/seed155-ccore-threejs-3d-scenes-v2",
            "02874d7a5f313879e6c76ad0880eb0ec38146cee",
            5000,
            "ec175348833a71430dfdcf60f8c2f2800c018d6a70eb09a9d8464299075c86d7",
            ["mit"],
            "Upstream source license: mit",
        ),
        _release(
            "crawlshark:text-to-svg",
            SourceOrigin.CRAWLSHARK,
            "text-to-svg",
            None,
            None,
            "crawlshark/text-to-svg",
            "svg-rendering",
            ("agentic", "svg", "drawing"),
            (
                "Repaired seed-rollout agentic TaskSpecs for crawlshark/text-to-svg: 20,000 distinct eligible"
                "keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['crawlshark/text-to-svg@83cc50128306547b9cd57db5cf962f427dcb553b']. Private canonical release"
                "open-athena/seed155-crawlshark-text-to-svg@1739235ee81a8976c875a6766eebfdf0d3aad3e6."
            ),
            "open-athena/seed155-crawlshark-text-to-svg",
            "1739235ee81a8976c875a6766eebfdf0d3aad3e6",
            20000,
            "02e3ff4c74cc2ef609cfb9daab5569cd88d37286e89b103a7212ae7c982ebc6d",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "dattasid:draftforge-cad-engineering-drawings",
            SourceOrigin.DATTASID,
            "draftforge-cad-engineering-drawings",
            None,
            None,
            "dattasid/draftforge-cad-engineering-drawings",
            "cad",
            ("agentic", "cad", "vision"),
            (
                "Repaired seed-rollout agentic TaskSpecs for dattasid/draftforge-cad-engineering-drawings: 32"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['dattasid/draftforge-cad-engineering-drawings@c9bd71eaf44075f8a589f38297d5b4312cd9dafa']."
                "Private canonical release"
                "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings@7d781e524347a835d6f34c24f91f80da12523fd6."
            ),
            "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings",
            "7d781e524347a835d6f34c24f91f80da12523fd6",
            32,
            "1c06a125ed77c64384d1279f2ac9554d7d367abcc3831dbb32cecc0701423fb5",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "kyhe:spec-first-geometry-tikz",
            SourceOrigin.KYHE,
            "spec-first-geometry-tikz",
            None,
            None,
            "kyhe/spec-first-geometry-tikz",
            "diagram-rendering",
            ("agentic", "tikz", "geometry"),
            (
                "Repaired seed-rollout agentic TaskSpecs for kyhe/spec-first-geometry-tikz: 16,242 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['kyhe/spec-first-geometry-tikz@7656a85f9dedd2338c310cf5c85f37064757f8bb']. Private canonical"
                "release"
                "open-athena/seed155-kyhe-spec-first-geometry-tikz@9eae2567bc20050b1a31f1023e4cd69a525223c1."
            ),
            "open-athena/seed155-kyhe-spec-first-geometry-tikz",
            "9eae2567bc20050b1a31f1023e4cd69a525223c1",
            16242,
            "e65f6148d5f28d67239edbb45e40a3609c67a0302e1450af1a5be1ed55facd94",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "piyushgupta53:english-to-latex-notation-sft",
            SourceOrigin.PIYUSHGUPTA53,
            "english-to-latex-notation-sft",
            None,
            None,
            "piyushgupta53:english-to-latex-notation-sft",
            "math-notation",
            ("agentic", "latex", "math"),
            (
                "Repaired seed-rollout agentic TaskSpecs for piyushgupta53:english-to-latex-notation-sft: 20,000"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['piyushgupta53/english-to-latex-notation-sft@9301953a5c7928b4a6cc34f1eb5ac580bf2228b9']."
                "Private canonical release"
                "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft@dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686."
            ),
            "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft",
            "dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686",
            20000,
            "b3d371f6a107bfb1af9454f1441e0d9ed7ee980bc613addd4cfc948463296c10",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "vinod-anbalagan:chart-reasoning-verified",
            SourceOrigin.VINOD_ANBALAGAN,
            "chart-reasoning-verified",
            None,
            None,
            "vinod-anbalagan/chart-reasoning-verified",
            "chart-reasoning",
            ("agentic", "vision", "chart"),
            (
                "Repaired seed-rollout agentic TaskSpecs for vinod-anbalagan/chart-reasoning-verified: 32"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['vinod-anbalagan/chart-reasoning-verified@05eaa0153e41abcdcc76879bbcc1f6b0db3e2f27']. Private"
                "canonical release"
                "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified@00dffc18130f6b9c8ae2988df53516c1468fe290."
            ),
            "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified",
            "00dffc18130f6b9c8ae2988df53516c1468fe290",
            32,
            "396c7661c611abf74b0c588c1459e050b47f7905ac744d57fb7bd3bf7680e928",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
    ]
