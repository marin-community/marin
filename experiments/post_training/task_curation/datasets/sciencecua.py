# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ScienceCUA's ScienceBoard-Verified computer-use benchmark declaration."""

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
)

SCIENCECUA_DATASET = "ScienceCUA"
SCIENCECUA_REPO = "DeepAutonomy-AI/ScienceCUA"
SCIENCECUA_REVISION = "c8ed025e387f314d7fed158a7f88b3674fdccebb"
SCIENCECUA_ENVIRONMENT_REPO = "lidaiqiang/ScienceBoard_Verified_Env"
SCIENCECUA_ENVIRONMENT_REVISION = "3923132089dd5f907101cb84fb65acd782731849"
SCIENCECUA_SOURCE_ID = source_identifier(SourceOrigin.DEEPAUTONOMY, SCIENCECUA_DATASET, None, None)
SCIENCECUA_TREE_URL = f"https://github.com/{SCIENCECUA_REPO}/tree/{SCIENCECUA_REVISION}/ScienceBoard-Verified"
SCIENCECUA_CENSUS_URI = "s3://marin-us-east-02a/marin/scratch/atlas-manager/sciencecua/20261229/census.json"


def _sciencecua_license() -> LicenseReceipt:
    """MIT at the task-definition pin and on the guest-environment card."""
    return LicenseReceipt(
        source_id=SCIENCECUA_SOURCE_ID,
        dataset_id=SCIENCECUA_REPO,
        revision=SCIENCECUA_REVISION,
        resolved_at="2026-12-29T22:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://raw.githubusercontent.com/{SCIENCECUA_REPO}/{SCIENCECUA_REVISION}/LICENSE",
                kind="license_file",
                sha256="460c20a051eaaaedf142324ab1ac7c60450a89361e48fa95fe66c909312eae57",
                license_ids=["mit"],
                quoted_lines=[
                    "MIT License",
                    "Copyright (c) 2026 Daiqiang Li",
                    "Copyright (c) 2026 DeepAutonomy Technology Co., Ltd.",
                ],
            ),
            LicenseEvidence(
                url=(
                    f"https://raw.githubusercontent.com/{SCIENCECUA_REPO}/{SCIENCECUA_REVISION}"
                    "/ScienceBoard-Verified/LICENSE"
                ),
                kind="license_file",
                sha256="cbb1d28b515a39c294963d4bfc24077e669a483fc5ebba9b84a727afd4187426",
                license_ids=["mit"],
                quoted_lines=[
                    "MIT License",
                    "Permission is hereby granted, free of charge, to any person obtaining a copy",
                ],
            ),
            LicenseEvidence(
                url=(
                    f"https://huggingface.co/{SCIENCECUA_ENVIRONMENT_REPO}/raw/"
                    f"{SCIENCECUA_ENVIRONMENT_REVISION}/README.md"
                ),
                kind="readme_license",
                sha256="3e0e15fa0c5cc81675bd69af8eb469d128a725c1a7bfc71f03b7877b7b650567",
                license_ids=["mit"],
                quoted_lines=["---", "license: mit", "---"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def sources() -> list[RlDataSource]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.DEEPAUTONOMY,
                upstream_dataset=SCIENCECUA_DATASET,
                upstream_name="ScienceBoard-Verified",
                build_path="ScienceCUA intake",
                family="computer-use",
                tags=(
                    "agentic",
                    "multi-turn",
                    "eval",
                    "benchmark",
                    "computer-use",
                    "vision",
                    "license:mit",
                ),
                intended_use=IntendedUse.EVAL,
                upstream_url=SCIENCECUA_TREE_URL,
                license_receipt=_sciencecua_license(),
                dataset=SourceReference(SCIENCECUA_REPO, SCIENCECUA_REVISION, SCIENCECUA_TREE_URL),
                notes=(
                    "Served as Inventory pending an environment repair, not excluded for a licence or data "
                    "defect. ScienceBoard-Verified is the "
                    "audited computer-use benchmark released with ScienceCUA: its task definitions drive six "
                    "GUI applications (Celestia, ChimeraX, GRASS GIS, KAlgebra, Lean 4 in VS Code, TeXstudio) "
                    "through a GNOME desktop, and its graders read the running application over the guest's "
                    "HTTP server, so the agent's machine and the grader both need the released guest rather "
                    "than a container. The guest is pinned separately at "
                    f"{SCIENCECUA_ENVIRONMENT_REPO}@{SCIENCECUA_ENVIRONMENT_REVISION} as one 22.3 GB VM.zip "
                    "holding the sci_bench and sci_bench_miktex_ready snapshots (LFS sha256 "
                    "4ee1cb7e5fc730959c665d83dff08f6ab07c60dd9cec48e1499c94940d7c673b), run under VMware "
                    "Workstation Pro through vmrun, with the per-application builds of the release's own "
                    "staff manual and the ChimeraX fixture structures (PDB, AlphaFold, UniProt) bundled in "
                    "the repository. Iris serves registry images and the desktop-v1 provider runs an X "
                    "display inside a container, so no Daytona image can host this appliance today; the "
                    "source is declared with no recipe, so the catalog serves it as Inventory pending this "
                    "repair rather than excluding it for the missing environment. Repair, "
                    "in order: build the guest as OCI images per application family that carry the guest "
                    "server, the application build and the task fixtures; lower tasks/VM/<app>/<id>.json "
                    "into TaskSpecs whose grader runs the released sci/<app>/task.py against that image; "
                    "then measure, sample and admit the population. Census evidence: "
                    f"{SCIENCECUA_CENSUS_URI} (168 tasks over the six applications, 479 repository files at "
                    "the pin)."
                ),
            )
        ),
    ]
