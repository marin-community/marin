# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Published Taskforge artifact-completion splits, pending Atlas admission.

The upstream release ships canonical TaskSpec JSONL and Parquet, not the task
directories required by agentic ingestion. Register its external evidence as
inventory without manufacturing a conversion, assessment or admission receipt.
"""

from finestore.rl.curation import IndependentQC, OversightEvidence, Verdict, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, SourceReference

REPO = "timodonnell/taskforge-artifact-completion"
REVISION = "8c031fe9f495fd251b2f25c83a8c04c0f6163542"
RELEASE_URL = f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}"
EVIDENCE_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}"
EXPERIMENT_URL = (
    "https://github.com/timodonnell/post-training-data-experiments/blob/"
    "7b2d8222de8fb7c1a8590c56012af70066eb23e9/"
    "experiments/2026-12-02-taskforge-artifact-completion/README.md"
)


def sources() -> list[RlDataSource]:
    return [
        _split("train", 5000, IntendedUse.TRAIN),
        _split("calibration", 6, IntendedUse.EVAL),
        _split("evaluation", 60, IntendedUse.EVAL),
    ]


def _split(split: str, count: int, use: IntendedUse) -> RlDataSource:
    source_id = source_identifier(SourceOrigin.TIMODONNELL, REPO, split, None)
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.TIMODONNELL,
            upstream_dataset=REPO,
            upstream_name="Taskforge artifact completion",
            subset=split,
            build_path="Campaign Release",
            data_restriction=DataRestriction.OPEN,
            intended_use=use,
            dataset=SourceReference(REPO, REVISION, RELEASE_URL),
            family="terminal-agent",
            tags=("agentic", "multi-turn", "synthetic", "taskforge", "artifact-completion", "license:apache-2.0")
            + (("eval",) if use is IntendedUse.EVAL else ()),
            notes=(
                f"{count:,} {split} tasks in taskspec/{split}.jsonl and data/{split}.parquet. "
                "Train only on train; calibration and evaluation are held out. Six seeded generator families "
                "exercise writing the required answer artifact, aggregation, script recovery, stale output, "
                "quoted paths and optional diagnostic context. DeepSeek V4.1 Flash authored the generators; "
                "the 5,000-task expansion used no additional model calls. Splits share templates but have "
                "disjoint seeds and visible fixtures. Only the 60-task evaluation split has model results: "
                "DeepSeek 60/60 artifact and clean-stop successes; mochi 53/60 artifact, 40/60 with clean stop. "
                "No model accuracy measured on train. Small answer spaces and fixed paths limit diversity; "
                "artifact reward does not penalize subsequent looping. Verifier resources and case_json "
                "contain private answers and must stay out of the policy workspace. "
                f"Generation, validation and limitations: {EXPERIMENT_URL}"
            ),
            independent_qc=IndependentQC(
                verdict=Verdict.GOOD,
                method=(
                    f"External deterministic QC: {count:,}/{count:,} Docker reference programs passed, "
                    f"{6 * count:,}/{6 * count:,} invalid-answer checks rejected, and all fixtures regenerated. "
                    "The negative checks are checker calls, not full agent episodes; missing-file and "
                    "chat-only/wrong-path checks share the absent-file input. Full rollout/private-verifier "
                    "controls cover 12 training and 6 calibration tasks, four controls each. "
                    "No blind content review, solver filtering, or Atlas admission is claimed."
                ),
                reviewed=count,
                evidence_url=f"{EVIDENCE_URL}/metadata/validation.jsonl",
            ),
            oversight=OversightEvidence(
                verification=(
                    "Atlas admission pending: the published payload is TaskSpec JSONL/Parquet, not an "
                    "accepted task-directory input. External QC is recorded separately. Package task "
                    "directories and obtain current-pin admission evidence before training selection. "
                    f"External rollout controls: {EVIDENCE_URL}/metadata/training-integration.json"
                ),
            ),
            license_receipt=LicenseReceipt(
                source_id=source_id,
                dataset_id=REPO,
                revision=REVISION,
                resolved_at="2026-12-03T16:38:55Z",
                resolver_version=LICENSE_RESOLVER_VERSION,
                bundled_third_party=False,
                model_generated_outputs=True,
                evidence=[
                    LicenseEvidence(
                        url=f"{EVIDENCE_URL}/README.md",
                        kind="dataset_card",
                        sha256="a57e5964eeb07ed94741d8992714a04866d0a2727d47f797ab4812f6fa7d94c7",
                        license_ids=["apache-2.0"],
                        quoted_lines=["license: apache-2.0"],
                    ),
                    LicenseEvidence(
                        url=f"{EVIDENCE_URL}/LICENSE",
                        kind="license_file",
                        sha256="c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
                        license_ids=["apache-2.0"],
                        quoted_lines=["Apache License", "Version 2.0, January 2004"],
                    ),
                ],
            ),
        )
    )
