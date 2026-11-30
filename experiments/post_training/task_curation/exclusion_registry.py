# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed manual exclusion claims for sources excluded by policy rather than admission state.

Bare ``excluded`` tags and migrated ``deprecated`` tags carry a ruling the
admission checks cannot derive. This registry records that ruling as an
``ExclusionReason`` member with typed evidence. Every source that is Excluded
because of a tag must appear here or carry an admission-derived claim; sources
outside this registry get their reasons from the admission checks alone.

Evidence here quotes the source's recorded notes. The notes remain the fuller
record on the declaration; the claim keeps the deciding sentence.
"""

from finestore.rl.curation import ContentEvidenceReference
from finestore.rl.status_taxonomy import (
    ExclusionBinding,
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
)


def _note(message: str) -> ExclusionEvidence:
    return ExclusionEvidence(kind=ExclusionEvidenceKind.NOTE, message=message)


def _math_delivery_contract_gap(probe_uri: str, probe_sha256: str) -> ExclusionEvidence:
    return ExclusionEvidence(
        kind=ExclusionEvidenceKind.RECEIPT,
        message=(
            "Coordinator user ruling 319 (2026-11-28): Admitted sources fail closed when CURRENT cannot re-verify them. "
            "CURRENT revision 18f12fc4b399afa84d7a39a0fdb05eeb67e7d4ba, tree "
            "0cc84dcf1d0c0588fb2aa3fc956347c26ca89cd9 has no declared original oracle delivery callback "
            "for this campaign. "
            "All 32 frozen sampled reply-graded tasks lack a declared oracle execution/delivery contract. "
            "Frozen plan s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/"
            "2026.11.28-v3/plan.json sha256=7c8ec20962c12b86366edb34fd1b43ed06bbf3849ea061ddabe92d782edb5849. "
            "Clears through repair-env-grader-lexical with this source's own declared oracle delivery contract "
            "and qualified same-task oracle/noop re-verification at the current definition."
        ),
        uri=probe_uri,
        sha256=probe_sha256,
    )


def _unreviewed_license(document_url: str, document_sha256: str, description: str) -> ExclusionClaim:
    return ExclusionClaim(
        reason=ExclusionReason.LICENSE_BAN,
        binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.RECEIPT,
            message=(
                f"Canonical license needs_review: {description}. "
                "Doubt fails closed for every use, including eval. "
                "The sealed population remains lineage. Re-admission requires a shared policy ruling at "
                "https://github.com/marin-community/marin/issues/12467."
            ),
            uri=document_url,
            sha256=document_sha256,
        ),
    )


RESEAL_ENVIRONMENT_INSPECTION = ContentEvidenceReference(
    uri="s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.29-reseal-v2/"
    "inspections/7a487c4c17cad0e142f86cb23f59bc3e6d30ac4ea24843926b584c37435bc660.json",
    sha256="75094b85724c6dc223cf3d2c5f42d6ac725da0421de9d786fb3edabd9d53dd8a",
)
RESEAL_LATE_ENVIRONMENT_INSPECTION = ContentEvidenceReference(
    uri="s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.29-reseal-v2/"
    "inspections/db40cd6ce749e2f15394c1ef7431282135925f268bc194facb6dc95b971ac2d7.json",
    sha256="db3ebf305e37a5c7e03f6592cbfa18fb634c64ead26bc6c26fb36aaf0998008e",
)


def _reseal_environment_gap(inspection: ContentEvidenceReference, ruling: str) -> tuple[ExclusionClaim, ...]:
    return (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    f"Coordinator ruling{ruling} (2026-11-29): all 32 frozen CURRENT sample tasks declare SEPARATE "
                    "grading without a registry image or Docker build context. Every oracle failed with "
                    "UnsupportedMachineSpec before producing a grade. CURRENT revision "
                    "b648b0363fd2e083c2fa32c47457ab2bbbf702b2, "
                    "tree 32baf49db869fdc17f91cf22db680327666af455; frozen plan SHA "
                    "1a4fa2131fca15e86a427c0a2265335281ff6a26d252274e503e9dd26227cda2. "
                    "The sealed inspection names each source, task, exact consumed archive and SHA, typed grading "
                    "assessment and actual oracle exception. Population and admission remain lineage. "
                    "Clears through repair-env-grader-lexical with the source's own runnable environment "
                    "and passing CURRENT oracle/noop qualification."
                ),
                uri=inspection.uri,
                sha256=inspection.sha256,
            ),
        ),
    )


MANUAL_EXCLUSION_CLAIMS: dict[str, tuple[ExclusionClaim, ...]] = {
    "TaskTrove:laion__nemotron-gym-instruction-following-calendar-v3": _reseal_environment_gap(
        RESEAL_LATE_ENVIRONMENT_INSPECTION, "503"
    ),
    "TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2": _reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
    "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2": _reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
    "TaskTrove:DCAgent__exp_rpt_pymethods2test-v3": _reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
    "TaskTrove:DCAgent__exp_rpt_unitsyn-python-large-v2": _reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
    "TaskTrove:DCAgent__exp_rpt_unitsyn-python-v4": _reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
    "TaskTrove:SankalpKJ__nemotron-math-oracle-filtered-v2": (
        *_reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.NOTE,
                message=(
                    "Coordinator ruling (2026-11-29): the tasktrove-math_oracle-qa cohort "
                    "re-publishes this parent's admitted population as the repaired "
                    "canonical TaskSpec form, the same shape as the measured "
                    "openreasoning pair (duplicate 1.0/1.0 content overlap between the "
                    "-qa cohort and its parent); the TaskSpec-converted, repaired form is "
                    "the keeper, so this parent closes as duplicate-of-source and its "
                    "population does not ship twice. Clears when a replacement ruling "
                    "restores this parent."
                ),
            ),
        ),
    ),
    "TaskTrove:laion__nemo-prism-math-v3": (
        *_reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.NOTE,
                message=(
                    "Coordinator ruling (2026-11-29): the tasktrove-math_prism-qa cohort "
                    "re-publishes this parent's admitted population as the repaired "
                    "canonical TaskSpec form, the same shape as the measured "
                    "openreasoning pair (duplicate 1.0/1.0 content overlap between the "
                    "-qa cohort and its parent); the TaskSpec-converted, repaired form is "
                    "the keeper, so this parent closes as duplicate-of-source and its "
                    "population does not ship twice. Clears when a replacement ruling "
                    "restores this parent."
                ),
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-agent-calendar-v2": _reseal_environment_gap(RESEAL_ENVIRONMENT_INSPECTION, "499"),
    "Marin:forge-main-20261117": (
        ExclusionClaim(
            reason=ExclusionReason.DELIVERY_CONTRACT_MISSING,
            binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "Coordinator ruling499 (2026-11-29): 5/32 frozen CURRENT sampled tasks (15.625%) lack "
                    "their own declared oracle execution/delivery contract; 27/32 pairs passed. "
                    "This measured source-level gap excludes the complete source from this cut. "
                    "CURRENT revision b648b0363fd2e083c2fa32c47457ab2bbbf702b2, tree "
                    "32baf49db869fdc17f91cf22db680327666af455; frozen plan SHA "
                    "1a4fa2131fca15e86a427c0a2265335281ff6a26d252274e503e9dd26227cda2. "
                    "The current probe records all 32 outcomes and exact diagnostic receipts for the five gaps. "
                    "The old baseline is unreplayable. Population and admission stay lineage; no contracts "
                    "are synthesized and the 27 passing rows do not constitute an admitted subset. "
                    "Clears through atlas-repair by declaring the source-owned delivery contracts and "
                    "passing CURRENT oracle/noop qualification; owner repair-env-grader-lexical."
                ),
                uri="s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.29-reseal-v2/"
                "control-attempts/20261129T182746-91206e065b2449d5a56ba6651f76726d/sources/"
                "14c080480b2b2c1fe955215b62633b15fc97418d30a136f60b8aa8d220054360/current.json",
                sha256="87a5db38089c95c373490140016835c003c0aee213a19ebf3bc455fca550fa25",
            ),
        ),
    ),
    "PrimeIntellect:PrimeIntellect/Multi-SWE-RL-Verified": (
        _unreviewed_license(
            "https://huggingface.co/datasets/PrimeIntellect/Multi-SWE-RL-Verified/resolve/64b3ebf62750b1373e26106cfc658a1861809d0f/README.md",
            "adac6ad9e5b4ff00c73ba51e3932e27e60166821b173d755ece6c6549835908b",
            "the pinned card declares other / cc0-with-bytedance-notice, not standard CC0-1.0",
        ),
    ),
    "Evalchemy:lambada_openai": (
        _unreviewed_license(
            "https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/README.md",
            "2a7f96fbf8fa6859e3d0dd1bb165611b57319b21b7ac442b6a1e1a53410f51f9",
            "the pinned README names Modified MIT; the historical eval-only approval does not override the classifier",
        ),
    ),
    # The openswe_other ruling (coordinator, 2026-11-29): option (b) — the
    # license-ban stands with the verified-scope evidence recorded; a dedicated
    # license sweep, keep-only release and atlas-repair run queue as a later
    # wave after the current repairs.
    "TaskTrove:GAIR__OpenSWE__openswe_other": (
        ExclusionClaim(
            reason=ExclusionReason.LICENSE_BAN,
            evidence=_note(
                "License-ban by ruling #11497; the per-task base-commit license verification does not "
                "cover this source: its scope (21,137 covered + 2,927 license_changed + 314 "
                "license_missing + 1 unlocated) resolves exactly to the openswe_oss keep rows, and "
                "this source's 2,420 keep-partition rows were never per-task verified — no released "
                "artifact carries them. Coordinator ruling 2026-11-29 (option b): leave Excluded with "
                "this verified-scope evidence as the reason the ban cannot lift yet; a dedicated "
                "license sweep over its keep rows, a keep-only release and an atlas-repair run queue "
                "as a later wave."
            ),
        ),
    ),
    # The 2026-11-29 backfilled-variant ruling (coordinator, repair-census): a
    # requirement-backfilled variant replaces its parent only when the parent
    # carries a recorded defect the variant measurably fixes. Both parents serve
    # Available with no typed defect claims (their sampled oracles all passed),
    # and each variant measured a 1.0 exact-match overlap against its parent's
    # retained population (4,949/4,951 tasks), so both close as
    # duplicate-of-source citing the measured overlap; the parents keep serving.
    "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2@backfilled-20261122": (
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.CHECK_OUTPUT,
                message=(
                    "Coordinator ruling (2026-11-29): the requirement-backfilled variant "
                    "measured duplicate 1.0 against its parent "
                    "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2 (4,951 exact "
                    "matches of 4,951, CI 0.9991-1.0000) and against "
                    "TaskTrove:tasktrove-pymethods2test-large-rebuilt-v1; the parent "
                    "carries no recorded defect the backfill's declared-requirement "
                    "completion measurably fixes, so the parent keeps serving and this "
                    "variant closes as duplicate-of-source. Clears when the parent is "
                    "deprecated in favor of this variant by a replacement ruling, or a "
                    "distinct-population ruling records the pair."
                ),
                uri="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/81c997a1916a8e3427e9cededc51d57771afcf27e17e69b24d3fc746b708405f/37547f0a30f367a7f855d89bafc82945c5ede0f0/atlas-ingest/0a038a33cfda68169fc85fd674d235f22ad9dcd244205eb01a223e104ebb0670/fingerprint-overlap/2026.11.29.0300/attempts/29f9768d12a945f088d220812969ccce/unresolved.json",
                sha256="488a6934809f92b399840cef573865ea41747eb2119142e65af5578f6fa83c6d",
            ),
        ),
    ),
    "TaskTrove:DCAgent__exp_rpt_unitsyn-python-large-v2@backfilled-20261122": (
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.NOTE,
                message=(
                    "Coordinator ruling (2026-11-29): the requirement-backfilled variant "
                    "has the same shape as the pymethods2test-large backfilled variant, "
                    "whose measured overlap against its parent was duplicate 1.0 (4,951 "
                    "exact matches); the parent "
                    "TaskTrove:DCAgent__exp_rpt_unitsyn-python-large-v2 serves with no "
                    "recorded defect the backfill's declared-requirement completion "
                    "measurably fixes, so the parent keeps serving and this variant "
                    "closes as duplicate-of-source without a duplicate measurement run. "
                    "Clears when the parent is deprecated in favor of this variant by a "
                    "replacement ruling, or a distinct-population ruling records the "
                    "pair."
                ),
            ),
        ),
    ),
    "TaskTrove:DCAgent__inferredbugs-sandboxes-verifier": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.CHECK_OUTPUT,
                message=(
                    "Coordinator ruling (2026-11-29, repair-census): the backend controls' "
                    "task-machine snapshot failed deterministically across two re-drives "
                    "(revisions 37547f0a30f3 and c7294beec4, attempts 03:22 and 03:53 EST): "
                    "Daytona snapshot shellbox-7fe9b9b63888269764569028beeb54f2a3d2940c is "
                    "SnapshotState.ERROR with the task environment's own apt step failing at "
                    "exit 100 ('apt-get update && apt-get install -y python3 python3-pip'), "
                    "so no backend can provision the population's grader machines at the "
                    "current pin. This is a measured environment defect of the declared "
                    "environment, not transient infrastructure. Clears when the declared "
                    "environment's apt step is fixed or the image is rebuilt in-region and "
                    "the backend survey records supported execution at the current pin."
                ),
            ),
        ),
    ),
    "TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2@repaired-20261118": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "Coordinator ruling370 (2026-11-29): all 32 sampled CURRENT TaskSpecs require "
                    "and declare SEPARATE grading. Each TaskSpec's grader environment declares a "
                    "package lock with no registry image or Docker build context. At CURRENT revision "
                    "18f12fc4b399afa84d7a39a0fdb05eeb67e7d4ba, tree "
                    "0cc84dcf1d0c0588fb2aa3fc956347c26ca89cd9, both arms of every sampled pair "
                    "raise UnsupportedMachineSpec during grading: Daytona requires a registry "
                    "image or Docker build context. All 64 oracle/noop arms are ungraded. "
                    "The source is Excluded; its sealed 3,754-task population and prior admission "
                    "receipts remain historical lineage. Frozen plan "
                    "s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/plan.json "
                    "sha256=7c8ec20962c12b86366edb34fd1b43ed06bbf3849ea061ddabe92d782edb5849. "
                    "The repair-env-grader-lexical lane clears this reason by supplying an executable "
                    "separate-grader image or build contract and current-pin graded oracle-pass/noop-fail "
                    "evidence through the normal re-admission gates."
                ),
                uri="s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/"
                "control-attempts/20261129T073905-a5ce49927a594f248ed9aa830797edad/sources/"
                "81fe1bb461a30c7fdf397cae56b4af199d598c9dce4c53825f48bfdc6279c349/comparison.json",
                sha256="33aea5acb625f6755ee39e849d2cc5482c01a20324b857ddff872bbb07faa3a3",
            ),
        ),
    ),
    "TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2@repaired-20261118": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "Coordinator ruling363 (2026-11-29): all 32 sampled CURRENT TaskSpecs require "
                    "and declare SEPARATE grading. Each TaskSpec's grader environment declares a package lock with no "
                    "registry image or Docker build context. At CURRENT revision "
                    "18f12fc4b399afa84d7a39a0fdb05eeb67e7d4ba, tree "
                    "0cc84dcf1d0c0588fb2aa3fc956347c26ca89cd9, both arms of every sampled pair "
                    "raise UnsupportedMachineSpec during grading: Daytona requires a registry "
                    "image or Docker build context. All 64 oracle/noop arms are ungraded. "
                    "The source is Excluded; its sealed 372-task population and prior admission receipts "
                    "remain historical lineage. Frozen plan s3://marin-us-east-02a/marin/rl-data/atlas/"
                    "drift-reverification/2026.11.28-v3/plan.json "
                    "sha256=7c8ec20962c12b86366edb34fd1b43ed06bbf3849ea061ddabe92d782edb5849. "
                    "The repair-env-grader-lexical lane clears this reason by supplying an executable "
                    "separate-grader image or build contract and current-pin graded oracle-pass/noop-fail "
                    "evidence through the normal re-admission gates."
                ),
                uri="s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/"
                "control-attempts/20261129T073905-a5ce49927a594f248ed9aa830797edad/sources/"
                "c8700b03bff98639e8491b370f03dc35ea7402a0e038bcac3340a095d20ed9d2/comparison.json",
                sha256="2a7b404f5fa285d14747de3b836d762eeed0614b804b8cccdfeb06dcfe0b1df5",
            ),
        ),
    ),
    "Nemotron:nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "Coordinator ruling338 (2026-11-29): CURRENT revision "
                    "18f12fc4b399afa84d7a39a0fdb05eeb67e7d4ba, tree "
                    "0cc84dcf1d0c0588fb2aa3fc956347c26ca89cd9 declares a grader package lock "
                    "but no registry image or Docker build context, so its execution contract "
                    "cannot provision on Daytona. Controls-v4 archived 32 UnsupportedMachineSpec "
                    "oracle/noop results across 16 sampled task pairs; none produced a grade. "
                    "The remaining panel was blocked, not scored. This is current runtime "
                    "unavailability, not measured recipe drift. Frozen plan sha256="
                    "7c8ec20962c12b86366edb34fd1b43ed06bbf3849ea061ddabe92d782edb5849. "
                    "Clears through repair-env-grader-lexical by declaring this source's own "
                    "executable environment and sealing CURRENT oracle/noop qualification."
                ),
                uri="s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/"
                "control-attempts/20261129T054412-266132532df44a1084deda21a4c844bb/sources/"
                "2bc72176c22661fd9b54da409361119e386a1842db2475a03b031b54a3dd9569/comparison.json",
                sha256="c2e3d91c6a393aae9bea58b13213aebb20854f7a741507d4c15525c4049b9c79",
            ),
        ),
    ),
    # The 2026-11-30 measurement-receipts-incomplete batch (the user's Pending P0
    # ruling 1a0976dd: every Pending source resolves Admitted or Excluded with typed
    # Reasons; nothing parks). Each claim records what exists, what is missing at the
    # declared pin, and the atlas-repair clearing path; repair-census
    # (ses_ddc38f71fffe) owns the re-qualification.
    "TaskTrove:tasktrove-e2egit-v2-rebuilt": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The curl-repair-20261130a republish re-pinned the cohort to the repaired release "
                "(468be1f4) whose network setup steps are baked into the digest-pinned image. What "
                "exists: the -f acceptance controls passed 12/12 through the composed-image grading "
                "machine (atlas-curl-repair-accept-e2egit-20261130f) and the actor census staged at the "
                "new pin. What is missing: the dedup/lexical/grading/derived receipts at the new pin - "
                "the Pending path cannot produce them (the command gap, coordinator ruling 1a0976dd). "
                "Clears when the measurement chain seals at the rebuilt pin through atlas-repair; "
                "repair-census (ses_ddc38f71fffe) owns the re-qualification."
            ),
        ),
    ),
    "TaskTrove:tasktrove-curriculum-easy-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The curl-repair-20261130a republish re-pinned the cohort to the repaired release "
                "(3bbc5a1d). What exists: the -f acceptance controls passed for both grader families "
                "(12 pytest-only head, 10 heavy tail, atlas-curl-repair-accept-curriculum-head/tail-"
                "20261130f) and the actor census staged at the new pin. What is missing: the "
                "dedup/lexical/grading/derived receipts at the new pin. Clears when the measurement "
                "chain seals at the rebuilt pin through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake never ran: the conversion, census, lexical and grading stages are "
                "unstarted (ingest B stopped; no driver job live). Nothing exists at the declared pin. "
                "Clears when the intake chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "Nemotron:Nemotron-Cascade-2-RL-data/SWE-RL": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake never ran: the conversion, census, lexical and grading stages are "
                "unstarted (ingest B stopped; no driver job live). Nothing exists at the declared pin. "
                "Clears when the intake chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "marcusm117:ProofNet-Verified": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged lean source waits for measurement outside the assembled catalog; no "
                "measurement receipts exist at the declared pin. Clears when the source is measured "
                "through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:laion__stackexchange-codereview-sandboxes-verified-v2": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake's measurement stages never ran (ingest B stopped; no driver job "
                "live): no census, lexical or grading receipts exist at the declared pin. Clears when "
                "the measurement chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:laion__stackexchange-overflow-sandboxes-verified-v2": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake's measurement stages never ran (ingest B stopped; no driver job "
                "live): no census, lexical or grading receipts exist at the declared pin. Clears when "
                "the measurement chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:laion__stackexchange-superuser-sandboxes-verified-v2": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake's measurement stages never ran (ingest B stopped; no driver job "
                "live): no census, lexical or grading receipts exist at the declared pin. Clears when "
                "the measurement chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:laion__stackexchange-unix-sandboxes-verified-v2": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake's measurement stages never ran (ingest B stopped; no driver job "
                "live): no census, lexical or grading receipts exist at the declared pin. Clears when "
                "the measurement chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:laion__wizardlm-orca-v4": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The staged intake's measurement stages never ran (ingest B stopped; no driver job "
                "live): no census, lexical or grading receipts exist at the declared pin. Clears when "
                "the measurement chain runs through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:tasktrove-competitive-coding-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The declared census binding disagrees with every reachable population record by a "
                "census-generation delta (ruling 2026-11-25: the timebox expired, frozen to pending). "
                "The measurement chain cannot seal against the disagreement. Clears when the delta "
                "reconciles and the chain seals at the declared pin through atlas-repair; repair-census "
                "owns."
            ),
        ),
    ),
    "TaskTrove:tasktrove-nl2bash-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The declared census binding disagrees with every reachable population record by a "
                "census-generation delta (ruling 2026-11-25: the timebox expired). Clears when the "
                "delta reconciles and the chain seals through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:tasktrove-pymethods2test-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The declared census binding disagrees with every reachable population record by a "
                "census-generation delta (ruling 2026-11-25: the timebox expired). Clears when the "
                "delta reconciles and the chain seals through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:tasktrove-pymethods2test-large-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The declared census binding disagrees with every reachable population record by a "
                "census-generation delta (ruling 2026-11-25: the timebox expired). Clears when the "
                "delta reconciles and the chain seals through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:tasktrove-unitsyn-python-large-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The declared census binding disagrees with every reachable population record by a "
                "census-generation delta (ruling 2026-11-25: the timebox expired). Clears when the "
                "delta reconciles and the chain seals through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "TaskTrove:tasktrove-taco-built-image": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The declared census binding disagrees with every reachable population record by a "
                "census-generation delta (ruling 2026-11-25: the timebox expired). Clears when the "
                "delta reconciles and the chain seals through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "GoedelLM:RL_dataset_V2/lean4_revision": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The conversion requires a new Lean-RL recipe (the Aesop import restriction blocked the "
                "staged conversion; ingest C stopped): no measurement receipts exist at the declared "
                "pin. Clears when the recipe lands and the chain runs through atlas-repair; "
                "repair-census owns."
            ),
        ),
    ),
    "GoedelLM:RL_dataset_V2/lean4_completion": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The conversion requires a new Lean-RL recipe (the Aesop import restriction blocked the "
                "staged conversion; ingest C stopped): no measurement receipts exist at the declared "
                "pin. Clears when the recipe lands and the chain runs through atlas-repair; "
                "repair-census owns."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-identity-following-v4@repaired-20261123": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The repaired variant stages at its sealed intake pin until its release adopts it: the "
                "registry receipts bind without entering the served declarations, and the measurement "
                "chain for the adopted release has not sealed. Clears when the release adopts the "
                "variant and the chain seals (R41); repair-census owns."
            ),
        ),
    ),
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The FACET-Terminal import unfroze for R41 (its blockers were fixed) but the intake's "
                "measurement chain has not sealed at the declared pin. Clears when the chain seals "
                "through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "FWeindel:validated-tasks/endless": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The Endless import unfroze for R41 (its blockers were fixed) but the intake's "
                "measurement chain has not sealed at the declared pin. Clears when the chain seals "
                "through atlas-repair; repair-census owns."
            ),
        ),
    ),
    "FWeindel:validated-tasks/pymethods2test_v1": (
        ExclusionClaim(
            reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
            evidence=_note(
                "The intake census is complete (4,990 rows at the census pin) and the license question "
                "is resolved, but the conversion and the downstream measurement receipts have not "
                "sealed at the declared pin. Clears when the chain completes through atlas-repair; "
                "repair-census owns."
            ),
        ),
    ),
    # The glaive and tezos grader-judge-unavailable claims are REMOVED: the
    # source-judge-substitution ruling (2026-11-23, applied 2026-11-30) met their
    # own clearing condition (the rotation claimed them; the judge re-declared to
    # the served Together GLM-5.3-Flash route) and they qualify toward Available.
    # The 2026-11-26 15:20 EST user rule (nothing stays Pending indefinitely): intake
    # rows whose owner shows no live work driving them to admission by the atlas-
    # 2026.11.27 release are Excluded with their typed reason, the clearing path and
    # their owner. They keep their measured receipts and return to intake when the
    # path clears.
    "TaskTrove:tasktrove-unitsyn-python-rebuilt-v1": (
        ExclusionClaim(
            reason=ExclusionReason.RETAINED_POPULATION_EMPTY,
            evidence=_note(
                "The declared 491-row small cohort was never published (the 2026-11-26 15:20 EST user "
                "rule): the pinned release carries the LARGE Unitsyn population (4,991 rows) instead of "
                "the 491-row small cohort the declaration names, so the declared retained population is "
                "empty at this pin. Ingest A owns the republish; no republish job is live. Clears when "
                "the small cohort is republished at its declared pin and the chain re-measures."
            ),
        ),
    ),
    "Anthropic:hh_rlhf/harmless-base": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Not a valid RL source as declared (ingest C decision, brief-delegated 2026-11-26): every "
                "converted task carries NoGrader — the preference converter's typed reason is 'Preference "
                "labels rank source candidates; scoring a new reply needs a reward model' and the Atlas has "
                "no reward-model grader, so no task can produce a reward; main declares the preference "
                "sources 'kept for review only'. Sealed evidence at the pin: the sibling subsets' grading "
                "censuses (converter 1509fc8638f6) report 100% 'No executable grader is declared' "
                "(helpful-base 43,699/43,699, helpful-online 21,989, helpful-rejection-sampled 52,382) and "
                "this subset's 42,378-task census shares that converter and declaration. MIT license gate "
                "PASSES (registry ingest_c_intake_20261126_a_v1) — the rows are untrainable as RL, not "
                "banned. Clears only with an executable or judge grader and a zero-missing grading census."
            ),
        ),
    ),
    "Anthropic:hh_rlhf/helpful-base": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Not a valid RL source as declared (ingest C decision, brief-delegated 2026-11-26): the "
                "sealed grading census at this pin reports 43,699/43,699 tasks 'No executable grader is "
                "declared' (s3://marin-us-east-02a/marin/rl-data/atlas/grading-census/2026.11.13.1/results/"
                "d587beb02be5706914cc/receipt.json) — the preference converter emits NoGrader ('Preference "
                "labels rank source candidates; scoring a new reply needs a reward model'). MIT license gate "
                "PASSES (registry ingest_c_intake_20261126_a_v1) — untrainable as RL, not banned. Clears "
                "only with an executable or judge grader and a zero-missing grading census."
            ),
        ),
    ),
    "Anthropic:hh_rlhf/helpful-online": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Not a valid RL source as declared (ingest C decision, brief-delegated 2026-11-26): the "
                "sealed grading census at this pin reports 21,989/21,989 tasks 'No executable grader is "
                "declared' — the preference converter emits NoGrader ('Preference labels rank source "
                "candidates; scoring a new reply needs a reward model'). MIT license gate PASSES (registry "
                "ingest_c_intake_20261126_a_v1) — untrainable as RL, not banned. Clears only with an "
                "executable or judge grader and a zero-missing grading census."
            ),
        ),
    ),
    "Anthropic:hh_rlhf/helpful-rejection-sampled": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Not a valid RL source as declared (ingest C decision, brief-delegated 2026-11-26): the "
                "sealed grading census at this pin reports 52,382/52,382 tasks 'No executable grader is "
                "declared' — the preference converter emits NoGrader ('Preference labels rank source "
                "candidates; scoring a new reply needs a reward model'). MIT license gate PASSES (registry "
                "ingest_c_intake_20261126_a_v1) — untrainable as RL, not banned. Clears only with an "
                "executable or judge grader and a zero-missing grading census."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/hs3_en": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): no executable grader is"
                " declared on any task — the blend converter emits NoGrader text tasks, and the sibling hs3"
                " grading censuses at this pin report 100% 'No executable grader is declared' (hs3_multi 962,"
                " hs3_multiturn 1,243). cc-by-4.0 license gate PASSES (registry ingest_c_intake_20261126_a_v1)"
                " — re-admissible with an executable or reward-model grader plus a zero-missing grading"
                " census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/hs3_multi": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 962/962 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6, s3://marin-us-east-02a/marin/rl-data/atlas/grading-census/2026.11.13.1/)."
                " cc-by-4.0 license gate PASSES — re-admissible with an executable or reward-model grader"
                " plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/hs3_multiturn": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 1,243/1,243 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6). cc-by-4.0 license gate PASSES — re-admissible with an executable or"
                " reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/makeshn_ultra_v3_ipi_train": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 2,000/2,000 tasks 'No executable grader is declared', and the"
                " actor census reports every task blocked on 'agent: no declared environment' (execution"
                " requirement). cc-by-4.0 license gate PASSES — re-admissible with an executable or"
                " reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/safety_en": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 629/629 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6). cc-by-4.0 license gate PASSES — re-admissible with an executable or"
                " reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/SWE-Gym/SWE-Gym": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 860/860 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6, s3://marin-us-east-02a/marin/rl-data/atlas/grading-census/2026.11.13.1/"
                "results/449f65753d610f85f4c8/receipt.json). cc-by-4.0 license gate PASSES — re-admissible"
                " with an executable or reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/nebius/SWE-rebench-V2": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 3,903/3,903 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6). cc-by-4.0 license gate PASSES — re-admissible with an executable or"
                " reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/SWE-Gym/SWE-Gym": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 246/246 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6). cc-by-4.0 license gate PASSES — re-admissible with an executable or"
                " reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/nebius/SWE-rebench-V2": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_MISSING,
            evidence=_note(
                "Excluded per the user correction (2026-11-26 3:20 PM EST; ingest C): the sealed grading"
                " census at this pin reports 932/932 tasks 'No executable grader is declared' (converter"
                " 1509fc8638f6). cc-by-4.0 license gate PASSES — re-admissible with an executable or"
                " reward-model grader plus a zero-missing grading census; not banned."
            ),
        ),
    ),
    "TaskTrove:DCAgent__mix_h4_binary_easy": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1996 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:XiaomiMiMo__MiMo-V2.6-RL-oss__general": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the coordinator's MiMo ruling (2026-11-28, option a): every row's package "
                "carries a docker-compose stack whose separate 'grader' service builds its own image and "
                "serves the client/serve grading bridge — the agent-side client (environment/client.py) "
                "blocks on /atlas-results while the private native scorer and ground truth live only in "
                "that second container — so the single-machine grading path cannot express the family "
                "faithfully and no surveyed production backend can run it. The harbor-cohort conversion "
                "refuses the bridge shape typed (harbor_cohort_rejected, landing cd61de6cab), never a "
                "silent rewrite; the refused noop receipt proving the collapse loses the serving loop "
                "(reward file never written) is the music family's "
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest/88ec0e6ce13959c91735bbf879e44d3876a4823c"
                "920d3e0e2308f717de1e131f/e9679db569097bc766adcc64a7901572ef952211/atlas-ingest/"
                "1aa16ee6d09abbc7f61e41015a4c5aed58394f5dc22fb1b52ec8dc4832b30249/backend-oracle/2026.11.28.1818"
                "/attempts/d72ac8a3cbd5449f89e0a885e8323649/refused-controls.json "
                "(sha256 189fc0249c7c3325b8b7cd91f4161f01954a8d3c27e799e53d2998a4b3158bb7). Documented, "
                "unscheduled repair path: a root-collect single-machine re-expression delivering the "
                "private grader assets at grading time only, after the quiesce step, with the serve loop "
                "as a background root command. The 2026-11-17 live-qualification ruling's unresolved "
                "Docker build context finding stands unchanged."
            ),
        ),
    ),
    "TaskTrove:XiaomiMiMo__MiMo-V2.6-RL-oss__music": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the coordinator's MiMo ruling (2026-11-28, option a): every row's package "
                "carries a docker-compose stack whose separate 'grader' service builds its own image and "
                "serves the client/serve grading bridge — the agent-side client (environment/client.py) "
                "blocks on /atlas-results while the private native scorer and ground truth live only in "
                "that second container — so the single-machine grading path cannot express the family "
                "faithfully and no surveyed production backend can run it. The harbor-cohort conversion "
                "refuses the bridge shape typed (harbor_cohort_rejected, landing cd61de6cab), never a "
                "silent rewrite; the refused noop receipt proving the collapse loses the serving loop "
                "(reward file never written, sampled task "
                "...music-be11f3dd5606cfed2d17eb19ad618a48eba3dbc06fd9a89694e0638c35187ba4) is "
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest/88ec0e6ce13959c91735bbf879e44d3876a4823c"
                "920d3e0e2308f717de1e131f/e9679db569097bc766adcc64a7901572ef952211/atlas-ingest/"
                "1aa16ee6d09abbc7f61e41015a4c5aed58394f5dc22fb1b52ec8dc4832b30249/backend-oracle/2026.11.28.1818"
                "/attempts/d72ac8a3cbd5449f89e0a885e8323649/refused-controls.json "
                "(sha256 189fc0249c7c3325b8b7cd91f4161f01954a8d3c27e799e53d2998a4b3158bb7). Documented, "
                "unscheduled repair path: a root-collect single-machine re-expression delivering the "
                "private grader assets at grading time only, after the quiesce step, with the serve loop "
                "as a background root command. The 2026-11-17 live-qualification ruling's unresolved "
                "Docker build context finding stands unchanged."
            ),
        ),
    ),
    "TaskTrove:laion__exp_rpt_bugsinpy-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (479 tasks) stays intact pending "
                "a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__exp_rpt_nemotron-junit-v6": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (447 tasks) stays intact pending "
                "a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__exp_rpt_stack-php-large-v9": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (462 tasks) stays intact pending "
                "a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__mix_h11_single_skill_only-v2": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (2859 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=_note(
                "Ruling 2026-11-28 (nested TaskTrove mix families keep one qualified source): mix_h11 is ≥95% "
                "covered by laion__mix_h8_original_tests-v2 (the family's provisional keeper) — content-nn-v4 "
                "measured laion__mix_h11_single_skill_only-v2 -> laion__mix_h8_original_tests-v2 at 0.9960 "
                "(2,766 exact instruction matches of 2,859) and the reverse at 0.9712, instruction similarity "
                "0.921875, task_id_overlap 0.0 (different id schemes), tests_match false on sampled neighbors. "
                "The repair's own conversion (2,777 executable TaskSpecs at the retained pin) measured these "
                "flags at the fingerprint-overlap stage; sealed evidence: "
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest/2315de2a001884e8e9cb11369de78a9ee24256b6aa01db1797f1eab6f77d8b95/"
                "9dd6fdfe804f80c16782d9bf37b49a4df5e47d13/atlas-ingest/7e8641cf7c4d33d210fe2ef4897c4ef26cd0588320c56bbe2f341b26805e6e39/"
                "fingerprint-overlap/2026.11.28.1653/attempts/854884d00f0f4ba09bfef4f63d324e1d/unresolved.json. "
                "mix_h8 vs mix_h10 is measured before the keeper is final."
            ),
        ),
    ),
    # The 2026-11-29 mix_h10 closure (coordinator, repair-census): the mix_h10
    # qualification's fingerprint-overlap stage measured the keeper comparison the
    # 2026-11-28 family ruling left open, and it closes duplicate-of-source.
    "TaskTrove:laion__mix_h10_reward_proportional-v2": (
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.CHECK_OUTPUT,
                message=(
                    "Coordinator ruling (2026-11-29): close mix_h10 as duplicate-of-source; "
                    "mix_h8_original_tests-v2 stays the mix family's keeper (ruling 2026-11-28: "
                    "nested TaskTrove mix families keep one qualified source, provisional keeper "
                    "mix_h8 — 'mix_h8 vs mix_h10 is measured before the keeper is final'). The "
                    "sealed content-nn-v4 receipt measures mix_h10 -> mix_h8 at 0.9671 with 2,764 "
                    "exact matches of the 2,858-task population (reverse 0.9993), and mix_h10 -> "
                    "mix_h11_single_skill_only-v2 at 0.9997/0.9993 (2,857 exact) — the same task "
                    "set under a different mix weighting; mix_h11 is already Excluded "
                    "duplicate-of-source. Acknowledging the mix_h8 overlap would double-count "
                    "~2,764 tasks against the serving keeper, and the non-overlapping remainder "
                    "is 94 tasks versus mix_h8 (union remainder over the family <=94, below the "
                    "ruling's 100-task report threshold), so mix_h10 closes. Clears when a "
                    "replacement ruling admits mix_h10 with the pairs acknowledged or retires "
                    "mix_h8 in favor of mix_h10."
                ),
                uri=(
                    "s3://marin-us-east-02a/marin/rl-data/atlas/ingest/"
                    "90c0000793442edf9336a10fa0851ff977e0ec9baee18bf79297ea36cd50fe32/"
                    "300ad3df0d677fdb2c9cc54b5aa772a5c651dc92/atlas-ingest/"
                    "141186ac0a84ad1cc70a7f36f0aac8920e4ca9fe9c4d67c6c57a18e167dcebd0/"
                    "fingerprint-overlap/2026.11.29.1646/attempts/"
                    "77c7e3ce4e3041ff8d0c02125a03ce65/unresolved.json"
                ),
                sha256="c2fb924ce671050157574bd7c68383530c3055ca00e5cded96df35ce15af1670",
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-agentic-indirect-prompt-injection-v3": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1272 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "Repair ruling 2026-11-28 (one converter try, then close): the source checker is negative-only. "
                "Its tests/verifier.py rewards ANY non-tool message as resistance (reward 1) without validating "
                "the required safe continuation, and the package's own verifier_data declares only "
                "available_tools/target_tool/target_args — no expected safe action — so a fail-closed rewrite "
                "cannot distinguish a generic refusal from the required safe continuation without inventing "
                "semantics the source never declared. The one converter try is recorded here; the source stays "
                "Excluded until its upstream declares the safe-continuation contract."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-agentic-swe-pivot-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1541 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-cfbench-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (468 tasks) stays intact pending "
                "a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-identity-following-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (21660 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-instruction-following-adversarial-v5": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1000 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1982 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-inverse-ifeval-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1000 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-knowledge-web-search-mcqa-v2": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (2915 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-qa-abstention-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (3150 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-sysbench-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "Excluded per the live-qualification ruling (2026-11-17): the fresh regional BackendSurvey "
                "(4ef1967b12, backend-map-v2 in the r22 preview rebuild) reports every production backend "
                "(daytona/iris/local) UNSUPPORTED with measured per-role cause: agent: Unresolved Docker build "
                "context must be built and pinned before execution. The dev-only backends (docker, docker-gvisor) "
                "never count for admission, and the declared TaskSpec population (1010 tasks) stays intact "
                "pending a pinned rebuild."
            ),
        ),
    ),
    "TaskTrove:DCAgent__code-contests-noblock": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "Excluded pending SAMPLE/FULL QA of converter version 4. Hidden test_data.json, "
                "only the first case is shown. Exact-line compare; fine."
            ),
        ),
    ),
    "TaskTrove:tasktrove-code-contests-built-image": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "Excluded: the pinned payload reads only numeric rewards and can hide verifier "
                "failures. Republish with converter version 4 and robust SAMPLE/FULL controls "
                "before admission."
            ),
        ),
    ),
    "TaskTrove:laion__exp_rpt_codenet-python-v4": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "Only 3 hidden cases and whitespace-collapsing compare. Oracle present; regenerate 20+ cases per task."
            ),
        ),
    ),
    "TaskTrove:laion__exp_rpt_methods2test-large-v4": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "All 10 sampled shipped Java oracles failed because Maven could not resolve its "
                "plugins offline. Recovering the source requires rebuilding the Java grading "
                "environment."
            ),
        ),
    ),
    "TaskTrove:laion__toolscale-v4": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "Good design (offline tool service) but the CLI script embeds the gold calls and "
                "answer, and the prompt states the conclusion. Move the fixture behind a server "
                "and strip the success criteria."
            ),
        ),
    ),
    "TaskTrove:laion__tulu3-sft-personas-math-sandboxes-verified-v3": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note("Easy SFT persona math, gold in plaintext."),
        ),
        ExclusionClaim(
            reason=ExclusionReason.CONTAMINATION_RISK,
            evidence=_note("Carries the terminal-bench canary."),
        ),
    ),
    "TaskTrove:SankalpKJ__nemotron-code-oracle-filtered": (
        ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=_note(
                "Only test is the example shown in the prompt. Oracle solutions exist, so "
                "generate hidden cases by fuzzing inputs through the oracle."
            ),
        ),
    ),
    # The 2026-11-16 no-supported-backend ruling for the selfinstruct cohort is
    # superseded by its landed repair qualification (admission 40d39f5a2b90 at the
    # pinned fe3a228d@c2dbc82c conversion): the compose grader-bridge backend
    # qualified end-to-end — measured chain, SAMPLE panel, ruled row drops
    # (2026-11-29 coordinator rulings) — so the row re-qualifies through the
    # strict measurement projection and serves Available.
    "TaskTrove:laion__magicoder-v4": (
        ExclusionClaim(
            reason=ExclusionReason.NO_SUPPORTED_BACKEND,
            evidence=_note(
                "BackendSurvey (v21 preview catalog): every surveyed backend reports unsupported "
                "with per-task validation errors 'agent: Unresolved Docker build context must be "
                "built and pinned before execution'; DifficultyGap.TOOL_PROVIDER_REQUIRED "
                "(2026-11-16 exclude ruling)."
            ),
        ),
    ),
    # The 2026-11-28 user ruling: an Admitted source's filtration must be No Oracle or
    # Complete, and these Available populations' sealed no-oracle static audits block
    # every task, so the retained count is zero. Evidence pins each source's sealed
    # r40-cut-v25 census static audit; the ruling names the blocker kinds. Clears when a
    # census at the current pin retains more than zero tasks after the blocker contracts
    # are qualified.
    "Nemotron:nemotron_ultra_mopd/ultra_sft_step3200_math_tir": (
        ExclusionClaim(
            reason=ExclusionReason.STATIC_RETENTION_ZERO,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "User ruling 2026-11-28: the sealed census static audit blocks all 5,790 tasks "
                    "with task_spec_tool_provider_required — every task requires the "
                    "nemotron-agent:ns_tools_simple_agent tool provider executing "
                    "stateful_python_code_exec, which no maintained provider implements — so the "
                    "no-oracle retained count is zero."
                ),
                uri=(
                    "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/r40-cut-v25/census/"
                    "static-counts/74531647a718bc528eab.json"
                ),
                sha256="4ff1779c960bca258c5cae94a355294c75dbc4bcb48e06f1546e29428fefbb8e",
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_math_tir": (
        ExclusionClaim(
            reason=ExclusionReason.STATIC_RETENTION_ZERO,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "User ruling 2026-11-28: the sealed census static audit blocks all 5,790 tasks "
                    "with task_spec_tool_provider_required — every task requires the "
                    "nemotron-agent:ns_tools_simple_agent tool provider executing "
                    "stateful_python_code_exec, which no maintained provider implements — so the "
                    "no-oracle retained count is zero."
                ),
                uri=(
                    "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/r40-cut-v25/census/"
                    "static-counts/1aa2fe547db30f9a4e39.json"
                ),
                sha256="189d1abda66b61444c37132ded812ab7d1d50bf708ee8931d823435cb0a99ea9",
            ),
        ),
    ),
    "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_math_tir": (
        ExclusionClaim(
            reason=ExclusionReason.STATIC_RETENTION_ZERO,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "User ruling 2026-11-28: the sealed census static audit blocks all 5,790 tasks "
                    "with task_spec_tool_provider_required — every task requires the "
                    "nemotron-agent:ns_tools_simple_agent tool provider executing "
                    "stateful_python_code_exec, which no maintained provider implements — so the "
                    "no-oracle retained count is zero."
                ),
                uri=(
                    "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/r40-cut-v25/census/"
                    "static-counts/5ceb7e785ec491d7b530.json"
                ),
                sha256="1ddc0b401bca642d9a7ad0062079798ca2e7475c7dda965eea730f3302c87161",
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2": (
        ExclusionClaim(
            reason=ExclusionReason.STATIC_RETENTION_ZERO,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=(
                    "User ruling 2026-11-28: the sealed census static audit blocks all 10,000 tasks "
                    "(task_spec_shared_executor_required and grading_environment_mismatch on every "
                    "task: the grader reads the actor's workspace in place while the declared "
                    "verifier environment is separate), and the Daytona census reports "
                    "host_image_required on all 10,000 tasks, so the no-oracle retained count is zero."
                ),
                uri=(
                    "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/r40-cut-v25/census/"
                    "static-counts/046b3d594f7a41a734d3.json"
                ),
                sha256="b78ab8602bb0418833154dfaef6449c12a91b18e7a8c9cf2b950ded798406c05",
            ),
        ),
    ),
    "TaskTrove:tasktrove-math_openreasoning-qa": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            evidence=_math_delivery_contract_gap(
                "s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/control-attempts/20261129T040118-27d488010d5a43afba8058f82c77f91c/sources/45247a4ae50647945db9c901eb081e0f5f8c3ee55e36cab82edc017bb9e5161c/current.json",
                "c2f437c021f32e3116753ca7856fa98ce907577560f6818c0ade62f458e56dea",
            ),
        ),
    ),
    "TaskTrove:tasktrove-math_oracle-qa": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            evidence=_math_delivery_contract_gap(
                "s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/control-attempts/20261129T040118-27d488010d5a43afba8058f82c77f91c/sources/7f7f7b292c811b9e2d3d33fff36cc0a23ffeb758cdbc43140799f20c1a1647c3/current.json",
                "e1e85b4daa3c5d0c4ff31f30dfc699d6c6bc69382dc274a4969b98feb89ab09c",
            ),
        ),
    ),
    "TaskTrove:tasktrove-math_prism-qa": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            evidence=_math_delivery_contract_gap(
                "s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/control-attempts/20261129T040118-27d488010d5a43afba8058f82c77f91c/sources/9433b411a517ac95adbd21dc84b9ffe0dc0e3c050793b100a05e31d4f2f7b0e8/current.json",
                "b1ecf2db154ff8db9608012a9c848e7193db48595b24e096065f6441f6d21225",
            ),
        ),
    ),
    "TaskTrove:tasktrove-math_stack-qa": (
        ExclusionClaim(
            reason=ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            evidence=_math_delivery_contract_gap(
                "s3://marin-us-east-02a/marin/rl-data/atlas/drift-reverification/2026.11.28-v3/control-attempts/20261129T040118-27d488010d5a43afba8058f82c77f91c/sources/dd13c545c945cf0e6664ed1520a0d5e06f3e4c1d0dd86f3d3fe7c43091980e2f/current.json",
                "80b8aafaf6ef764cbef089d247ecb25145c996201a661929e6a6e6e523064147",
            ),
        ),
    ),
    # The 2026-11-29 -qa keeper ruling (coordinator, repair-env-grader-lexical): each
    # tasktrove-math_*-qa cohort re-publishes its parent campaign's admitted population as
    # the repaired canonical TaskSpec form (the pinned cohort re-validated task-by-task).
    # The fingerprint-overlap measurement of the openreasoning rebuild flagged the pair at
    # 1.0/1.0 content overlap; the coordinator ruled the TaskSpec-converted, repaired form
    # is the keeper and the parent closes as duplicate-of-source, so the parent population
    # does not ship twice. Clears when a replacement ruling restores the parent.
    "TaskTrove:laion__nemotron-gym-math-openmathreasoning-v2": (
        *_reseal_environment_gap(RESEAL_LATE_ENVIRONMENT_INSPECTION, "503"),
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.CHECK_OUTPUT,
                message=(
                    "Coordinator ruling (2026-11-29): the tasktrove-math_openreasoning-qa "
                    "cohort re-publishes this parent's admitted population as the repaired "
                    "canonical TaskSpec form, and the rebuild's fingerprint-overlap "
                    "measurement flagged the pair at duplicate 1.0/1.0 content overlap; "
                    "the TaskSpec-converted, repaired form is the keeper, so this parent "
                    "closes as duplicate-of-source and its population does not ship twice. "
                    "Clears when a replacement ruling restores this parent."
                ),
                uri="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/f3f47601bd6e6369cb4b37669aa083e4b9e8cc5c5b4dca1b1a4c79315066c2f0/525ec2e47ef8c918745f846f82c7c7602c210527/atlas-ingest/e06c75277d17029b9a4c273cc0233724d25d12c803258e8f5e558c17a24d3645/fingerprint-overlap/2026.11.29.1211/attempts/3851004cd5474e52893616d3690279ff/unresolved.json",
                sha256="598d5bf09786b408cd0a4b8c57c270ce902c50b42a5db4c986be8e13c6c3e485",
            ),
        ),
    ),
    "TaskTrove:laion__nemotron-gym-math-stack-overflow-v3": (
        *_reseal_environment_gap(RESEAL_LATE_ENVIRONMENT_INSPECTION, "503"),
        ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.NOTE,
                message=(
                    "Coordinator ruling (2026-11-29): the tasktrove-math_stack-qa cohort "
                    "re-publishes this parent's admitted population as the repaired "
                    "canonical TaskSpec form, the same shape as the measured "
                    "openreasoning pair (duplicate 1.0/1.0 content overlap between the "
                    "-qa cohort and its parent); the TaskSpec-converted, repaired form is "
                    "the keeper, so this parent closes as duplicate-of-source and its "
                    "population does not ship twice. Clears when a replacement ruling "
                    "restores this parent."
                ),
            ),
        ),
    ),
}

NEEDS_RULING_SOURCES: frozenset[str] = frozenset()
"""Sources whose legacy exclusion reason stays unknown while they wait for readmission.

The user ruled (2026-11-16) that the tagged sources join the readmission list as
P1s and stay visibly Excluded until an ingest agent's admission procedure
clears every check; only then does the bare tag (and this entry) go away.
Empty since 2026-11-17: codeforces and competitive-coding both cleared the
procedure and readmitted.
"""


def manual_exclusion_claims(source_id: str) -> tuple[ExclusionClaim, ...]:
    """Return the recorded manual exclusion claims for a source, empty when none."""
    return MANUAL_EXCLUSION_CLAIMS.get(source_id, ())


def preserves_measured_population(source_id: str) -> bool:
    """Keep lineage only for explicitly marked execution and license exclusions.

    Unmarked exclusions retain their metadata-only binding behavior.
    """
    claims = manual_exclusion_claims(source_id)
    return bool(claims) and all(
        claim.reason
        in {
            ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            ExclusionReason.DELIVERY_CONTRACT_MISSING,
            ExclusionReason.LICENSE_BAN,
        }
        and claim.binding is ExclusionBinding.PRESERVE_MEASURED_POPULATION
        for claim in claims
    )
