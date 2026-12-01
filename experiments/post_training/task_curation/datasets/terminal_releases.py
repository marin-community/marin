# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Native terminal-environment releases admitted from their qualified execution pins.

Each entry pins the immutable revision a terminal-environment retention campaign qualified,
admitting the published canonical TaskSpec cohort through ``import_taskcompendium_prebuilt``
without lowering its tasks again. The declarations, pins and qualification notes are carried
from the audit branch, which owns their qualification.
"""

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_taskcompendium_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat


def _terminal_lego_release() -> RlDataSource[PrebuiltCohort]:
    """The qualified Terminal-Lego-15k native execution release over its private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="terminal-lego-root-delivery-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/terminal-lego-root-delivery-qualified-ruled-subset-20261129-v2",
        revision="e5055f98c1e5351a06621014da4106be8936322a",
        expected_rows=1215,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.LEGO_X,
            upstream_dataset="Terminal-Lego-15k",
            upstream_name="Terminal-Lego-15k",
            upstream_url="https://huggingface.co/datasets/Lego-X/Terminal-Lego-15k",
            build_path="Native task scripts and budgets with versioned root-delivery verifier transport",
            current_release=DatasetRelease(
                repo="open-athena/terminal-lego-root-delivery-qualified-ruled-subset-20261129-v2",
                revision="e5055f98c1e5351a06621014da4106be8936322a",
                url="https://huggingface.co/datasets/open-athena/terminal-lego-root-delivery-qualified-ruled-subset-20261129-v2/tree/e5055f98c1e5351a06621014da4106be8936322a",
            ),
            family="terminal",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=1215,
            notes="Qualification retained 1215/1241. Typed exclusions: {'negative_control_pending': 2, 'oracle_failed': 19, 'resource_calibration:infrastructure': 1, 'resource_calibration:verifier_timeout': 3, 'ruled_exclusion': 1}. Original source and prior retention evidence remain archived in the release receipt. Transport version 2026.11.22.root-delivery.1 preserves public prompts, archived source files and role budgets. Private verifier delivery and actor quiescence use the maintained root-delivery contract. Fresh DATA oracle and NoP filtration retains 1,216 of 1,241 tasks; all 25 typed exclusions remain archived. Legacy repaired, unprocessed and policy-gap tasks remain outside this population and uncounted. All ten SAMPLE issues and the unavailable observation remain recorded.",
        ),
    )

def _litecoder_release() -> RlDataSource[PrebuiltCohort]:
    """The qualified LiteCoder Terminal RL preview native execution release over its private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="litecoder-file-state-execution-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/litecoder-file-state-qualified-20261123-b-v1",
        revision="ac69555e731ec72b83104f8c208aa9b7c88e1bc2",
        expected_rows=25,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.LITE_CODER,
            upstream_dataset="LiteCoder-Terminal-RL-preview",
            upstream_name="LiteCoder Terminal RL preview",
            upstream_url="https://huggingface.co/datasets/Lite-Coder/LiteCoder-Terminal-RL-preview",
            build_path="Native file-state task controls with RootDeliveryContract quiescence",
            current_release=DatasetRelease(
                repo="open-athena/litecoder-file-state-qualified-20261123-b-v1",
                revision="ac69555e731ec72b83104f8c208aa9b7c88e1bc2",
                url="https://huggingface.co/datasets/open-athena/litecoder-file-state-qualified-20261123-b-v1/tree/ac69555e731ec72b83104f8c208aa9b7c88e1bc2",
            ),
            family="terminal",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=25,
            notes="Qualification retained 25/48. Typed exclusions: {'oracle_failed': 23}. Original source and prior retention evidence remain archived in the release receipt. Only the 48-task file-state execution scope is selected before filtration. Native prompts, archived task files and declared role budgets are preserved. RootDeliveryContract kills agent processes before verification; service-dependent rows are outside this population. Fresh original-oracle and physical NoP controls retain 25 tasks and record 23 oracle failures. The other 554 source rows remain held and uncounted, including service rows without a declared verifier-side restart command. All 25 final tasks received content review: GOOD with one recorded concern about an exact-match DSA reference. The finding remains visible; no task or grader repair is claimed.",
        ),
    )

def _terminalworld_release() -> RlDataSource[PrebuiltCohort]:
    """The qualified TerminalWorld full native execution release over its private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="terminalworld-seven-native-execution-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/terminalworld-terminalworld-a9818dbb-retained-20261124-b-final-tw-seven",
        revision="7a6cfbda8afd30a91a60c27e0a2877141b0c611d",
        expected_rows=2,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TERMINALWORLD,
            upstream_dataset="TerminalWorld",
            upstream_name="TerminalWorld full",
            upstream_url="https://huggingface.co/datasets/terminalworld/TerminalWorld/tree/364549435c0fc130eaf0ccfc047a8a698c72643c",
            build_path="Native Harbor files with root-delivery transport and current-pin oracle filtration",
            current_release=DatasetRelease(
                repo="open-athena/terminalworld-terminalworld-a9818dbb-retained-20261124-b-final-tw-seven",
                revision="7a6cfbda8afd30a91a60c27e0a2877141b0c611d",
                url="https://huggingface.co/datasets/open-athena/terminalworld-terminalworld-a9818dbb-retained-20261124-b-final-tw-seven/tree/7a6cfbda8afd30a91a60c27e0a2877141b0c611d",
            ),
            family="terminal",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=2,
            notes="Qualification retained 2/4. Typed exclusions: {'oracle_failed': 1, 'resource_calibration:infrastructure': 1}. Original source and prior retention evidence remain archived in the release receipt. TRAIN per user ruling2026-11-22; upstream split=test is source naming. This four-task native execution scope preserves original task files, oracle, grader, allocations and RootDeliveryContract quiescence. Canonical filtration retains2; one oracle failure and one infrastructure hold remain uncounted, alongside the other incomplete DATA and LOCAL20GiB rows. Seed-zero SAMPLE reviews both retained tasks: BAD with one issue and zero missing. The git-nomad invocation-order/purge concern remains recorded verbatim; BAD alone never rejects under task-curation.md499\u2013503/624. Ten nearest-source pairs are distinct. No source repair, budget increase or new oracle trial is claimed.",
        ),
    )

def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _terminal_lego_release(),
        _litecoder_release(),
        _terminalworld_release(),
    ]
