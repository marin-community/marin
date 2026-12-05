# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task catalog: training and evaluation dataset declarations, keyed by name."""

from dataclasses import replace
from functools import lru_cache
from logging import getLogger
from pathlib import Path

from finestore.rl.curation import OversightLevel, WithinSourceDedupEvidence
from finestore.rl.status_taxonomy import ExclusionReason

from experiments.post_training.task_curation.census_binding import bind_actor_census
from experiments.post_training.task_curation.content_identity import read_content_identity_receipts
from experiments.post_training.task_curation.conversion_admission import (
    bind_conversion_admission,
    conversion_admission_receipts,
)
from experiments.post_training.task_curation.datasets import (
    acecode_89k_admitted,
    backfill_releases,
    big_math_admitted,
    campaign_releases,
    citation_formatting_admitted,
    crosscode_python_repair,
    dolci_precise_if_admitted,
    edge_websearch_admitted,
    facet_terminal,
    freeform_formatting_admitted,
    hardmath_rhs_admitted,
    hierarchy_intake,
    inverse_ifeval_admitted,
    leetcode_dataset_admitted,
    native_releases,
    nemo_mcqa,
    nemo_structured,
    nemotron_ultra_renames_admitted,
    qa_abstention_admitted,
    repair_releases,
    s1_deepresearch_admitted,
    structeval_admitted,
    structure_closure,
    taskforge_artifact_completion,
    tasktrove_structured_native,
    terminus_pivot,
    thoughtcrime,
    workplace,
)
from experiments.post_training.task_curation.datasets.arc import arc
from experiments.post_training.task_curation.datasets.carried_admissions import carried_admissions
from experiments.post_training.task_curation.datasets.cascade import tasks as cascade
from experiments.post_training.task_curation.datasets.consumer_decisions import consumer_decisions
from experiments.post_training.task_curation.datasets.consumer_receipts import consumer_receipts
from experiments.post_training.task_curation.datasets.daytona_measurements import actor_census_receipts
from experiments.post_training.task_curation.datasets.derived_contract_measurements import derived_contract_receipts
from experiments.post_training.task_curation.datasets.endless import tasks as endless
from experiments.post_training.task_curation.datasets.evalchemy import code as eval_code
from experiments.post_training.task_curation.datasets.evalchemy import financebench as eval_financebench
from experiments.post_training.task_curation.datasets.evalchemy import harness as eval_harness
from experiments.post_training.task_curation.datasets.evalchemy import instructions as eval_instructions
from experiments.post_training.task_curation.datasets.evalchemy import jee as eval_jee
from experiments.post_training.task_curation.datasets.evalchemy import long_context as eval_long_context
from experiments.post_training.task_curation.datasets.evalchemy import math as eval_math
from experiments.post_training.task_curation.datasets.evalchemy import mmlu as eval_mmlu
from experiments.post_training.task_curation.datasets.evalchemy import nupa as eval_nupa
from experiments.post_training.task_curation.datasets.evalchemy import reasoning as eval_reasoning
from experiments.post_training.task_curation.datasets.evalchemy import simpleqa as eval_simpleqa
from experiments.post_training.task_curation.datasets.facet import tasks as facet
from experiments.post_training.task_curation.datasets.fineenvs import tasks as fineenvs
from experiments.post_training.task_curation.datasets.full_content_results import full_content_result_bindings
from experiments.post_training.task_curation.datasets.grading_measurements import grading_census_receipts
from experiments.post_training.task_curation.datasets.ifbench import tasks as ifbench
from experiments.post_training.task_curation.datasets.lean import goedel as goedel_lean
from experiments.post_training.task_curation.datasets.lean import numina as lean_numina
from experiments.post_training.task_curation.datasets.lean import proofs as lean_proofs
from experiments.post_training.task_curation.datasets.lexical_measurements import lexical_measurements
from experiments.post_training.task_curation.datasets.litecoder import tasks as litecoder
from experiments.post_training.task_curation.datasets.mcp_atlas_easy import tasks as mcp_atlas_easy
from experiments.post_training.task_curation.datasets.mimo import tasks as mimo
from experiments.post_training.task_curation.datasets.nemotron_ultra import components as nemotron_ultra
from experiments.post_training.task_curation.datasets.openresearcher import recipe as openresearcher
from experiments.post_training.task_curation.datasets.oracle_admitted_releases import oracle_admitted_release_receipts
from experiments.post_training.task_curation.datasets.oracle_releases import oracle_release_receipts
from experiments.post_training.task_curation.datasets.pdbthink import tasks as pdbthink
from experiments.post_training.task_curation.datasets.polaris import tasks as polaris
from experiments.post_training.task_curation.datasets.prime_intellect import swe as prime_swe
from experiments.post_training.task_curation.datasets.prime_intellect.multiswe import convert as prime_multiswe
from experiments.post_training.task_curation.datasets.pymethods2test import tasks as pymethods2test
from experiments.post_training.task_curation.datasets.reasoning_gym import tasks as reasoning_gym
from experiments.post_training.task_curation.datasets.repair_releases import bind_sealed_receipts
from experiments.post_training.task_curation.datasets.retained_releases import retained_release_receipts
from experiments.post_training.task_curation.datasets.sample_qc_results import sample_qc_receipts
from experiments.post_training.task_curation.datasets.skyrl import code as skyrl_code
from experiments.post_training.task_curation.datasets.skyrl import ifeval as skyrl_ifeval
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from experiments.post_training.task_curation.datasets.skyrl import mcq as skyrl_mcq
from experiments.post_training.task_curation.datasets.skyrl import preference as skyrl_preference
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import sources as swe_rebench_v2
from experiments.post_training.task_curation.datasets.tasktrove import calendar as tasktrove_calendar
from experiments.post_training.task_curation.datasets.tasktrove import code as tasktrove_code
from experiments.post_training.task_curation.datasets.tasktrove import identity_following as tasktrove_identity_repair
from experiments.post_training.task_curation.datasets.tasktrove import instruction_following as tasktrove_instructions
from experiments.post_training.task_curation.datasets.tasktrove import judged as tasktrove_judged
from experiments.post_training.task_curation.datasets.tasktrove import math as tasktrove_math
from experiments.post_training.task_curation.datasets.tasktrove import multichallenge as tasktrove_multichallenge
from experiments.post_training.task_curation.datasets.tasktrove import nl2bash as tasktrove_nl2bash
from experiments.post_training.task_curation.datasets.tasktrove import puzzles as tasktrove_puzzles
from experiments.post_training.task_curation.datasets.tasktrove import python_tests as tasktrove_python_tests
from experiments.post_training.task_curation.datasets.tasktrove import qa as tasktrove_qa
from experiments.post_training.task_curation.datasets.tasktrove import repositories as tasktrove_repositories
from experiments.post_training.task_curation.datasets.tasktrove import structured_outputs as tasktrove_structured_outputs
from experiments.post_training.task_curation.datasets.terminal_lego import tasks as terminal_lego
from experiments.post_training.task_curation.datasets.terminalworld import qualified as terminalworld
from experiments.post_training.task_curation.derived_contract_tags import bind_derived_contract_tags
from experiments.post_training.task_curation.exclusion_registry import (
    manual_exclusion_claims,
    preserves_measured_population,
)
from experiments.post_training.task_curation.grading_binding import bind_grading_census
from experiments.post_training.task_curation.ingest_registration import (
    registered_sources,
    repair_admission_source_ids,
)
from experiments.post_training.task_curation.lexical_binding import bind_lexical_measurement
from experiments.post_training.task_curation.lexical_policy import source_lexical_use
from experiments.post_training.task_curation.license_binding import (
    LICENSE_RECEIPT_INDEX,
    bind_license_lineage,
    bind_license_receipt,
    read_license_receipts,
)
from experiments.post_training.task_curation.oracle_admitted_release import (
    bind_oracle_admitted_release,
    bind_selected_source_content,
)
from experiments.post_training.task_curation.oracle_release import bind_oracle_filtered_release
from experiments.post_training.task_curation.oversight_binding import bind_derived_oversight
from experiments.post_training.task_curation.registry import read_registry_json
from experiments.post_training.task_curation.remediation_binding import (
    RetainedReleaseReceipt,
    bind_archived_retained_release,
    bind_retained_release,
    retained_lineage,
    retained_plan_identity,
)
from experiments.post_training.task_curation.retirement import retired_admission_source_ids
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.within_source_binding import bind_within_source_dedup, read_dedup_receipts

logger = getLogger(__name__)

CASCADE_RETAINED_SUBSETS = ("multi-domain-RL", "MOPD")

# Awaiting the intake measurements listed in docs/references/task-curation.md#pending-source-intake.
OUT_OF_REGION_PENDING_IDS = frozenset(
    {
        # Sealed populations and censuses exist only in the rno2a region; the release
        # census refuses out-of-region populations (ruling 2026-11-24: don't block
        # R40). They stage here for R41, re-measured in-region.
        "TaskTrove:laion__stackexchange-codereview-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-overflow-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-superuser-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-unix-sandboxes-verified-v2",
        "TaskTrove:laion__wizardlm-orca-v4",
    }
)

# Sources origin/main declares that the Atlas r39 cut does not carry under any ID
# (user request 2026-11-25, the main-source-sync landing). They enter through the
# standing pending mechanism only — staged for R41 intake at their main pins — never
# the served declarations. The KTO components are additionally license-banned: their
# pinned upstream trl-lib/kto-mix-14k declares no license (doubt-means-ban ruling,
# license registry 2026.11.25.a-main-sync, #11497), so they hold out of the served
# set and never enter intake; the ban lifts only off the registry with new primary
# evidence of a permissive grant.
MAIN_SYNC_STAGED_IDS = frozenset(
    {
        "Anthropic:hh_rlhf/harmless-base",
        "Anthropic:hh_rlhf/helpful-base",
        "Anthropic:hh_rlhf/helpful-online",
        "Anthropic:hh_rlhf/helpful-rejection-sampled",
        "TaskTrove:laion__glaive-code-assistant-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-tezos-sandboxes-verified-v2",
        "Nemotron:nemotron_ultra_mopd/hs3_en",
        "Nemotron:nemotron_ultra_mopd/hs3_multi",
        "Nemotron:nemotron_ultra_mopd/hs3_multiturn",
        "Nemotron:nemotron_ultra_mopd/makeshn_ultra_v3_ipi_train",
        "Nemotron:nemotron_ultra_mopd/safety_en",
        "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/SWE-Gym/SWE-Gym",
        "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/nebius/SWE-rebench-V2",
        "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/SWE-Gym/SWE-Gym",
        "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/nebius/SWE-rebench-V2",
        "project-numina:NuminaMath-LEAN",
    }
)

MAIN_SYNC_BANNED_IDS = frozenset(
    {
        "TRL:kto_mix/argilla/distilabel-capybara-dpo-7k-binarized",
        "TRL:kto_mix/argilla/distilabel-intel-orca-dpo-pairs",
        "TRL:kto_mix/argilla/ultrafeedback-binarized-preferences-cleaned",
    }
)

MAIN_SYNC_PENDING_IDS = MAIN_SYNC_STAGED_IDS | MAIN_SYNC_BANNED_IDS

# The 2026-11-24 freeze ruling: R40's source set was frozen at the cut — sources
# admitted or imported after it route to R41 through the standing mechanism.
# The FACET-Terminal and Endless imports unfroze for R41 (their blockers were fixed
# after the 5:10 PM EST ruling), but the R40 cut is frozen at the 334-source exact
# cover per that ruling — they hold here until the cut completes, then re-enter the
# served set for R41.
R41_PENDING_SOURCE_IDS = (
    OUT_OF_REGION_PENDING_IDS
    | MAIN_SYNC_PENDING_IDS
    | {
        "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
        "FWeindel:validated-tasks/endless",
        # The pinned population record measures one task more than the declared census
        # binding (13,969 vs 13,968) — the delta needs its owner's reconciliation, so it
        # holds here rather than refusing the release census.
        "TaskTrove:tasktrove-competitive-coding-rebuilt-v1",
        # The seven campaign-release rebuilds whose declared census bindings disagree
        # with every reachable population record by a census-generation delta
        # (ruling 2026-11-25: timebox expired, freeze to pending for R41).
        "TaskTrove:tasktrove-code-contests-built-image",
        "TaskTrove:tasktrove-nl2bash-rebuilt-v1",
        "TaskTrove:tasktrove-pymethods2test-large-rebuilt-v1",
        "TaskTrove:tasktrove-pymethods2test-rebuilt-v1",
        "TaskTrove:tasktrove-taco-built-image",
        "TaskTrove:tasktrove-unitsyn-python-large-rebuilt-v1",
        "TaskTrove:tasktrove-unitsyn-python-rebuilt-v1",
        # The five Nemotron lean/rdkit renames: ADMITTED 2026-11-26 (SAMPLE reviews
        # sealed GOOD, admission packets landed 0ee7a9b052 / 84af24317c / 57abfb47f2)
        # and released by the 2026-11-29 unfreeze ruling — see UNFROZEN_ADMITTED_IDS.
        # The eight ingest-B R41-routed admissions (instruction-hierarchy c42f355d09,
        # Dolci precise-if, InverseIFEval, the IF Free-Form + Citation pair,
        # QA-Abstention, Edge-Agent-WebSearch, S1-DeepResearch) also released by the
        # 2026-11-30 unfreeze ruling — see UNFROZEN_ADMITTED_IDS.
        # SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124 released 2026-11-29
        # through the receipt-binding admission (the six sealed receipts bound at the
        # census-measured cohort release; the ledger entry landed 21949ac50d).
    }
)

# The 2026-11-29 unfreeze rulings: these admitted sources left the R41 freeze —
# "admitted sources are served unless broken" — and serve from their qualification
# receipts. The three workplace/knowledge-mcqa/structured-outputs admissions
# completed after the 2026-11-24 freeze ruling; the five Nemotron lean/rdkit
# renames were admitted 2026-11-26 with their SAMPLE reviews sealed GOOD and the
# admission packets landed (0ee7a9b052 wave-1 packet; 84af24317c rlvr1-lean +
# rlvr2-lean; 57abfb47f2 rlvr2-rdkit). The v45 release stays pinned to its own
# freeze revision, so this re-enters them at the next served load. They also
# leave the pending-intake listing below.
UNFROZEN_ADMITTED_IDS = frozenset(
    {
        "Nvidia:Nemotron-RL-agent-workplace_assistant",
        "Nemotron:Nemotron-RL-knowledge-mcqa",
        "TaskTrove:laion__nemotron-gym-structured-outputs-v4",
        "Nemotron:nemotron_ultra_mopd/ultra_sft_step3200_lean",
        "Nemotron:nemotron_ultra_mopd/ultra_sft_step3200_rdkit",
        "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_lean",
        "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_lean",
        "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_rdkit",
        # The 2026-11-30 unfreeze ruling: the eight ingest-B R41-routed
        # admissions (retained receipts verified, all serve Available).
        "AllenAI:Dolci-Think-SFT-Clean-v2/precise-if",
        "Nvidia:Nemotron-RL-InverseIFEval-v1",
        "Nvidia:Nemotron-RL-Instruction-Following-Citation-Formatting-v1",
        "Nvidia:Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1",
        "Nvidia:Nemotron-RL-QA-Abstention-v1",
        "ScienceOne:S1-DeepResearch-15k",
        "Yatin:Edge-Agent-Reasoning-WebSearch-260K",
        "Nvidia:Nemotron-System-User-Instruction-Hierarchy-v1",
    }
)

# The 2026-11-29 pending-listing ruling: these admitted sources serve from their
# retained receipts (three Available; StructEval a final-empty Excluded) and were
# never in the R41 freeze — their staging entries leave the pending-intake
# listing below.
ADMITTED_LISTED_IDS = frozenset(
    {
        "SynthLabs:Big-Math-RL-Verified",
        "Tiger-lab:AceCode-89K",
        "Newfacade:LeetCodeDataset",
        "Tiger-lab:StructEval",
    }
)


# The 2026-11-30 exclusion-declaration ruling: the thirteen grader-missing intake
# rows the user's 2026-11-25 ruling excluded stay in the Atlas pinned and visible
# with their Reasons — atlas-repair starts from an Excluded row. Their claims-registry
# exclusions drive the served Excluded status; they leave the pending-intake listing.
EXCLUDED_VISIBLE_IDS = frozenset(
    {
        # The 2026-11-30 measurement-receipts-incomplete batch: the claims-carrying
        # rows serve Excluded with their Reasons and leave the pending-intake listing.
        "TaskTrove:tasktrove-e2egit-v2-rebuilt",
        "TaskTrove:tasktrove-curriculum-easy-rebuilt-v1",
        "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL",
        "Nemotron:Nemotron-Cascade-2-RL-data/SWE-RL",
        "marcusm117:ProofNet-Verified",
        "TaskTrove:laion__stackexchange-codereview-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-overflow-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-superuser-sandboxes-verified-v2",
        "TaskTrove:laion__stackexchange-unix-sandboxes-verified-v2",
        "TaskTrove:laion__wizardlm-orca-v4",
        "TaskTrove:tasktrove-competitive-coding-rebuilt-v1",
        "TaskTrove:tasktrove-nl2bash-rebuilt-v1",
        "TaskTrove:tasktrove-pymethods2test-rebuilt-v1",
        "TaskTrove:tasktrove-pymethods2test-large-rebuilt-v1",
        "TaskTrove:tasktrove-unitsyn-python-large-rebuilt-v1",
        "TaskTrove:tasktrove-taco-built-image",
        "GoedelLM:RL_dataset_V2/lean4_revision",
        "GoedelLM:RL_dataset_V2/lean4_completion",
        "TaskTrove:laion__nemotron-gym-identity-following-v4@repaired-20261123",
        "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
        "FWeindel:validated-tasks/endless",
        "FWeindel:validated-tasks/pymethods2test_v1",
        "Anthropic:hh_rlhf/harmless-base",
        "Anthropic:hh_rlhf/helpful-base",
        "Anthropic:hh_rlhf/helpful-online",
        "Anthropic:hh_rlhf/helpful-rejection-sampled",
        "Nemotron:nemotron_ultra_mopd/hs3_en",
        "Nemotron:nemotron_ultra_mopd/hs3_multi",
        "Nemotron:nemotron_ultra_mopd/hs3_multiturn",
        "Nemotron:nemotron_ultra_mopd/makeshn_ultra_v3_ipi_train",
        "Nemotron:nemotron_ultra_mopd/safety_en",
        "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/SWE-Gym/SWE-Gym",
        "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/nebius/SWE-rebench-V2",
        "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/SWE-Gym/SWE-Gym",
        "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/nebius/SWE-rebench-V2",
    }
)


@lru_cache(maxsize=1)
def pending_measurement_sources() -> tuple[RlDataSource, ...]:
    """The pending-intake declarations the Atlas measures before admission.

    Computed at first call, not at import: a pending source's module may read its
    pinned registry document, and importing ``sources`` must do no network I/O.
    """
    staged = (
        *taskforge_artifact_completion.sources(),
        *(
            source
            for source in bind_sealed_receipts(repair_releases.sources())
            if source.info.id == "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124"
        ),
        *(source for source in cascade.sources() if source.info.subset not in CASCADE_RETAINED_SUBSETS),
        *lean_proofs.sources(),
        *lean_numina.sources(),
        *(
            source
            for source in swe_rebench_v2.sources()
            if source.info.id != "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@repaired-20261119"
        ),
        # The repaired identity-following variant is measured and admission-gated at its
        # sealed intake pin; it stages here until its release adopts it (R41), so its
        # registry receipts bind without entering the served declarations.
        *tasktrove_identity_repair.repaired_sources(),
        *(source for source in tasktrove_judged.sources() if source.info.id in OUT_OF_REGION_PENDING_IDS),
        *facet_terminal.sources(),
        *endless.cohort_source(),
        *pymethods2test.sources(),
        # The unfrozen admitted sources (UNFROZEN_ADMITTED_IDS) serve from their
        # qualification receipts above, not as pending intake.
        *(source for source in workplace.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in nemo_mcqa.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in hierarchy_intake.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in dolci_precise_if_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in inverse_ifeval_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in qa_abstention_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in edge_websearch_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in s1_deepresearch_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in freeform_formatting_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in citation_formatting_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        # The four ADMITTED_LISTED_IDS rows serve from their retained receipts
        # above; they are not pending intake.
        *(source for source in big_math_admitted.sources() if source.info.id not in ADMITTED_LISTED_IDS),
        *(source for source in acecode_89k_admitted.sources() if source.info.id not in ADMITTED_LISTED_IDS),
        *(source for source in leetcode_dataset_admitted.sources() if source.info.id not in ADMITTED_LISTED_IDS),
        *(source for source in structeval_admitted.sources() if source.info.id not in ADMITTED_LISTED_IDS),
        *(
            source
            for source in campaign_releases.sources()
            if source.info.id == "TaskTrove:tasktrove-competitive-coding-rebuilt-v1"
        ),
        *(
            source
            for source in campaign_releases.sources()
            if source.info.id
            in {
                "TaskTrove:tasktrove-code-contests-built-image",
                "TaskTrove:tasktrove-nl2bash-rebuilt-v1",
                "TaskTrove:tasktrove-pymethods2test-large-rebuilt-v1",
                "TaskTrove:tasktrove-pymethods2test-rebuilt-v1",
                "TaskTrove:tasktrove-taco-built-image",
                "TaskTrove:tasktrove-unitsyn-python-large-rebuilt-v1",
                "TaskTrove:tasktrove-unitsyn-python-rebuilt-v1",
            }
        ),
        *(
            source
            for source in nemotron_ultra.sources()
            if source.info.id
            in {
                "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_lean",
                "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_lean",
                "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_rdkit",
            }
            and source.info.id not in UNFROZEN_ADMITTED_IDS
        ),
        # The admitted renames bind their qualification records and serve from
        # their retained receipts (UNFROZEN_ADMITTED_IDS); they are not pending intake.
        *(source for source in nemotron_ultra_renames_admitted.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        # The main-sync staged sources (2026-11-25): declared on origin/main, absent
        # from the Atlas r39 cut, staged for R41 intake at their main pins. The
        # license-banned KTO components never enter this listing.
        # The EXCLUDED_VISIBLE_IDS rows serve Excluded with their Reasons; they
        # are dispositioned, not intake.
        *(
            source
            for source in skyrl_preference.sources()
            if source.info.id in MAIN_SYNC_STAGED_IDS and source.info.id not in EXCLUDED_VISIBLE_IDS
        ),
        *(
            source
            for source in nemotron_ultra.sources()
            if source.info.id in MAIN_SYNC_STAGED_IDS and source.info.id not in EXCLUDED_VISIBLE_IDS
        ),
        *goedel_lean.sources(),
        *(source for source in tasktrove_structured_native.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *(source for source in tasktrove_judged.candidate_sources() if source.info.id in MAIN_SYNC_STAGED_IDS),
    )
    # A claims-carrying source is dispositioned (Excluded with its Reasons); it
    # leaves the pending-intake listing.
    return tuple(source for source in staged if not _dispositioned(source))


def _dispositioned(source: RlDataSource) -> bool:
    """Whether the source carries the measurement-receipts-incomplete disposition.

    Reason-scoped on purpose: other claims (an earlier no-supported-backend
    disposition, say) keep their own binding chains — only this batch's
    disposition skips the strict measurement bindings.
    """
    return any(
        claim.reason is ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE
        for claim in manual_exclusion_claims(source.info.id)
    )


def measured_pending_sources(selected: set[str]) -> dict[str, RlDataSource]:
    """Pending-intake sources whose retained cohort an explicit ``-retained`` selection runs.

    A pending source's verified retained release is its live population: selecting the
    cohort's ``<name>-retained`` invocation binds the same measured receipts the
    declaration audit's handed-on rows get, so the campaign's population and its
    decontamination receipt share one pin. Nothing is read unless a selection names a
    retained cohort.
    """
    cohort_selections = {name for name in selected if name.endswith("-retained")}
    if not cohort_selections:
        return {}
    cohort_names = {f"{source.name}-retained": source for source in pending_measurement_sources()}
    handed_on = [cohort_names[name] for name in cohort_selections if name in cohort_names]
    if not handed_on:
        return {}
    bound = bind_measured_receipts(handed_on)
    return {f"{source.name}-retained": bound_source for source, bound_source in zip(handed_on, bound, strict=True)}


def configured_sources() -> list[RlDataSource]:
    """Return source populations registered for Atlas evidence binding."""
    sources = [
        *litecoder.sources(),
        *terminalworld.sources(),
        *mcp_atlas_easy.sources(),
        *eval_code.sources(),
        *eval_harness.sources(),
        *eval_instructions.sources(),
        *eval_jee.sources(),
        *eval_math.sources(),
        *eval_reasoning.sources(),
        *eval_mmlu.sources(),
        *eval_financebench.sources(),
        *eval_simpleqa.sources(),
        *eval_long_context.sources(),
        *eval_nupa.sources(),
        *(source for source in skyrl_math.sources() if source.info.id != "pafitis:hardmath@rhs"),
        *hardmath_rhs_admitted.sources(),
        *skyrl_code.sources(),
        *skyrl_ifeval.sources(),
        *skyrl_mcq.sources(),
        *skyrl_preference.sources(),
        *tasktrove_code.sources(),
        *tasktrove_python_tests.sources(),
        *tasktrove_nl2bash.sources(),
        *tasktrove_structured_outputs.sources(),
        *tasktrove_structured_native.sources(),
        *tasktrove_repositories.sources(),
        *swe_rebench_v2.admitted_sources(),
        *tasktrove_math.sources(),
        *(source for source in tasktrove_judged.sources() if source.info.id not in OUT_OF_REGION_PENDING_IDS),
        *(source for source in tasktrove_judged.candidate_sources() if source.info.id in EXCLUDED_VISIBLE_IDS),
        *tasktrove_qa.sources(),
        *tasktrove_calendar.sources(),
        *tasktrove_instructions.sources(),
        *tasktrove_multichallenge.sources(),
        *tasktrove_puzzles.sources(),
        *arc.sources(),
        *reasoning_gym.sources(),
        # The five admitted renames serve from nemotron_ultra_renames_admitted below;
        # the component declarations here would duplicate them (UNFROZEN_ADMITTED_IDS).
        *(source for source in nemotron_ultra.sources() if source.info.id not in UNFROZEN_ADMITTED_IDS),
        *nemo_structured.sources(),
        *hierarchy_intake.sources(),
        *dolci_precise_if_admitted.sources(),
        *inverse_ifeval_admitted.sources(),
        *qa_abstention_admitted.sources(),
        *edge_websearch_admitted.sources(),
        *s1_deepresearch_admitted.sources(),
        *freeform_formatting_admitted.sources(),
        *citation_formatting_admitted.sources(),
        *big_math_admitted.sources(),
        *acecode_89k_admitted.sources(),
        *leetcode_dataset_admitted.sources(),
        *structeval_admitted.sources(),
        *nemotron_ultra_renames_admitted.sources(),
        *workplace.sources(),
        *nemo_mcqa.sources(),
        *(
            source
            for source in cascade.sources()
            if source.info.subset in CASCADE_RETAINED_SUBSETS or source.info.id in EXCLUDED_VISIBLE_IDS
        ),
        # The claims-carrying rows from the pending-only modules serve Excluded
        # with their Reasons (the exclusion-declaration ruling's generalization).
        *(source for source in lean_proofs.sources() if source.info.id in EXCLUDED_VISIBLE_IDS),
        *(source for source in pymethods2test.sources() if source.info.id in EXCLUDED_VISIBLE_IDS),
        *(source for source in tasktrove_identity_repair.repaired_sources() if source.info.id in EXCLUDED_VISIBLE_IDS),
        *(source for source in goedel_lean.sources() if source.info.id in EXCLUDED_VISIBLE_IDS),
        *ifbench.sources(),
        *openresearcher.sources(),
        *polaris.sources(),
        *pdbthink.sources(),
        *facet.sources(),
        *facet_terminal.sources(),
        *endless.cohort_source(),
        *fineenvs.sources(fineenvs.PUBLISHED_IMAGES),
        *mimo.sources(),
        *terminal_lego.sources(),
        *structure_closure.sources(),
        *thoughtcrime.sources(),
        *campaign_releases.sources(),
        *native_releases.sources(),
        *bind_sealed_receipts(repair_releases.sources()),
        *backfill_releases.sources(),
        *terminus_pivot.sources(),
        *prime_multiswe.sources(),
        *prime_swe.sources(),
    ]
    return [
        source
        for source in sources
        if source.info.id not in R41_PENDING_SOURCE_IDS or source.info.id in EXCLUDED_VISIBLE_IDS
    ]


def retained_binding(source: RlDataSource, receipt: RetainedReleaseReceipt) -> RlDataSource:
    """Bind the retained release, or keep the configured pin and record the drift.

    A receipt whose conversion pin no longer matches the configured declaration used to
    crash the whole population build; the audit reports the drift as a typed
    served-catalog gap instead (ruling 2026-11-19), so one drifted source cannot block
    every lane's landing. The configured declaration stays current and carries the note.
    """
    try:
        return bind_retained_release(source, receipt)
    except ValueError as error:
        RETAINED_BINDING_DRIFTS[source.info.id] = receipt.publication.plan.source_revision
        note = f"Retained release drift: {error}."
        return replace(source, info=replace(source.info, notes=f"{source.info.notes} {note}".strip()))


RETAINED_BINDING_DRIFTS: dict[str, str] = {}
"""The retained release receipts whose conversion pin no longer matches the configured
declaration, recorded by the population build for the declaration audit (ruling
2026-11-19): the audit routes each drifted source to a waivable served-catalog gap
instead of failing the run."""


def bind_measured_receipts(
    sources: list[RlDataSource], candidate_dedup: dict[str, WithinSourceDedupEvidence] | None = None
) -> list[RlDataSource]:
    """Bind each source's measurement receipts and retained release, in serving order.

    A claims-carrying source skips strict measurement bindings unless its
    measured runtime demotion explicitly preserves the sealed population. Its
    claims-registry exclusion is the status, and the measurement chain re-seals
    at its declared pin through atlas-repair (the measurement-receipts-incomplete
    ruling 2026-11-30).

    ``candidate_dedup`` carries the repair execution's own conversion dedup
    output: for THE SOURCE UNDER REPAIR it supersedes that source's stale
    registry receipt (the two-gate ruling 2026-11-30 — the served pin is the
    authority, and the landing registers the conversion's fresh receipt). Every
    other source keeps the strict registry binding; no general tolerance.
    """
    actor_receipts = actor_census_receipts()
    lexical_receipts = lexical_measurements()
    retained_receipts = retained_release_receipts()
    grading_receipts = grading_census_receipts()
    dedup_receipts = read_dedup_receipts(
        Path(__file__).with_name("datasets") / "within_source_dedup.json", load_json=read_registry_json
    )
    if candidate_dedup:
        dedup_receipts = {**dedup_receipts, **candidate_dedup}
    dispositioned = {
        source.info.id
        for source in sources
        if manual_exclusion_claims(source.info.id) and not preserves_measured_population(source.info.id)
    }
    measured = [source for source in sources if source.info.id not in dispositioned]
    measured = [bind_actor_census(source, actor_receipts.get(source.info.id)) for source in measured]
    measured = [
        bind_lexical_measurement(source, lexical_receipts.get(source.info.id), source_lexical_use(source))
        for source in measured
    ]
    measured = [bind_within_source_dedup(source, dedup_receipts[source.info.id]) for source in measured]
    measured = [
        retained_binding(source, retained_receipts[source.info.id]) if source.info.id in retained_receipts else source
        for source in measured
    ]
    # Retained selection changes the active pin and actor input for new measurements.
    measured = [
        bind_lexical_measurement(source, lexical_receipts.get(source.info.id), source_lexical_use(source))
        for source in measured
    ]
    measured = [
        bind_grading_census(source, grading_receipts[source.info.id]) if source.info.id in grading_receipts else source
        for source in measured
    ]
    by_id = {source.info.id: source for source in measured}
    return [by_id.get(source.info.id, source) for source in sources]


def sources_before_oracle_filtration(
    candidate_dedup: dict[str, dict] | None = None,
) -> dict[str, RlDataSource]:
    """Return configured populations before selecting oracle-filtered private pins."""
    archived = {
        source_id: receipt.archived_original
        for source_id, receipt in oracle_admitted_release_receipts().items()
        if receipt.archived_original is not None
    }
    sources = bind_measured_receipts(
        [source for source in configured_sources() if source.info.id not in archived],
        candidate_dedup={
            key: WithinSourceDedupEvidence.model_validate(row) for key, row in (candidate_dedup or {}).items()
        },
    )
    sources.extend(bind_archived_retained_release(binding) for binding in archived.values())
    identifiers = [source.info.id for source in sources]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate RL source identifiers")
    # The exclusion-declaration ruling: a claim-carrying row stays served even when
    # its admission check was retired - the claim makes it Excluded with Reasons, and
    # atlas-repair starts from a visible Excluded row.
    return {
        source.info.id: source
        for source in sources
        if source.info.id not in retired_admission_source_ids() or source.info.id in EXCLUDED_VISIBLE_IDS
    }


def all_sources(candidate_dedup: dict[str, dict] | None = None) -> dict[str, RlDataSource]:
    receipts = oracle_release_receipts()
    admitted = oracle_admitted_release_receipts()
    if receipts.keys() & admitted.keys():
        raise ValueError("A source cannot select both empty and admitted oracle releases")
    originals = sources_before_oracle_filtration(candidate_dedup=candidate_dedup)
    sources = dict(originals)
    # A registered repair admission supersedes the source's original-admission
    # receipt chains: the qualified retained binding is the live population, and a
    # ruled drop or re-pin legitimately moves the measured state away from the
    # pre-repair population the old receipt recorded. Bind while the receipt still
    # describes the source (some sample panels pin the oracle-bound release); fall
    # back to the unbound entry when it no longer does — qualified_source re-binds
    # the retained pin either way.
    superseded = repair_admission_source_ids()
    # Ordinary claims skip admission-evidence bindings. Explicit execution and
    # license exclusions preserve those bindings as population lineage. The
    # claims-registry exclusion is the status, and the evidence re-seals at its
    # declared pin through atlas-repair (the measurement-receipts-incomplete
    # ruling 2026-11-30).
    claim_carried = {
        source_id
        for source_id in sources
        if manual_exclusion_claims(source_id) and not preserves_measured_population(source_id)
    }
    for source_id, receipt in receipts.items():
        if source_id not in sources or source_id in claim_carried:
            continue  # the R40 freeze routes sources admitted after the cut to R41
        if source_id in superseded:
            try:
                sources[source_id] = bind_oracle_filtered_release(sources[source_id], receipt)
            except ValueError as error:
                logger.info("Superseding %s's empty-release receipt binding: %s", source_id, error)
            continue
        sources[source_id] = bind_oracle_filtered_release(sources[source_id], receipt)
    for source_id, receipt in admitted.items():
        if source_id not in sources or source_id in claim_carried:
            continue  # the R40 freeze routes sources admitted after the cut to R41
        if source_id in superseded:
            try:
                sources[source_id] = bind_oracle_admitted_release(sources[source_id], receipt)
            except ValueError as error:
                logger.info("Superseding %s's oracle-admission receipt binding: %s", source_id, error)
            continue
        sources[source_id] = bind_oracle_admitted_release(sources[source_id], receipt)
    sources = {source_id: crosscode_python_repair.bind_source(source) for source_id, source in sources.items()}
    # The oracle-flow conversion admissions (the 2026-11-26 base-pinned conversions):
    # a registered receipt re-binds its configured original declaration to the
    # conversion release as an executable TaskSpec population.
    for source_id, admission in conversion_admission_receipts().items():
        if source_id in sources:
            sources[source_id] = bind_conversion_admission(sources[source_id], admission)
    samples, full_content = sample_qc_receipts(), full_content_result_bindings()
    content_identities = read_content_identity_receipts()
    retained_records = dict(retained_release_receipts())
    for source_id, receipt in admitted.items():
        if receipt.archived_original is not None:
            retained_records[source_id] = receipt.archived_original.retained
    lineages = {
        source_id: retained_lineage(receipt) for source_id, receipt in retained_records.items() if source_id in sources
    }
    retention_plans = {
        source_id: retained_plan_identity(receipt)
        for source_id, receipt in retained_records.items()
        if source_id in sources
    }
    selected = {}
    for source_id, source in sources.items():
        if source_id in claim_carried:
            selected[source_id] = source
            continue
        try:
            selected[source_id] = bind_selected_source_content(
                originals[source_id],
                source,
                samples.get(source_id),
                full_content.get(source_id),
                retained_lineage=lineages.get(source_id),
                content_identity=content_identities.get(source_id),
                retention_plan=retention_plans.get(source_id),
            )
        except ValueError as error:
            # A registered repair admission supersedes the original-admission
            # content bindings: a ruled drop or re-pin legitimately moves the
            # measured state away from the pre-repair population the archived
            # panels recorded. Fall back to the chained source — qualified_source
            # re-binds the retained pin; every other source stays loud.
            if source_id not in superseded:
                raise
            logger.info("Superseding %s's selected-content bindings: %s", source_id, error)
            selected[source_id] = source
    license_receipts = read_license_receipts(LICENSE_RECEIPT_INDEX)
    # The typed license lineages from the reviewed ingest configs: a cohort's license
    # receipt is its tracked parent's reviewed receipt re-keyed to the cohort's
    # identity (the same licensed upstream; a license never changes after ingest).
    for source_id, parent_source_id in repair_releases.license_lineage():
        license_receipts = bind_license_lineage(license_receipts, source_id, parent_source_id)
    selected = {
        source_id: bind_license_receipt(source, license_receipts.get(source_id))
        for source_id, source in selected.items()
    }
    receipts = derived_contract_receipts()
    selected = {
        source_id: bind_derived_oversight(
            source,
            samples.get(source.info.id),
            full_content.get(source.info.id),
            lineages.get(source.info.id),
        )
        for source_id, source in selected.items()
    }
    selected = {
        source_id: bind_derived_contract_tags(source, receipts.get(source.info.id))
        for source_id, source in selected.items()
    }
    consumers = consumer_receipts()
    decisions = consumer_decisions()
    carries = carried_admissions()
    registered = {
        source_id: replace(
            source,
            info=replace(
                source.info,
                consumer_receipt=consumers.get(source_id),
                consumer_requirements=tuple(sorted(consumers[source_id].requirements)) if source_id in consumers else (),
                consumer_decision=decisions.get(source_id),
                carried_admission=carries.get(source_id),
            ),
        )
        for source_id, source in selected.items()
    }
    undeclared = sorted(source.info.id for source in registered.values() if source.info.task_format is None)
    if undeclared:
        raise ValueError(
            "Sources declare no task format; every source registration states exactly one TaskFormat value: "
            + ", ".join(undeclared)
        )
    ruled = registered_sources(registered)
    # The ingest registrations re-build their rows from serialized registry
    # state, so a carry bound on `selected` does not survive them: bind the
    # carry on the ruled rows themselves, then verify every ruled carry sits on
    # a tip-Available row.
    ruled = {
        source_id: (
            replace(source, info=replace(source.info, carried_admission=carries.get(source_id)))
            if source_id in carries
            else source
        )
        for source_id, source in ruled.items()
    }
    unruled = sorted(
        source_id
        for source_id in carries
        if (source := ruled.get(source_id)) is None
        or source.declaration.model_dump(mode="json")["status"] != "Available"
    )
    if unruled:
        raise ValueError("Carried admissions exist for rows that are not tip-Available: " + ", ".join(unruled))
    return ruled


def require_accepted_task_format(source: RlDataSource) -> None:
    """Reject a source whose registration states no task format.

    Every registration states exactly one shape; the conversion census verifies
    the declared shape against every row's detected shape.
    """
    if source.info.task_format is None:
        raise ValueError(
            f"Source {source.info.id} declares no task format; "
            "every source registration states exactly one TaskFormat value"
        )


def runnable_sources() -> dict[str, RlDataSource]:
    """Available sources with dataset-owned execution, keyed by invocation name.

    Sources whose evidence-derived oversight is QUICK stay out of the default
    selection: QUICK QC admits them to the Atlas but not to default training.
    Explicitly requested selections reach them through the driver's registered
    catalog, like Deprecated sources.
    """
    sources = [
        source
        for source in all_sources().values()
        if not source.admission_blockers
        and source.declaration.status == "Available"
        and (source.info.oversight is None or source.info.oversight.level is not OversightLevel.QUICK)
    ]
    for source in sources:
        require_accepted_task_format(source)
    names = [source.name for source in sources]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate RL pipeline names")
    return {source.name: source for source in sources}
