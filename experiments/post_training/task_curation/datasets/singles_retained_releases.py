# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-population retention releases admitted from their published pins.

Each entry pins the immutable retention release a qualification campaign published,
admitted through ``import_retained`` against its recorded tasks.parquet sha256 and
frozen row count. The declarations, pins and qualification notes are carried from
the audit branch, which owns their qualification.
"""

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.retained_release import RetainedCohort, import_retained
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)


def _dolci_precise_if_release() -> RlDataSource[RetainedCohort]:
    """The Dolci-Think-SFT-Clean-v2 retention release over its published pin."""
    config = RetainedCohort(
        name="dolci-precise-if-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/allenai-dolci-think-sft-clean-v2-precise-if-37ed6d9f-retained-20261125-b-dolci-v1",
            revision="3705ff47972eef44df33e4c160e7329b72af6021",
            url="https://huggingface.co/datasets/open-athena/allenai-dolci-think-sft-clean-v2-precise-if-37ed6d9f-retained-20261125-b-dolci-v1/tree/3705ff47972eef44df33e4c160e7329b72af6021",
        ),
        original_dataset=SourceReference(
            "allenai/Dolci-Think-SFT-Clean-v2",
            "b83abf4073b66569ba788ba25f4a092f9ad2a116",
            "https://huggingface.co/datasets/allenai/Dolci-Think-SFT-Clean-v2/tree/b83abf4073b66569ba788ba25f4a092f9ad2a116",
        ),
        expected_rows=132151,
        tasks_parquet_sha256="2d2c7ca4f39e060381dfd5f7b6552d123eaa2a8a52a8df6c38991975abadfbcb",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/dolci-precise-if/2026.11.25.1/retained-publication-sample-inputs-v1/retention-publication/37ed6d9f3f256779930c/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.ALLENAI,
            upstream_dataset="Dolci-Think-SFT-Clean-v2",
            upstream_name="Dolci-Think-SFT-Clean-v2",
            upstream_url="https://huggingface.co/datasets/allenai/Dolci-Think-SFT-Clean-v2/tree/b83abf4073b66569ba788ba25f4a092f9ad2a116",
            build_path="dolci-precise-if-prompt-judge-v1",
            subset="precise-if",
            current_release=DatasetRelease(
                repo="open-athena/allenai-dolci-think-sft-clean-v2-precise-if-37ed6d9f-retained-20261125-b-dolci-v1",
                revision="3705ff47972eef44df33e4c160e7329b72af6021",
                url="https://huggingface.co/datasets/open-athena/allenai-dolci-think-sft-clean-v2-precise-if-37ed6d9f-retained-20261125-b-dolci-v1/tree/3705ff47972eef44df33e4c160e7329b72af6021",
            ),
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=132151,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/dolci-precise-if/2026.11.25.1/retained-publication-sample-inputs-v1/retention-publication/37ed6d9f3f256779930c/result.json. TRAIN Precise IF subset only. New declared prompt-only MEDIUM checklist judge (MiniMax-M3); the SFT export has no original scorer, native oracle or executable constraint metadata. Generated SFT assistant answers remain private provenance, never judge gold. Source user prompts and all retained TaskSpec/runtime bytes are preserved. Standard lexical retention removed eight of 132,159 input rows; no within-source duplicates. Canonical static retention covers all 132,151 current-pin tasks under the no-oracle policy, with executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 99/100, found 14 issues and one unavailable; Result some_issues. Contradictory prompts, ambiguous counting/format requirements and all individual findings remain verbatim in the SAMPLE receipt. The content survey classifies all ten measured neighbors distinct. The nearest IFBench pair has directional near-neighbor rates 0.415039%/0.952148% and exact fractions 0.031782%/0.038802%; these remain measured reuse evidence. Quality never vetoes admission. The canonical consumer-runtime check at b9373278 is advisory: bespoke failures 0/132151; global schema rejections 132151/132151, paths {'integrity_contract': 132151, 'grader.verifyit': 132151}. This records loader and launch binding, not a live MiniMax API response or executable-grader qualification. Explicit source model and judge settings remain unchanged. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/dolci-precise-if/2026.11.25.1/final-pin-sample-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/dolci-precise-if/2026.11.25.1/admission-evidence-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/dolci-precise-if/2026.11.25.1/consumer-binding-v1/result.json.",
        ),
    )

def _mimo_release() -> RlDataSource[RetainedCohort]:
    """The MiMo code tasks retention release over its published pin."""
    config = RetainedCohort(
        name="fweindel-mimo-v1-prepared-images",
        version="2026.11.22.native-prepared-images.1",
        release=DatasetRelease(
            repo="open-athena/fweindel-validated-tasks-mimo-v1-local-images-20261122-b-v1",
            revision="9efbd74114d232e5d3607af847c75418a1a798d8",
            url="https://huggingface.co/datasets/open-athena/fweindel-validated-tasks-mimo-v1-local-images-20261122-b-v1/tree/9efbd74114d232e5d3607af847c75418a1a798d8",
        ),
        original_dataset=SourceReference(
            "FWeindel/validated-tasks",
            "317659ac88c8b706d318020c5fc3813a931fb6ec",
            "https://huggingface.co/datasets/FWeindel/validated-tasks/tree/317659ac88c8b706d318020c5fc3813a931fb6ec/mimo_v1",
        ),
        expected_rows=2509,
        tasks_parquet_sha256="066696fadb0ae245f0d8a25916976f1fb13a20a97d6d0b63a94641b1b2f0afdd",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/fweindel-mimo-v1/2026.11.20.1/prepared-image-final-pin-v1/identity-proof.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FWEINDEL,
            upstream_dataset="validated-tasks",
            upstream_name="MiMo code tasks",
            upstream_url="https://huggingface.co/datasets/FWeindel/validated-tasks/tree/317659ac88c8b706d318020c5fc3813a931fb6ec/mimo_v1",
            build_path="Native Harbor files with unchanged budgets;DATA declarative builds,typed LOCAL route for8native16GiB tasks",
            subset="mimo_v1",
            current_release=DatasetRelease(
                repo="open-athena/fweindel-validated-tasks-mimo-v1-local-images-20261122-b-v1",
                revision="9efbd74114d232e5d3607af847c75418a1a798d8",
                url="https://huggingface.co/datasets/open-athena/fweindel-validated-tasks-mimo-v1-local-images-20261122-b-v1/tree/9efbd74114d232e5d3607af847c75418a1a798d8",
            ),
            family="terminal",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=2509,
            notes="Approved no-oracle static retention;executability unmeasured. Eightalready-LOCAL tasks embed exact digest-pinned prepared-image sidecars for cold replay;2501TaskSpecs byte-identical. All original native files,prompts and budgets unchanged. Diagnostic controls are precursor evidence,not new-pin qualification. Source disk remains undeclared. Public-text identity to frozen285 proven independently.",
        ),
    )

def _openresearcher_release() -> RlDataSource[RetainedCohort]:
    """The OpenResearcher TRAIN retention release over its published pin."""
    config = RetainedCohort(
        name="openresearcher-train-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1",
            revision="8d5a48bf4994f861c903cc90f34e1530c25ea052",
            url="https://huggingface.co/datasets/open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1/tree/8d5a48bf4994f861c903cc90f34e1530c25ea052",
        ),
        original_dataset=SourceReference(
            "OpenResearcher/OpenResearcher-Dataset",
            "1edca18c5d7c9c105762da4f3c5c2b83855b3c6e",
            "https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset/tree/1edca18c5d7c9c105762da4f3c5c2b83855b3c6e",
        ),
        expected_rows=283,
        tasks_parquet_sha256="695f81b5e1415d15eafe2984c45736013a2ced58d44d0e1bf0e02e5aae313200",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/consumer/20261121/openresearcher-bootstrap-v2/publications/8d7d09e17e8f7692ed07/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENRESEARCHER,
            upstream_dataset="OpenResearcher-Dataset",
            upstream_name="OpenResearcher TRAIN",
            upstream_url="https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset/tree/1edca18c5d7c9c105762da4f3c5c2b83855b3c6e",
            build_path="Grounded offline research intake",
            current_release=DatasetRelease(
                repo="open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1",
                revision="8d5a48bf4994f861c903cc90f34e1530c25ea052",
                url="https://huggingface.co/datasets/open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1/tree/8d5a48bf4994f861c903cc90f34e1530c25ea052",
            ),
            family="offline-search",
            tags=("license:mit", "corpus-license:odc-by",),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=283,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/consumer/20261121/openresearcher-bootstrap-v2/publications/8d7d09e17e8f7692ed07/result.json. ",
        ),
    )

def _s1_deepresearch_release() -> RlDataSource[RetainedCohort]:
    """The S1-DeepResearch-15k retention release over its published pin."""
    config = RetainedCohort(
        name="s1-deepresearch-research-judge-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/scienceone-s1-deepresearch-15k-1d9a44f7-retained-20261126-b-s1-v1",
            revision="93e8e029301fbfc3fb70ba47b6405d66e9c9e613",
            url="https://huggingface.co/datasets/open-athena/scienceone-s1-deepresearch-15k-1d9a44f7-retained-20261126-b-s1-v1/tree/93e8e029301fbfc3fb70ba47b6405d66e9c9e613",
        ),
        original_dataset=SourceReference(
            "ScienceOne-AI/S1-DeepResearch-15k",
            "1e9685c7c7277514a7eac1ba286a5b941cfca312",
            "https://huggingface.co/datasets/ScienceOne-AI/S1-DeepResearch-15k/tree/1e9685c7c7277514a7eac1ba286a5b941cfca312",
        ),
        expected_rows=14999,
        tasks_parquet_sha256="79e5a5eb36db6543ffd5de63bbe298ab46de2b18b655bef5b0ea36c943d74861",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/1d9a44f71d5945db15f3/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SCIENCE_ONE,
            upstream_dataset="S1-DeepResearch-15k",
            upstream_name="S1-DeepResearch-15k",
            upstream_url="https://huggingface.co/datasets/ScienceOne-AI/S1-DeepResearch-15k/tree/1e9685c7c7277514a7eac1ba286a5b941cfca312",
            build_path="s1-deepresearch-research-judge-v1",
            current_release=DatasetRelease(
                repo="open-athena/scienceone-s1-deepresearch-15k-1d9a44f7-retained-20261126-b-s1-v1",
                revision="93e8e029301fbfc3fb70ba47b6405d66e9c9e613",
                url="https://huggingface.co/datasets/open-athena/scienceone-s1-deepresearch-15k-1d9a44f7-retained-20261126-b-s1-v1/tree/93e8e029301fbfc3fb70ba47b6405d66e9c9e613",
            ),
            family="deep-research",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=14999,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/1d9a44f71d5945db15f3/result.json. TRAIN deep-research tasks under two declared judge families: closed-ended multi-hop rows are graded by a MEDIUM reference judge against the dataset-authored meta.answer (the card calls it a reference answer required for verifiable tasks; the sealed provenance receipt records the answer string only in the final assistant turn for 14/1,192 answered sample rows, nowhere in the trajectory for 586, and a different final-turn stated answer for 234), and every open-ended exploration row by the same MEDIUM prompt-only research-quality checklist. The task context carries the source's own system instruction and first user message verbatim; generated assistant and tool trajectory turns stay private provenance and never serve as judge gold. Bilingual en/zh kept as shipped. Standard lexical retention removed zero of the 15,000 converted input rows (one typed fail-closed contract rejection, incomplete_s1_native_contract); no within-source duplicates; 14,999 retained. Canonical static retention covers all 14,999 current-pin tasks under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 99/100, found 7 issues and one unavailable; Result some_issues per the recorded receipt; findings remain verbatim. The content survey measured ten neighbors, all DISTINCT. Quality never vetoes admission. The canonical consumer-runtime check at b9373278 is advisory: bespoke failures 0/14999; global schema rejections advisory per the standing policy. This records loader and launch binding, not live judge responses or executable-grader qualification. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/final-pin-sample-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/admission-evidence-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/consumer-binding-v1/result.json.",
        ),
    )

def _big_math_release() -> RlDataSource[RetainedCohort]:
    """The Big-Math-RL-Verified retention release over its published pin."""
    config = RetainedCohort(
        name="big-math-reference-judge-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/synthlabs-big-math-rl-verified-e85c52ce-retained-20261127-b-big-math-v1",
            revision="74e24a22f5a5458ceace7915e4a511ee3996a79f",
            url="https://huggingface.co/datasets/open-athena/synthlabs-big-math-rl-verified-e85c52ce-retained-20261127-b-big-math-v1/tree/74e24a22f5a5458ceace7915e4a511ee3996a79f",
        ),
        original_dataset=SourceReference(
            "SynthLabsAI/Big-Math-RL-Verified",
            "c75d2f117cddfecb6bd08756e61e508e59732b21",
            "https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified/tree/c75d2f117cddfecb6bd08756e61e508e59732b21",
        ),
        expected_rows=239611,
        tasks_parquet_sha256="c13d0c2a8599a1a92bd7ce4df69a1d17d0a0285d8a08f9388bba6bd6db80e114",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/big-math/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/e85c52ceae00d6f0ec8f/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SYNTHLABS,
            upstream_dataset="Big-Math-RL-Verified",
            upstream_name="Big-Math-RL-Verified",
            upstream_url="https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified/tree/c75d2f117cddfecb6bd08756e61e508e59732b21",
            build_path="big-math-reference-judge-v1",
            current_release=DatasetRelease(
                repo="open-athena/synthlabs-big-math-rl-verified-e85c52ce-retained-20261127-b-big-math-v1",
                revision="74e24a22f5a5458ceace7915e4a511ee3996a79f",
                url="https://huggingface.co/datasets/open-athena/synthlabs-big-math-rl-verified-e85c52ce-retained-20261127-b-big-math-v1/tree/74e24a22f5a5458ceace7915e4a511ee3996a79f",
            ),
            family="math",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=239611,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/big-math/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/e85c52ceae00d6f0ec8f/result.json. TRAIN math tasks under one declared judge family: the context is the verbatim verified problem as the sole user message, and the dataset's closed-form answer is the MEDIUM reference judge's gold (the S1 closed-ended precedent). The llama8b_solve_rate difficulty column stays in task labels, never in the policy context. Standard lexical retention removed 3,328 of the 242,939 converted input rows (contamination against the standing eval basis); the conversion's typed fail-closed rejections removed 19 (incomplete_big_math_contract) and within-source dedup removed 8,164 duplicates; 239,611 retained. Canonical static retention covers all 239,611 current-pin tasks under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 100/100, found 8 issues and zero unavailable; Result good; findings remain verbatim. The content survey measured ten neighbors and the recorded disposition acknowledges the three flagged math-source pairs (deepscaler, numina_math, POLARIS-53K - shared upstream and overlapping populations; 15/41 inspected pairs share identical public problem texts); retain both, no double-counting. Quality never vetoes admission. The canonical consumer-runtime receipt binds the substituted runtime f26f6059d043191a89cf76ecdba41090d8ddff4d per the coordinator ruling (the declared MiniMax-M3 judge served as GLM-5.3-Flash, reasoning_effort low): bespoke failures 0/239611; global schema rejections advisory per the standing policy. This records loader and launch binding, not live judge responses or executable-grader qualification. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/big-math/2026.11.26.1/final-pin-sample-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/big-math/2026.11.26.1/admission-evidence-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/big-math/2026.11.27.1/consumer-binding-v1/result.json.",
        ),
    )

def _edge_agent_reasoning_release() -> RlDataSource[RetainedCohort]:
    """The Edge-Agent-Reasoning-WebSearch-260K retention release over its published pin."""
    config = RetainedCohort(
        name="edge-websearch-preparation-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/yatin-edge-agent-reasoning-websearch-260k-22100917-retained-20261126-b-edge-v1",
            revision="35e3503813686e787b5e45db9647cb10222fa32c",
            url="https://huggingface.co/datasets/open-athena/yatin-edge-agent-reasoning-websearch-260k-22100917-retained-20261126-b-edge-v1/tree/35e3503813686e787b5e45db9647cb10222fa32c",
        ),
        original_dataset=SourceReference(
            "yatin-superintelligence/Edge-Agent-Reasoning-WebSearch-260K",
            "7e8e455fff52e6d21dce4ce4a5a1bddd13031e1a",
            "https://huggingface.co/datasets/yatin-superintelligence/Edge-Agent-Reasoning-WebSearch-260K/tree/7e8e455fff52e6d21dce4ce4a5a1bddd13031e1a",
        ),
        expected_rows=260293,
        tasks_parquet_sha256="ce5211140f2a5a51f4bb9c749b62856526f7c651e744ce31f6de396f175e31cd",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/edge-websearch/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/22100917203f2a036bbe/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.YATIN,
            upstream_dataset="Edge-Agent-Reasoning-WebSearch-260K",
            upstream_name="Edge-Agent-Reasoning-WebSearch-260K",
            upstream_url="https://huggingface.co/datasets/yatin-superintelligence/Edge-Agent-Reasoning-WebSearch-260K/tree/7e8e455fff52e6d21dce4ce4a5a1bddd13031e1a",
            build_path="edge-websearch-preparation-judge-v1",
            current_release=DatasetRelease(
                repo="open-athena/yatin-edge-agent-reasoning-websearch-260k-22100917-retained-20261126-b-edge-v1",
                revision="35e3503813686e787b5e45db9647cb10222fa32c",
                url="https://huggingface.co/datasets/open-athena/yatin-edge-agent-reasoning-websearch-260k-22100917-retained-20261126-b-edge-v1/tree/35e3503813686e787b5e45db9647cb10222fa32c",
            ),
            family="preparation-planning",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=260293,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/edge-websearch/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/22100917203f2a036bbe/result.json. TRAIN preparation-planning tasks converted from the pinned Edge WebSearch card: the raw user_prompt and role/industry/OS values are unchanged, and each task records the source-card-derived preparation-planning system contract as an explicit NormalizationChange. The added contract and new MEDIUM checklist judge are declared, not represented as a native grader or old-byte lineage; the generator checkpoint identity is undeclared by the source. Generated agent_reasoning stays private provenance, never judge gold or oracle, and no live search tool, environment, agent budget or native oracle is invented. Standard lexical retention removed zero of 260,293 input rows; no within-source duplicates. Canonical static retention covers all 260,293 current-pin tasks under the no-oracle policy, with executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 100/100 with zero issues, zero unavailable and zero uncertain; Result good. The content survey measured ten neighbors, all DISTINCT. Quality never vetoes admission. The canonical consumer-runtime check at b9373278 is advisory: bespoke failures 0/260293; global schema rejections 260293/260293, paths {'integrity_contract': 260293, 'grader.verifyit': 260293}. This records loader and launch binding, not a live judge response or executable-grader qualification. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/edge-websearch/2026.11.26.1/final-pin-sample-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/edge-websearch/2026.11.26.1/admission-evidence-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/edge-websearch/2026.11.26.1/consumer-binding-v1/result.json.",
        ),
    )

def sources() -> list[RlDataSource[RetainedCohort]]:
    return [
        _dolci_precise_if_release(),
        _mimo_release(),
        _openresearcher_release(),
        _s1_deepresearch_release(),
        _big_math_release(),
        _edge_agent_reasoning_release(),
    ]
