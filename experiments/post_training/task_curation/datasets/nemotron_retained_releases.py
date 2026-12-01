# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron instruction-following retention releases admitted from their published pins.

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


def _structured_outputs_release() -> RlDataSource[RetainedCohort]:
    """The NeMo structured outputs retention release over its published pin."""
    config = RetainedCohort(
        name="nemo-structured-native-train-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nemotron-nemotron-rl-instruction-following-structured-o-6abcd1f2-retained-20261124-b-final-nemo",
            revision="be4cd53e7d59041e5a401b03a0fe4018ca401c29",
            url="https://huggingface.co/datasets/open-athena/nemotron-nemotron-rl-instruction-following-structured-o-6abcd1f2-retained-20261124-b-final-nemo/tree/be4cd53e7d59041e5a401b03a0fe4018ca401c29",
        ),
        original_dataset=SourceReference(
            "open-athena/nemo-structured-outputs-train-20261124-b-v1",
            "5ded632a368b9a7665f08f94348f46346789e7d7",
            "https://huggingface.co/datasets/open-athena/nemo-structured-outputs-train-20261124-b-v1/tree/5ded632a368b9a7665f08f94348f46346789e7d7",
        ),
        expected_rows=9213,
        tasks_parquet_sha256="300120b1f815d32c2cd1f8a4634936874711e5b914aecaf2083ec17577a3275f",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1/structured-release-sample-v1/retention-publication/6abcd1f2134e7ef00f0d/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NEMOTRON,
            upstream_dataset="Nemotron-RL-instruction_following-structured_outputs",
            upstream_name="NeMo structured outputs",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-instruction_following-structured_outputs/tree/4ed3d0e404c03dd47453217ce498c3511aa90a44",
            build_path="Pinned NeMo native structured-output verifier with unchanged private schema",
            current_release=DatasetRelease(
                repo="open-athena/nemotron-nemotron-rl-instruction-following-structured-o-6abcd1f2-retained-20261124-b-final-nemo",
                revision="be4cd53e7d59041e5a401b03a0fe4018ca401c29",
                url="https://huggingface.co/datasets/open-athena/nemotron-nemotron-rl-instruction-following-structured-o-6abcd1f2-retained-20261124-b-final-nemo/tree/be4cd53e7d59041e5a401b03a0fe4018ca401c29",
            ),
            family="instruction_following",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=9213,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1/structured-release-sample-v1/retention-publication/6abcd1f2134e7ef00f0d/result.json. The native TRAIN9437 population converts9213 TaskSpecs and records224 native schema failures outside selection; validation512 is archived and not selected. Original prompts/private schema/source native verifier are unchanged. No per-task original answer exists; no generated oracle or empty liveness is required under the maintained no-oracle static-retention policy. Final-pin static retention preserves all9213. SAMPLE99reviewed/100attempted,12issues/1unavailable (within5% tolerance); every quality finding stays recorded. Six measured cross-source partial overlaps are below95% containment in both directions and stay directional advisory notes; no display fold or source task removal. Actor has no environment; separate native script grader declares its pinned build context; snapshot-census grader unresolved-build notes are retained, not relabelled as live execution support.",
        ),
    )

def _citation_formatting_release() -> RlDataSource[RetainedCohort]:
    """The Nemotron-RL-Instruction-Following-Citation-Formatting-v1 retention release over its published pin."""
    config = RetainedCohort(
        name="nemotron-standalone-citation-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nvidia-nemotron-rl-instruction-following-citation-forma-c6f315f5-retained-20261126-b",
            revision="2a2ca94144066f5b4e77707d2854f584c74b463e",
            url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-instruction-following-citation-forma-c6f315f5-retained-20261126-b/tree/2a2ca94144066f5b4e77707d2854f584c74b463e",
        ),
        original_dataset=SourceReference(
            "nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1",
            "06ef53e2f2ddbac6b7c45dba9f522e3ce3b02584",
            "https://huggingface.co/datasets/nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1/tree/06ef53e2f2ddbac6b7c45dba9f522e3ce3b02584",
        ),
        expected_rows=9525,
        tasks_parquet_sha256="c95c366f05e3b3cefd0572fef1fe51692dd7485c0e71178abfd7a757bf02c7cf",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/retained-publication-sample-inputs-v2/citation/retention-publication/c6f315f5b6fbdc7b91e9/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-Instruction-Following-Citation-Formatting-v1",
            upstream_name="Nemotron-RL-Instruction-Following-Citation-Formatting-v1",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1/tree/06ef53e2f2ddbac6b7c45dba9f522e3ce3b02584",
            build_path="standalone-nemotron-qa-formatting-native-v1",
            current_release=DatasetRelease(
                repo="open-athena/nvidia-nemotron-rl-instruction-following-citation-forma-c6f315f5-retained-20261126-b",
                revision="2a2ca94144066f5b4e77707d2854f584c74b463e",
                url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-instruction-following-citation-forma-c6f315f5-retained-20261126-b/tree/2a2ca94144066f5b4e77707d2854f584c74b463e",
            ),
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=9525,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/retained-publication-sample-inputs-v2/citation/retention-publication/c6f315f5b6fbdc7b91e9/result.json. TRAIN citation formatting: the original native user prompts, role metadata and the source's own system instructions are preserved verbatim; the tasks grade through deterministic native format verifiers (no judge), so no judge execution is claimed or needed. Standard lexical retention removed 0 input row(s); no within-source duplicates. Canonical static retention covers all 9,525 current-pin tasks under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 100/100, found 16 issues and 0 unavailable; Result some_issues; findings remain verbatim. The content survey measured ten neighbors and the recorded disposition acknowledges the four family pairs: the Ultra SFT components carry these sources' prompts verbatim (40/40 inspected pairs identical) and the TaskTrove freeform/citation cohorts rephrase the shared upstream questions (0/40 identical); retain both, no double-counting. Quality never vetoes admission. The canonical consumer-runtime check at b9373278 is advisory: bespoke failures 0/9525; global schema rejections advisory per the standing policy. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/final-pin-sample-v3/citation-flat.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/admission-evidence-citation-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/consumer-binding-citation-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/overlap-disposition-v6/disposition-receipt.json.",
        ),
    )

def _freeform_formatting_release() -> RlDataSource[RetainedCohort]:
    """The Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1 retention release over its published pin."""
    config = RetainedCohort(
        name="nemotron-standalone-freeform-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nvidia-nemotron-rl-instruction-following-free-form-form-bb5f3ada-retained-20261126-b",
            revision="10a8438368a3d70ff0b81aaa60578d9aafbb719e",
            url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-instruction-following-free-form-form-bb5f3ada-retained-20261126-b/tree/10a8438368a3d70ff0b81aaa60578d9aafbb719e",
        ),
        original_dataset=SourceReference(
            "nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1",
            "cc50bed77acc58bd710499402c8903c873db3577",
            "https://huggingface.co/datasets/nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1/tree/cc50bed77acc58bd710499402c8903c873db3577",
        ),
        expected_rows=9036,
        tasks_parquet_sha256="fa47e2ae26be9475ac98ecd6c3bbdf9478d238045cca7f0eea809ceeb3264071",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/retained-publication-sample-inputs-v2/freeform/retention-publication/bb5f3ada5329a808ceb8/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1",
            upstream_name="Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1/tree/cc50bed77acc58bd710499402c8903c873db3577",
            build_path="standalone-nemotron-qa-formatting-native-v1",
            current_release=DatasetRelease(
                repo="open-athena/nvidia-nemotron-rl-instruction-following-free-form-form-bb5f3ada-retained-20261126-b",
                revision="10a8438368a3d70ff0b81aaa60578d9aafbb719e",
                url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-instruction-following-free-form-form-bb5f3ada-retained-20261126-b/tree/10a8438368a3d70ff0b81aaa60578d9aafbb719e",
            ),
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=9036,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/retained-publication-sample-inputs-v2/freeform/retention-publication/bb5f3ada5329a808ceb8/result.json. TRAIN freeform formatting: the original native user prompts, role metadata and the source's own system instructions are preserved verbatim; the tasks grade through deterministic native format verifiers (no judge), so no judge execution is claimed or needed. Standard lexical retention removed 1 input row(s); no within-source duplicates. Canonical static retention covers all 9,036 current-pin tasks under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 100/100, found 7 issues and 0 unavailable; Result good; findings remain verbatim. The content survey measured ten neighbors and the recorded disposition acknowledges the four family pairs: the Ultra SFT components carry these sources' prompts verbatim (40/40 inspected pairs identical) and the TaskTrove freeform/citation cohorts rephrase the shared upstream questions (0/40 identical); retain both, no double-counting. Quality never vetoes admission. The canonical consumer-runtime check at b9373278 is advisory: bespoke failures 0/9036; global schema rejections advisory per the standing policy. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/final-pin-sample-v3/freeform-flat.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/admission-evidence-freeform-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/consumer-binding-freeform-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/overlap-disposition-v6/disposition-receipt.json.",
        ),
    )

def _inverse_ifeval_release() -> RlDataSource[RetainedCohort]:
    """The Nemotron-RL-InverseIFEval-v1 retention release over its published pin."""
    config = RetainedCohort(
        name="nemotron-inverse-ifeval-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nvidia-nemotron-rl-inverseifeval-v1-f11aeae5-retained-20261125-b-inverse-v1",
            revision="bd070ec13a632a8fa4da24cdb68e633e3787c710",
            url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-inverseifeval-v1-f11aeae5-retained-20261125-b-inverse-v1/tree/bd070ec13a632a8fa4da24cdb68e633e3787c710",
        ),
        original_dataset=SourceReference(
            "nvidia/Nemotron-RL-InverseIFEval-v1",
            "6958020c40dc3df170ed3ef90f88d6c290427148",
            "https://huggingface.co/datasets/nvidia/Nemotron-RL-InverseIFEval-v1/tree/6958020c40dc3df170ed3ef90f88d6c290427148",
        ),
        expected_rows=1000,
        tasks_parquet_sha256="571177d74ecf4909e5991c2da09105b0ddcb241cc955fbe9e080b175b463635b",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-inverse-ifeval/2026.11.25.1/retained-publication-sample-inputs-v1/retention-publication/f11aeae59629313f7475/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-InverseIFEval-v1",
            upstream_name="Nemotron-RL-InverseIFEval-v1",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-InverseIFEval-v1/tree/6958020c40dc3df170ed3ef90f88d6c290427148",
            build_path="inverse-ifeval-native-checks-v1",
            current_release=DatasetRelease(
                repo="open-athena/nvidia-nemotron-rl-inverseifeval-v1-f11aeae5-retained-20261125-b-inverse-v1",
                revision="bd070ec13a632a8fa4da24cdb68e633e3787c710",
                url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-inverseifeval-v1-f11aeae5-retained-20261125-b-inverse-v1/tree/bd070ec13a632a8fa4da24cdb68e633e3787c710",
            ),
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=1000,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-inverse-ifeval/2026.11.25.1/retained-publication-sample-inputs-v1/retention-publication/f11aeae59629313f7475/result.json. TRAIN InverseIFEval with original public user messages, private per-check YES/NO polarity, native independent judge calls and ALL aggregation preserved. The source policy_model_name alias is bound to the declared MEDIUM MiniMax-M3 judge, with the native prompt and top_p0.8/max10000 settings. No native oracle or live endpoint execution is claimed. Original and retained populations contain1,000 tasks with zero within-source duplicates and zero lexical drops; release CLEAN evidence binds the exact private pin. Static retention covers all1,000 under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE attempted100, reviewed99, recorded6findings,1unavailable and0uncertain; ResultGOOD,1%no-verdict. All individual findings remain verbatim, including reported inverted private checks, a hidden newline requirement, disputed factual keys and a date-dependent criterion; QC is not a veto and no grader repair is implied. The neighbor survey records9DISTINCT and1PARTIAL pair: TaskTrove:laion__nemotron-gym-instruction-following-adversarial-v5, directional nearest-neighbor fractions76.6%/76.6%(766/1000both), exact0/0. The measured label and digest stay unchanged; any authorized disposition is separately bound. Canonical consumerb9373278 diagnostics are advisory: bespoke failures0/1000;global schema rejections1000/1000,paths{'integrity_contract': 1000, 'grader.script.timeout': 1000, 'grader.script.judge.context_char_limit': 1000, 'grader.script.judge.max_turns': 1000, 'grader.script.judge.temperature': 1000, 'grader.script.judge.parse_attempts': 1000, 'grader.script.judge.chat_template_kwargs': 1000}. CUSTOM_JUDGE needs are retained; no globalruntime pin changes or alias across cohorts. Evidence:s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-inverse-ifeval/2026.11.25.1/final-pin-sample-v1/result.json,s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-inverse-ifeval/2026.11.25.1/admission-evidence-v1/result.json,s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-inverse-ifeval/2026.11.25.1/consumer-binding-v1/result.json.",
        ),
    )

def _qa_abstention_release() -> RlDataSource[RetainedCohort]:
    """The Nemotron-RL-QA-Abstention-v1 retention release over its published pin."""
    config = RetainedCohort(
        name="nemotron-standalone-abstention-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nvidia-nemotron-rl-qa-abstention-v1-ad3ef71a-retained-20261126-b-qa-abstention-v1",
            revision="1f430a90e017d97c89689b07e63e98a95a25dcb5",
            url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-qa-abstention-v1-ad3ef71a-retained-20261126-b-qa-abstention-v1/tree/1f430a90e017d97c89689b07e63e98a95a25dcb5",
        ),
        original_dataset=SourceReference(
            "nvidia/Nemotron-RL-QA-Abstention-v1",
            "7c2ead1dcfd549874c106c0da8a24554cc4dc746",
            "https://huggingface.co/datasets/nvidia/Nemotron-RL-QA-Abstention-v1/tree/7c2ead1dcfd549874c106c0da8a24554cc4dc746",
        ),
        expected_rows=3150,
        tasks_parquet_sha256="05ec859859805eeca8090423a4fd0ee60482ca33de5cd3b5ca955c85036c66c1",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/ad3ef71a0a2d7c5b0cb3/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-QA-Abstention-v1",
            upstream_name="Nemotron-RL-QA-Abstention-v1",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-QA-Abstention-v1/tree/7c2ead1dcfd549874c106c0da8a24554cc4dc746",
            build_path="standalone-nemotron-qa-formatting-native-v1",
            current_release=DatasetRelease(
                repo="open-athena/nvidia-nemotron-rl-qa-abstention-v1-ad3ef71a-retained-20261126-b-qa-abstention-v1",
                revision="1f430a90e017d97c89689b07e63e98a95a25dcb5",
                url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-qa-abstention-v1-ad3ef71a-retained-20261126-b-qa-abstention-v1/tree/1f430a90e017d97c89689b07e63e98a95a25dcb5",
            ),
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=3150,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/retained-publication-sample-inputs-v1/retention-publication/ad3ef71a0a2d7c5b0cb3/result.json. TRAIN abstention only: the original 3,150-task native train split with the original abstention prompt, private native A/B/C rewards 1/0/0.5 and the native MEDIUM genrm judge (temperature 0, top_p 1, 64-token cap) preserved at Gym e597c962; the boxed-answer and grade parsing bodies are unchanged. No exact-only replacement, agent budget or native oracle is invented. Source user prompts and all retained TaskSpec/runtime bytes are preserved. Standard lexical retention removed zero of 3,150 input rows; no within-source duplicates. Canonical static retention covers all 3,150 current-pin tasks under the no-oracle policy, with executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 99/100, found 2 issues and one unavailable; Result some_issues; both findings remain verbatim in the SAMPLE receipt. The content survey measured ten neighbors: seven distinct and three partial pairs with the admitted Nemotron-Ultra SFT abstention components (ultra_sft_step3200_abstention x mopd/rlvr1/rlvr2), each an exact-content cohort of this source (2,299/2,299 exact at similarity 1.0; this source 2,302/3,150 matched, 2,299 exact). The delegated d2 disposition acknowledges the derived lineage and retains both populations with the substantial reuse caveat; training mixes must not treat the routes as independent abstention data or double-count the shared content; labels, digests and inputs are unchanged. Quality never vetoes admission. The canonical consumer-runtime check at b9373278 is advisory: bespoke failures 0/3150; global schema rejections 3150/3150, paths {'integrity_contract': 3150, 'grader.script.timeout': 3150, 'grader.script.judge.context_char_limit': 3150, 'grader.script.judge.max_turns': 3150, 'grader.script.judge.temperature': 3150, 'grader.script.judge.parse_attempts': 3150, 'grader.script.judge.chat_template_kwargs': 3150}. This records loader and launch binding, not a live judge response or executable-grader qualification. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/retained-final-pin-sample-v1/result.json, s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/admission-evidence-v1/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/consumer-binding-v1/result.json.",
        ),
    )

def _litmus_bench_release() -> RlDataSource[RetainedCohort]:
    """The Nemotron-RL-litmus-bench-v0.2/train retention release over its published pin."""
    config = RetainedCohort(
        name="Nvidia:Nemotron-RL-litmus-bench-v0.2/train-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nvidia-nemotron-rl-litmus-bench-v0-2-32c801b3-retained-13fac5a00684db20c153ff5add3c8547b6e29586",
            revision="43faa68e934072ffc8dc8658db1ce14f87bc43cf",
            url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-litmus-bench-v0-2-32c801b3-retained-13fac5a00684db20c153ff5add3c8547b6e29586/tree/43faa68e934072ffc8dc8658db1ce14f87bc43cf",
        ),
        original_dataset=SourceReference(
            "nvidia/Nemotron-RL-litmus-bench-v0.2",
            "c180425444ebcc6db8dafdb897e51a94927df62a",
            "https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.2/tree/c180425444ebcc6db8dafdb897e51a94927df62a",
        ),
        expected_rows=47118,
        tasks_parquet_sha256="12835e2972c2d71e058326594a1db31dc3eddfc70f8bd45d4f084b25f2e3c4ad",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/70c462c15e2ae02e7594900bbceca704fd494b11792eeed80c36885ed503597b/13fac5a00684db20c153ff5add3c8547b6e29586/publication-continuations/3f7becfbd9d590c60cc1da15d7f718060355925a85a919a0bebe6b8cb6136ac3/publication/3e2921cad27f4d16d45753dea65e22b7f6c99c102d497246f919c6a20e06af3f/attempts/0c4e21cf73a64e6da655ff3b14db60bf/publication/32c801b3724a029eb0ad/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-litmus-bench-v0.2/train",
            upstream_name="Nemotron-RL-litmus-bench-v0.2/train",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.2/tree/c180425444ebcc6db8dafdb897e51a94927df62a",
            build_path="atlas-ingest",
            current_release=DatasetRelease(
                repo="open-athena/nvidia-nemotron-rl-litmus-bench-v0-2-32c801b3-retained-13fac5a00684db20c153ff5add3c8547b6e29586",
                revision="43faa68e934072ffc8dc8658db1ce14f87bc43cf",
                url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-rl-litmus-bench-v0-2-32c801b3-retained-13fac5a00684db20c153ff5add3c8547b6e29586/tree/43faa68e934072ffc8dc8658db1ce14f87bc43cf",
            ),
            family="Nemotron-RL-litmus-bench-v0.2",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=47118,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/70c462c15e2ae02e7594900bbceca704fd494b11792eeed80c36885ed503597b/13fac5a00684db20c153ff5add3c8547b6e29586/publication-continuations/3f7becfbd9d590c60cc1da15d7f718060355925a85a919a0bebe6b8cb6136ac3/publication/3e2921cad27f4d16d45753dea65e22b7f6c99c102d497246f919c6a20e06af3f/attempts/0c4e21cf73a64e6da655ff3b14db60bf/publication/32c801b3724a029eb0ad/result.json. ",
        ),
    )

def _instruction_hierarchy_release() -> RlDataSource[RetainedCohort]:
    """The Nemotron-System-User-Instruction-Hierarchy-v1 retention release over its published pin."""
    config = RetainedCohort(
        name="nemotron-instruction-hierarchy-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/nvidia-nemotron-system-user-instruction-hierarchy-v1-7c0a2502-retained-1125-b-ih",
            revision="0c4584e8239e60fc7f743a4556767542bada148b",
            url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-system-user-instruction-hierarchy-v1-7c0a2502-retained-1125-b-ih/tree/0c4584e8239e60fc7f743a4556767542bada148b",
        ),
        original_dataset=SourceReference(
            "nvidia/Nemotron-System-User-Instruction-Hierarchy-v1",
            "7f4939cdafbcc7d67aa643157a106f5f96866237",
            "https://huggingface.co/datasets/nvidia/Nemotron-System-User-Instruction-Hierarchy-v1/tree/7f4939cdafbcc7d67aa643157a106f5f96866237",
        ),
        expected_rows=43739,
        tasks_parquet_sha256="48bba3b8b2bdf702364eba4bfba6beb3020aa35061614217ffad5889687fcbb0",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-system-user-instruction-hierarchy/2026.11.25.1/retained-release-sample-v1/retention-publication/7c0a2502431f6edfb34c/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-System-User-Instruction-Hierarchy-v1",
            upstream_name="Nemotron-System-User-Instruction-Hierarchy-v1",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-System-User-Instruction-Hierarchy-v1/tree/7f4939cdafbcc7d67aa643157a106f5f96866237",
            build_path="Source hierarchy rubrics with the maintained checklist judge",
            current_release=DatasetRelease(
                repo="open-athena/nvidia-nemotron-system-user-instruction-hierarchy-v1-7c0a2502-retained-1125-b-ih",
                revision="0c4584e8239e60fc7f743a4556767542bada148b",
                url="https://huggingface.co/datasets/open-athena/nvidia-nemotron-system-user-instruction-hierarchy-v1-7c0a2502-retained-1125-b-ih/tree/0c4584e8239e60fc7f743a4556767542bada148b",
            ),
            family="instruction-following",
            tags=("instruction-following", "judge", "checklist",),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=43739,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-system-user-instruction-hierarchy/2026.11.25.1/retained-release-sample-v1/retention-publication/7c0a2502431f6edfb34c/result.json. TRAIN source rubrics; original role messages and all private evaluation criteria preserved. The user_only N/A sentinel means no system event. No source reference responses or executable scorer exist; verifyit checklist fraction with explicit MEDIUM MiniMax M3 settings binds grading. No live judge execution is claimed. One unsupported source criterion remains uncounted;63 lexical rows removed. Fresh SAMPLE99/100 reviewed,3issues,1unavailable,GOOD. Known weaknesses: contradictory mandatory constraints and a task with missing advertisement context; every finding remains recorded. Static no-oracle retention follows the pinned policy; consumer findings remain advisory.",
        ),
    )

def sources() -> list[RlDataSource[RetainedCohort]]:
    return [
        _structured_outputs_release(),
        _citation_formatting_release(),
        _freeform_formatting_release(),
        _inverse_ifeval_release(),
        _qa_abstention_release(),
        _litmus_bench_release(),
        _instruction_hierarchy_release(),
    ]
