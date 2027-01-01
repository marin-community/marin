# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a registered full source, then issue its Datakit SFT receipt."""

import argparse
from collections.abc import Mapping
from functools import partial

from finestore.sft import (
    DatasetVariantInput,
    SftEvalFamily,
    SftEvidenceReference,
    SftPreparationReceipt,
    SftRecord,
    SftStage,
)
from marin.datakit.decon import (
    ScoreWorkers,
    decon_keys_step,
    decon_mark_step,
    decon_scan_step,
    decon_score_step,
)
from marin.datakit.sft_qc import (
    DEFAULT_JUDGE_BASE_URL,
    DEFAULT_JUDGE_KEY,
    ServeSftQcJudge,
    SftQcJudge,
    judge_connection,
)
from marin.datakit.sft_registration import (
    TRAINING_MANIFEST_FILENAME,
    PreparedSftData,
    SftEvalRequirement,
    SftFileManifest,
    SftPreparationInput,
    SftRegistrationPlan,
    pin_file,
    prepare_sft_training,
    qualification_implementation_sha256,
    qualify_sft_variant,
    read_pinned,
)
from marin.datakit.sft_sources import DatakitChatSource, all_sft_sources
from marin.execution.artifact import RECORD_FILENAME, read_record
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.decontam.config import (
    CPU_SCORE_WORKERS,
    CUTOFF,
    FLAGGED_SAMPLE_SIZE,
    GPU_SCORE_WORKERS,
    REFERENCE_SEED,
    REFERENCE_SHARDS_PER_SOURCE,
    decon_models,
    require_decon_models,
)
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.decontam.required_binding import required_eval_binding
from experiments.datakit.reference_pipeline import DEFAULT_SCALE, require_prebuilt_inputs, select_sources

_SCORE_WORKERS = {"gpu": GPU_SCORE_WORKERS, "cpu": CPU_SCORE_WORKERS}

SFT_PIN_PREFIX = "s3://marin-us-east-02a/marin/datakit/sft-pins/"
"""Where the registration lanes pinned the shared tokenizer manifest and chat template."""


class SftRegistrationRequest(SftRecord):
    registry_source: str
    source_id: str
    variant_id: str
    repository: str
    revision: str
    task_specs_sha256: str | None = None
    tokenizer: SftEvidenceReference
    chat_template: SftEvidenceReference


def required_sft_evals() -> dict[SftEvalFamily, SftEvalRequirement]:
    binding = required_eval_binding()
    result = {
        family: SftEvalRequirement(
            manifest=pin_file(StoragePath(suite.manifest_path)), version=binding.version, names=suite.names
        )
        for family, suite in ((SftEvalFamily.AA, binding.aa), (SftEvalFamily.UNCHEATABLE, binding.uncheatable))
    }
    result[SftEvalFamily.LM_EVAL] = SftEvalRequirement(
        manifest=pin_file(StoragePath(binding.lmh.manifest_path)),
        version=binding.lmh.corpus_version,
        required_tasks=binding.lmh.required_tasks,
    )
    result[SftEvalFamily.ATLAS_REFERENCES] = SftEvalRequirement(
        manifest=pin_file(StoragePath(binding.atlas.path)),
        version=binding.atlas.version,
        names=binding.atlas.names,
        source_catalog_sha256=binding.atlas.source_catalog_sha256,
    )
    return result


def registered_download(source: DatakitChatSource, repository: str, revision: str) -> StepSpec:
    if source.provenance_pin == (repository, revision):
        return source.chat_steps[0]
    pending = [source.chat_normalized]
    downloads = {}
    seen = set()
    while pending:
        step = pending.pop()
        if step.output_path in seen:
            continue
        seen.add(step.output_path)
        if (step.hash_attrs.get("hf_dataset_id"), step.hash_attrs.get("revision")) == (repository, revision):
            downloads[step.output_path] = step
        pending.extend(step.deps)
    if len(downloads) != 1:
        raise ValueError("SFT source must have one download for the selected repository and revision")
    return next(iter(downloads.values()))


def _training_output(filter_path: str, output_path: str) -> dict:
    prepared = PreparedSftData.model_validate(read_record(filter_path).result)
    (StoragePath(output_path) / TRAINING_MANIFEST_FILENAME).write_bytes(
        StoragePath(prepared.output_manifest.uri).read_bytes(), auto_mkdir=True
    )
    return prepared.model_dump(mode="json")


def _register(
    request: SftRegistrationRequest,
    stages: dict[SftStage, StepSpec],
    qc_judge: SftQcJudge | None,
    output_path: str,
) -> SftPreparationReceipt:
    prepared = PreparedSftData.model_validate(read_record(stages[SftStage.FILTER].output_path).result)
    plan = SftRegistrationPlan(
        input=DatasetVariantInput(
            source_id=request.source_id,
            variant_id=request.variant_id,
            repository=request.repository,
            revision=request.revision,
            data_sha256=prepared.input.data_sha256,
            task_specs_sha256=request.task_specs_sha256,
        ),
        registry_source=request.registry_source,
        input_manifest=prepared.input_manifest,
        stages={stage: pin_file(StoragePath(step.output_path) / RECORD_FILENAME) for stage, step in stages.items()},
        stage_files=prepared.stage_files,
        evals=required_sft_evals(),
        output_manifest=prepared.output_manifest,
        tokenizer=request.tokenizer,
        chat_template=request.chat_template,
    )
    return qualify_sft_variant(plan, prefix_join(output_path, "receipt.json"), qc_judge=qc_judge)


def prepared_keys_step(keys_path: str) -> StepSpec:
    """Reference a pre-built ``DeconKeys`` directory as a step the pipeline reads without rebuilding."""
    return StepSpec(name="datakit/decontam/_keys", override_output_path=keys_path)


def chat_template_reference(receipt: SftPreparationReceipt) -> SftEvidenceReference:
    """The pinned chat template a receipt measured.

    A registration request pins the template separately from the tokenizer files,
    and the receipt records only its digest. The template is the Marin chat
    template the registration lanes pinned beside the tokenizer, whose directory
    is named by the first twelve digits of that digest; the reference keeps the
    recorded digest, so reading it verifies the bytes the receipt measured.
    """
    manifest = SftFileManifest.model_validate_json(read_pinned(receipt.tokenizer))
    for reference in manifest.files:
        if reference.sha256 == receipt.chat_template_sha256:
            return reference
    pinned = f"{SFT_PIN_PREFIX}marin-chat-template-{receipt.chat_template_sha256[:12]}/chat_template.jinja"
    if not StoragePath(pinned).exists():
        raise ValueError(f"The chat template a receipt measured is not pinned: {pinned}")
    reference = SftEvidenceReference(uri=pinned, sha256=receipt.chat_template_sha256)
    read_pinned(reference)
    return reference


def registration_plan_from_receipt(receipt: SftPreparationReceipt) -> SftRegistrationPlan:
    """Rebuild the pinned inputs of a completed registration from its own receipt.

    Everything the audit reads is recorded: the variant identity, every stage and
    stage-file pin, the prepared output and the tokenizer. The eval requirements
    are re-derived from the current binding, so the audit's own receipt comparison
    refuses a reconstruction that no longer states the same eval policy.
    """
    filtering_record = read_record(str(StoragePath(receipt.stages[SftStage.FILTER].uri).parent))
    if filtering_record is None:
        raise ValueError("The receipt's FILTER stage record is missing")
    filtering = PreparedSftData.model_validate(filtering_record.result)
    return SftRegistrationPlan(
        input=receipt.input,
        registry_source=receipt.registry_source,
        input_manifest=filtering.input_manifest,
        stages=receipt.stages,
        stage_files=receipt.stage_files,
        evals=required_sft_evals(),
        output_manifest=receipt.output_manifest,
        tokenizer=receipt.tokenizer,
        chat_template=chat_template_reference(receipt),
    )


def refresh_sft_receipt(
    receipt_uri: str, *, qc_judge: SftQcJudge | None, output_uri: str | None = None
) -> SftPreparationReceipt:
    """Re-measure a completed registration, refreshing its content panels.

    The audit re-reads every pinned stage and re-encodes the retained
    conversations, so the mixing summary, the deterministic PII scan, the seeded
    curriculum panel and (when a reviewer is supplied) the content-QC record
    describe the same population the receipt already certified. The previous
    receipt at the destination refuses any difference in evidence.
    """
    receipt = SftPreparationReceipt.model_validate_json(StoragePath(receipt_uri).read_bytes())
    plan = registration_plan_from_receipt(receipt)
    return qualify_sft_variant(plan, output_uri or receipt_uri, qc_judge=qc_judge)


def registration_step(
    request: SftRegistrationRequest,
    *,
    output_prefix: str | None = None,
    score_workers: ScoreWorkers = GPU_SCORE_WORKERS,
    keys_path: str | None = None,
    reference_sources: Mapping[str, StepSpec] | None = None,
    qc_judge: SftQcJudge | None = None,
) -> StepSpec:
    source = all_sft_sources()[request.registry_source]
    stages = {
        SftStage.DOWNLOAD: registered_download(source, request.repository, request.revision),
        SftStage.CHAT: source.chat_normalized,
        SftStage.RENDER: source.rendered,
        SftStage.NORMALIZE: source.normalized,
    }
    worker_resources = DEFAULT_SCALE.pool.worker
    max_workers = DEFAULT_SCALE.pool.n_workers
    items = prepared_items_step()
    # Count key rarity over the PT reference corpus (or use pre-built keys) rather than the target SFT
    # source itself, so copies in a small SFT dataset never poison key selection or drop passage/unlettered keys.
    if keys_path is not None:
        keys = prepared_keys_step(keys_path)
    else:
        keys = decon_keys_step(
            name="datakit/decontam/_keys",
            items=items,
            sources=select_sources(None) if reference_sources is None else reference_sources,
            shards_per_source=REFERENCE_SHARDS_PER_SOURCE,
            seed=REFERENCE_SEED,
            worker_resources=worker_resources,
            max_workers=max_workers,
            output_path_prefix=output_prefix,
        )
    scan = decon_scan_step(
        name=f"datakit/sft-decontam-scan/{request.registry_source}",
        normalized=source.normalized,
        keys=keys,
        worker_resources=worker_resources,
        max_workers=max_workers,
        output_path_prefix=output_prefix,
    )
    scores = decon_score_step(
        name=f"datakit/sft-decontam-score/{request.registry_source}",
        scan=scan,
        keys=keys,
        scorer=decon_models(),
        score_workers=score_workers,
        output_path_prefix=output_prefix,
    )
    marks = decon_mark_step(
        name=f"datakit/sft-decontamination/{request.registry_source}",
        normalized=source.normalized,
        scores=scores,
        cutoff=CUTOFF,
        flagged_sample_size=FLAGGED_SAMPLE_SIZE,
        worker_resources=worker_resources,
        max_workers=max_workers,
        output_path_prefix=output_prefix,
    )
    stages.update(
        {
            SftStage.EVAL_ITEMS: items,
            SftStage.DECON_KEYS: keys,
            SftStage.DECON_SCAN: scan,
            SftStage.DECON_SCORE: scores,
            SftStage.DECONTAM: marks,
        }
    )
    preparation = SftPreparationInput(
        source_id=request.source_id,
        variant_id=request.variant_id,
        repository=request.repository,
        revision=request.revision,
        task_specs_sha256=request.task_specs_sha256,
        stage_paths={stage: step.output_path for stage, step in stages.items()},
        tokenizer=request.tokenizer,
        chat_template=request.chat_template,
    )
    filtering = StepSpec(
        name=f"datakit/sft-filter/{request.registry_source}",
        deps=list(stages.values()),
        hash_attrs={"request": request.model_dump(mode="json"), "implementation": qualification_implementation_sha256()},
        fn=partial(prepare_sft_training, preparation),
        output_path_prefix=output_prefix,
    )
    training = StepSpec(
        name=f"datakit/sft-training/{request.registry_source}",
        deps=[filtering],
        hash_attrs={"request": request.model_dump(mode="json")},
        fn=partial(_training_output, filtering.output_path),
        output_path_prefix=output_prefix,
    )
    stages.update({SftStage.FILTER: filtering, SftStage.TRAINING: training})
    return StepSpec(
        name=f"datakit/sft-registration/{request.registry_source}",
        deps=[training],
        hash_attrs={"request": request.model_dump(mode="json"), "implementation": qualification_implementation_sha256()},
        fn=partial(_register, request, stages, qc_judge),
        output_path_prefix=output_prefix,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, help="Source identity and pinned tokenizer/template JSON")
    parser.add_argument("--output-prefix")
    parser.add_argument("--keys-path", help="Pre-built DeconKeys directory (defaults to the PT reference keys step)")
    parser.add_argument("--score-workers", choices=tuple(_SCORE_WORKERS), default="gpu")
    parser.add_argument("--judge-base-url", default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-key", default=DEFAULT_JUDGE_KEY)
    parser.add_argument("--no-judge", action="store_true", help="Register without the pinned content review")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    request = SftRegistrationRequest.model_validate_json(StoragePath(args.request).read_bytes())
    judge = None if args.no_judge else ServeSftQcJudge(judge_connection(args.judge_base_url, args.judge_key))
    step = registration_step(
        request,
        output_prefix=args.output_prefix,
        score_workers=_SCORE_WORKERS[args.score_workers],
        keys_path=args.keys_path,
        qc_judge=judge,
    )
    print(step.output_path)
    if args.run:
        prebuilt = [prepared_items_step()]
        if args.keys_path:
            prebuilt.append(prepared_keys_step(args.keys_path))
        require_prebuilt_inputs(prebuilt)
        require_decon_models()
        StepRunner().run([step], max_concurrent=1)


if __name__ == "__main__":
    main()
