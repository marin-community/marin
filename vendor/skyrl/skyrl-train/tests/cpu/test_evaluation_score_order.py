# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import hashlib
from inspect import getfile
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.run_records import iter_evaluation_traces, read_evaluations
from finestore.rl.strata import TaskEvaluationIdentity, TaskStrata
from omegaconf import OmegaConf
from skyrlrecipe.declared import EvaluationCoverage, EvaluationProfile, PooledCheckpointEvaluation
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import AutoTokenizer
from rolloutengine.models import ModelTurn
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import ExitCodeReward, GraderMachine, ScriptGrader

from skyrl_train.batch_sampling import filter_trajectory_batch
from skyrl_train.callbacks.base import TrainerCallback, TrainerState
from skyrl_train.callbacks.builtin import BestCheckpointCallback, EvaluationCallback, create_callback_from_config
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient, InferenceFleetUnavailable
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset.tasks import write_tasks
from skyrl_train.entrypoints.main_base import BasePPOExp
from skyrl_train.evaluate import evaluate
from skyrl_train.evaluation_pool import EvaluationPool
from skyrl_train.evaluation_profiles import (
    evaluation_metric_prefix,
    evaluation_profile_config,
    resolve_evaluation_profiles,
)
from skyrl_train.rollouts.group_grader import GENRM_GROUP_GRADER, GroupGraderSpec
from skyrl_train.rollouts.group_grading import GroupGradingInvariantError, grade_groups
from skyrl_train.rollouts.task_projections import StepTaskProjection, WholeTaskProjection
from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition, mask_rollout_error
from skyrl_train.trajectory_runners.trajectory_processing import (
    concatenate_trajectory_batches,
    get_metrics_from_trajectory_batch,
)
from skyrl_train.trajectory_runners.types import TaskRequestBatch, TrajectoryID
from skyrl_train.task_error_handling import DEFAULT_ERROR_HANDLING_CONFIG
from skyrl_train.utils.trainer_utils import evaluation_response_metrics
from tests.cpu.task_specs import NATIVE_ENVIRONMENT, lowered_task, task_input, text_task, write_selection_panel
from tests.cpu.tiny_training.tiny_model import build_tiny_policy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "drain", "setup", "native", "cohort", "optional", "aggregation", "teardown", "masked", "fleet", "group",
        "group-type", "sync", "checkpoint", "skip-storage",
    ],
)
async def test_step_end_evaluation_failure_policy(tmp_path, monkeypatch, failure):
    assert Path(getfile(RayPPOTrainer)).resolve().is_relative_to(Path(__file__).resolve().parents[2])
    cfg = get_default_config()
    cfg.trainer.epochs = 3
    cfg.trainer.train_batch_size = 1
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.training_metrics = False
    cfg.trainer.dump_eval_results = False
    cfg.trainer.export_path = str(tmp_path / "exports")
    cfg.trainer.ckpt_path = str(tmp_path / "checkpoints")
    cfg.trajectory_runner.max_concurrent_tasks = 2
    OmegaConf.update(cfg, "runtime", {"attempt_id": "eval-attempt", "model": "test-policy"}, force_add=True)
    task = text_task("validation-task")
    row = task_input(lowered_task(task), metric_class="script", data_source="validation")
    tokenizer = SimpleNamespace(eos_token_id=2, decode=lambda _tokens: "answer")
    projection = WholeTaskProjection(cfg.generator, tokenizer)
    rollout = TrainingRollout(
        task_id=task.id,
        messages=({"role": "assistant", "content": "answer"},),
        prompt_token_ids=(1,),
        response_token_ids=(2,),
        loss_mask=(1,),
        logprobs=(-0.1,),
        grade=GradeResult(Outcome.GRADED, 1.0),
        stop_reason="stop",
    )

    class Dataset(list):
        collate_fn = staticmethod(list)

    class Scheduler:
        dispatch_open = True

        async def pause_and_drain(self):
            assert self.dispatch_open
            self.dispatch_open = False
            if failure == "drain" and trainer.global_step == 1:
                raise OSError("rollout drain failed")

        def resume(self):
            self.dispatch_open = True

    class Runner:
        active = False
        step = 0

        async def start_eval_session(self, *, eval_step, **_):
            assert not scheduler.dispatch_open and not self.active
            if failure == "setup" and eval_step == 1:
                raise OSError("evaluation worker setup failed")
            self.active = True
            self.step = eval_step

        async def stop_eval_session(self):
            self.active = False
            if failure in {"teardown", "group"} and self.step == 1:
                raise OSError("evaluation worker cleanup failed")

        async def run(self, request):
            assert self.active and not scheduler.dispatch_open
            evaluation_key = request.batch_metadata.evaluation
            native = evaluation_key == evaluation_metric_prefix(None)
            result = rollout
            if self.step == 1:
                if failure in {"native", "skip-storage"} and native:
                    raise OSError("evaluation worker request failed")
                if failure == "cohort" and evaluation_key == evaluation_metric_prefix("cohort"):
                    await asyncio.Event().wait()
                if failure in {"group", "group-type"} and native:
                    await grade_groups(
                        [task],
                        [GroupGraderSpec(name=GENRM_GROUP_GRADER, parameters_json="{}")],
                        [rollout],
                        [task.id],
                        {GENRM_GROUP_GRADER: lambda *_: [] if failure == "group" else None},
                        "eval",
                        DEFAULT_ERROR_HANDLING_CONFIG,
                        logprobs_required=True,
                    )
                if failure == "masked" and native:
                    result = mask_rollout_error(rollout, OSError("model unavailable"), operation="model")
            elif failure == "masked" and native:
                result = replace(rollout, grade=GradeResult(Outcome.GRADED, 0.0))
            return projection.project([result], request)

    class Engine:
        async def pause_generation(self):
            raise OSError("failed to pause for weight sync")

    class OptionalEvaluation(TrainerCallback):
        async def collect_evaluation(self, state, *, trainer, pool):
            if failure == "fleet":
                raise InferenceFleetUnavailable("generation engines stopped")
            if state.global_step == 1:
                raise OSError("optional evaluation request failed")
            return {}

    coverage = EvaluationCoverage(expected_tasks=1, minimum_scored_tasks=1)
    evaluation = create_callback_from_config({
        "type": "evaluation",
        "eval_steps": 1,
        "metric_groups": {"eval/aggregate": ["eval/missing"]} if failure == "aggregation" else None,
        "additional_evaluations": {"cohort": EvaluationProfile(n_samples_per_prompt=1)},
        "checkpoint_scores": PooledCheckpointEvaluation(primary=coverage, cohorts={"cohort": coverage}, timeout=1),
    })
    assert isinstance(evaluation, EvaluationCallback)
    callbacks: list[TrainerCallback] = [evaluation]
    if failure in {"fleet", "optional"}:
        callbacks.append(OptionalEvaluation())
    if failure == "checkpoint":
        Path(cfg.trainer.ckpt_path).touch()
        callbacks.append(
            BestCheckpointCallback(
                initial_model_uri="base-model",
                expected_tasks=2,
                minimum_scored_tasks=2,
                selection_window=2,
                selection_interval=1,
            )
        )
    scheduler, runner = Scheduler(), Runner()
    observations = []

    def log_metrics(metrics, **_):
        observations.append(metrics)
        if failure == "skip-storage" and "eval/failures" in metrics:
            raise OSError("metrics storage is unavailable")

    if failure == "skip-storage":
        def fail_skip_write(*_):
            raise OSError("evaluation storage is unavailable")

        monkeypatch.setattr("skyrl_train.trainer.record_evaluation_failure", fail_skip_write)

    dataset = Dataset([{"input": row}])
    trainer = RayPPOTrainer(
        cfg=cfg,
        tracker=SimpleNamespace(log=log_metrics),
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=dataset,
        inference_engine_client=InferenceEngineClient([Engine()] if failure == "sync" else [], tokenizer, cfg),
        trajectory_runner=runner,
        context=scheduler,
        callbacks=callbacks,
    )
    trainer.global_step = 1
    first = TrainerState(global_step=1, epoch=0, total_steps=3, num_steps_per_epoch=3)

    fatal = {
        "fleet": pytest.RaisesGroup(InferenceFleetUnavailable, flatten_subgroups=True),
        "group": pytest.RaisesGroup(GroupGradingInvariantError, flatten_subgroups=True),
        "group-type": pytest.RaisesGroup(GroupGradingInvariantError, flatten_subgroups=True),
        "sync": pytest.raises(OSError, match="failed to pause for weight sync"),
        "checkpoint": pytest.raises(FileExistsError),
    }
    if failure in fatal:
        with fatal[failure]:
            await trainer._run_step_end_callbacks(first)
        assert observations == []
        assert scheduler.dispatch_open and not runner.active
        return

    await trainer._run_step_end_callbacks(first)
    if failure == "optional":
        assert observations[-1]["eval/selection_eligible"] == 1.0
        assert observations[-1]["eval/optional_source_failures"] == 1.0
    else:
        assert observations == [{"eval/failures": 1.0}]
        if failure != "skip-storage":
            assert read_evaluations(cfg.trainer.export_path, attempt_id="eval-attempt", step=1) == []
    assert scheduler.dispatch_open and not runner.active
    evaluation.metric_groups.clear()
    trainer.global_step = 2
    await trainer._run_step_end_callbacks(replace(first, global_step=2))
    assert observations[-1]["eval/selection_eligible"] == 1.0
    assert observations[-1]["eval/all/num_scored"] == 2.0
    if failure == "masked":
        primary = evaluation_metric_prefix(None)
        [wrong] = read_evaluations(cfg.trainer.export_path, attempt_id="eval-attempt", evaluation=primary, step=2)
        assert wrong.score == 0.0


def test_final_profiles_build_primary_and_additional_datasets_without_periodic_evaluation(tmp_path):
    config = get_default_config()
    primary, named = tmp_path / "primary" / "tasks.parquet", tmp_path / "named" / "tasks.parquet"
    task = text_task("shared").model_copy(update={"tags": ("agentic",)})
    digest = canonical_sha256(task.model_dump(mode="json"))
    for path in (primary, named):
        path.parent.mkdir()
        if path == primary:
            pq.write_table(
                pa.table(
                    {
                        "task_spec": [task.model_dump_json()],
                        "family": ["primary"],
                        "aai_category": ["general"],
                        "source": ["declared-source"],
                        "topic": ["algebra"],
                        "difficulty": ["hard"],
                        "agentic": pa.array([None], type=pa.bool_()),
                    }
                ),
                path,
            )
        else:
            write_tasks(path, [lowered_task(task)])
        write_selection_panel(
            path.parent, [task], path.parent.name, "1",
            lambda _: {"family": path.parent.name, "source": "declared-source",
                       "aai_category": "general", "topic": "algebra", "difficulty": "hard", "agentic": True},
        )
    config.data.val_data = [str(primary)]
    manifest_path = primary.parent / "summary.json"
    faults = [(manifest_path, b'{"selection_strata": null}', "SelectionDefinition")]
    config.trainer.eval_interval = 0
    config.trainer.callbacks = [
        {
            "type": "evaluation",
            "eval_steps": 0,
            "additional_evaluations": {
                "primary_final": {"schedule": "final"},
                "named_final": {"schedule": "final", "data_files": [str(named)]},
            },
        }
    ]
    experiment = BasePPOExp.__new__(BasePPOExp)
    experiment.cfg = config
    original_config = OmegaConf.to_container(config, resolve=True)
    experiment.evaluation_profiles = resolve_evaluation_profiles(config)
    experiment.tokenizer = AutoTokenizer.from_pretrained(build_tiny_policy(tmp_path / "model"))

    primary_dataset = experiment.get_eval_dataset()
    additional_datasets = experiment.get_additional_eval_datasets()

    assert primary_dataset is not None
    assert [row["input"].spec.task.id for row in primary_dataset.collate_fn(list(primary_dataset))] == ["shared"]
    additional_dataset = additional_datasets["named_final"]
    assert [row["input"].spec.task.id for row in additional_dataset.collate_fn(list(additional_dataset))] == ["shared"]

    identities = [
        dataset.collate_fn(list(dataset))[0]["input"].metadata for dataset in (primary_dataset, additional_dataset)
    ]
    assert [
        (
            item.evaluation_identity.panel_name,
            item.evaluation_identity.strata.family,
            item.evaluation_identity.strata.source,
            item.evaluation_identity.strata.aai_category,
            item.evaluation_identity.strata.topic,
            item.evaluation_identity.strata.difficulty,
        )
        for item in identities
    ] == [
        ("primary", "primary", "declared-source", "general", "algebra", "hard"),
        ("named", "named", "declared-source", "general", "algebra", "hard"),
    ]
    assert all(item.data_source != "declared-source" for item in identities)
    assert all(item.subset_id == "declared-source" for item in identities)
    assert all(item.evaluation_identity.strata.agentic for item in identities)
    assert all(item.evaluation_identity.task_digest == digest for item in identities)
    assert OmegaConf.to_container(config, resolve=True) == original_config
    config.data.val_data = [str(primary), str(named)]
    with pytest.raises(ValueError, match="conflicting selection identities"):
        experiment.get_eval_dataset()
    raw = {
        "prompt": [{"role": "user", "content": "Count cats."}],
        "env_class": "cat_count",
        "data_source": "original",
        "extra_info": {"n": 1},
    }
    source_file = tmp_path / "raw.jsonl"
    source_file.write_text(json.dumps(raw) + "\n")
    source_dataset = experiment.get_eval_dataset([str(source_file)])
    source_task = source_dataset.collate_fn(list(source_dataset))[0]["input"].spec.task
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert source_task.source.revision == "sha256:" + hashlib.sha256(payload).hexdigest()
    original = pq.read_table(primary)
    changed = task.model_copy(update={"tags": ()})
    pq.write_table(pa.table({"task_spec": [changed.model_dump_json()]}), primary)
    changed_dataset = experiment.get_eval_dataset([str(primary)])
    changed_metadata = changed_dataset.collate_fn(list(changed_dataset))[0]["input"].metadata
    assert changed_metadata.evaluation_identity.task_digest == canonical_sha256(changed.model_dump(mode="json"))
    mismatched = original.set_column(original.schema.get_field_index("family"), "family", pa.array(["wrong-family"]))
    false_label = original.set_column(original.schema.get_field_index("agentic"), "agentic", pa.array([False]))
    membership_path = primary.parent / "validation.parquet"
    membership = pq.read_table(membership_path)
    changed_task = json.loads(membership["task_spec"][0].as_py())
    changed_task["id"] = "edited"
    faults.extend(
        [
            (primary, mismatched, "row strata differ from selection manifest"),
            (primary, false_label, "row strata differ from selection manifest"),
            (membership_path, pa.table({"task_spec": [json.dumps(changed_task)]}), "manifest population differs"),
        ]
    )
    config.data.val_data = [str(primary)]
    for path, replacement, expected in faults:
        original = path.read_bytes()
        if isinstance(replacement, bytes):
            path.write_bytes(replacement)
        else:
            pq.write_table(replacement, path)
        try:
            with pytest.raises(ValueError, match=expected):
                experiment.get_eval_dataset()
        finally:
            path.write_bytes(original)


@pytest.mark.parametrize("per_token", [False, True])
def test_evaluation_mean_survives_cancellation_and_completion_order(per_token):
    means = set()
    for values in permutations((1e16, 1.0, -1e16, 2.0)):
        rewards = [list(values)] if per_token else list(values)
        batch = {"rewards": rewards, "unshaped_rewards": [1.0] * len(rewards)}
        mean, passed = get_metrics_from_trajectory_batch(batch, [str(i) for i in range(len(rewards))])
        means.add(mean)
        assert passed == 1.0
    assert means == ({3.0} if per_token else {0.75})


@pytest.mark.asyncio
@pytest.mark.parametrize("dump_eval_results", [False, True], ids=["scores-only", "full-traces"])
async def test_evaluation_collector_keeps_task_id_and_scoring_metadata(tmp_path, dump_eval_results):
    config = get_default_config()
    config.trainer.export_path = str(tmp_path)
    config.trainer.dump_eval_results = dump_eval_results
    config.trainer.dump_grader_report = True
    config.generator.eval_n_samples_per_prompt = 1
    OmegaConf.update(config, "runtime", {"attempt_id": "eval-attempt", "model": "test-policy"}, force_add=True)
    task = text_task("validation-task")
    row = task_input(lowered_task(task), metric_class="script", data_source="validation")
    identity = TaskEvaluationIdentity(strata=TaskStrata(family="math", source="fixture"))
    row = replace(
        row, metadata=replace(row.metadata, evaluation_identity=identity, task_id=task.id, subset_id="math")
    )
    loader = StatefulDataLoader([{"input": row}], collate_fn=list)
    tokenizer = SimpleNamespace(eos_token_id=2, decode=lambda _tokens: "answer")
    projection = WholeTaskProjection(config.generator, tokenizer)
    response = TrainingRollout(
        task_id="validation-task",
        messages=({"role": "assistant", "content": "answer"},),
        prompt_token_ids=(1,),
        response_token_ids=(2,),
        loss_mask=(1,),
        logprobs=(-0.1,),
        grade=GradeResult(Outcome.GRADED, 1.0),
        stop_reason="stop",
    )

    async def run(request):
        return projection.project([response], request)

    async with EvaluationPool(concurrency=1) as pool:
        await evaluate(loader, SimpleNamespace(run=run), config, 0, tokenizer, evaluation_pool=pool)
        named_loader = StatefulDataLoader([{"input": row}], collate_fn=list)
        named_config = evaluation_profile_config(config, EvaluationProfile())
        await evaluate(
            named_loader, SimpleNamespace(run=run), named_config, 0, tokenizer, val_set_name="named", evaluation_pool=pool
        )

    [saved] = read_evaluations(str(tmp_path), attempt_id="eval-attempt", step=0, evaluation="eval/")
    assert saved.task_id == task.id
    assert saved.data_source == "validation"
    assert saved.strata == identity.strata
    assert saved.model == "test-policy"
    [answer] = saved.answers
    assert answer.response_token_count == 1
    report = json.loads((tmp_path / "grader_report.json").read_text())
    assert set(report["evaluation"]) == {"0", "named/0"}
    assert report["evaluation"]["named/0"][0]["subset_id"] == "math"
    assert {
        key: [(row["task_id"], row["success_rate"]) for row in rows]
        for key, rows in report["evaluation_tasks"].items()
    } == {"0": [(task.id, 1.0)], "named/0": [(task.id, 1.0)]}

    traces = list(iter_evaluation_traces(str(tmp_path), attempt_id="eval-attempt", step=0))
    if not dump_eval_results:
        assert not traces
        return
    trace, named = traces
    assert (trace.evaluation, named.evaluation) == ("eval/", "eval/named/")
    assert trace.task_id == named.task_id == task.id
    assert (trace.prompt_token_ids, trace.response_token_ids) == ([1], [2])
    assert json.loads(trace.messages_json) == [{"role": "assistant", "content": "answer"}]
    assert (trace.verification.status, trace.verification.score) == ("verified", 1.0)


def test_task_timings_survive_projection_concatenation_and_row_selection():
    projection_args = get_default_config().generator, SimpleNamespace(eos_token_id=2)
    inputs, rollouts = [], []
    turn = ModelTurn(
        message={"role": "assistant", "content": "answer"},
        prompt_token_ids=(1,),
        response_token_ids=(2,),
        logprobs=(-0.1,),
        stop_reason="stop",
    )
    for index, duration in enumerate((1.0, 3.0, 5.0, 101.0, None)):
        turn_count = 1 if duration == 101.0 else 2
        task = text_task(str(index)).model_copy(
            update={
                "grader": ScriptGrader(
                    argv=("true",), placement=GraderMachine(environment=NATIVE_ENVIRONMENT), reward=ExitCodeReward()
                )
            }
        )
        inputs.append(
            task_input(
                lowered_task(task, verifier=True),
                metric_class="taskcompendium" if index % 2 else "other",
            )
        )
        rollouts.append(
            TrainingRollout(
                task_id=task.id,
                messages=(),
                prompt_token_ids=(1,),
                response_token_ids=(2,) * turn_count,
                loss_mask=(1,) * turn_count,
                logprobs=(-0.1,) * turn_count,
                grade=GradeResult(Outcome.GRADED, 1.0),
                stop_reason="stop",
                steps=tuple(
                    TrainingStep(
                        turn,
                        TrainingTransition(done=last, reward=float(last)),
                        i,
                        i,
                    )
                    for i, last in enumerate((False,) * (turn_count - 1) + (True,))
                ),
                metrics={} if duration is None else {"timing/grading": duration, "timing/setup": duration - 1},
            )
        )
    ids = tuple(TrajectoryID(str(i), 0) for i in range(len(inputs)))
    request = TaskRequestBatch(rows=tuple(inputs), trajectory_ids=ids)
    whole = WholeTaskProjection(*projection_args)
    batches = [
        whole.project(rollouts[part], replace(request, rows=request.rows[part], trajectory_ids=ids[part]))
        for part in (slice(0, 1), slice(1, None))
    ]
    combined = concatenate_trajectory_batches(batches)
    combined = concatenate_trajectory_batches([combined])
    stepped = StepTaskProjection(*projection_args).project(rollouts, request)
    for batch in (combined, stepped):
        for metrics in (batch["rollout_metrics"], evaluation_response_metrics(batch)):
            assert {key: metrics[f"timing/grading/{key}"] for key in ("mean", "p50", "p95", "max")} == pytest.approx(
                {"mean": 27.5, "p50": 4.0, "p95": 86.6, "max": 101.0}
            )
            assert metrics["timing/setup/mean"] == 26.5
            assert metrics["timing/setup/p50"] == 3.0
            assert metrics["timing/setup/p95"] == pytest.approx(85.6)
            assert not any(key.startswith("environment/timing/") for key in metrics)
            assert not {"timing/grading", "timing/setup"} & metrics.keys()
    first_turns = filter_trajectory_batch(
        stepped, [index for index, last in enumerate(stepped["is_last_step"]) if not last]
    )
    assert not any(key.startswith(("timing/grading/", "timing/setup/")) for key in first_turns["rollout_metrics"])
