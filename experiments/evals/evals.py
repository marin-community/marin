# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Curated checkpoint menus and direct harness adapters for data-mixing experiments."""

import logging
from collections.abc import Sequence

from evalrecords.records import EvaluationSelection
from fray.types import ResourceConfig
from marin.evaluation.evaluation_config import EvalTaskConfig, EvaluationConfig
from marin.evaluation.hardware import AcceleratorChoice
from marin.evaluation.model_config import ServeConfig
from marin.evaluation.run import evaluate
from marin.execution.remote import remote
from marin.execution.types import ExecutorStep, InputName, output_path_of, this_output_path, versioned

from experiments.evals.evaluation import DEFAULT_ACCELERATOR, EvalGroup

CORE = (
    EvaluationSelection(benchmark="agieval-lsat-ar", protocol="likelihood", num_fewshot=3),
    EvaluationSelection(benchmark="arc-easy", protocol="harness", num_fewshot=10),
    EvaluationSelection(benchmark="arc-challenge", protocol="harness", num_fewshot=10),
    EvaluationSelection(benchmark="boolq", protocol="harness", num_fewshot=10),
    EvaluationSelection(benchmark="commonsense-qa", protocol="likelihood", num_fewshot=10),
    EvaluationSelection(benchmark="copa", protocol="likelihood", num_fewshot=0),
    EvaluationSelection(benchmark="hellaswag", protocol="harness", num_fewshot=0),
    EvaluationSelection(benchmark="hellaswag", protocol="harness", num_fewshot=10),
    EvaluationSelection(benchmark="lambada", protocol="harness"),
    EvaluationSelection(benchmark="openbookqa", protocol="harness", num_fewshot=0),
    EvaluationSelection(benchmark="piqa", protocol="harness", num_fewshot=10),
    EvaluationSelection(benchmark="wsc273", protocol="likelihood", num_fewshot=0),
    EvaluationSelection(benchmark="winogrande", protocol="harness", num_fewshot=0),
)

logger = logging.getLogger(__name__)

EVAL_DEPENDENCY_GROUPS = ["lm_eval", "vllm", "tpu"]
LEVANTER_EVAL_DEPENDENCY_GROUPS = ["lm_eval", "tpu"]

LM_EVAL_CODE_ENV_VARS: dict[str, str] = {
    "HF_ALLOW_CODE_EVAL": "1",
}
TPU_VLLM_ENV_VARS: dict[str, str] = {
    "MARIN_VLLM_MODE": "native",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    "VLLM_TPU_DISABLE_TOPK_TOPP_OPTIMIZATION": "1",
    "VLLM_TPU_SKIP_PRECOMPILE": "1",
}


def _is_tpu_resource(resource_config: ResourceConfig | None) -> bool:
    if resource_config is None:
        return False
    return getattr(getattr(resource_config, "device", None), "kind", None) == "tpu"


def _needs_code_eval(evals: Sequence[EvalTaskConfig]) -> bool:
    return any(task.name == "humaneval" for task in evals)


def _lm_eval_env_vars(
    resource_config: ResourceConfig | None,
    evals: Sequence[EvalTaskConfig],
    env_vars: dict[str, str] | None,
) -> dict[str, str]:
    merged = dict(LM_EVAL_CODE_ENV_VARS) if _needs_code_eval(evals) else {}
    if _is_tpu_resource(resource_config):
        merged.update(TPU_VLLM_ENV_VARS)
    if env_vars:
        merged.update(env_vars)
    return merged


def evaluate_lm_evaluation_harness(
    model_name: str,
    model_path: str,
    evals: list[EvalTaskConfig],
    max_eval_instances: int | None = None,
    engine_kwargs: dict | None = None,
    generation_params: dict | None = None,
    resource_config: ResourceConfig | None = None,
    apply_chat_template: bool = False,
    wandb_tags: list[str] | None = None,
    discover_latest_checkpoint: bool = True,
    env_vars: dict[str, str] | None = None,
) -> ExecutorStep:
    """Create a legacy served LM Evaluation Harness step."""
    resources = resource_config or ResourceConfig.with_cpu()
    return ExecutorStep(
        name=f"evaluation/lm_evaluation_harness/{model_name}",
        fn=remote(
            evaluate,
            resources=resources,
            env_vars=_lm_eval_env_vars(resources, evals, env_vars),
            pip_dependency_groups=EVAL_DEPENDENCY_GROUPS,
        ),
        config=EvaluationConfig(
            evaluator="lm_evaluation_harness",
            model_name=model_name,
            model_path=model_path,
            evaluation_path=this_output_path(),
            evals=evals,
            max_eval_instances=max_eval_instances,
            discover_latest_checkpoint=discover_latest_checkpoint,
            engine_kwargs=engine_kwargs,
            generation_params=generation_params,
            resource_config=resources,
            apply_chat_template=apply_chat_template,
            wandb_tags=wandb_tags,
        ),
    )


def _infer_model_name_for_path(model_path: str) -> str:
    model_path = model_path.rstrip("/")
    return "_".join(model_path.split("/")[-2:])


def extract_model_name_and_path(step: ExecutorStep | InputName | str) -> tuple[str, InputName | str]:
    """Extract a stable model name and HF path from a legacy executor input."""
    if isinstance(step, ExecutorStep):
        return step.name, output_path_of(step, "hf")
    if isinstance(step, InputName):
        if step.step is None:
            if step.name is None:
                raise ValueError("Invalid InputName: both `step` and `name` are None.")
            return _infer_model_name_for_path(step.name), step.name
        model_path = step if step.name is not None else output_path_of(step.step, "hf")
        return step.step.name, model_path
    if isinstance(step, str):
        return _infer_model_name_for_path(step), step
    raise ValueError(f"Invalid step type: {step}")


def evaluate_levanter_lm_evaluation_harness(
    model_name: str,
    model_path: str,
    evals: list[EvalTaskConfig],
    resource_config: ResourceConfig,
    max_eval_instances: int | None = None,
    apply_chat_template: bool = False,
    discover_latest_checkpoint: bool = True,
    eval_datasets_cache_path: str | None = None,
    eval_datasets_cache_dependency: InputName | str | None = None,
    log_samples: bool = False,
    sample_log_all: bool = False,
    max_logged_samples_per_task: int | None = None,
    sample_smooth_metrics: bool = False,
    drop_samples_after_metrics: bool = False,
    use_wandb_tracker: bool = True,
) -> ExecutorStep:
    """Create a legacy direct-Levanter LM Evaluation Harness step."""
    logger.info("Running evals on the following tasks: %s", evals)
    return ExecutorStep(
        name=f"evaluation/lm_evaluation_harness_levanter/lmeval_debug_{model_name}",
        fn=remote(
            evaluate,
            resources=resource_config,
            pip_dependency_groups=LEVANTER_EVAL_DEPENDENCY_GROUPS,
        ),
        config=EvaluationConfig(
            evaluator="levanter_lm_evaluation_harness",
            model_name=None,
            model_path=model_path,
            evaluation_path=this_output_path(),
            evals=versioned(evals),
            discover_latest_checkpoint=discover_latest_checkpoint,
            max_eval_instances=versioned(max_eval_instances),
            resource_config=resource_config,
            apply_chat_template=apply_chat_template,
            eval_datasets_cache_path=versioned(eval_datasets_cache_path),
            eval_datasets_cache_dependency=eval_datasets_cache_dependency,
            log_samples=log_samples,
            sample_log_all=sample_log_all,
            max_logged_samples_per_task=versioned(max_logged_samples_per_task),
            sample_smooth_metrics=sample_smooth_metrics,
            drop_samples_after_metrics=drop_samples_after_metrics,
            use_wandb_tracker=use_wandb_tracker,
        ),
    )


def core_evals(serve: ServeConfig | None = None, accelerator: AcceleratorChoice | None = None) -> list[EvalGroup]:
    return [
        EvalGroup(
            name="core",
            evals=CORE,
            serve=serve or ServeConfig(),
            accelerator=accelerator or DEFAULT_ACCELERATOR,
        )
    ]


def key_evals(
    serve: ServeConfig | None = None, accelerator: AcceleratorChoice | None = None, max_eval_instances: int | None = None
) -> list[EvalGroup]:
    serving = serve or ServeConfig()
    hardware = accelerator or DEFAULT_ACCELERATOR
    return [
        EvalGroup(
            name="key_generation",
            evals=(
                EvaluationSelection(benchmark="ifeval", protocol="evalchemy"),
                EvaluationSelection(benchmark="gsm8k", protocol="cot", num_fewshot=8),
                EvaluationSelection(benchmark="drop", protocol="harness", num_fewshot=0),
                EvaluationSelection(benchmark="humaneval", protocol="evalchemy", num_fewshot=10),
                EvaluationSelection(benchmark="bbh", protocol="cot", num_fewshot=3),
                EvaluationSelection(benchmark="hendrycks-math", protocol="cot", num_fewshot=4),
            ),
            serve=serving,
            accelerator=hardware,
            max_tokens=4096,
            limit=max_eval_instances,
        ),
        EvalGroup(
            name="key_multiple_choice",
            evals=(
                EvaluationSelection(benchmark="mmlu", protocol="harness", num_fewshot=0),
                EvaluationSelection(benchmark="mmlu", protocol="harness", num_fewshot=5),
                EvaluationSelection(benchmark="truthfulqa", protocol="harness", num_fewshot=6),
            ),
            serve=serving,
            accelerator=hardware,
            limit=max_eval_instances,
        ),
    ]


def base_model_evals(
    serve: ServeConfig | None = None,
    accelerator: AcceleratorChoice | None = None,
    run_generation_evals: bool = True,
    discover_latest_checkpoint: bool = True,
) -> list[EvalGroup]:
    serving = serve or ServeConfig()
    hardware = accelerator or DEFAULT_ACCELERATOR
    selections = [
        (
            "core_leaderboard",
            (
                EvaluationSelection(benchmark="bbh", protocol="likelihood", num_fewshot=3),
                EvaluationSelection(benchmark="gpqa", protocol="likelihood", num_fewshot=0),
                *CORE,
            ),
        ),
        ("mmlu_0shot", (EvaluationSelection(benchmark="mmlu", protocol="harness", num_fewshot=0),)),
        ("mmlu_5shot", (EvaluationSelection(benchmark="mmlu", protocol="harness", num_fewshot=5),)),
        ("mmlu_pro_5shot", (EvaluationSelection(benchmark="mmlu-pro", protocol="likelihood", num_fewshot=5),)),
    ]
    if run_generation_evals:
        selections.append(
            (
                "base_generation",
                (
                    EvaluationSelection(benchmark="bbh", protocol="cot", num_fewshot=3),
                    EvaluationSelection(benchmark="gsm8k", protocol="cot", num_fewshot=8),
                    EvaluationSelection(benchmark="nq-open", protocol="harness", num_fewshot=0),
                    EvaluationSelection(benchmark="triviaqa", protocol="harness", num_fewshot=0),
                ),
            )
        )
    return [
        EvalGroup(
            name=name,
            evals=evals,
            serve=serving,
            accelerator=hardware,
            discover_latest_checkpoint=discover_latest_checkpoint,
            max_tokens=4096 if name == "base_generation" else None,
        )
        for name, evals in selections
    ]
