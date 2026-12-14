"""Hosted policies use the production task worker without generating trainable evidence."""

import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cloud.iris.check_tasks import check_config
from finestore.rl.rollouts import read_rollout
from finestore.rl.run_records import EVAL_ONLY_STEP, run_records_root
from omegaconf import OmegaConf, open_dict
from openai import AsyncOpenAI
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel
from skyrl_train.dataset.tasks import SourceTaskDataset
from skyrl_train.rollouts.task_worker import TaskRolloutWorkerSpec
from skyrl_train.rollouts.workers import WorkerShard
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch
from taskcompendium.grader import verifyit_package
from tests.cpu.task_specs import text_task
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from verifyit.spec import NumericSpec


@pytest.fixture
def message_check(tmp_path: Path):
    config = check_config(None, StoragePath(str(tmp_path / "records")), None)
    with open_dict(config):
        config.runtime = {"attempt_id": "endpoint-check", "run_id": "endpoint-check"}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message.content }} {% endfor %}",
    )
    task = text_task().model_copy(update={"grader": verifyit_package(NumericSpec("12", 0, 0)).grader})
    path = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json()}]), path)
    sessions = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
    dataset = SourceTaskDataset([str(path)], tokenizer, 128, environment_configs=sessions, num_workers=1)
    rows = tuple(row["input"] for row in dataset.collate_fn(list(dataset)))
    return config, tokenizer, TaskRequestBatch(rows, batch_metadata=BatchMetadata(None, "eval"))


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,reward", [("12", 1.0), ("13", 0.0)])
async def test_hosted_policy_preserves_native_grading_and_eval_archive(message_check, answer, reward):
    config, tokenizer, request = message_check
    requests = []

    def endpoint(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-check",
                "object": "chat.completion",
                "created": 0,
                "model": "hosted-policy",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            },
        )

    async with AsyncOpenAI(
        base_url="https://policy.example/v1",
        api_key="fixture",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint)),
    ) as client:
        worker = TaskRolloutWorkerSpec.from_config(config, []).build(
            tokenizer, WorkerShard(0, 1), message_model=ChatModel(client, "hosted-policy", max_tokens=1024)
        )
        try:
            (result,) = await worker.generate(request)
        finally:
            await worker.shutdown()
    assert result.grade.reward == reward
    assert result.failure is None
    assert result.prompt_token_ids == result.response_token_ids == result.loss_mask == ()
    assert result.logprobs is None
    assert requests[0]["model"] == "hosted-policy"
    assert requests[0]["messages"][0]["content"] == "Question"
    record = read_rollout(
        run_records_root(str(config.trainer.export_path)), attempt_id="endpoint-check", rollout_id=result.rollout_id
    )
    assert record is not None
    assert record.attempt.phase == "eval"
    assert record.attempt.evaluation_step == EVAL_ONLY_STEP
    assert record.attempt.outcome.reward == reward


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["train", "project"])
async def test_message_only_worker_refuses_training_before_model_io(message_check, operation):
    config, tokenizer, request = message_check

    def endpoint(_request: httpx.Request) -> httpx.Response:
        pytest.fail("A non-trainable task check must fail before requesting model work")

    async with AsyncOpenAI(
        base_url="https://policy.example/v1",
        api_key="fixture",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint)),
    ) as client:
        worker = TaskRolloutWorkerSpec.from_config(config, []).build(
            tokenizer, WorkerShard(0, 1), message_model=ChatModel(client, "hosted-policy", max_tokens=1024)
        )
        try:
            with pytest.raises(ValueError, match="training"):
                if operation == "train":
                    await worker.generate(TaskRequestBatch(request.rows, batch_metadata=BatchMetadata(None, "train")))
                else:
                    await worker.run(request)
        finally:
            await worker.shutdown()
