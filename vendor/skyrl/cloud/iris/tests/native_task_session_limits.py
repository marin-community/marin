# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from cloud.iris import launch_config
from cloud.iris.config_cli import verify_checkout
from skyrl_train.dataset import tasks
from skyrl_train.entrypoints.main_base import BasePPOExp
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from tests.cpu.task_specs import NATIVE_ENVIRONMENT, text_task


def main() -> None:
    verify_checkout(Path(sys.argv[1]), launch_config, tasks)
    launches = [Path(path) for path in sys.argv[2:]]
    dataset_path = launches[0].with_name("turn-limit-tasks.parquet")
    calibforge = text_task("calibforge", source="smartie-calibforge-rebuilt").model_copy(
        update={"tags": ("agentic",), "environment_requirements": NATIVE_ENVIRONMENT}
    )
    calendar = text_task("calendar", source="open-thoughts/TaskTrove")
    pq.write_table(pa.table({"task_spec": [task.model_dump_json() for task in (calibforge, calendar)]}), dataset_path)
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template="{{ messages[0]['content'] }}",
    )
    limits = []
    for path in launches:
        cfg = launch_config.load_launch_config(path).skyrl
        dataset = BasePPOExp.task_dataset(SimpleNamespace(cfg=cfg, tokenizer=tokenizer), [str(dataset_path)])
        inputs = dataset.collate_fn([dataset[i] for i in range(len(dataset))])
        limits.append({row["input"].spec.task.id: row["input"].spec.limits.max_turns for row in inputs})
    print(json.dumps(limits))


if __name__ == "__main__":
    main()
