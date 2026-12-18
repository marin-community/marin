# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""

import argparse
import re
import os

import datasets
from taskcompendium.convert.answers import math_answer_task, source_row
from taskcompendium.pipeline.models import ImportRejection

DATASET = "openai/gsm8k"
SOURCE = "skyrl-example-gsm8k"
SOURCE_REVISION = "skyrl-example-gsm8k-v1"
IMPORTER_REVISION = "skyrl-answer-task-v1"


def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="~/data/gsm8k")

    args = parser.parse_args()

    args.output_dir = os.path.expanduser(args.output_dir)

    dataset = datasets.load_dataset(DATASET, "main")

    train_dataset = dataset["train"]
    val_dataset = dataset["test"]

    instruction_following = 'Let\'s think step by step and output the final answer after "####".'

    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            question = example.pop("question") + " " + instruction_following
            solution = extract_solution(example.pop("answer"))
            task = math_answer_task(
                source_row(SOURCE, SOURCE_REVISION, idx, IMPORTER_REVISION), prompt=question, answer=solution
            )
            if isinstance(task, ImportRejection):
                raise ValueError(f"GSM8K row {split}/{idx} is unusable: {task.reason}")
            return {"task_spec": task.model_dump_json(), "data_source": DATASET, "split": split}

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    val_dataset = val_dataset.map(function=make_map_fn("test"), with_indices=True)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    train_dataset.to_parquet(os.path.join(output_dir, "train.parquet"))
    val_dataset.to_parquet(os.path.join(output_dir, "validation.parquet"))
