# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FrontierScience admits each problem with the reply budget its prompt leaves in the window."""

import json

import pytest
from taskcompendium.evaluation.selection import select_cases

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.publication_cases import published_corpus

WINDOW = 4096
PROMPT_WORDS = 1000
# ContextPolicy's default context_reserve.
CONTEXT_RESERVE = 64


class WordTokenizer:
    def encode(self, text, *, add_special_tokens=False):
        return [0] * len(text.split())

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt, return_dict=False, **kwargs):
        return [0] * sum(len(message["content"].split()) for message in conversation)


def write_rows(file):
    row = {"problem": "word " * PROMPT_WORDS, "answer": "42", "subject": "physics", "task_group_id": "g0"}
    file.write_text(json.dumps(row) + "\n")


@pytest.mark.parametrize("name", ["frontierscience-olympiad", "frontierscience-research"])
def test_an_uncapped_run_admits_a_problem_with_the_window_its_prompt_leaves(name, tmp_path, monkeypatch):
    [source] = evaluation_benchmarks()[name].resolve()
    root = published_corpus(source, write_rows, tmp_path, monkeypatch, 1)
    protocol = source.config.protocol.model_copy(update={"expected_population": 1})
    # With no run cap, the run's reply budget is the window less one token.
    [decision] = select_cases(
        root,
        protocol,
        dataset_id=name,
        context_window=WINDOW,
        max_tokens=WINDOW - 1,
        limit=None,
        tokenizer=WordTokenizer(),
    )
    assert decision.case is not None
    assert decision.record.prompt_tokens == PROMPT_WORDS
    assert decision.record.max_tokens == WINDOW - PROMPT_WORDS - CONTEXT_RESERVE
