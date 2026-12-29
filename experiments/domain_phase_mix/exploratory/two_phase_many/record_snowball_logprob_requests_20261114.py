# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the swarm pipeline's logprob requests for the two target tasks, in the 67B scorer's request format.

The 840-run swarm and the mixture/proportional ladder scored ``logprob_gsm8k_5shot`` and
``logprob_humaneval_10shot`` with ``experiments/grug/moe/eval_logprob.py`` on
``origin/codex/grug-moe-aux-perturbations`` (commit 77a02837c2), which builds the tasks from the inlined dicts of
``experiments/exp1337_eval_suite.py`` and runs lm-eval from ``Helw150/lm-evaluation-harness`` at 433a01666dde. This
script repeats that pipeline's task construction and tokenization with a model that records each request, then
writes the token rows the way ``lm_eval_mcq_record_replay.py`` does on ``origin/larry/67b-a2b-open-model-bpb-eval``,
so ``eval_67b_a2b_lm_eval_mcq.py`` can score them with a 67B-A2B checkpoint.

Run from the repository root, with a checkout of the pinned lm-eval fork first on the path::

    PYTHONPATH=<lm-evaluation-harness checkout>:. uv run --offline --no-sync python \
        experiments/domain_phase_mix/exploratory/two_phase_many/record_snowball_logprob_requests_20261114.py \
        <lm-evaluation-harness checkout> <output directory>
"""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import lm_eval
import numpy as np
from levanter.tokenizers import load_tokenizer
from lm_eval import evaluator
from lm_eval.api.model import LM
from lm_eval.tasks import TaskManager, get_task_dict

from experiments.marin_tokenizer import marin_tokenizer

LM_EVAL_COMMIT = "433a01666dded5e3b5a261bb3688ad38607c0e8c"
MAX_SEQ_LEN = 4096  # the ladder models' context, and the 67B scorer's MAX_LENGTH
MAX_CONT_LEN = 256  # GrugLogprobEvalConfig.max_cont_len in the swarm pipeline
METRICS = [
    {"metric": "bpb", "aggregation": "mean", "higher_is_better": False},
    {"metric": "nll", "aggregation": "mean", "higher_is_better": False},
]
# name, shots, and task_kwargs exactly as in experiments/exp1337_eval_suite.py LOGPROB_TASKS.
TASKS: tuple[tuple[str, int, dict], ...] = (
    (
        "logprob_gsm8k_5shot",
        5,
        {
            "tag": ["logprob_generative", "math_word_problems"],
            "dataset_path": "openai/gsm8k",
            "dataset_name": "main",
            "output_type": "loglikelihood",
            "training_split": "train",
            "fewshot_split": "train",
            "test_split": "test",
            "doc_to_text": "Question: {{question}}\nAnswer:",
            "doc_to_target": " {{answer}}",
            "metric_list": METRICS,
            "metadata": {"version": 1.0},
        },
    ),
    (
        "logprob_humaneval_10shot",
        10,
        {
            "tag": ["logprob_generative", "code"],
            "dataset_path": "openai/openai_humaneval",
            "output_type": "loglikelihood",
            "test_split": "test",
            "doc_to_text": "{{prompt}}",
            "doc_to_target": "{{canonical_solution}}",
            "metric_list": METRICS,
            "metadata": {"version": 1.0},
        },
    ),
)


class RecordingLM(LM):
    """Keeps every loglikelihood request and returns placeholder scores."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list = []

    def loglikelihood(self, requests):
        self.requests.extend(requests)
        return [(0.0, False)] * len(requests)

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    def generate_until(self, requests):
        raise NotImplementedError


def apply_task_field(task_dict: dict, key: str, value) -> None:
    """Set ``key`` on each leaf task after construction, as the swarm pipeline's ``_apply_task_field`` does."""
    for v in task_dict.values():
        if hasattr(v, "set_config"):
            v.set_config(key=key, value=value)
        elif isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], dict):
            apply_task_field(v[1], key, value)
        elif isinstance(v, dict):
            apply_task_field(v, key, value)


def leaf_tasks(task_dict: dict) -> list:
    leaves = []
    for v in task_dict.values():
        if hasattr(v, "set_config"):
            leaves.append(v)
        elif isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], dict):
            leaves.extend(leaf_tasks(v[1]))
        elif isinstance(v, dict):
            leaves.extend(leaf_tasks(v))
    return leaves


def placeholder_results(doc, results) -> dict[str, float]:
    return {"bpb": 0.0, "nll": 0.0}


def tokenize_request(prompt: str, continuation: str, tokenizer) -> tuple[list[int], int, int, bool]:
    """Token row, continuation start, untruncated target length and left-truncation flag (``_tokenize_request``)."""
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
    cont_ids = list(tokenizer.encode(continuation, add_special_tokens=False))
    target_tokens = len(cont_ids)
    if target_tokens == 0:
        raise ValueError(f"Continuation tokenized to empty string: {continuation!r}")
    cont_ids = cont_ids[:MAX_CONT_LEN]
    full_ids = prompt_ids + cont_ids
    if len(full_ids) > MAX_SEQ_LEN:
        return full_ids[-MAX_SEQ_LEN:], MAX_SEQ_LEN - len(cont_ids), target_tokens, True
    return full_ids, len(prompt_ids), target_tokens, False


def rows_digest(tokens: np.ndarray, offsets: np.ndarray, ctxlens: np.ndarray) -> str:
    """The digest ``lm_eval_mcq_record_replay.py`` writes and the 67B scorer copies into its output."""
    h = hashlib.sha256()
    for a in (tokens, offsets, ctxlens):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def record_task(name: str, num_fewshot: int, task_kwargs: dict, tokenizer, out_dir: Path) -> dict:
    task_dict = get_task_dict([{"task": name, **task_kwargs, "task_alias": name}], task_manager=TaskManager())
    apply_task_field(task_dict, "num_fewshot", num_fewshot)
    apply_task_field(task_dict, "task_alias", name)
    (task,) = leaf_tasks(task_dict)
    task._config.process_results = placeholder_results
    lm = RecordingLM()
    evaluator.evaluate(lm=lm, task_dict=task_dict, limit=None, log_samples=False)

    rows, ctxlens, details, texts = [], [], [], []
    for request in lm.requests:
        prompt, continuation = request.args
        target = str(task.doc_to_target(request.doc))
        assert continuation == target, (name, request.doc_id)
        row, ctxlen, target_tokens, left_truncated = tokenize_request(prompt, continuation, tokenizer)
        rows.append(row)
        ctxlens.append(ctxlen)
        details.append(
            {
                "doc_id": int(request.doc_id),
                "target_bytes": len(target.encode("utf-8")),
                "target_tokens": target_tokens,
                "scored_tokens": len(row) - ctxlen,
                "row_tokens": len(row),
                "left_truncated": left_truncated,
            }
        )
        texts.append({"doc_id": int(request.doc_id), "context": prompt, "continuation": continuation})

    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in rows])
    tokens = np.fromiter((t for r in rows for t in r), dtype=np.int32, count=int(offsets[-1]))
    ctxlen_array = np.asarray(ctxlens, dtype=np.int32)
    lengths = np.diff(offsets)
    assert lengths.max() <= MAX_SEQ_LEN and (ctxlen_array > 0).all() and (lengths > ctxlen_array).all()
    assert len({d["doc_id"] for d in details}) == len(details)

    buffer = io.BytesIO()
    np.savez_compressed(buffer, tokens=tokens, offsets=offsets, ctxlens=ctxlen_array)
    (out_dir / f"{name}.npz").write_bytes(buffer.getvalue())
    meta = {
        "task": name,
        "num_fewshot": num_fewshot,
        "rows": len(rows),
        "tokens": int(offsets[-1]),
        "max_row": int(lengths.max()),
        "digest": rows_digest(tokens, offsets, ctxlen_array),
        "max_seq_len": MAX_SEQ_LEN,
        "max_cont_len": MAX_CONT_LEN,
        "left_truncated_rows": sum(d["left_truncated"] for d in details),
        "targets_cut_at_max_cont_len": sum(d["target_tokens"] > MAX_CONT_LEN for d in details),
        "rows_starting_with_bos": sum(row[0] == tokenizer.bos_token_id for row in rows),
        "tokenizer": marin_tokenizer,
        "lm_eval_commit": LM_EVAL_COMMIT,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta))
    (out_dir / f"{name}_rows.jsonl").write_text("".join(json.dumps(d) + "\n" for d in details))
    (out_dir / f"{name}_text.jsonl").write_text("".join(json.dumps(t) + "\n" for t in texts))
    return meta


def main() -> None:
    fork, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    module_file = lm_eval.__file__
    assert module_file is not None and Path(module_file).resolve().is_relative_to(fork), module_file
    head = subprocess.run(["git", "-C", str(fork), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert head.stdout.strip() == LM_EVAL_COMMIT, head.stdout
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(marin_tokenizer)
    for name, num_fewshot, task_kwargs in TASKS:
        print(json.dumps(record_task(name, num_fewshot, task_kwargs, tokenizer, out_dir)))


if __name__ == "__main__":
    main()
