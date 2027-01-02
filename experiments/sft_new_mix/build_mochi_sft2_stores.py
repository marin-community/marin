# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build fresh in-region Mochi-tokenized Levanter TreeCaches for Mochi SFT2.

Every store is rendered and tokenized from its pinned raw Hugging Face source using Mochi's pinned
tokenizer (marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09) and
MARIN_CHAT_TEMPLATE. No Snowball token caches are reused.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from huggingface_hub import HfApi, hf_hub_download
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.store.cache import (
    CacheLedger,
    SerialCacheWriter,
    TreeCache,
    consolidate_shard_cache_ledgers,
    write_levanter_cache,
)
from levanter.store.tree_store import TreeStore
from levanter.utils.thread_utils import blocking_wait
from marin.datakit.download.goedel_prover_v3 import (
    ANSWER_SEEKING_TURNS_FILE,
    AUDIT_DATASET_ID,
    AUDIT_DIRECTORY,
    AUDIT_REVISION,
    EVAL_OVERLAP_FILE,
    EVAL_OVERLAP_KEYS,
    SUMMARY_TURNS_FILE,
    load_audit_lists,
)
from marin.datakit.download.goedel_prover_v3 import (
    ITERATIONS as GOEDEL_ITERATIONS,
)
from marin.datakit.download.goedel_prover_v3 import (
    REPOSITORY as GOEDEL_REPO,
)
from marin.datakit.download.goedel_prover_v3 import (
    REVISION as GOEDEL_REVISION,
)
from marin.datakit.download.nemotron_lean_upgrade import load_lean_upgrade, upgrade_messages
from marin.datakit.download.nemotron_sft_v3 import NEMOTRON_SFT_V3_REPOSITORIES
from marin.processing.tokenize.tokenize import TokenizeConfig, tokenize
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from transformers import AutoTokenizer, BatchEncoding

from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI
from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    PINNED_INPUTS as LEAN_EVAL_INPUTS,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    THRESHOLD as LEAN_OVERLAP_THRESHOLD,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    eval_problems as lean_eval_problems,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    shingles as lean_shingles,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    statement_key as lean_statement_key,
)
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    _extract_main_lean,
    protected_target,
)
from experiments.sft_new_mix.decontaminate_1005 import read_drop_rows
from experiments.sft_new_mix.scan_sft_stores import (
    all_chunks,
    build_index,
    read_manifest_stores,
    scan_chunks,
    write_drop_list,
    write_index,
)
from experiments.sft_new_mix.scan_sft_stores import (
    collect as collect_scan,
)
from experiments.sft_new_mix.sources import (
    LEAN_UPGRADE_DATASET_ID,
    LEAN_UPGRADE_FILE,
    LEAN_UPGRADE_REVISION,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_ROOT = "s3://marin-us-east-08a/marin/experiments/mochi-sft2/stores"
RECEIPT_FILENAME = "receipt.json"
TOKENIZER_SUBDIR = "_tokenizer"
PHASE3_RAW_SUBDIR = "phase3-pooled-nmax-raw"
SEQ_LEN = 262_144
PACK = 256
BOS_ID = 128000
EOS_ID = 128001
EOT_ID = 128009
MSG_START_ID = 128006
ASSISTANT_PREFIX = (128006, 78191, 128007, 198)

STORE_SUBDIRS = {
    "sft/mochisft2/phase3-pooled-nmax": "phase3-pooled-nmax",
    "sft/mochisft2/phase3-terminal-bench": "phase3-terminal-bench",
    "sft/mochisft2/phase3-tb-science-lite": "phase3-tb-science-lite",
    "sft/mochisft2/phase1-n31623": "phase1-n31623",
    "sft/mochisft2/lean-arm3-goedel": "lean-arm3-goedel",
    "sft/mochisft2/lean-arm3-nemotron": "lean-arm3-nemotron",
    "sft/mochisft2/bigmochi-trace-repair": "bigmochi-trace-repair",
}

EXEMPLAR = {
    "input_ids": np.zeros((0,), dtype=np.int32),
    "assistant_masks": np.zeros((0,), dtype=np.int32),
}

# Pinned raw sources
REPAIR_REPO = "open-athena/bigmochi-trace-repair"
REPAIR_REV = "cd45daa17caf002e7b8892eb81f38dd7bf7a1d0a"

PHASE1_REPO = "open-thoughts/OpenThoughts-Agent-SFT-100K"
PHASE1_REV = "45fb28fcc38d352133cb28a1c8a43a2f14fea97b"
PHASE1_SIZE = 31_623
PHASE1_SEED = "snowball-sft-scaling-134-v1"

PHASE3_REPO = "ricdomolm/deepseek-synthetic"
PHASE3_REV = "68135eb233746d430197a9cc2da295a4e4409857"
PHASE3_SPLIT_SHARDS: dict[str, int] = {
    "deepswe": 3,
    "swebench_pro": 2,
    "swebench_science": 1,
    "paperbench": 2,
    "imo_answerbench": 1,
    "imo_proofbench": 1,
    "healthbench": 1,
}
PHASE3_ADDED_SPLITS: dict[str, str] = {
    "terminal_bench": "phase3-terminal-bench",
    "tb_science_lite": "phase3-tb-science-lite",
}
TB_SCIENCE_0_1_TARBALL_URL = "https://github.com/harbor-framework/terminal-bench-science/archive/refs/tags/v0.1.0.tar.gz"
TB_SCIENCE_0_1_TASK_COUNT = 70
PHASE3_ASSISTANT_WITH_WEIGHTS = """
    {%- set cut = message.get('budget_cut', false) -%}
    {%- set reasoning_cut = cut and message.get('reasoning_content')
          and not message.get('content') and not message.get('tool_calls') -%}
    {%- set response -%}
      {%- if message.get('reasoning_content') -%}
        {{- '<|start_think|>' ~ message.reasoning_content -}}
        {%- if not reasoning_cut -%}{{- '<|end_think|>' -}}{%- endif -%}
      {%- endif -%}
      {{- text(content) | trim -}}
      {{- tool_calls(message.get('tool_calls') or []) -}}
      {%- if not cut -%}{{- '<|eot_id|>' -}}{%- endif -%}
    {%- endset -%}
    {%- if message.get('weight', 1) == 1 -%}
      {% generation %}{{- response -}}{% endgeneration %}
    {%- else -%}
      {{- response -}}
    {%- endif -%}
    {%- if reasoning_cut -%}{{- '<|end_think|>' -}}{%- endif -%}
    {%- if cut -%}{{- '<|eot_id|>' -}}{%- endif -%}
"""

DEFAULT_CONTAM_INDEX = "s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz"
DEFAULT_CONTAM_REFERENCE = "s3://marin-us-east-02a/marin/analysis/contam_report/sft_full_ab_step400407/reference.parquet"

_LEAN_FENCE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class LeanEvalOverlapIndex:
    """Formal statement keys and informal shingle index across the four frozen Lean eval suites."""

    formal_keys: frozenset[str]
    eval_shingles: tuple[frozenset[tuple[str, ...]], ...]
    inverted: dict[tuple[str, ...], list[int]]

    def matches_informal(self, text: str) -> bool:
        cand = lean_shingles(text)
        if not cand:
            return False
        hits: dict[int, int] = {}
        for sh in cand:
            for idx in self.inverted.get(sh, ()):
                hits[idx] = hits.get(idx, 0) + 1
        for idx, inter in hits.items():
            ref = self.eval_shingles[idx]
            union = len(cand) + len(ref) - inter
            if union > 0 and inter / union >= LEAN_OVERLAP_THRESHOLD:
                return True
        return False


def _as_token_ids(encoded: BatchEncoding | list[int]) -> list[int]:
    if isinstance(encoded, BatchEncoding):
        return list(encoded["input_ids"])
    return list(encoded)


def _download_mochi_tokenizer(dst: Path) -> tuple[AutoTokenizer, Path]:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        local = hf_hub_download(
            repo_id=MOCHI_TOKENIZER_URI,
            revision=MOCHI_TOKENIZER_REVISION,
            filename=name,
            repo_type="model",
        )
        (dst / name).write_bytes(Path(local).read_bytes())
    tok = AutoTokenizer.from_pretrained(str(dst))
    if not tok.chat_template:
        tok.chat_template = MARIN_CHAT_TEMPLATE
    return tok, dst


def _mirror_tokenizer_to_s3(tok_dir: Path, output_root: str) -> str:
    tok_s3 = prefix_join(output_root, "_tokenizer")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        dst = StoragePath(tok_s3) / name
        if not dst.exists():
            dst.write_bytes((tok_dir / name).read_bytes(), auto_mkdir=True)
    return tok_s3


def _finalize_tokenized_store(out_dir: str, expected_rows: int, extra_receipt: dict) -> dict:
    train_path = prefix_join(out_dir, "train")
    cache = TreeCache.load(
        train_path,
        {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)},
    )
    if len(cache) != expected_rows:
        raise ValueError(f"Expected {expected_rows} cached rows at {train_path}, got {len(cache)}")
    offsets = blocking_wait(cache.flat_field_document_offsets("input_ids", 0, len(cache)))
    lengths = np.diff(offsets)
    if not np.all((lengths > 0) & (lengths <= SEQ_LEN)):
        raise ValueError(f"Cache {train_path} contains a row outside {SEQ_LEN} context")
    receipt = {
        **extra_receipt,
        "cache_path": out_dir,
        "train_path": train_path,
        "rows": len(cache),
        "total_tokens": int(lengths.sum()),
        "max_length": int(lengths.max()),
        "tokenizer": f"{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    }
    (StoragePath(out_dir) / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _assistant_mask_from_ids(full_ids: list[int], trained_assistant_indices: set[int] | None = None) -> np.ndarray:
    """Compute assistant-only mask from Llama-3/Marin header tokens (128006, 78191, 128007, 198)."""
    n = len(full_ids)
    mask = np.zeros(n, dtype=np.int32)
    msg_starts = [pos for pos, tok in enumerate(full_ids) if tok == MSG_START_ID]
    assistant_idx = 0
    for k, pos in enumerate(msg_starts):
        if pos + 4 <= n and tuple(full_ids[pos : pos + 4]) == ASSISTANT_PREFIX:
            end = msg_starts[k + 1] if k + 1 < len(msg_starts) else n
            if trained_assistant_indices is None or assistant_idx in trained_assistant_indices:
                mask[pos + 4 : end] = 1
            assistant_idx += 1
    return mask


def _write_serial_cache(examples: list[dict[str, np.ndarray]], out_dir: str) -> dict:
    train_dir = prefix_join(out_dir, "train")
    metadata = {"tokenizer": f"{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}"}
    with SerialCacheWriter(train_dir, EXEMPLAR, metadata=metadata) as writer:
        for i in range(0, len(examples), 256):
            writer.write_batch(examples[i : i + 256])
    cache = TreeCache.load(train_dir, EXEMPLAR)
    if len(cache) != len(examples):
        raise ValueError(f"Cache row mismatch at {train_dir}: {len(cache)} != {len(examples)}")
    total_tokens = sum(len(ex["input_ids"]) for ex in examples)
    trained_tokens = sum(int(ex["assistant_masks"].sum()) for ex in examples)
    eot_ok = sum(1 for ex in examples if len(ex["input_ids"]) > 0 and int(ex["input_ids"][-1]) == EOT_ID)
    lengths = sorted(len(ex["input_ids"]) for ex in examples)
    return {
        "cache_path": out_dir,
        "train_path": train_dir,
        "rows": len(examples),
        "total_tokens": total_tokens,
        "trained_tokens": trained_tokens,
        "eot_128009_rows": eot_ok,
        "max_length": lengths[-1] if lengths else 0,
        "p50_length": lengths[len(lengths) // 2] if lengths else 0,
        "p95_length": lengths[int(len(lengths) * 0.95)] if lengths else 0,
        "tokenizer": f"{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    }


def build_repair(output_root: str) -> None:
    """Build Mochi-tokenized TreeCache for open-athena/bigmochi-trace-repair."""
    configure_coreweave_s3()
    with TemporaryDirectory() as tmpdir:
        tok, _ = _download_mochi_tokenizer(Path(tmpdir) / "tokenizer")
        api = HfApi()
        files = sorted(
            f
            for f in api.list_repo_files(repo_id=REPAIR_REPO, revision=REPAIR_REV, repo_type="dataset")
            if f.endswith(".parquet")
        )
        rows = []
        for f in files:
            local = hf_hub_download(repo_id=REPAIR_REPO, revision=REPAIR_REV, filename=f, repo_type="dataset")
            rows.extend(pq.read_table(local).to_pylist())

        examples: list[dict[str, np.ndarray]] = []
        skipped_unverified = 0
        skipped_too_long = 0
        exact_token_parity = 0
        used_stored_mochi_tokens = 0
        used_rendered_messages = 0

        for row in rows:
            if row.get("grade_status") != "graded" or float(row.get("reward") or 0.0) < 1.0:
                skipped_unverified += 1
                continue

            prompt_ids = list(row.get("prompt_token_ids") or [])
            resp_ids = list(row.get("response_token_ids") or [])
            stored_ids = prompt_ids + resp_ids
            msgs = json.loads(row["messages_json"])

            rendered_ids = _as_token_ids(
                tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, enable_thinking=True)
            )
            if stored_ids and rendered_ids == stored_ids:
                exact_token_parity += 1
                ids = rendered_ids
                used_rendered_messages += 1
            elif stored_ids and stored_ids[0] == BOS_ID and stored_ids[-1] == EOT_ID:
                # bigmochi-trace-repair preserves exact Mochi rollout token IDs (including tool schemas).
                ids = stored_ids
                used_stored_mochi_tokens += 1
            elif rendered_ids[-1] == EOT_ID:
                ids = rendered_ids
                used_rendered_messages += 1
            else:
                raise ValueError(
                    f"Repair row {row.get('rollout_id')} has neither valid stored Mochi tokens nor valid render"
                )

            if len(ids) > SEQ_LEN:
                skipped_too_long += 1
                continue

            mask = _assistant_mask_from_ids(ids)
            if int(mask.sum()) == 0:
                raise ValueError(f"Repair row {row.get('rollout_id')} has zero assistant tokens")
            examples.append({"input_ids": np.asarray(ids, dtype=np.int32), "assistant_masks": mask})

        out_dir = prefix_join(output_root, STORE_SUBDIRS["sft/mochisft2/bigmochi-trace-repair"])
        receipt = _write_serial_cache(examples, out_dir)
        receipt.update(
            {
                "source": f"{REPAIR_REPO}@{REPAIR_REV}",
                "input_rows": len(rows),
                "skipped_unverified": skipped_unverified,
                "skipped_too_long": skipped_too_long,
                "exact_token_parity": exact_token_parity,
                "used_rendered_messages": used_rendered_messages,
                "used_stored_mochi_tokens": used_stored_mochi_tokens,
            }
        )
        (StoragePath(out_dir) / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        logger.info("bigmochi-trace-repair complete: %s", json.dumps(receipt, sort_keys=True))


def build_phase1(output_root: str) -> None:
    """Build Mochi-tokenized TreeCache for Phase 1 OT-Agent n31623 from raw HF."""
    configure_coreweave_s3()
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        _, tok_dir = _download_mochi_tokenizer(tmp / "tokenizer")

        ranked: list[tuple[str, int, int]] = []
        shard_paths: list[Path] = []
        for shard in range(10):
            fname = f"data/train-{shard:05d}-of-00010.parquet"
            local = Path(hf_hub_download(repo_id=PHASE1_REPO, revision=PHASE1_REV, filename=fname, repo_type="dataset"))
            shard_paths.append(local)
            pf = pq.ParquetFile(local)
            for batch in pf.iter_batches(batch_size=256, columns=["conversations"]):
                for row in batch.to_pylist():
                    msgs = row["conversations"]
                    ident = hashlib.sha256(_canonical_json(msgs)).hexdigest()
                    rank = hashlib.sha256(f"{PHASE1_SEED}:{ident}".encode()).hexdigest()
                    ranked.append((rank, shard, len(ranked)))

        if len(ranked) != 94_334:
            raise ValueError(f"Expected 94,334 Phase 1 rows, got {len(ranked)}")
        ranked.sort()
        selected_global = {global_idx for _, _, global_idx in ranked[:PHASE1_SIZE]}

        out_dir = prefix_join(output_root, STORE_SUBDIRS["sft/mochisft2/phase1-n31623"])
        tok_s3 = _mirror_tokenizer_to_s3(tok_dir, output_root)

        jsonl_path = prefix_join(out_dir, "staged/train.jsonl")
        written = 0
        global_idx = 0
        with StoragePath(jsonl_path).open("wt") as handle:
            for local in shard_paths:
                pf = pq.ParquetFile(local)
                for batch in pf.iter_batches(batch_size=256, columns=["conversations"]):
                    for row in batch.to_pylist():
                        if global_idx in selected_global:
                            handle.write(json.dumps({"messages": row["conversations"]}, ensure_ascii=False) + "\n")
                            written += 1
                        global_idx += 1
        if written != PHASE1_SIZE:
            raise ValueError(f"Expected {PHASE1_SIZE} written Phase 1 rows, got {written}")

        tokenize(
            TokenizeConfig(
                train_paths=[jsonl_path],
                validation_paths=[],
                tokenizer=tok_s3,
                cache_path=out_dir,
                format=ChatLmDatasetFormat(
                    chat_template=MARIN_CHAT_TEMPLATE, mask_user_turns=True, pack=PACK, slice_strategy="raise"
                ),
                max_workers=8,
                worker_resources=ResourceConfig(cpu=2, ram="8GB", disk="16GB"),
                levanter_batch_size=16,
            )
        )
        receipt = _finalize_tokenized_store(
            out_dir, PHASE1_SIZE, {"source": f"{PHASE1_REPO}@{PHASE1_REV}", "seed": PHASE1_SEED}
        )
        logger.info("phase1-n31623 complete: %s", json.dumps(receipt, sort_keys=True))


def _phase3_chat_format() -> ChatLmDatasetFormat:
    before, generation, assistant = MARIN_CHAT_TEMPLATE.partition("{% generation %}")
    _, end_generation, after = assistant.partition("{% endgeneration %}")
    if not generation or not end_generation or "message.role == 'assistant'" not in before:
        raise ValueError("Missing assistant generation block in MARIN_CHAT_TEMPLATE")
    return ChatLmDatasetFormat(
        chat_template=before + PHASE3_ASSISTANT_WITH_WEIGHTS + after,
        mask_user_turns=True,
        pack=PACK,
        slice_strategy="raise",
    )


def _stage_and_tokenize_phase3_splits(
    all_files: list[str],
    split_expected_shards: dict[str, int | None],
    out_dir: str,
    tok_s3: str,
    extra_receipt: dict,
) -> dict:
    """Stage selected Phase 3 HF parquet splits to JSONL and tokenize with Mochi's chat format."""
    train_paths: list[str] = []
    total_written = 0
    cols = ["id", "trace_id", "messages", "tools", "n_train_tokens"]

    for split, expected_shards in split_expected_shards.items():
        split_files = sorted(f for f in all_files if f.startswith(f"data/{split}/") and f.endswith(".parquet"))
        if expected_shards is not None and len(split_files) != expected_shards:
            raise ValueError(f"Expected {expected_shards} shards for {split}, found {len(split_files)}")
        if not split_files:
            raise ValueError(f"No parquet shards found for Phase 3 split {split}")
        for f in split_files:
            local = hf_hub_download(repo_id=PHASE3_REPO, revision=PHASE3_REV, filename=f, repo_type="dataset")
            shard_stem = Path(f).stem
            dest = prefix_join(out_dir, f"staged/{split}/{shard_stem}.jsonl")
            written = 0
            with StoragePath(dest).open("wt") as handle:
                for batch in pq.ParquetFile(local).iter_batches(batch_size=64, columns=cols):
                    for row in batch.to_pylist():
                        if row["n_train_tokens"] == 0:
                            continue
                        tools = json.loads(row["tools"]) if row["tools"] else []
                        handle.write(
                            json.dumps(
                                {"messages": row["messages"], "chat_template_kwargs": {"tools": tools}},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        written += 1
            if written:
                train_paths.append(dest)
                total_written += written
            logger.info("Phase 3 %s/%s: wrote %d rows", split, shard_stem, written)

    tokenize(
        TokenizeConfig(
            train_paths=train_paths,
            validation_paths=[],
            tokenizer=tok_s3,
            cache_path=out_dir,
            format=_phase3_chat_format(),
            max_workers=16,
            worker_resources=ResourceConfig(cpu=2, ram="12GB", disk="24GB"),
            levanter_batch_size=8,
        )
    )
    return _finalize_tokenized_store(out_dir, total_written, extra_receipt)


def build_phase3(output_root: str) -> None:
    """Build Mochi-tokenized TreeCache for Phase 3 pooled nmax from raw HF (pre-decontamination)."""
    configure_coreweave_s3()
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        _, tok_dir = _download_mochi_tokenizer(tmp / "tokenizer")
        tok_s3 = _mirror_tokenizer_to_s3(tok_dir, output_root)

        api = HfApi()
        all_files = api.list_repo_files(repo_id=PHASE3_REPO, revision=PHASE3_REV, repo_type="dataset")
        out_dir = prefix_join(output_root, PHASE3_RAW_SUBDIR)
        receipt = _stage_and_tokenize_phase3_splits(
            all_files,
            dict(PHASE3_SPLIT_SHARDS),
            out_dir,
            tok_s3,
            {"source": f"{PHASE3_REPO}@{PHASE3_REV}"},
        )
        logger.info("%s complete: %s", PHASE3_RAW_SUBDIR, json.dumps(receipt, sort_keys=True))


def _build_lean_eval_overlap(tmp: Path) -> LeanEvalOverlapIndex:
    eval_dir = tmp / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("Test.lean", "Valid.lean", "proofnet-verified.jsonl", "putnam.json", "lean_proof_bench_v2.csv"):
        url = LEAN_EVAL_INPUTS[filename]
        req = urllib.request.Request(url, headers={"User-Agent": "marin-mochi-sft2"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            (eval_dir / filename).write_bytes(resp.read())
    problems = lean_eval_problems(
        [eval_dir / "Test.lean", eval_dir / "Valid.lean"],
        eval_dir / "proofnet-verified.jsonl",
        eval_dir / "putnam.json",
        eval_dir / "lean_proof_bench_v2.csv",
    )
    formal_keys: set[str] = set()
    informal_shingles: list[frozenset[tuple[str, ...]]] = []
    for prob in problems:
        if prob.get("formal"):
            key = lean_statement_key(prob["formal"])
            if key:
                formal_keys.add(key)
        if prob.get("informal"):
            sh = lean_shingles(prob["informal"])
            if sh:
                informal_shingles.append(sh)
    inverted: dict[tuple[str, ...], list[int]] = {}
    for idx, sh_set in enumerate(informal_shingles):
        for sh in sh_set:
            inverted.setdefault(sh, []).append(idx)
    return LeanEvalOverlapIndex(
        formal_keys=frozenset(formal_keys),
        eval_shingles=tuple(informal_shingles),
        inverted=inverted,
    )


def _normalize_messages(raw_messages: list[dict]) -> list[dict]:
    converted: list[dict] = []
    for msg in raw_messages:
        entry: dict = {"role": msg.get("role"), "content": msg.get("content") or ""}
        for field in ("reasoning_content", "tool_calls", "tool_call_id", "name"):
            if msg.get(field):
                entry[field] = msg[field]
        converted.append(entry)
    return converted


def _parse_tools_json(tools_json: str | None) -> list[dict]:
    if not tools_json or not tools_json.strip():
        return []
    return list(json.loads(tools_json))


def _build_lean_goedel(tmp: Path, tok: AutoTokenizer, overlap: LeanEvalOverlapIndex, output_root: str) -> dict:
    audit_dir = tmp / "audit"
    for name in (EVAL_OVERLAP_FILE, SUMMARY_TURNS_FILE, ANSWER_SEEKING_TURNS_FILE):
        downloaded = hf_hub_download(
            repo_id=AUDIT_DATASET_ID,
            revision=AUDIT_REVISION,
            filename=f"{AUDIT_DIRECTORY}/{name}",
            repo_type="dataset",
        )
        dest = audit_dir / AUDIT_DIRECTORY / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(Path(downloaded).read_bytes())

    examples: list[dict[str, np.ndarray]] = []
    dropped_overlap = 0
    dropped_long = 0
    for iteration in GOEDEL_ITERATIONS:
        audit = load_audit_lists(str(audit_dir), iteration)
        parquet_path = hf_hub_download(
            repo_id=GOEDEL_REPO,
            revision=GOEDEL_REVISION,
            filename=f"{iteration}/train.parquet",
            repo_type="dataset",
        )
        pf = pq.ParquetFile(parquet_path)
        row_offset = 0
        for rg_idx in range(pf.num_row_groups):
            for row in pf.read_row_group(rg_idx).to_pylist():
                row_idx = row_offset
                row_offset += 1
                if row.get("key") in EVAL_OVERLAP_KEYS:
                    dropped_overlap += 1
                    continue
                entry = audit.rows.get(row_idx)
                if entry is not None and entry.eval_name is not None:
                    dropped_overlap += 1
                    continue
                target = protected_target(row)
                if target is not None:
                    extracted = _extract_main_lean(row["messages"], target)
                    if extracted is not None:
                        sk = lean_statement_key(extracted[1])
                        if sk and sk in overlap.formal_keys:
                            dropped_overlap += 1
                            continue
                messages = list(row["messages"])
                masked_indices: set[int] = set()
                if entry is not None:
                    if entry.drop_turns is not None:
                        start_drop = entry.drop_turns[0]
                        cut = (
                            start_drop - 1
                            if start_drop > 0 and messages[start_drop - 1].get("role") == "tool"
                            else start_drop
                        )
                        messages = messages[:cut]
                    if entry.answer_seeking_turns:
                        masked_indices = set(entry.answer_seeking_turns)
                user_text = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
                if overlap.matches_informal(user_text):
                    dropped_overlap += 1
                    continue

                converted = _normalize_messages(messages)
                tools = _parse_tools_json(row.get("tools"))
                assistant_msg_indices = [i for i, m in enumerate(converted) if m.get("role") == "assistant"]
                trained_assistant_ordinal = {
                    ord_i for ord_i, msg_i in enumerate(assistant_msg_indices) if msg_i not in masked_indices
                }
                if not trained_assistant_ordinal:
                    continue
                kwargs = {"tools": tools, "enable_thinking": True} if tools else {"enable_thinking": True}
                full_ids = _as_token_ids(
                    tok.apply_chat_template(converted, tokenize=True, add_generation_prompt=False, **kwargs)
                )
                if len(full_ids) > SEQ_LEN:
                    dropped_long += 1
                    continue
                mask = _assistant_mask_from_ids(full_ids, trained_assistant_ordinal)
                examples.append({"input_ids": np.asarray(full_ids, dtype=np.int32), "assistant_masks": mask})
                if len(examples) % 1000 == 0:
                    logger.info("Goedel tokenized: %d rows", len(examples))

    out_dir = prefix_join(output_root, STORE_SUBDIRS["sft/mochisft2/lean-arm3-goedel"])
    receipt = _write_serial_cache(examples, out_dir)
    receipt.update(
        {
            "source": f"{GOEDEL_REPO}@{GOEDEL_REVISION}",
            "dropped_overlap": dropped_overlap,
            "dropped_too_long": dropped_long,
        }
    )
    (StoragePath(out_dir) / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    logger.info("Goedel complete: %s", json.dumps(receipt, sort_keys=True))
    return receipt


def _build_lean_nemotron(
    tok: AutoTokenizer,
    overlap: LeanEvalOverlapIndex,
    target_trained_tokens: int,
    output_root: str,
) -> dict:
    upgrade_file = hf_hub_download(
        repo_id=LEAN_UPGRADE_DATASET_ID,
        revision=LEAN_UPGRADE_REVISION,
        filename=LEAN_UPGRADE_FILE,
        repo_type="dataset",
    )
    upgrade = load_lean_upgrade(str(Path(upgrade_file).parent), Path(upgrade_file).name)
    repo_id, revision, files = NEMOTRON_SFT_V3_REPOSITORIES["math_proofs_v1"]
    lean_jsonl = hf_hub_download(repo_id=repo_id, revision=revision, filename=files["lean"], repo_type="dataset")

    eligible_uuids = upgrade.unchanged | set(upgrade.renamed.keys())
    ranked = sorted(eligible_uuids, key=lambda u: hashlib.sha256(f"leansnow-arm2:{u}".encode()).digest())
    needed_pool = set(ranked[:160_000])
    rank_order = {u: i for i, u in enumerate(ranked[:160_000])}

    pool_rows: list[tuple[int, str, list[dict]]] = []
    dropped_overlap = 0
    dropped_rename = 0
    with Path(lean_jsonl).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            uuid = row.get("uuid")
            if uuid not in needed_pool:
                continue
            messages = row.get("messages") or []
            if not messages or messages[-1].get("role") != "assistant":
                continue
            if uuid in upgrade.renamed:
                upgraded = upgrade_messages(messages, upgrade.renamed[uuid])
                if upgraded is None:
                    dropped_rename += 1
                    continue
                messages = upgraded
            has_overlap = False
            for m in messages:
                content = m.get("content") or ""
                for block in _LEAN_FENCE.findall(content):
                    sk = lean_statement_key(block)
                    if sk and sk in overlap.formal_keys:
                        has_overlap = True
                        break
                if has_overlap:
                    break
            if not has_overlap:
                user_text = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
                if overlap.matches_informal(user_text):
                    has_overlap = True
            if has_overlap:
                dropped_overlap += 1
                continue
            if messages[0].get("role") == "system" and not (messages[0].get("content") or "").strip():
                messages = messages[1:]
            pool_rows.append((rank_order[uuid], uuid, messages))

    pool_rows.sort(key=lambda x: x[0])
    examples: list[dict[str, np.ndarray]] = []
    trained_tokens = 0
    for _, _, messages in pool_rows:
        if trained_tokens >= target_trained_tokens:
            break
        full_ids = _as_token_ids(
            tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=True)
        )
        if len(full_ids) > SEQ_LEN:
            continue
        prompt_ids = _as_token_ids(
            tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=True)
        )
        mask = np.zeros(len(full_ids), dtype=np.int32)
        mask[len(prompt_ids) :] = 1
        examples.append({"input_ids": np.asarray(full_ids, dtype=np.int32), "assistant_masks": mask})
        trained_tokens += int(mask.sum())
        if len(examples) % 10_000 == 0:
            logger.info("Nemotron Lean tokenized: %d rows (%dM trained tok)", len(examples), trained_tokens // 1_000_000)

    out_dir = prefix_join(output_root, STORE_SUBDIRS["sft/mochisft2/lean-arm3-nemotron"])
    receipt = _write_serial_cache(examples, out_dir)
    receipt.update(
        {
            "source": f"{repo_id}@{revision} + {LEAN_UPGRADE_DATASET_ID}@{LEAN_UPGRADE_REVISION}",
            "target_trained_tokens": target_trained_tokens,
            "dropped_overlap": dropped_overlap,
            "dropped_rename_fail": dropped_rename,
        }
    )
    (StoragePath(out_dir) / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    logger.info("Nemotron Lean complete: %s", json.dumps(receipt, sort_keys=True))
    return receipt


def build_lean(output_root: str) -> None:
    """Build Mochi-tokenized TreeCaches for Goedel-Prover-V3 and token-matched verified Nemotron Lean."""
    configure_coreweave_s3()
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tok, _ = _download_mochi_tokenizer(tmp / "tokenizer")
        overlap = _build_lean_eval_overlap(tmp)
        goedel_receipt = _build_lean_goedel(tmp, tok, overlap, output_root)
        _build_lean_nemotron(tok, overlap, goedel_receipt["trained_tokens"], output_root)


def decontam_phase3(output_root: str) -> None:
    """Scan phase3-pooled-nmax-raw against the SFT evaluation reference and drop matched rows."""
    configure_coreweave_s3()
    raw_dir = prefix_join(output_root, PHASE3_RAW_SUBDIR)
    clean_dir = prefix_join(output_root, STORE_SUBDIRS["sft/mochisft2/phase3-pooled-nmax"])
    scan_dir = prefix_join(output_root, "phase3-decontam-scan")
    tok_s3 = prefix_join(output_root, TOKENIZER_SUBDIR)

    raw_train = prefix_join(raw_dir, "train")
    raw_ledger = CacheLedger.load(raw_train)
    if not raw_ledger.is_finished:
        raise ValueError(f"Unfinished raw Phase 3 cache at {raw_train}")

    drops, drop_list_path = _scan_store_drops(
        "phase3-pooled-nmax",
        raw_dir,
        int(raw_ledger.total_num_rows),
        tok_s3,
        scan_dir,
        DEFAULT_CONTAM_INDEX,
        DEFAULT_CONTAM_REFERENCE,
    )
    total_dropped = sum(len(v) for v in drops.values())
    logger.info("Phase 3 scan matched %d rows across %d shards", total_dropped, len(drops))

    clean_train = prefix_join(clean_dir, "train")
    clean_ledger = _filter_chat_store(raw_train, clean_train, drops)
    receipt = {
        "raw_cache_path": raw_dir,
        "cache_path": clean_dir,
        "train_path": clean_train,
        "drop_list_path": drop_list_path,
        "raw_rows": int(raw_ledger.total_num_rows),
        "dropped_rows": total_dropped,
        "rows": int(clean_ledger.total_num_rows),
        "total_tokens": int(clean_ledger.field_counts["input_ids"]),
        "tokenizer": f"{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    }
    (StoragePath(clean_dir) / RECEIPT_FILENAME).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    logger.info("phase3-pooled-nmax decontaminated complete: %s", json.dumps(receipt, sort_keys=True))


def _build_tb_science_0_1_reference(scan_dir: str) -> tuple[str, str]:
    """Download TB-Science 0.1 (70 tasks) from GitHub tag v0.1.0 and build an n-gram scan index."""
    ref_path = prefix_join(scan_dir, "tb_science_0_1_reference.parquet")
    idx_path = prefix_join(scan_dir, "tb_science_0_1_index.npz")
    if StoragePath(ref_path).exists() and StoragePath(idx_path).exists():
        return ref_path, idx_path

    req = urllib.request.Request(TB_SCIENCE_0_1_TARBALL_URL, headers={"User-Agent": "marin-mochi-sft2"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        tarball_bytes = resp.read()

    rows: list[dict[str, str]] = []
    with tarfile.open(fileobj=io.BytesIO(tarball_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) >= 3 and parts[1] == "tasks" and parts[-1] == "instruction.md":
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                task_id = "/".join(parts[2:-1])
                text = extracted.read().decode("utf-8")
                rows.append({"id": task_id, "eval": "tb-science-0.1", "text": text})

    rows.sort(key=lambda r: r["id"])
    if len(rows) != TB_SCIENCE_0_1_TASK_COUNT:
        raise ValueError(f"Expected {TB_SCIENCE_0_1_TASK_COUNT} TB-Science 0.1 tasks, found {len(rows)}")

    StoragePath(scan_dir).mkdirs()
    with StoragePath(ref_path).open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows), stream)
    write_index(build_index(rows), idx_path)
    logger.info("Built TB-Science 0.1 reference (%d tasks) at %s", len(rows), ref_path)
    return ref_path, idx_path


def _scan_store_drops(
    store_key: str,
    raw_dir: str,
    raw_rows: int,
    tok_s3: str,
    scan_dir: str,
    index_path: str,
    ref_path: str,
) -> tuple[dict[str, frozenset[int]], str]:
    manifest_path = prefix_join(scan_dir, "raw_manifest.json")
    StoragePath(scan_dir).mkdirs()
    StoragePath(manifest_path).write_text(
        json.dumps(
            {
                "stores": {
                    store_key: {
                        "cache_path": raw_dir,
                        "tokenizer": tok_s3,
                        "max_length": SEQ_LEN,
                        "packed_sequences": raw_rows,
                    }
                }
            },
            indent=2,
        )
    )
    stores = read_manifest_stores(manifest_path)
    chunks = all_chunks(stores)
    chunks_dir = prefix_join(scan_dir, "chunks")
    collected_dir = prefix_join(scan_dir, "collected")
    drop_list_path = prefix_join(scan_dir, "drop_list.parquet")

    if not StoragePath(drop_list_path).exists():
        logger.info("Scanning %d chunks for %s against %s...", len(chunks), store_key, index_path)
        scan_chunks(chunks, index_path, tok_s3, chunks_dir, workers=16, worker_ram="8g")
        collect_scan(chunks, chunks_dir, collected_dir)
        write_drop_list(collected_dir, ref_path, stores, None, drop_list_path)

    return read_drop_rows(drop_list_path).get(store_key, {}), drop_list_path


def _filter_chat_store(raw_train: str, clean_train: str, drops: dict[str, frozenset[int]]) -> CacheLedger:
    raw_ledger = CacheLedger.load(raw_train)
    shard_dests: list[str] = []
    chat_ex = {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)}
    for shard_name in raw_ledger.shard_rows:
        src_shard = prefix_join(raw_train, shard_name)
        dst_shard = prefix_join(clean_train, shard_name)
        dropped = drops.get(shard_name, frozenset())
        if not (StoragePath(dst_shard) / "shard_ledger.json").exists():

            def _iter_kept(path: str = src_shard, skip: frozenset[int] = dropped):
                store = TreeStore.open(chat_ex, path, mode="r", cache_metadata=True)
                kept = [r for r in range(len(store)) if r not in skip]
                for i in range(0, len(kept), 64):
                    yield from store.get_batch_sync(kept[i : i + 64])

            write_levanter_cache(_iter_kept(), dst_shard, metadata={}, batch_size=256)
        shard_dests.append(dst_shard)

    consolidate_shard_cache_ledgers(shard_dests, clean_train, chat_ex)
    clean_ledger = CacheLedger.load(clean_train)
    if "assistant_masks" not in clean_ledger.field_counts:
        raise ValueError(f"Decontaminated cache at {clean_train} is missing assistant_masks")
    return clean_ledger


def _decontam_phase3_split(
    split: str,
    store_subdir: str,
    output_root: str,
    tok_s3: str,
    tb_science_ref: tuple[str, str],
) -> None:
    raw_dir = prefix_join(output_root, f"{store_subdir}-raw")
    clean_dir = prefix_join(output_root, store_subdir)
    raw_train = prefix_join(raw_dir, "train")
    raw_ledger = CacheLedger.load(raw_train)
    if not raw_ledger.is_finished:
        raise ValueError(f"Unfinished raw cache at {raw_train}")
    raw_rows = int(raw_ledger.total_num_rows)

    drops_eval_ref, eval_ref_drop_list = _scan_store_drops(
        store_subdir,
        raw_dir,
        raw_rows,
        tok_s3,
        prefix_join(output_root, f"{store_subdir}-decontam-dec-id"),
        DEFAULT_CONTAM_INDEX,
        DEFAULT_CONTAM_REFERENCE,
    )
    drops_tb: dict[str, frozenset[int]] = {}
    tb_drop_list: str | None = None
    if split == "tb_science_lite":
        tb_ref_path, tb_idx_path = tb_science_ref
        drops_tb, tb_drop_list = _scan_store_drops(
            store_subdir,
            raw_dir,
            raw_rows,
            tok_s3,
            prefix_join(output_root, f"{store_subdir}-decontam-tb-science-0-1"),
            tb_idx_path,
            tb_ref_path,
        )

    all_shards = set(drops_eval_ref) | set(drops_tb)
    merged_drops: dict[str, frozenset[int]] = {
        shard: drops_eval_ref.get(shard, frozenset()) | drops_tb.get(shard, frozenset()) for shard in all_shards
    }
    dropped_eval_ref = sum(len(v) for v in drops_eval_ref.values())
    dropped_tb_science_0_1 = sum(len(v) for v in drops_tb.values())
    dropped_total = sum(len(v) for v in merged_drops.values())
    dropped_overlap_both = dropped_eval_ref + dropped_tb_science_0_1 - dropped_total

    clean_train = prefix_join(clean_dir, "train")
    clean_ledger = _filter_chat_store(raw_train, clean_train, merged_drops)
    receipt = {
        "source": f"{PHASE3_REPO}@{PHASE3_REV}",
        "split": split,
        "raw_cache_path": raw_dir,
        "cache_path": clean_dir,
        "train_path": clean_train,
        "eval_ref_drop_list_path": eval_ref_drop_list,
        "tb_science_0_1_drop_list_path": tb_drop_list,
        "raw_rows": raw_rows,
        "dropped_eval_ref": dropped_eval_ref,
        "dropped_tb_science_0_1": dropped_tb_science_0_1,
        "dropped_overlap_both": dropped_overlap_both,
        "dropped_total": dropped_total,
        "rows": int(clean_ledger.total_num_rows),
        "total_tokens": int(clean_ledger.field_counts["input_ids"]),
        "tokenizer": f"{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    }
    (StoragePath(clean_dir) / RECEIPT_FILENAME).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    logger.info("%s decontaminated complete: %s", store_subdir, json.dumps(receipt, sort_keys=True))


def build_and_decontam_phase3_added(output_root: str) -> None:
    """Tokenize and decontaminate the 2 added Phase 3 splits (terminal_bench, tb_science_lite)."""
    configure_coreweave_s3()
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        _, tok_dir = _download_mochi_tokenizer(tmp / "tokenizer")
        tok_s3 = _mirror_tokenizer_to_s3(tok_dir, output_root)

        api = HfApi()
        all_files = api.list_repo_files(repo_id=PHASE3_REPO, revision=PHASE3_REV, repo_type="dataset")
        tb_science_ref = _build_tb_science_0_1_reference(prefix_join(output_root, "phase3-tb-science-0-1-ref"))

        for split, store_subdir in PHASE3_ADDED_SPLITS.items():
            raw_dir = prefix_join(output_root, f"{store_subdir}-raw")
            if not (StoragePath(raw_dir) / RECEIPT_FILENAME).exists():
                raw_receipt = _stage_and_tokenize_phase3_splits(
                    all_files,
                    {split: None},
                    raw_dir,
                    tok_s3,
                    {"source": f"{PHASE3_REPO}@{PHASE3_REV}", "split": split},
                )
                logger.info("%s-raw complete: %s", store_subdir, json.dumps(raw_receipt, sort_keys=True))
            _decontam_phase3_split(split, store_subdir, output_root, tok_s3, tb_science_ref)


@click.group()
def cli() -> None:
    """Build fresh Mochi-tokenized SFT2 stores in cw-us-east-08a."""


@cli.command()
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
def repair(output_root: str) -> None:
    build_repair(output_root)


@cli.command()
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
def phase1(output_root: str) -> None:
    build_phase1(output_root)


@cli.command()
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
def phase3(output_root: str) -> None:
    build_phase3(output_root)


@cli.command()
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
def lean(output_root: str) -> None:
    build_lean(output_root)


@cli.command("decontam-phase3")
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
def decontam_phase3_cmd(output_root: str) -> None:
    decontam_phase3(output_root)


@cli.command("phase3-added")
@click.option("--output-root", default=DEFAULT_OUTPUT_ROOT)
def phase3_added_cmd(output_root: str) -> None:
    build_and_decontam_phase3_added(output_root)


if __name__ == "__main__":
    cli()
