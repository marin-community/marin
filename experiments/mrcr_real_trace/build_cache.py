"""Build the final-assistant-only document cache for kept real-trace rows (V10.2 component layout).

  python build_cache.py KEPT_JSONL OUT_DIR

Each kept row is rendered with sft_rows.render_final_only (V10.2 row layout: target-aligned weights, document tail
<|eot_id|> Ġ <|end_of_text|>). Rows whose rendered history trips the V10.3 IF `leaked_reference` filter are dropped,
so the cache does not reintroduce text V10.3 removes. The output is a Levanter document cache plus a receipt; the mix
packs it like every other V10.x component (flat_cache, prebuilt, pack 256).
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path("/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pilot-100-453456e333d0d21e")
IF_FILTER = Path("/mnt/storage/karan-scratchpad/burndown-v10-2-if-finance/if_v10_3_filter.py")
IF_FILTER_SHA = "1bfd2670eea37439"  # prefix recorded in the V10.3 cleanup spec
SOURCE = "sft/source/mrcr_real_trace/run1_final_only"
sys.path.insert(0, str(HERE))
import sft_rows  # noqa: E402


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_filter():
    if not file_sha(IF_FILTER).startswith(IF_FILTER_SHA):
        raise ValueError("V10.3 IF filter differs from the spec")
    spec = importlib.util.spec_from_file_location("if_v10_3_filter", IF_FILTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(kept_path, out_dir):
    from levanter.store.cache import CacheLedger, write_levanter_cache
    from transformers import AutoTokenizer
    kept_path, out_dir = Path(kept_path), Path(out_dir)
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    flt = load_filter()
    out_dir.mkdir(exist_ok=False)
    stats = dict(rows_in=0, rows=0, input_tokens=0, supervised_positions=0, if_filter_drops={})

    def records():
        for line in kept_path.open():
            row = json.loads(line)
            stats["rows_in"] += 1
            history = tok.apply_chat_template(row["messages"][:-1], tokenize=False, **row["chat_template_kwargs"])
            reasons = flt.drop_reasons(history)
            if reasons:
                stats["if_filter_drops"][row["id"]] = reasons
                continue
            rec = sft_rows.render_final_only(row, tok)
            stats["rows"] += 1
            stats["input_tokens"] += len(rec["input_ids"])
            stats["supervised_positions"] += int(rec["loss_weights"].sum())
            yield rec

    meta = dict(source=SOURCE, loss_mode=sft_rows.LOSS_MODE, kept_sha256=file_sha(kept_path),
                tokenizer_json_sha256=file_sha(BASE / "tokenizer/tokenizer.json"), if_filter_sha256=file_sha(IF_FILTER))
    result = write_levanter_cache(records(), str(out_dir / "train"), metadata=meta, batch_size=16, max_pending_batches=4)
    ledger = CacheLedger.load(str(out_dir / "train"))
    if not ledger.is_finished or ledger.total_num_rows != stats["rows"] or result["count"] != stats["rows"] or any(
            ledger.field_counts.get(k) != stats["input_tokens"] for k in ("input_ids", "loss_weights")):
        raise ValueError("Cache ledger disagrees with the rendered rows")
    component = dict(type="cached", cache_dir=str(out_dir / "train"), flat_cache=True, split="train", pack=256,
                     format=dict(type="prebuilt", input_ids_key="input_ids", loss_weights_key="loss_weights"))
    receipt = dict(meta, **stats, component=component, ledger=json.loads(ledger.to_json()) if hasattr(ledger, "to_json") else None)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("ledger", "if_filter_drops")} | {"if_filter_drops": len(stats["if_filter_drops"])}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
