"""Build the final-assistant-only document cache for kept real-trace rows (V10.2 component layout).

  python build_cache.py KEPT_JSONL OUT_DIR

Each kept row is rendered with sft_rows.render_final_only (V10.2 row layout: target-aligned weights, document tail
<|eot_id|> Ġ <|end_of_text|>). The V10.3 IF filter is not applied here: history has its source reasoning stripped, so
the filter cannot see the leaks. It runs on raw source rows in pool.select_row (and run1 was filtered by source id). The output is a Levanter document cache plus a receipt; the mix
packs it like every other V10.x component (flat_cache, prebuilt, pack 256).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path("/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pilot-100-453456e333d0d21e")
SOURCE = "sft/source/mrcr_real_trace/run1_final_only"
sys.path.insert(0, str(HERE))
import sft_rows  # noqa: E402


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(kept_path, out_dir):
    from levanter.store.cache import CacheLedger, write_levanter_cache
    from transformers import AutoTokenizer
    kept_path, out_dir = Path(kept_path), Path(out_dir)
    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    out_dir.mkdir(exist_ok=False)
    stats = dict(rows_in=0, rows=0, input_tokens=0, supervised_positions=0)

    def records():
        for line in kept_path.open():
            row = json.loads(line)
            stats["rows_in"] += 1
            rec = sft_rows.render_final_only(row, tok)
            stats["rows"] += 1
            stats["input_tokens"] += len(rec["input_ids"])
            stats["supervised_positions"] += int(rec["loss_weights"].sum())
            yield rec

    meta = dict(source=SOURCE, loss_mode=sft_rows.LOSS_MODE, kept_sha256=file_sha(kept_path),
                tokenizer_json_sha256=file_sha(BASE / "tokenizer/tokenizer.json"))
    result = write_levanter_cache(records(), str(out_dir / "train"), metadata=meta, batch_size=16, max_pending_batches=4)
    ledger = CacheLedger.load(str(out_dir / "train"))
    if not ledger.is_finished or ledger.total_num_rows != stats["rows"] or result["count"] != stats["rows"] or any(
            ledger.field_counts.get(k) != stats["input_tokens"] for k in ("input_ids", "loss_weights")):
        raise ValueError("Cache ledger disagrees with the rendered rows")
    component = dict(type="cached", cache_dir=str(out_dir / "train"), flat_cache=True, split="train", pack=256,
                     format=dict(type="prebuilt", input_ids_key="input_ids", loss_weights_key="loss_weights"))
    receipt = dict(meta, **stats, component=component, ledger=json.loads(ledger.to_json()) if hasattr(ledger, "to_json") else None)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    print(json.dumps({k: v for k, v in receipt.items() if k != "ledger"}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
