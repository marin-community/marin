"""Write the packed pillars as Levanter caches and read them back through Levanter's own prebuilt loader (#684).

Run with the Mochi source tree's levanter on PYTHONPATH so the cache format and loader are the ones Mochi trains with.
For every sequence the readback checks: tokens and weights equal the packed arrays (weights after Grug's causal
mask), the EOS-derived segments match the packing layout, and no supervised position predicts across a segment.
"""
import asyncio, hashlib, json, sys
from pathlib import Path

import jax
import numpy as np
from haliax import Axis
from levanter.data.text.datasets import PrebuiltLmDataset
from levanter.store.cache import CacheLedger, TreeCache, write_levanter_cache

SEQ_LEN = 262144


def main(packed: Path, out: Path, remote_root: str):
    manifest = json.loads((packed / "manifest.json").read_text())
    eos = manifest["eos_id"]
    report = dict(levanter=__import__("levanter").__file__, eos_id=eos, pillars={})
    for pillar in manifest["pillars"]:
        arrays = np.load(packed / f"{pillar}.npz")
        ids, w = arrays["input_ids"], arrays["loss_weights"]
        path = out / pillar
        meta = dict(pillar=pillar, npz_sha256=manifest["pillars"][pillar]["npz_sha256"], seq_len=SEQ_LEN, eos_id=eos)
        write_levanter_cache(({"input_ids": ids[i], "loss_weights": w[i]} for i in range(ids.shape[0])), str(path),
                             metadata=meta, batch_size=8, max_pending_batches=2)
        # Name the shard by its final S3 location, as the control catalog does. The readback below then runs with
        # shard names that do not exist locally, so it also proves the loader never opens shards by ledger name.
        ledger_file = path / "shard_ledger.json"
        raw = json.loads(ledger_file.read_text())
        assert raw["finished_shards"] == [str(path)] and list(raw["shard_rows"]) == [str(path)], raw
        remote = f"{remote_root}/{pillar}"
        raw["finished_shards"], raw["shard_rows"] = [remote], {remote: raw["shard_rows"][str(path)]}
        ledger_file.write_text(json.dumps(raw))
        exemplar = {"input_ids": np.zeros(0, np.int32), "loss_weights": np.zeros(0, np.float32)}
        cache = TreeCache.load(str(path), exemplar)
        ds = PrebuiltLmDataset(cache, Axis("position", SEQ_LEN), input_ids_key="input_ids", loss_weights_key="loss_weights",
                               loss_weight_transform=None, eos_id=eos, block_cross_document_attention=True)
        n = len(ds.as_sync_dataset())
        assert n == ids.shape[0], (n, ids.shape)
        layout = json.loads((packed / f"{pillar}-layout.json").read_text())
        docs_per_seq = {}
        for _, s, pos, length in layout:
            docs_per_seq.setdefault(s, []).append((pos, length))
        sup = 0
        for start in range(0, n, 16):
            batch = asyncio.run(ds.get_batch(list(range(start, min(n, start + 16)))))
            for k, ex in enumerate(batch):
                s = start + k
                tok, lw = np.asarray(ex.tokens), np.asarray(ex.loss_weight)
                seg = np.asarray(ex.attn_mask.segment_ids[0] if isinstance(ex.attn_mask.segment_ids, tuple) else ex.attn_mask.segment_ids)
                assert (tok == ids[s]).all(), s
                want = w[s].copy(); want[-1] = 0.0
                assert np.array_equal(lw, want), s
                for pos, length in docs_per_seq[s]:  # every document is exactly one segment
                    assert (seg[pos:pos + length] == seg[pos]).all() and (pos == 0 or seg[pos] != seg[pos - 1]), (s, pos)
                hot = np.flatnonzero(lw > 0)
                assert (seg[hot] == seg[hot + 1]).all(), s
                sup += int(lw.sum())
        assert sup == manifest["pillars"][pillar]["supervised"], (sup, pillar)
        ledger = CacheLedger.load(str(path))
        report["pillars"][pillar] = dict(sequences=n, supervised=sup, docs=len(layout), ledger_rows=ledger.total_num_rows,
                                         is_finished=ledger.is_finished)
        print(json.dumps({pillar: report["pillars"][pillar]}), flush=True)
    (out / "readback.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].rstrip("/"))
