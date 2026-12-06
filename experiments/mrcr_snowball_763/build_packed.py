"""Render the #763 MRCR (Pillar 2) and ACC (Pillar 3) pool and pre-pack it for Snowball c150-recipe SFT.

Same packing as #684/#690 (task/684 experiments/mrcr_mochi_ablation/build_packed.py): first-fit decreasing into
exact SEQ_LEN sequences of at most MAX_DOCS documents, EOS padding at weight 0, final assistant turn supervised
(`sft_rows.render_final_only`). Rows come from `pool.py`; rows flagged by the scan (`scan.py`) are dropped by name.

  python build_packed.py TOKENIZER_DIR SCAN_JSON... OUT_DIR
Output: <out>/<pillar>.npz (input_ids, loss_weights, [n_seq, SEQ_LEN]), <pillar>-layout.json, manifest.json.
"""
import argparse, hashlib, json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import pool
import sft_rows

SEQ_LEN = 262144
MAX_DOCS = 256  # same cap as the V10.x packing


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack(docs, eos):
    """First-fit decreasing into SEQ_LEN bins of at most MAX_DOCS documents."""
    bins = []  # [used, [doc indices]]
    for k in sorted(range(len(docs)), key=lambda k: -len(docs[k][1])):
        n = len(docs[k][1])
        if n > SEQ_LEN:
            raise ValueError(f"{docs[k][0]} has {n} tokens > {SEQ_LEN}")
        for b in bins:
            if b[0] + n <= SEQ_LEN and len(b[1]) < MAX_DOCS:
                b[0] += n; b[1].append(k); break
        else:
            bins.append([n, [k]])
    ids = np.full((len(bins), SEQ_LEN), eos, dtype=np.int32)
    w = np.zeros((len(bins), SEQ_LEN), dtype=np.float32)
    layout = []
    for s, (_, members) in enumerate(bins):
        pos = 0
        for k in sorted(members):
            name, tok, wt = docs[k]
            ids[s, pos:pos + len(tok)] = tok; w[s, pos:pos + len(tok)] = wt
            layout.append((name, s, pos, len(tok)))
            pos += len(tok)
    return ids, w, layout


def verify(ids, w, layout, docs, eos):
    """Replay Grug's segment rule and check every supervised position stays inside its own document."""
    by_name = {d[0]: d for d in docs}
    for name, s, pos, n in layout:
        _, tok, wt = by_name[name]
        assert (ids[s, pos:pos + n] == tok).all() and (w[s, pos:pos + n] == wt).all(), name
    for s in range(ids.shape[0]):
        t = ids[s]
        seg = np.cumsum(np.concatenate([[0], (t[:-1] == eos).astype(np.int64)]))
        sup = np.flatnonzero(w[s] > 0)
        assert sup.size and sup.max() < SEQ_LEN - 1, s
        assert (seg[sup] == seg[sup + 1]).all(), f"cross-document supervision in sequence {s}"
        assert (t[sup + 1] != eos).sum() == len(sup) - sum(1 for name, ss, *_ in layout if ss == s), s  # only EOS targets are the doc ends
    # float64: a float32 sum of 0/1 weights stops being exact past 2**24 supervised tokens.
    assert int(w.sum(dtype=np.float64)) == sum(int(d[2].sum(dtype=np.float64)) for d in docs)


# Answer-side scan hits are reported, not gated: 7 of the 8 Pillar 2 hits are topical ("juice" in a wrestling chat, a
# game's "system message", a Minecraft "registration system asks"). This one is a model-identity "my knowledge cutoff"
# line in the supervised answer, the term #684 v4 dropped rows for.
ANSWER_SIDE_DROP = {"p2-run4:B-17111"}


def flagged(scans):
    """Names to drop: phantom terms in the final reasoning, a decontamination veto, a duplicate, ANSWER_SIDE_DROP."""
    out = set(ANSWER_SIDE_DROP)
    for path in scans:
        s = json.loads(Path(path).read_text())
        out |= {name for name, _ in s["phantom_reasoning"]} | set(s["decontam"]) | {b for _, b in s["duplicates"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("scans", type=Path, nargs="+")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer))
    eos = tok.convert_tokens_to_ids("<|end_of_text|>")
    args.out.mkdir(parents=True, exist_ok=True)
    drop = flagged(args.scans)
    manifest = dict(seq_len=SEQ_LEN, max_docs=MAX_DOCS, eos_id=eos, tokenizer_json_sha256=sha(args.tokenizer / "tokenizer.json"),
                    chat_template_sha256=sha(args.tokenizer / "chat_template.jinja"),
                    scans={str(p): sha(p) for p in args.scans}, dropped=sorted(drop), pillars={})
    for pillar, rows in pool.PILLARS.items():
        docs = []
        for name, row in rows():
            if name in drop:
                continue
            a = sft_rows.render_final_only(row, tok)
            docs.append((name, a["input_ids"], a["loss_weights"]))
        ids, w, layout = pack(docs, eos)
        verify(ids, w, layout, docs, eos)
        np.savez(args.out / f"{pillar}.npz", input_ids=ids, loss_weights=w)
        (args.out / f"{pillar}-layout.json").write_text(json.dumps(layout))
        lens = np.array([len(d[1]) for d in docs])
        manifest["pillars"][pillar] = dict(
            rows=len(docs), sequences=int(ids.shape[0]), tokens=int(lens.sum()), supervised=int(w.sum(dtype=np.float64)),
            fill=round(float(lens.sum()) / (ids.shape[0] * SEQ_LEN), 4), max_doc_tokens=int(lens.max()),
            median_doc_tokens=int(np.median(lens)), npz_sha256=sha(args.out / f"{pillar}.npz"))
        print(json.dumps({pillar: manifest["pillars"][pillar]}), flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
