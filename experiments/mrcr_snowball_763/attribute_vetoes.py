"""Map each decontam-vetoed row to the eval items it shares 13-word spans with.

  python attribute_vetoes.py PILLAR SCAN_JSON OUT_JSON
For every vetoed row: the matched 13-word keys per family (with the matched words) (the guard's own check path), then every eval item of that
family whose fields contain one of those keys, keyed the way the word index was built (attempt4/build_words.py:
per field, normalized, [\\W_]+ -> space, native tokens, 13-grams). Item ids: LongBench-v2 `_id`; openai/mrcr
`<file>#<row>`; Marin core jsonl `<file>#<line>`. Templates (graphwalks regexes) are listed by name.
"""
import hashlib
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import ijson
import numpy as np
import pyarrow.parquet as pq

import pool
import scan

DECONTAM = pool.BASE / "decontam"
# The word index was built with decontam/shared.py; the guard already imported b2/shared.py as `shared`.
_spec = importlib.util.spec_from_file_location("index_shared", DECONTAM / "shared.py")
index_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(index_shared)
NATIVE, grams, normalized = index_shared.NATIVE, index_shared.grams, index_shared.normalized
import decontam  # noqa: E402  (the guard module scan.py loaded; for WORDS, WIDTH, GRAPH)

INDEX_MANIFEST = json.loads((scan.GUARD_BASE / "b2/index/manifest.json").read_text())


def row_keys(messages):
    """Matched 13-word keys per family and template names, exactly as Guard.check computes them."""
    norm = scan.GUARD.normalized("\n\n".join(scan.texts(messages)))
    tokens = [m.group() for m in decontam.WORDS.finditer(norm)]
    words = np.fromiter((scan.GUARD.hash(w) for w in tokens), dtype=np.uint64)
    keys = scan.GUARD.grams(words, decontam.WIDTH)
    hits = {}  # family -> {key: the 13 matched words, first occurrence}
    for family, index in scan.GUARD.index.items():
        found = scan.GUARD.matches(keys, index)
        if len(found):
            hits[family] = {}
            for i in found:
                hits[family].setdefault(int(keys[i]), " ".join(tokens[i:i + decontam.WIDTH]))
    return hits, [name for name, rx in decontam.GRAPH.items() if rx.search(norm)]


def items(family):
    """(item id, fields) for every eval item of a family, in the index builder's field layout."""
    for record in INDEX_MANIFEST["sources"][family]["inputs"]:
        path = Path(record["path"])
        if family == "longbench_v2":
            with path.open("rb") as stream:
                for r in ijson.items(stream, "item"):
                    yield r["_id"], [r[k] for k in ("context", "question", "choice_A", "choice_B", "choice_C", "choice_D")]
        elif family in ("mrcr", "graphwalks"):
            for i, r in enumerate(pq.read_table(path).to_pylist()):
                fields = ([m["content"] for m in json.loads(r["prompt"])] + [r["answer"]] if family == "mrcr"
                          else [r["prompt"], " ".join(r["answer_nodes"]), ", ".join(r["answer_nodes"])])
                yield f"{path.parent.name}/{path.name}#{i}", fields
        else:
            with path.open() as stream:
                for i, line in enumerate(stream):
                    _, stem, msgs, choices, _ = json.loads(line)
                    yield f"{path.name}#{i}", ([stem] if stem else []) + [m["content"] for m in msgs] + [c["text"] for c in choices or []]


def field_keys(field):
    raw = re.sub(r"[\W_]+", " ", normalized(field)).encode()
    buf = np.empty(len(raw), dtype=np.uint64)
    n = NATIVE.tokens(raw, len(raw), buf)
    return set(int(k) for k in grams(buf[:n], 13))


def main(pillar, scan_json, out):
    vetoed = set(json.loads(Path(scan_json).read_text())["decontam"])
    per_row, wanted = {}, defaultdict(set)
    for name, r in pool.PILLARS[pillar]():
        if name in vetoed:
            hits, templates = row_keys(r["messages"])
            per_row[name] = dict(templates=templates, families={f: len(k) for f, k in hits.items()}, keys=hits)
            for f, k in hits.items():
                wanted[f] |= set(k)
    assert set(per_row) == vetoed, vetoed - set(per_row)
    owner = defaultdict(lambda: defaultdict(set))  # family -> key -> item ids
    for family, keys in wanted.items():
        for item_id, fields in items(family):
            for k in set().union(*(field_keys(f) for f in fields if f)) & keys:
                owner[family][k].add(item_id)
        print(family, len(keys), "keys", len(owner[family]), "attributed", flush=True)
    report = {}
    for name, rec in sorted(per_row.items()):
        fam = {}
        for f, keys in rec["keys"].items():
            counts = defaultdict(int)
            for k in keys:
                for item_id in owner[f][k]:
                    counts[item_id] += 1
            fam[f] = dict(shared_13grams=len(keys), items=dict(sorted(counts.items(), key=lambda kv: -kv[1])),
                          unattributed=sum(1 for k in keys if not owner[f][k]),
                          spans=[dict(key=f"{k:016x}", words=w, items=sorted(owner[f][k])) for k, w in sorted(keys.items())])
        report[name] = dict(templates=rec["templates"], families=fam)
    Path(out).write_text(json.dumps(report, indent=1))
    print("rows", len(report), "sha256", hashlib.sha256(Path(out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
