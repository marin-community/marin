"""The sealed #763 MRCR/ACC pool: every row, by stable name, with each source file's sha256 asserted.

Pillar 2 (MRCR): #684 v4e's Pillar 2 rows (run1/run2 after the phantom and knowledge-cutoff drops), run3 and run4.
Pillar 3 (ACC): shrike's sealed t1 v2, t2 v2, t3 and t4 pools, materialized as v4e-schema rows.
Row schema: messages (the final one is the supervised assistant reply with reasoning_content),
supervised_message_index, chat_template_kwargs.
"""
import hashlib
import json
from pathlib import Path

BASE = Path("/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202")
V4E = ("task-684/v4e/export/rows.jsonl", "3aac541ae2de0ee7da198ba7070a441eba7082f3dc516208d30c172dfc2d9762")
P2_RUNS = {
    "p2-run3": ("pillar2/run3-output/kept-final.jsonl", "afe981b6d902f13dcbaa605e68e72f964bf3da2979a35dd00c8e1bdeb7b8835f"),
    "p2-run4": ("pillar2/run4-output/kept-final.jsonl", "a45a5637be2cc301c30266f5fdd107acf183e0d1d8c1da3d25e4939b2c21c9b3"),
}
# shrike's materialized ACC rows: t1 v2 0ab65497, t2 v2 ecbf8c45, t3 9cbdea37, t4 25c3504b (task-763-p3/build_p3_rows.py
# c015c6de, which copies v4e's pillar3_rows and pins the four pool shas); same schema as the v4e export.
ACC = ("task-763-p3/out/rows.jsonl", "8549c05f4cd5d09d355d81687cc1d867fc9d4e157e6f4c76946988a599267e46")
EXPECTED_ROWS = {"pillar2": 2484 + 5523 + 14805, "pillar3": 544 + 1021 + 1491 + 4525}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, want):
    got = sha256(path)
    if not got.startswith(want):
        raise ValueError(f"{path}: sha256 {got} != {want}")
    return path


def jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def row(messages, chat_template_kwargs):
    return dict(messages=messages, supervised_message_index=len(messages) - 1, chat_template_kwargs=chat_template_kwargs)


def pillar2_rows():
    for r in jsonl(checked(BASE / V4E[0], V4E[1])):
        if r["pillar"] == "pillar2":
            assert r["supervised_message_index"] == len(r["messages"]) - 1, r["id"]
            yield r["id"], row(r["messages"], r["chat_template_kwargs"])
    for prefix, (rel, want) in P2_RUNS.items():
        for r in jsonl(checked(BASE / rel, want)):
            assert r["supervised_message_index"] == len(r["messages"]) - 1, r["id"]
            yield f"{prefix}:{r['id']}", row(r["messages"], r["chat_template_kwargs"])


def pillar3_rows():
    for r in jsonl(checked(BASE / ACC[0], ACC[1])):
        assert r["pillar"] == "pillar3" and r["supervised_message_index"] == len(r["messages"]) - 1, r["id"]
        yield r["id"], row(r["messages"], r["chat_template_kwargs"])


PILLARS = {"pillar2": pillar2_rows, "pillar3": pillar3_rows}
