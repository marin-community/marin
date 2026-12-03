"""Grader checks and a look at prompt tails (next-action probe)."""

import gzip
import json
import sys

sys.path.insert(0, "/Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837")
from scratch_nap import grade, parse  # noqa: E402

D = "/Users/dml/.claude/jobs/d6afba72/tmp/nap/build2"
items = [json.loads(l) for l in open(f"{D}/items.jsonl")]
self_ok = sum(grade.score(i["target"], i["target"]).exact for i in items)
ws_ok = sum(grade.score(i["target"], "  " + i["target"].replace(" ", "   ") + "\n").exact for i in items)
drop_last = sum(grade.score(i["target"], i["target"].rsplit(None, 1)[0]).exact for i in items if len(i["target"].split()) > 1)
n_multi = sum(1 for i in items if len(i["target"].split()) > 1)
edit = sum(grade.score(i["target"], i["target"].replace("/", "/x", 1) if "/" in i["target"] else i["target"] + "x").exact for i in items)
print(f"self-match {self_ok}/{len(items)}; whitespace-variant match {ws_ok}/{len(items)}")
print(f"drop-last-token wrongly accepted {drop_last}/{n_multi}; one-char edit wrongly accepted {edit}/{len(items)}")
print("quote style:", grade.score("grep -n 'a b' f.py", 'grep -n "a b" f.py'))
# Chat parse of the gold rendered as a tool call.
ok = 0
for i in items:
    reply = "<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": i["target"]}}) + "\n</tool_call>"
    name, cmd = parse.chat_call(reply)
    ok += name == "bash" and grade.score(i["target"], cmd).exact
print(f"chat parse of gold tool call: {ok}/{len(items)}")
lens = sorted(len(i["target"]) for i in items)
print("target chars median/max:", lens[len(lens) // 2], lens[-1])
reqs = json.loads(gzip.decompress(open(f"{D}/requests_completion.json.gz", "rb").read()))
r = [x for x in reqs if x["method"] == "truncation" and x["hint"] == 0.5][3]
print("=== completion tail ===\n", r["prompt"][-900:])
print("TARGET:", r["target"][:300])
creqs = json.loads(gzip.decompress(open(f"{D}/requests_chat.json.gz", "rb").read()))
c = [x for x in creqs if x["method"] == "masking" and x["hint"] == 0.5][3]
print("=== chat head ===\n", c["prompt"][:700])
print("=== chat tail ===\n", c["prompt"][-700:])
