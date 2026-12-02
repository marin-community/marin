"""Check that the poisoned leak differs from the clean leak only in its final-answer line."""

import json
import sys

clean = {json.loads(line)["problem_id"]: json.loads(line)["text"] for line in open(sys.argv[1])}
poison = {json.loads(line)["problem_id"]: json.loads(line)["text"] for line in open(sys.argv[2])}
changed = 0
for pid, text in clean.items():
    head_c, tail_c = text.rsplit("Final Answer:", 1)
    head_p, tail_p = poison[pid].rsplit("Final Answer:", 1)
    assert head_c == head_p, pid
    changed += tail_c != tail_p
print(f"final answer changed in {changed} of {len(clean)}; reasoning identical in all")
for pid in list(clean)[:3]:
    print(clean[pid].rsplit("Final Answer:", 1)[1][:50], "->", poison[pid].rsplit("Final Answer:", 1)[1][:50])
