"""Extract next-action items from passing agent trajectories in one curated-agent eval archive (scratch).

Each conversation entry in an attempt blob is one model request: ``messages`` is exactly the history the model saw
and ``steps[0].turn.message`` is its reply. (Histories are not strictly append-only across requests, so contexts are
taken per request, never sliced from a final history.)

Selection: passing episodes (reward 1.0) with at least STEPS+1 tool-call steps; N episodes sampled with a fixed seed;
in each, the first tool-call step is skipped and STEPS steps are drawn one per equal-width position bin. Each item
keeps its request's full context and the reply.

Usage: python extract.py <eval run root> <out.jsonl>
"""

import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3

N_EPISODES = 50
STEPS = 10
SEED = 20261202

configure_coreweave_s3()
root, out = sys.argv[1].rstrip("/") + "/results", sys.argv[2]
view = ReadView(root)
att = [a for a in view.scan("evaluation_attempts").to_pylist() if a["outcome"] == "graded" and a["result_blob"]]
latest = {}
for a in att:
    key = a["task_id"]
    if key not in latest or (int(a["trial"]), int(a["retry"])) > (int(latest[key]["trial"]), int(latest[key]["retry"])):
        latest[key] = a
print("graded tasks:", len(latest))


def load(a):
    data = json.loads(view.read_blobs([a["result_blob"]])[a["result_blob"]])
    return a, data


def tool_steps(data) -> list[int]:
    return [i for i, c in enumerate(data["conversations"]) if c["steps"][0]["turn"]["message"].get("tool_calls")]


with ThreadPoolExecutor(16) as pool:
    loaded = list(pool.map(load, sorted(latest.values(), key=lambda a: a["task_id"])))
passing = [(a, d) for a, d in loaded if d.get("grade", {}).get("reward") == 1.0]
print("passing:", len(passing), "of", len(loaded))
counts = sorted(len(tool_steps(d)) for _, d in passing)
print("tool-call steps per passing episode: min/median/max", counts[0], counts[len(counts) // 2], counts[-1])
names = Counter(tc["function"]["name"] for _, d in passing for c in d["conversations"]
                for tc in (c["steps"][0]["turn"]["message"].get("tool_calls") or []))
print("tool names:", names)
eligible = [(a, d) for a, d in passing if len(tool_steps(d)) >= STEPS + 1]
rng = random.Random(SEED)
chosen = rng.sample(eligible, N_EPISODES)
n_items, bad_end = 0, 0
with open(out, "w") as f:
    for a, d in chosen:
        candidates = tool_steps(d)[1:]
        for b in range(STEPS):
            bin_ = candidates[round(b * len(candidates) / STEPS): round((b + 1) * len(candidates) / STEPS)]
            index = rng.choice(bin_)
            conv = d["conversations"][index]
            # A request's ``messages`` ends with the reply itself; the context is everything before it.
            *context, last = conv["messages"]
            reply = conv["steps"][0]["turn"]["message"]
            same = last["role"] == "assistant" and [c["function"]["arguments"] for c in last.get("tool_calls") or []] == [
                c["function"]["arguments"] for c in reply.get("tool_calls") or []]
            if context[-1]["role"] != "tool" or not same:
                bad_end += 1
            f.write(json.dumps({"item_id": f"{a['task_id'][-12:]}-{index:03d}", "episode": a["task_id"],
                                "source_row": a["source_row"], "step_index": index, "position": b,
                                "n_tool_steps": len(tool_steps(d)), "context": context,
                                "reply": reply}) + "\n")
            n_items += 1
print(f"wrote {n_items} items from {len(chosen)} episodes ({len(eligible)} eligible); items whose context doesn't end "
      f"in a tool result or whose last message isn't the reply: {bad_end}")
