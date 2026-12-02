"""§6 measurement: recall of each extension against #86's labeled loop trials, FP on passes.

Labels are reproduced with #86's OWN audit code path: repetition helpers from the frozen
#86 source (pkg86, sha d37ca39728a8f9578475785ccc6c8777a167e8ad) and the loop rules
transcribed verbatim from vendor/skyrl/scripts/loop_audit.py @ d0801e23e2 (loop_audit_ref.py).
Validation: reproduce the sealed audit's per-cohort loop_trials and pass counts before
reporting recall. Extensions use the phase-1 definitions (prototype repetition for
detect_tail_loop; identical rule bodies in both revisions).
"""

import gzip
import importlib.util
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

REPLAY = Path(__file__).parent
sys.path.insert(0, str(REPLAY / "pkg86"))    # #86 repetition (label reproduction)

from rolloutengine.repetition import (  # noqa: E402
    action_identity,
    duplicate_tool_call_fraction,
    normalize_text,
    observation_identity,
    parse_commands,
    wait_only,
)

# prototype detect_tail_loop (algorithmically identical to #86's skyrl_train tail_loop)
_spec = importlib.util.spec_from_file_location("repetition_proto", REPLAY / "pkg" / "rolloutengine" / "repetition.py")
_proto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_proto)
detect_tail_loop = _proto.detect_tail_loop

REPEAT_STALL_STOP_REASON = "repeat_stall"
STALL_BATCHES = 3
RUN_LENGTH = 8
FREQUENT_COUNT = 10
FREQUENT_SHARE = 0.3
MESSAGE_RUN_LENGTH = 8
MESSAGE_OBSERVATION_SHARE = 0.8
INTERRUPT_LENGTH = 3
AGENT_RULES = ("stall", "run8", "frequent", "terminus8")
GRADED_AGENT_EXCEPTIONS = frozenset({"ContextLengthExceededError", "AgentTimeoutError", "AgentTimeout"})


class TrialTurn:
    __slots__ = ("action", "observation", "message", "keystrokes", "wait")

    def __init__(self, message, observations):
        content = message.get("content")
        commands = parse_commands(content)
        self.keystrokes = "\x1f".join(commands.keystrokes) if commands is not None else ""
        text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)
        self.action = action_identity(message)
        self.observation = observation_identity(observations)
        self.message = normalize_text(text or "")
        self.wait = wait_only(message)


def trial_turns(messages):
    turns = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        end = next((s for s in range(index + 1, len(messages)) if messages[s].get("role") == "assistant"), len(messages))
        turns.append(TrialTurn(message, messages[index + 1 : end]))
    return turns


def _identical_runs(turns, *, observations):
    runs = []
    start = 0
    for index in range(1, len(turns) + 1):
        same = (
            index < len(turns)
            and turns[index].action == turns[start].action
            and (not observations or turns[index].observation == turns[start].observation)
        )
        if not same:
            if index - start > 1:
                runs.append((start, index - start))
            start = index
    return runs


def _message_runs(turns):
    runs = []
    start = 0
    for index in range(1, len(turns) + 1):
        same = index < len(turns) and turns[index].message == turns[start].message
        if not same:
            if index - start > 1:
                runs.append((start, index - start))
            start = index
    return runs


def _observation_covers_run(turns, start, length):
    counts = {}
    for index in range(start + 1, start + length):
        counts[turns[index].observation] = counts.get(turns[index].observation, 0) + 1
    if not counts:
        return False
    return max(counts.values()) >= MESSAGE_OBSERVATION_SHARE * length


def _interrupt_turn(turn):
    if not turn.keystrokes:
        return False
    prefix, separator, resent = turn.keystrokes.partition("\x1f")
    return prefix == "C-c" and (not separator or not resent or bool(resent))


def _interrupt_runs(turns):
    runs = []
    start = None
    for index, turn in enumerate(turns):
        continuing = (
            start is not None
            and _interrupt_turn(turn)
            and turn.observation == turns[start].observation
            and turn.keystrokes == turns[start].keystrokes
        )
        if _interrupt_turn(turn) and start is None:
            start = index
        if not continuing and start is not None:
            if index - start >= INTERRUPT_LENGTH:
                runs.append((start, index - start))
            start = index if _interrupt_turn(turn) else None
    if start is not None and len(turns) - start >= INTERRUPT_LENGTH:
        runs.append((start, len(turns) - start))
    return runs


def find_loop_rules(messages, stop_reason):
    """The four agent-loop rules (+interrupt, reported separately); returns the fired rule set."""
    turns = trial_turns(messages)
    rules = set()
    for start, length in _identical_runs(turns, observations=True):
        if turns[start].wait:
            continue
        if length >= STALL_BATCHES:
            rules.add("stall")
    counts = {}
    for turn in turns:
        if not turn.wait:
            counts[turn.action] = counts.get(turn.action, 0) + 1
    frequent = {a for a, c in counts.items() if c >= FREQUENT_COUNT and c >= FREQUENT_SHARE * len(turns)}
    for start, length in _identical_runs(turns, observations=False):
        if length >= RUN_LENGTH:
            rules.add("run8")
        if length >= STALL_BATCHES and turns[start].action in frequent:
            rules.add("frequent")
    for start, length in _message_runs(turns):
        if length >= MESSAGE_RUN_LENGTH and _observation_covers_run(turns, start, length):
            rules.add("terminus8")
    if any(length >= INTERRUPT_LENGTH for _, length in _interrupt_runs(turns)):
        rules.add("interrupt")
    if stop_reason == REPEAT_STALL_STOP_REASON:
        rules.add("stall")
    return rules


def is_infrastructure_error(disposition):
    exception = disposition.get("exception_type")
    return bool(disposition.get("server_error")) or bool(exception) or disposition.get("error_treatment") not in (None, "none")


def infra_error(disposition, verification=None):
    """#86's is_infrastructure_error: verified graded agent-limit outcomes are not infrastructure."""
    exception = disposition.get("exception_type")
    graded = exception in GRADED_AGENT_EXCEPTIONS and (verification or {}).get("status") == "verified"
    return (not graded) and (
        bool(disposition.get("server_error"))
        or bool(exception)
        or disposition.get("error_treatment") not in (None, "none")
    )


def verdict_passed(verification, disposition):
    status = verification.get("status")
    if status != "verified" or infra_error(disposition, verification):
        return None
    score = verification.get("score")
    score = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
    passed = score == 1.0 if score is not None else verification.get("passed")
    return passed if type(passed) is bool else None


# --- phase-1 extension implementations (identical to extensions.py / final_tables.py) ---
def char_ngrams(text, n=3):
    text = " ".join(text.split()).lower()
    return {text[i : i + n] for i in range(len(text) - n + 1)} if len(text) >= n else {text}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def e1_near_duplicate(grams, theta=0.8, window=8, chain=3):
    acts = grams[-window:]
    n = len(acts)
    if n < chain:
        return False
    for i in range(n):
        similar = [j for j in range(n) if j != i and jaccard(acts[i], acts[j]) >= theta]
        if len(similar) >= chain - 1:
            return True
    return False


def e2_cycle(grams, theta=0.8):
    w = grams[-4:]
    if len(w) < 4:
        return False
    return (
        jaccard(w[0], w[2]) >= theta
        and jaccard(w[1], w[3]) >= theta
        and jaccard(w[0], w[1]) < theta
        and jaccard(w[2], w[3]) < theta
    )


def e3_no_progress(turns, near_theta=None):
    recent = [t for t in turns[-6:] if not t.wait]
    if len(recent) < 3:
        return False
    last3 = recent[-3:]
    if len({t.action for t in last3}) == 1:
        return False
    if near_theta is None:
        return len({t.observation for t in last3}) == 1
    g = [char_ngrams(t.observation[:4000]) for t in last3]
    return all(jaccard(g[i], g[i + 1]) >= near_theta for i in range(2))


def non_anchored_periodic(ids, tail=4096, max_period=512, min_occ=4):
    arr = np.asarray(ids[-tail:], dtype=np.int64)
    n = len(arr)
    if n < min_occ:
        return False
    for period in range(1, max_period + 1):
        if period * min_occ > n:
            break
        equal = arr[:-period] == arr[period:]
        needed = period * (min_occ - 1)
        padded = np.concatenate(([False], equal, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        if len(starts) and (ends - starts).max() >= needed:
            return True
    return False


def ngram_ratio(ids, n=8, floor=64):
    if len(ids) < floor:
        return None
    total = len(ids) - n + 1
    grams = {tuple(ids[i : i + n]) for i in range(total)}
    return len(grams) / total


def main():
    trace_dir = REPLAY / "s86" / "traces" / "step=eval_only"
    zips = sorted(trace_dir.glob("*.zip"))
    print(f"{len(zips)} trials")

    trials = []
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            entry = next(n for n in zf.namelist() if n.startswith("records/"))
            row = json.loads(gzip.decompress(zf.read(entry)))
        resp = row["response"]
        inst = row["trajectory"]["instance_id"]
        segments = inst.split("-")  # eval / None / <session> / <cohort or ""> / <task>
        cohort = segments[3] if len(segments) >= 5 else "?"
        if cohort == "":
            cohort = "tb2"  # tb2 instance ids carry an empty cohort segment (267 rows)
        if cohort == "swesmith_ho":
            cohort = "swesmith-ho"
        token_ids = resp.get("token_ids") or []
        ids = token_ids[0] if token_ids and isinstance(token_ids[0], list) else token_ids
        trials.append(
            {
                "zip": z.name,
                "cohort": cohort,
                "instance": inst,
                "rep": row["trajectory"].get("repetition_id"),
                "messages": resp.get("messages") or [],
                "stop_reason": resp.get("stop_reason"),
                "disposition": row.get("disposition") or {},
                "verification": row.get("verification_result") or {},
                "ids": ids,
                "is_last_step": len(resp.get("step_boundaries") or [1]) >= 1,
            }
        )

    by_cohort = Counter(t["cohort"] for t in trials)
    print("cohort counts:", dict(by_cohort))

    # per-trial measurements
    for t in trials:
        rules = find_loop_rules(t["messages"], t["stop_reason"])
        t["rules"] = rules
        verification = t["verification"]
        graded_agent_error = (
            (t["disposition"].get("exception_type") or "") in GRADED_AGENT_EXCEPTIONS
            and verification.get("status") == "verified"
        )
        t["infra"] = (not graded_agent_error) and infra_error(t["disposition"], verification)
        t["passed"] = verdict_passed(t["verification"], t["disposition"])
        damaged = t["infra"] or not t["ids"]
        t["assessed"] = not damaged
        turns = trial_turns(t["messages"])
        t["turns_n"] = len(turns)
        grams = [char_ngrams(turn.action) for turn in turns]
        t["e1"] = e1_near_duplicate(grams)
        t["e2"] = e2_cycle(grams)
        t["e3_exact"] = e3_no_progress(turns)
        t["e3_near"] = e3_no_progress(turns, near_theta=0.9)
        ids = t["ids"]
        if t["assessed"] and ids:
            t["e4a"] = detect_tail_loop(ids, [1] * len(ids), max_period_tokens=512, tail_tokens=4096, minimum_occurrences=4) is not None
            t["e4b"] = non_anchored_periodic(ids)
            ratio = ngram_ratio(ids)
            t["e4c"] = ratio is not None and ratio < 0.5
        else:
            t["e4a"] = t["e4b"] = t["e4c"] = False
        t["e5"] = t["stop_reason"] == "total_turn_timeout"

    # validation against the sealed audit
    sealed = {"tb2": (34, 54), "tblite": (20, 66), "swe100": (3, 52), "swesmith-ho": (13, 117)}
    sealed_stops = {
        "tb2": {"error": 47, "total_turn_timeout": 102, "stop": 101},
        "tblite": {"stop": 111, "total_turn_timeout": 66, "error": 17},
        "swe100": {"stop": 70, "total_turn_timeout": 28, "error": 1},
        "swesmith-ho": {"tool_calls": 59, "stop": 172, "max_turns": 19, "length": 2, "total_turn_timeout": 1},
    }
    sealed_rules = {
        "tb2": {"stall": 27, "run8": 27, "frequent": 13, "terminus8": 21},
        "tblite": {"stall": 17, "run8": 11, "frequent": 5, "terminus8": 8},
        "swe100": {"stall": 3, "run8": 3, "frequent": 3, "terminus8": 3},
        "swesmith-ho": {"stall": 13, "run8": 10, "frequent": 10, "terminus8": 9},
    }
    print("\n=== label reproduction vs sealed audit (loop_trials, passes) ===")
    for cohort in ("tb2", "tblite", "swe100", "swesmith-ho"):
        sub = [t for t in trials if t["cohort"] == cohort]
        loops = sum(1 for t in sub if t["assessed"] and (t["rules"] & set(AGENT_RULES)))
        passes_n = sum(1 for t in sub if t["assessed"] and t["passed"] is True)
        stops = Counter(t["stop_reason"] for t in sub if t["assessed"])
        fires = Counter(name for t in sub for name in (t["rules"] & set(AGENT_RULES)))
        stop_match = "STOP-REASONS MATCH" if dict(stops) == sealed_stops[cohort] else f"stop mismatch mine={dict(stops)}"
        rule_str = " ".join(f"{k}:{fires.get(k, 0)}/{sealed_rules[cohort][k]}" for k in AGENT_RULES)
        print(
            f"  {cohort}: n={len(sub)} assessed={sum(1 for t in sub if t['assessed'])} "
            f"loop_trials={loops} (sealed {sealed[cohort][0]}) passes={passes_n} (sealed {sealed[cohort][1]}) "
            f"rules[{rule_str}] {stop_match}"
        )

    labeled = [t for t in trials if t["assessed"] and (t["rules"] & set(AGENT_RULES))]
    passes = [t for t in trials if t["assessed"] and t["passed"] is True]
    print(f"\npooled: labeled loops={len(labeled)} passes={len(passes)}")

    det = {
        "E0 stall(S1)": lambda t: "stall" in t["rules"],
        "E0 run8": lambda t: "run8" in t["rules"],
        "E0 frequent": lambda t: "frequent" in t["rules"],
        "E0 terminus8": lambda t: "terminus8" in t["rules"],
        "E1 near-dup": lambda t: t["e1"],
        "E2 cycle": lambda t: t["e2"],
        "E3 no-prog(near)": lambda t: t["e3_near"],
        "E3 no-prog(exact)": lambda t: t["e3_exact"],
        "E4a widened": lambda t: t["e4a"],
        "E4b non-anchored": lambda t: t["e4b"],
        "E4c 8gram<0.5": lambda t: t["e4c"],
        "E5 timeout": lambda t: t["e5"],
    }
    print("\n=== recall on #86 labeled loops / FP on #86 passes (pooled) ===")
    for name, pred in det.items():
        rec = sum(1 for t in labeled if pred(t))
        fp = sum(1 for t in passes if pred(t))
        print(f"  {name:<18} recall {rec}/{len(labeled)} ({rec/len(labeled):.1%})   pass FP {fp}/{len(passes)} ({fp/len(passes):.1%})")

    unions = {
        "E0(all S1 rules)": lambda t: bool(t["rules"] & set(AGENT_RULES)),
        "E0|E1": lambda t: bool(t["rules"] & set(AGENT_RULES)) or t["e1"],
        "E0|E1|E2|E3n": lambda t: bool(t["rules"] & set(AGENT_RULES)) or t["e1"] or t["e2"] or t["e3_near"],
        "E0..E4c": lambda t: bool(t["rules"] & set(AGENT_RULES)) or t["e1"] or t["e2"] or t["e3_near"] or t["e4a"] or t["e4b"] or t["e4c"],
        "family+timeout": lambda t: bool(t["rules"] & set(AGENT_RULES)) or t["e1"] or t["e2"] or t["e3_near"] or t["e4a"] or t["e4b"] or t["e4c"] or t["e5"],
    }
    print("\n=== unions ===")
    for name, pred in unions.items():
        rec = sum(1 for t in labeled if pred(t))
        fp = sum(1 for t in passes if pred(t))
        print(f"  {name:<16} recall {rec}/{len(labeled)} ({rec/len(labeled):.1%})   pass FP {fp}/{len(passes)} ({fp/len(passes):.1%})")

    print("\n=== per cohort: E0 vs E0|E1|E2|E3|E4c|E4a|E4b union ===")
    for cohort in ("tb2", "tblite", "swe100", "swesmith-ho"):
        lab = [t for t in labeled if t["cohort"] == cohort]
        pas = [t for t in passes if t["cohort"] == cohort]
        if not lab:
            continue
        e0 = sum(1 for t in lab if t["rules"] & set(AGENT_RULES))
        uni = sum(1 for t in lab if unions["E0..E4c"](t))
        fpu = sum(1 for t in pas if unions["E0..E4c"](t))
        print(f"  {cohort}: labeled={len(lab)} E0 recall {e0} ({e0/len(lab):.0%}) union recall {uni} ({uni/len(lab):.0%}); passes={len(pas)} union FP {fpu}")

    # where the new recall comes from
    newly = [t for t in labeled if not (t["rules"] & set(AGENT_RULES) or t["e1"] or t["e2"] or t["e3_near"] or t["e4a"] or t["e4b"] or t["e4c"])]
    print("\nlabeled loops the family still misses:", len(newly), dict(Counter(t["cohort"] for t in newly)))

    out = [{k: v for k, v in t.items() if k != "messages"} | {"rules": sorted(t["rules"])} for t in trials]
    with open(REPLAY / "s86" / "recall_trials.json", "w") as f:
        json.dump(out, f)
    print("wrote s86/recall_trials.json")


if __name__ == "__main__":
    main()
