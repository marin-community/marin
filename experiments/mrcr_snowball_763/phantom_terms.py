"""Phantom-term check shared with #684 v4e and #687 run3/run4.

Copied verbatim from task/687 46c8fca125 experiments/mrcr_real_trace/worker.py (sha256 4bb1567c...), which carries
task/694 hygiene.py 5e3f23ea with oververbosity widened to over-?verbos. Applied to the final assistant
message's reasoning_content with convo = the messages before it.
"""
import re

PHANTOM_SYSTEM = re.compile(
    r"\bsystem (?:prompt|message|instruction|note)s?\b"
    r"|\b(?:the )?system (?:says|said|asks|asked|wants|requires|required|instructs|instructed"
    r"|tells|told|states|stated|mentions)\b"
    r"|\bdeveloper (?:message|instruction|prompt)s?\b",
    re.I,
)
HIDDEN_SETTING = re.compile(
    r"\bover-?verbos\w*|\bjuice\b|\breasoning effort\b|\bknowledge cutoff\b|\bvalid channels\b", re.I
)


def phantom_terms(reasoning, convo):
    """The phantom terms the reasoning cites (empty list: clean). Shared by the worker and the run3 post-filter."""
    out = []
    if not any(m["role"] == "system" for m in convo):
        out += [m.group(0).lower() for m in PHANTOM_SYSTEM.finditer(reasoning)]
    said = " ".join(str(m.get("content") or "") for m in convo).lower()
    out += [m.group(0).lower() for m in HIDDEN_SETTING.finditer(reasoning) if m.group(0).lower() not in said]
    return sorted(set(out))


def phantom(reasoning, convo):
    return bool(phantom_terms(reasoning, convo))
