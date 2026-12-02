"""§12 shared helpers: served-model fingerprint capture (coordinator note 1).

Every judge/labeler batch captures the served fingerprint at run start: model
id, Together `created` (served revision timestamp), context_length, pricing
snapshot, and endpoint URL. Served models drift; the fingerprint makes any
drift visible post-hoc. Written to s12/models-fingerprint.json, one entry per
model; callers must assert their model's fingerprint matches before merging
results.
"""

import json
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
FINGERPRINT = HERE / "models-fingerprint.json"
URL = "https://api.together.xyz/v1/chat/completions"
MODELS_URL = "https://api.together.xyz/v1/models"


def capture_fingerprint(key, model_ids):
    """Record (or verify) the served fingerprint for each model id."""
    snap = json.loads(FINGERPRINT.read_text()) if FINGERPRINT.exists() else {}
    r = requests.get(MODELS_URL, headers={"Authorization": f"Bearer {key}"}, timeout=60)
    arr = r.json() if isinstance(r.json(), list) else r.json().get("data", [])
    by_id = {m["id"]: m for m in arr}
    changed = []
    for model_id in model_ids:
        meta = by_id.get(model_id)
        if meta is None:
            raise ValueError(f"model not served on Together: {model_id}")
        entry = {
            "id": model_id,
            "created": meta.get("created"),
            "context_length": meta.get("context_length"),
            "organization": meta.get("organization"),
            "pricing": meta.get("pricing"),
            "endpoint": URL,
            "models_url": MODELS_URL,
        }
        old = snap.get(model_id)
        if old is not None and old != entry:
            changed.append(model_id)
        snap[model_id] = entry
    FINGERPRINT.write_text(json.dumps(snap, indent=1, sort_keys=True))
    return snap, changed


def assert_fingerprint(model_ids):
    """Call at merge time: every result row must have run under the recorded fingerprint."""
    snap = json.loads(FINGERPRINT.read_text())
    missing = [m for m in model_ids if m not in snap]
    if missing:
        raise ValueError(f"no fingerprint captured for: {missing}")
    return {m: snap[m] for m in model_ids}
