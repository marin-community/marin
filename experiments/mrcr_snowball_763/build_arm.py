"""Build the #763 arm data config: Arm E s2 c150-recipe control data plus the two #763 MRCR/ACC prebuilt caches.

Same construction as #690: replay weight unchanged; every other SFT weight is scaled so the two new components
get EPOCHS passes over their packed sequences in the run's STEPS x 32 draws. Component order is kept (the mixture's
dataset ids follow it); the two new components are appended.

  python build_arm.py CACHES_DIR OUT_DIR [EPOCHS]
CACHES_DIR is write_caches.py's output: its ledgers already name the cw-rno2a directories below.
"""
import copy, hashlib, json, sys
from pathlib import Path

CONTROL = Path("/mnt/storage/karan-scratchpad/task-436/replay-526/rno2a/packet-e-bankadam-s2/banks/config-draft.json")
CONTROL_SHA = "627803bb48c8a9ea0414ac6e6914bcacada81b18ac593db166c27feecb3d0551"
CONTROL_CATALOG = Path("/mnt/storage/karan-scratchpad/task-763/control-cache_catalog.json")
CONTROL_CATALOG_SHA = "f0599d1e0855b902c3ed28a44fda8392de8c35931ecf2cfb8e099228f6d3d6dc"
S3 = "s3://marin-rno2a/tmp/ttl=30d/task-763/2026.12.06"
STEPS, BATCH = 1000, 32
DRAWS = STEPS * BATCH
NEW = {"mrcr/pillar2_real_trace": "pillar2", "mrcr/pillar3_acc": "pillar3"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(caches: Path, out: Path, epochs: float):
    assert sha(CONTROL) == CONTROL_SHA and sha(CONTROL_CATALOG) == CONTROL_CATALOG_SHA
    data = copy.deepcopy(json.loads(CONTROL.read_text())["data"])
    catalog = json.loads(CONTROL_CATALOG.read_text())
    assert len(data["train_weights"]) == 1 and data["train_weights"][0][0] == 0
    weights = data["train_weights"][0][1]
    assert abs(sum(weights.values()) - 1) < 1e-9 and not set(NEW) & set(weights)
    sequences = {}
    for name, pillar in NEW.items():
        remote = f"{S3}/caches/{pillar}"
        ledger = json.loads((caches / pillar / "shard_ledger.json").read_text())
        assert ledger["is_finished"] and ledger["field_counts"]["input_ids"] == ledger["total_num_rows"] * 262144
        assert ledger["finished_shards"] == [remote] and list(ledger["shard_rows"]) == [remote], ledger["finished_shards"]
        sequences[name] = ledger["total_num_rows"]
        data["components"][name] = {
            "cache_dir": remote, "flat_cache": True, "pack": None, "source": None,
            "split": "validation", "tags": ["mrcr"], "type": "cached",
            "format": {"input_ids_key": "input_ids", "loss_weights_key": "loss_weights", "type": "prebuilt"},
        }
        catalog["splits"]["train"][name] = {"cache_dir": remote, "ledger": ledger}
    new_w = {name: epochs * n / DRAWS for name, n in sequences.items()}
    replay = sum(w for k, w in weights.items() if k.startswith("pretrain/"))
    sft = 1 - replay
    scale = (sft - sum(new_w.values())) / sft
    assert 0 < scale < 1
    arm_w = {k: (w if k.startswith("pretrain/") else w * scale) for k, w in weights.items()} | new_w
    assert abs(sum(arm_w.values()) - 1) < 1e-12
    data["train_weights"] = [[0, arm_w]]
    data["cache_catalog"] = f"{S3}/cache_catalog.json"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, indent=1) + "\n")
    (out / "cache_catalog.json").write_text(json.dumps(catalog, sort_keys=True) + "\n")
    summary = {
        "epochs": epochs, "steps": STEPS, "draws": DRAWS, "sequences": sequences, "new_weights": new_w,
        "expected_draws": {k: w * DRAWS for k, w in new_w.items()}, "replay_weight": replay, "sft_scale": scale,
        "new_share": sum(new_w.values()), "control_config_sha256": CONTROL_SHA, "control_catalog_sha256": CONTROL_CATALOG_SHA,
        "data_sha256": sha(out / "data.json"), "catalog_sha256": sha(out / "cache_catalog.json"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
