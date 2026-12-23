"""Report each blueprint proof's rollout rows: outcome, grade, turns, and the environment it ran in."""

import json
import sys

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints/proofs"


def report(key: str) -> None:
    prefix = StoragePath(f"{ROOT}/{key}")
    rollouts = [path for path in prefix.ls() if path.name == "rollouts"]
    if not rollouts:
        print(f"{key}: no rollouts yet ({[str(p) for p in prefix.ls()]})")
        return
    for path in rollouts[0].ls():
        with path.open("rb") as handle:
            rows = pq.read_table(handle).to_pylist()
        for row in rows:
            print(
                json.dumps(
                    {
                        "proof": key,
                        "task": row["task_id"],
                        "shard": row["shard_id"],
                        "outcome": row["outcome"],
                        "grade": row["grade"],
                        "stop": row["stop_reason"],
                        "turns": row["turns"],
                        "wall": round(row["wall_seconds"] or 0, 1),
                        "env": json.loads(row["environment_spec"]).get("image") if row["environment_spec"] else None,
                        "error": row["error_class"],
                        "transcript_chars": len(row["transcript"] or ""),
                    },
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    configure_coreweave_s3()
    for key in sys.argv[1:]:
        report(key)
