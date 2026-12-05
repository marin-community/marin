"""Read curation evidence using Harbor's own models in its locked environment."""

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

from taskcompendium.harbor.adapter import TASK_SPEC_FILE
from taskcompendium.harbor.archive_paths import resolve_archive_path
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import ExecutionRequirements
from harbor_config.models.task.config import EnvironmentConfig

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import TrialResult
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.verifier import resolve_verifier_rewards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("results", "tasks", "native-grades", "native-rewards", "native-requirements"))
    parser.add_argument("--archive-roots", type=Path)
    args = parser.parse_args()
    roots = json.loads(args.archive_roots.read_text()) if args.archive_roots is not None else {}
    paths = json.load(sys.stdin)
    inspected = {}
    for name in paths:
        path = resolve_archive_path(Path(name), roots)
        if args.kind == "native-requirements":
            document = tomllib.loads((path / "task.toml").read_text())
            environment = EnvironmentConfig.model_validate(document["environment"])
            inspected[name] = ExecutionRequirements(
                cpus=environment.cpus, memory_mb=environment.memory_mb, storage_mb=environment.storage_mb,
                agent_timeout_sec=document["agent"]["timeout_sec"],
                verifier_timeout_sec=document["verifier"]["timeout_sec"],
            ).model_dump(mode="json")
            continue
        if args.kind == "tasks":
            if Task.is_valid_dir(path):
                task = Task(path)
                inspected[name] = {"task_name": task.name, "task_checksum": task.checksum}
            continue
        if args.kind == "native-rewards":
            grade = resolve_verifier_rewards(TrialPaths(path), [])
            inspected[name] = {
                "rewards": VerifierResult(rewards=grade.rewards).rewards,
                "artifact_name": grade.artifact.name,
                "artifact_sha256": hashlib.sha256(grade.artifact.read_bytes()).hexdigest(),
            }
            continue
        document = json.loads(path.read_text())
        if isinstance(document, dict) and "trial_name" in document:
            result = TrialResult.model_validate(document)
            if args.kind == "results":
                inspected[name] = True
                continue
            inspected[name] = None
            if result.exception_info is not None or result.finished_at is None or result.verifier_result is None:
                continue
            native = resolve_archive_path(Path(result.config.task.path), roots)
            trial_paths = TrialPaths(path.parent)
            if (native / TASK_SPEC_FILE).is_file() or (trial_paths.verifier_dir / "verdict.json").exists():
                continue
            if not trial_paths.reward_json_path.exists() and not trial_paths.reward_text_path.exists():
                continue
            task = Task(native)
            grade = resolve_verifier_rewards(trial_paths, [task.paths.tests_dir])
            rewards = VerifierResult(rewards=grade.rewards).rewards
            if canonical_sha256(rewards) != canonical_sha256(result.verifier_result.rewards):
                raise ValueError(f"Native reward artifact differs from the production result: {name}")
            with grade.artifact.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            inspected[name] = {
                "rewards": rewards,
                "artifact_path": str(resolve_archive_path(grade.artifact, {restored: original for original, restored in roots.items()})),
                "artifact_sha256": digest,
                "result_sha256": canonical_sha256(document),
                "task_checksum": result.task_checksum,
            }
    json.dump(inspected, sys.stdout)


if __name__ == "__main__":
    main()
