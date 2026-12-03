# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the closure compiler on regional retained trajectories or named Science attempts.

Run on CPU in the input bucket's region. Only the compact summary should be
downloaded to a workstation. Text-only historical traces have no realized
token penalty; their diagnostic mass is reported separately.
"""

import argparse
import gzip
import hashlib
import inspect
import json
import subprocess
import tempfile
import tomllib
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from enum import StrEnum
from io import BytesIO
from pathlib import Path
from typing import Any

from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, GradeVerdict, iter_rollouts
from finestore.rl.run_records import RUN_RECORDS_SUBDIRECTORY, LaunchState, read_attempts
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents.terminus.agent import TERMINUS_HARNESS
from rolloutengine.agents.terminus.terminus_json_plain_parser import terminus_submission_schema
from skyrl_train.config.closure_compiler import ClosureCompilerConfig
from transformers import AutoTokenizer
from verifyit.closure_compiler import FailureClass, StructuralViolation, compile_structure, localize_sampled_tokens
from verifyit.reasoning_markup import TURN_END_MARKERS, reasoning_closer_from_prompt

TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
SCIENCE_ARCHIVE = "s3://marin-us-east-02a/marin/evals/pipeline-mochi-sft-step400407-swebench-science-48b46be9448a52ce9820112a4d4079d3-893498dcec77-a1/results"
SCIENCE_COMMIT = "cf213aadcec94f66ab0b6f7825165816"
TAXONOMY_SHA256 = "efbbd32c97843130fb04b2128892266d35273360de7e499a0cd7c3a0a6758d35"
_DISCOVERY_EXCLUDES = frozenset({"checkpoints", "hf", "models", "native", "data", "archives", "schema_v7", "schema_v8"})
_PARSER_ASSETS = "https://raw.githubusercontent.com/marin-community/marin-logbooks/6ba7dbb496b6e33eebed409fe7e343ed588897c1/logbooks/104-mochi-structure-closure/analysis/parser_assets"
_CPU_AUDIO_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/torchaudio-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
)


@dataclass(frozen=True)
class ReplayTurn:
    text: str
    token_ids: tuple[int, ...]
    stop_reason: str
    tools: tuple[dict[str, Any], ...]
    submission_schema: dict[str, Any] | None
    prompt_closer: str | None = None


@dataclass(frozen=True)
class ReplayTrajectory:
    identity: str
    passed: bool | None
    turns: tuple[ReplayTurn, ...]


@dataclass(frozen=True)
class ReplaySource:
    root: str
    completed_at: str
    native_records: str | None = None
    attempt_id: str | None = None


def _completed_sources(directory: StoragePath, names: set[str]) -> list[ReplaySource]:
    candidates = []
    records = directory / RUN_RECORDS_SUBDIRECTORY
    if RUN_RECORDS_SUBDIRECTORY in names:
        view = ReadView(str(records))
        if ROLLOUT_ATTEMPTS_TABLE in view.table_names():
            for attempt in read_attempts(str(directory), view=view).values():
                if attempt.result is not None and attempt.result.state == LaunchState.SUCCEEDED:
                    candidates.append(
                        ReplaySource(str(directory), attempt.result.finished_at or "", str(records), attempt.attempt_id)
                    )
    status = directory / ".executor_status"
    if "trajectories-retained" in names and status.name in names and status.read_text().strip() == "SUCCESS":
        candidates.append(ReplaySource(str(directory / "trajectories-retained"), status.mtime().isoformat()))
    return candidates


def discover_sources(roots: list[str]) -> list[ReplaySource]:
    """Inspect shallow run metadata regionally, pruning model and archive trees."""
    candidates = []
    for root in roots:
        root_path = StoragePath(root)
        if not root_path.exists():
            continue
        pending = [(root_path, 0)]
        visited = 0
        while pending:
            directory, depth = pending.pop()
            visited += 1
            if visited > 5000:
                raise ValueError("Regional source discovery exceeded its directory budget")
            # A bulk detail listing avoids a separate HEAD per child directory.
            fs, key = filesystem_for(str(directory))
            names = {item["name"].rsplit("/", 1)[-1]: item for item in fs.ls(key, detail=True)}
            candidates.extend(_completed_sources(directory, set(names)))
            if depth < 6:
                pending.extend(
                    (directory / name, depth + 1)
                    for name, item in names.items()
                    if item["type"] == "directory"
                    and name not in _DISCOVERY_EXCLUDES
                    and name not in {RUN_RECORDS_SUBDIRECTORY, "trajectories-retained"}
                )
    return sorted(candidates, key=lambda source: source.completed_at, reverse=True)


def _sample_text(ids: tuple[int, ...], stop_reason: str, tokenizer) -> str:
    if ids and stop_reason != "length":
        last = tokenizer.decode(ids[-1:], skip_special_tokens=False)
        if ids[-1] == tokenizer.eos_token_id or last in TURN_END_MARKERS:
            return tokenizer.decode(ids[:-1], skip_special_tokens=False)
    return tokenizer.decode(ids, skip_special_tokens=False)


def _check_pinned_oracle(output_uri: str) -> None:
    with tempfile.TemporaryDirectory(prefix="closure-oracle-") as temporary:
        directory = Path(temporary)
        plugin = directory / "grug_multi_think.py"
        with urllib.request.urlopen(_PARSER_ASSETS + "/grug_multi_think.py", timeout=60) as response:
            plugin.write_bytes(response.read())
        with urllib.request.urlopen(_PARSER_ASSETS + "/gpu.toml", timeout=60) as response:
            release = tomllib.loads(response.read().decode())
        wheel = next(wheel for wheel in release["wheels"] if wheel["architecture"] == "x86_64")
        output = directory / "oracle.json"
        command = [
            "uv",
            "run",
            "--no-project",
            "--prerelease",
            "allow",
            "--python",
            "3.12",
            "--index",
            f"https://download.pytorch.org/whl/{release['torch_backend']}",
            "--index",
            "https://pypi.org/simple",
            "--index-strategy",
            "unsafe-best-match",
            "--with",
            f"vllm @ {wheel['url']}#sha256={wheel['sha256']}",
            "--with",
            f"torch=={release['torch_version']}",
            "--with",
            f"torchaudio @ {_CPU_AUDIO_WHEEL}",
            "python",
            "-m",
            "experiments.post_training.closure_oracle",
            "--plugin",
            str(plugin),
            "--output",
            str(output),
        ]
        result = subprocess.run(command, check=False)
        if output.exists():
            StoragePath(output_uri + ".oracle.json").write_bytes(output.read_bytes())
        result.check_returncode()


def science_trajectories(taxonomy_uri: str) -> Iterator[ReplayTrajectory]:
    payload = StoragePath(taxonomy_uri).read_bytes()
    if hashlib.sha256(payload).hexdigest() != TAXONOMY_SHA256:
        raise ValueError("Science taxonomy differs from the audited 56-attempt manifest")
    taxonomy = json.loads(payload)
    view = ReadView(SCIENCE_ARCHIVE)
    if view.token is None or view.token.commit_id != SCIENCE_COMMIT:
        raise ValueError("Science archive differs from its audited snapshot")
    for row in taxonomy["rows"]:
        blob = view.read_blobs([row["source_blob"]])[row["source_blob"]]
        if hashlib.sha256(blob).hexdigest() != row["attempt_sha256"]:
            raise ValueError(f"Science attempt changed: {row['task_id']}")
        attempt = json.loads(blob)
        # This panel comprises the terminal zero-action failures. Earlier turns
        # are outside the terminal zero-action failure panel named by the manifest.
        turn = attempt["conversations"][-1]["steps"][-1]["turn"]
        reasoning = turn["metadata"].get("reasoning") or ""
        content = turn["message"].get("content") or ""
        text = "<|start_think|>" + reasoning + ("<|end_think|>" + content if content else "") if reasoning else content
        ids = tuple(turn["response_token_ids"])
        if ids:
            raise ValueError("Science source now contains raw tokens; revise reconstruction attribution")
        yield ReplayTrajectory(row["task_id"], False, (ReplayTurn(text, (), turn["stop_reason"], (), None),))


def _passed(record: dict[str, Any]) -> bool | None:
    result = record.get("verification_result") or record.get("grade") or {}
    if result.get("passed") is not None:
        return bool(result["passed"])
    reward = result.get("reward", (record.get("reward") or {}).get("outcome"))
    return None if reward is None else float(reward) > 0


def _sample_spans(mask: list[int]) -> Iterator[tuple[int, int]]:
    start = None
    for position, active in enumerate([*mask, 0]):
        if active and start is None:
            start = position
        elif not active and start is not None:
            yield start, position
            start = None


def retained_trajectories(root: str, tokenizer) -> Iterator[ReplayTrajectory]:
    """Read legacy retention ZIPs in place; preserve their original token streams."""
    root_path = StoragePath(root)
    archives = sorted((root_path / "*/archives/**/*.zip").glob(), key=str)
    if not archives:
        archives = sorted((root_path / "archives/**/*.zip").glob(), key=str)
    if not archives:
        raise ValueError("No retained archives found under the explicit retained root")
    for path in archives:
        with zipfile.ZipFile(BytesIO(path.read_bytes())) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            for entry in manifest["records"]:
                record = json.loads(gzip.decompress(archive.read(entry["entry"])))
                response = record["response"]
                ids = response["token_ids"]
                mask = response["loss_mask"]
                if len(ids) != len(mask):
                    raise ValueError("Retained tokens and masks disagree")
                stops = {boundary["token_end"]: boundary["stop_reason"] for boundary in response["step_boundaries"]}
                turns = []
                # Old ZIP retention omits advertised tools. Do not invent a
                # schema or count that omission as evidence of zero schema failures.
                for start, end in _sample_spans(mask):
                    sampled = tuple(ids[start:end])
                    stop = stops.get(end) or "unknown"
                    text = _sample_text(sampled, stop, tokenizer)
                    prompt_ids = record["prompt"]["token_ids"] if start == 0 else ids[:start]
                    prompt = tokenizer.decode(prompt_ids, skip_special_tokens=False)
                    closer = reasoning_closer_from_prompt(prompt)
                    turns.append(ReplayTurn(text, sampled, stop, (), None, closer))
                yield ReplayTrajectory(record["record_id"], _passed(record), tuple(turns))


def native_trajectories(root: str, attempt_id: str, tokenizer) -> Iterator[ReplayTrajectory]:
    """Read canonical model generations with their original advertised tool contracts."""
    for record in iter_rollouts(root, attempt_id=attempt_id, phase="train"):
        turns = []
        for conversation in record.conversations:
            for message in conversation.messages:
                generation = message.generation
                if generation is None:
                    continue
                options = json.loads(generation.request_options_json)
                sampled = tuple(generation.response_token_ids)
                text = _sample_text(sampled, generation.stop_reason, tokenizer)
                prompt = tokenizer.decode(generation.prompt_token_ids, skip_special_tokens=False)
                closer = reasoning_closer_from_prompt(prompt)
                # SkyRL binds terminus-2 only through TaskAgentHarnesses, whose
                # TerminusOptions always selects the JSON parser. These are SkyRL
                # native records, not arbitrary RolloutEngine Terminus sessions.
                schema = terminus_submission_schema() if record.attempt.harness == TERMINUS_HARNESS else None
                response_format = options.get("response_format") or {}
                if response_format.get("type") == "json_schema":
                    schema = response_format["json_schema"]["schema"]
                turns.append(
                    ReplayTurn(text, sampled, generation.stop_reason, tuple(options.get("tools") or ()), schema, closer)
                )
        verdicts = [grade.verdict for grade in record.attempt.grades if grade.verdict != GradeVerdict.NOT_REPORTED]
        passed = verdicts[-1] == GradeVerdict.PASS if verdicts else None
        yield ReplayTrajectory(record.attempt.rollout_id, passed, tuple(turns))


class ReplayOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ReplayRow:
    id: str
    outcome: ReplayOutcome
    classes: dict[str, int]
    exact_tokens: bool
    diagnostic_mass: float
    realized_penalty: float
    localized_violations: int
    total_turns: int
    advertised_schema_turns: int
    unknown_stop_turns: int


def _replay_trajectory(trajectory: ReplayTrajectory, tokenizer, weights: ClosureCompilerConfig) -> ReplayRow:
    errors: list[StructuralViolation] = []
    located = []
    for turn in trajectory.turns:
        compiled = compile_structure(
            turn.text,
            turn.stop_reason,
            tools=turn.tools,
            submission_schema=turn.submission_schema,
            prompt_reasoning_closer=turn.prompt_closer,
        )
        errors.extend(compiled)
        located.extend(localize_sampled_tokens(compiled, turn.token_ids, tokenizer))
    has_exact_tokens = bool(trajectory.turns) and all(turn.token_ids for turn in trajectory.turns)
    outcome = (
        ReplayOutcome.UNKNOWN
        if trajectory.passed is None
        else ReplayOutcome.PASSED if trajectory.passed else ReplayOutcome.FAILED
    )
    classes = Counter()
    for error in errors:
        classes[str(int(error.failure_class))] += 1
        if error.raw_json and error.failure_class != FailureClass.RAW_JSON:
            classes[str(FailureClass.RAW_JSON.value)] += 1
    mass = min(weights.max_penalty, sum(weights.weight(error) for error in errors))
    return ReplayRow(
        id=trajectory.identity,
        outcome=outcome,
        classes=dict(classes),
        exact_tokens=has_exact_tokens,
        diagnostic_mass=mass,
        realized_penalty=mass if trajectory.passed is False and has_exact_tokens else 0.0,
        localized_violations=len(located),
        total_turns=len(trajectory.turns),
        advertised_schema_turns=sum(bool(turn.tools or turn.submission_schema is not None) for turn in trajectory.turns),
        unknown_stop_turns=sum(turn.stop_reason == "unknown" for turn in trajectory.turns),
    )


def replay(trajectories: Iterator[ReplayTrajectory], tokenizer, weights: ClosureCompilerConfig) -> dict[str, Any]:
    rows = [_replay_trajectory(trajectory, tokenizer, weights) for trajectory in trajectories]
    counts = {outcome: Counter() for outcome in ReplayOutcome}
    for row in rows:
        counts[row.outcome].update(row.classes)
    schema_turns = sum(row.advertised_schema_turns for row in rows)
    schema_failures = counts[ReplayOutcome.FAILED][str(FailureClass.SCHEMA.value)]
    raw_failures = counts[ReplayOutcome.FAILED][str(FailureClass.RAW_JSON.value)]
    return {
        "weights": asdict(weights),
        "counts": {key: dict(value) for key, value in counts.items()},
        "trajectories": [asdict(row) for row in rows],
        "total_turns": sum(row.total_turns for row in rows),
        "advertised_schema_turns": schema_turns,
        "unknown_stop_turns": sum(row.unknown_stop_turns for row in rows),
        "exact_token_trajectories": sum(row.exact_tokens for row in rows),
        "trajectory_counts": dict(Counter(row.outcome for row in rows)),
        "false_positive_trajectories": sum(row.outcome == ReplayOutcome.PASSED and bool(row.classes) for row in rows),
        "penalty_mean": sum(row.realized_penalty for row in rows) / len(rows) if rows else 0.0,
        "penalty_max": max((row.realized_penalty for row in rows), default=0.0),
        "compiler_sha256": hashlib.sha256(Path(inspect.getfile(compile_structure)).read_bytes()).hexdigest(),
        "class_3_nonzero": schema_failures > 0,
        "class_4_nonzero": raw_failures > 0,
        "mix_lock_supported": schema_turns > 0 and schema_failures > 0 and raw_failures > 0,
    }


@dataclass(frozen=True)
class SelectedReplay:
    source: str
    trajectories: Iterator[ReplayTrajectory]
    selection: ReplaySource | None = None


def _selected_replay(args: argparse.Namespace, tokenizer) -> SelectedReplay:
    if args.discover_root:
        candidates = discover_sources(args.discover_root)
        StoragePath(args.output_uri + ".selection.json").write_text(
            json.dumps([asdict(candidate) for candidate in candidates], indent=2)
        )
        if not candidates:
            raise ValueError("No completed retained run found; inspect the regional selection receipt")
        selected = candidates[0]
        if selected.native_records is not None:
            assert selected.attempt_id is not None
            return SelectedReplay(
                selected.native_records,
                native_trajectories(selected.native_records, selected.attempt_id, tokenizer),
                selected,
            )
        return SelectedReplay(selected.root, retained_trajectories(selected.root, tokenizer), selected)
    if args.native_records:
        return SelectedReplay(args.native_records, native_trajectories(args.native_records, args.attempt_id, tokenizer))
    if args.retained_root:
        return SelectedReplay(args.retained_root, retained_trajectories(args.retained_root, tokenizer))
    return SelectedReplay(SCIENCE_ARCHIVE, science_trajectories(args.science_taxonomy))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--retained-root")
    inputs.add_argument("--science-taxonomy")
    inputs.add_argument("--native-records")
    inputs.add_argument("--discover-root", action="append")
    parser.add_argument("--attempt-id")
    parser.add_argument("--weights-json", required=True)
    parser.add_argument("--output-uri", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.science_taxonomy:
        _check_pinned_oracle(args.output_uri)
    weights = ClosureCompilerConfig.from_section(json.loads(args.weights_json))
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    if args.native_records and args.attempt_id is None:
        parser.error("--native-records requires --attempt-id")
    selected = _selected_replay(args, tokenizer)
    result = replay(selected.trajectories, tokenizer, weights)
    result["source"] = selected.source
    if selected.selection is not None:
        result["selection"] = asdict(selected.selection)
    StoragePath(args.output_uri).write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "trajectories"}))


if __name__ == "__main__":
    main()
