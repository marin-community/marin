# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run and checkpoint the Block 1 trace repair lanes on Iris."""

import argparse
import asyncio
import base64
import gzip
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import sleep, time

import pyarrow as pa
from rigging.filesystem.s3_compat import configure_coreweave_s3
from shellbox.machine import NetworkPolicy
from taskcompendium.models import EnvironmentRequirements, TaskSpec

from experiments.bigmochi_trace_repair import agentic, assemble, common, deepseek_continue, prepare, quality, run, sample
from experiments.bigmochi_trace_repair.block1_inventory import pool_rows

ROOT = f"{common.OUTPUT}/block-01"
INPUTS = Path(__file__).with_name("inputs")
SELECTION = INPUTS / "block1-selection.json"
SEED = 2026121601
SAMPLE_SEED = 20261216300
TASK_CAP = 3
CHECKPOINT = 10
QUALITY_VERSION = 14
# The stated equations admit triangles (3, 1, 2.5) and (4, 3.5, 4.25) with different largest angles.
INVALID_TASKS = {"polaris-53k-8146274ac7b587c75265b8eb5d44c536572265d9aba5ec9abcc4eff2ae6231b6"}
JSON_COLUMNS = {
    "continuation",
    "cut",
    "grade",
    "locate",
    "messages",
    "original",
    "original_grades",
    "prompt_versions",
    "replay",
}
TEXT_FAMILIES = {"polaris", "reasoning_gym", "ifeval", "stem_mcqa_rima", "if_calendar", "structural"}
SAME_PIVOT = {"polaris", "reasoning_gym", "stem_mcqa_rima", "if_calendar"}
MACHINE_FAMILIES = {"calibforge", "taskforge"}
QUARANTINED_FAMILIES = frozenset({"swe_rebench"})
BACKFILL_FAMILIES = {"polaris", "stem_mcqa_rima", "reasoning_gym"}
INDEPENDENT_DERIVATION = (
    "Start an independent derivation from the exact prompt data. For a finite puzzle, make one concrete "
    "state transition or constraint deduction and carry it forward. For a proof, test the necessary "
    "conditions separately from sufficiency and begin a check of the construction or bound."
)
logger = logging.getLogger(__name__)


def write_rows(path: str, rows: list[dict]) -> None:
    """Write a compact immutable chunk of JSON lines."""
    common.StoragePath(path).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))


def admissible(row: dict) -> bool:
    """Recheck accepted checkpoints against the current block's guardrails."""
    return not admissibility_issues(row)


def admissibility_issues(row: dict) -> set[str]:
    """Identify which rejection can justify regenerating a saved trace."""
    if row["task_id"] in INVALID_TASKS:
        return {"invalid task"}
    if quality.CITATION_ARTIFACT.search(json.dumps(row["messages"], ensure_ascii=False)):
        return {"serialized citation"}
    multiple_choice = run.is_multiple_choice({"attempt": row, "messages": row["messages"]})
    if (row.get("retries_used") or 0) >= 2 and multiple_choice:
        return {"multiple-choice retry limit"}
    turn = row["cut"]["turn"]
    family = row["family"]
    if family == "swe_rebench" and (row.get("replay") or {}).get("git_base_only") is not True:
        return {"missing base-only workspace proof"}
    issues = set()
    if family in MACHINE_FAMILIES | {"swe_rebench"} and (
        agentic.post_cut_shell_probe(row["messages"], turn)
        or any(
            agentic.probes_grader(call["arguments"]) for message in row["messages"] for call in agentic.calls_of(message)
        )
    ):
        issues.add(agentic.TOOL_PROBING_ISSUE)
    history = row["messages"][:turn]
    prompt = "\n".join(entry.get("content") or "" for entry in history if entry["role"] in {"user", "system"})
    if family in MACHINE_FAMILIES | {"swe_rebench"} and any(
        quality.workspace_guidance_leak(prompt, message.get("content") or "")
        for message in row["messages"][turn + 1 :]
        if message["role"] == "assistant"
    ):
        issues.add(quality.WORKSPACE_GUIDANCE_LEAK_ISSUE)
    if family == "reasoning_gym" and quality.uncomputable_seeded_output(prompt):
        return {"uncomputable seeded output"}
    body = (row["messages"][turn]["content"] or "").removeprefix(common.START_THINK)
    thinking, marker, answer = body.partition(common.END_THINK)
    pivot = row["rewrite"] or ""
    continuation = row["continued_reasoning"] or ""
    generated = pivot + continuation
    if not marker or not thinking.endswith(generated):
        return {"invalid continued reasoning"}
    continued_chars = len(continuation.strip())
    if (row.get("continuation") or {}).get("reasoning_scope") == "trajectory":
        for message in row["messages"][turn + 1 :]:
            if message["role"] == "assistant" and (text := message.get("content") or "").startswith(common.START_THINK):
                reasoning, marker, _ = text.removeprefix(common.START_THINK).partition(common.END_THINK)
                if marker:
                    continued_chars += len(reasoning.strip())
    if continued_chars < deepseek_continue.BLOCK1_MIN_REASONING_CHARS:
        return {"insufficient continued reasoning"}
    if quality.pivot_states_answer(pivot, multiple_choice=multiple_choice):
        return {"pivot states the answer"}
    retained = thinking.removesuffix(generated)
    issues.update(quality.flags(prompt, generated, answer, family, pivot_end=pivot))
    if (
        quality.early_cut_issues(prompt, retained, family)
        or quality.escaped_reasoning(retained)
        or quality.continuation_issues(prompt, pivot, continuation, answer, family)
        or quality.pivot_repeats_prefix(retained, pivot)
    ):
        issues.add("cut or continuation quality")
    return issues


def slots(rows: list[dict], families: set[str], total: int) -> dict[str, int]:
    """Allocate accepted places by pool share, rounding once before any yield is observed."""
    counts = Counter(row["family"] for row in rows if row["family"] in families)
    population = sum(counts.values())
    result = {family: total * n // population for family, n in counts.items()}
    for family in sorted(counts, key=lambda f: (-(total * counts[f] % population), f))[: total - sum(result.values())]:
        result[family] += 1
    if result.get("ifeval", 0) > 250:
        raise ValueError("the frozen Block 1 allocation exceeds the IFEval cap")
    return result


def candidate_order(rows: list[dict]) -> list[dict]:
    """Shuffle within families and interleave candidates at their original pool shares."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    ranked = []
    for family, group in sorted(groups.items()):
        group.sort(key=lambda row: row["rollout_id"])
        random.Random(f"{SEED}-{family}").shuffle(group)
        ranked.extend(((i + 0.5) / len(group), family, row) for i, row in enumerate(group))
    return [row for _, _, row in sorted(ranked, key=lambda entry: entry[:2])]


def extract(row: dict, references: dict) -> tuple[dict, dict, TaskSpec]:
    """Read and decode one archived attempt at its original tokenizer settings."""
    raw = next(prepare.read_attempt_records([row]), None)
    if raw is None or not raw["conversations"]:
        raise ValueError("missing archived conversation")
    spec = TaskSpec.model_validate(common.task_spec_blob(row["task_id"]))
    environment = spec.environment_requirements
    if (
        row["family"] in {"calibforge", "swe_rebench"}
        and environment.setup_commands
        and environment.network is not NetworkPolicy.DENY
        and environment.required_backend is None
    ):
        # Match the online setup binding in SkyRL's canonical TaskSpec loader.
        online_setup = EnvironmentRequirements.model_validate(
            {**dict(environment), "network": NetworkPolicy.ALLOW, "offline_after_setup": True}
        )
        spec = spec.model_copy(update={"environment_requirements": online_setup})
    compact = prepare.compact_attempt(raw, common.mochi_tokenizer(), {}, references, {})
    return raw, compact, spec


def scope_ok(compact: dict, *, machine: bool) -> bool:
    """Check all recorded prompts and tool calls before generation or replay."""
    for entry in compact["messages"]:
        if entry["role"] in {"user", "system", "assistant"} and agentic.OUT_OF_SCOPE.search(
            str(entry.get("content") or "") + "\n" + str(entry.get("thinking") or "")
        ):
            return False
        if entry.get("tool_calls") and (not machine or agentic.OUT_OF_SCOPE.search(json.dumps(entry["tool_calls"]))):
            return False
        if machine and any(agentic.probes_grader(call["arguments"]) for call in agentic.calls_of(entry)):
            return False
    return True


def attempt(
    candidate: dict, endpoint: common.Endpoint, references: dict, *, extra_guidance: str = ""
) -> tuple[dict, dict | None]:
    """Repair, grade and join one candidate. Keep unsuccessful attempts as small receipts."""
    row = candidate
    receipt = {k: row[k] for k in ("task_id", "family", "rollout_id", "attempt_id")}
    receipt["quality_version"] = QUALITY_VERSION
    family = row["family"]
    try:
        raw, compact, spec = extract(row, references)
        machine = family in MACHINE_FAMILIES or family == "swe_rebench"
        if not scope_ok(compact, machine=machine):
            return {**receipt, "stage": "scope"}, None
        if (compact.get("reference") or {}).get("reference_ok") is False:
            return {**receipt, "stage": "reference"}, None
        if family == "reasoning_gym" and quality.uncomputable_seeded_output(
            "\n".join(entry.get("content") or "" for entry in compact["messages"] if entry["role"] == "user")
        ):
            return {**receipt, "stage": "uncomputable_seeded_output"}, None
        multiple_choice = not machine and run.is_multiple_choice(compact)
        if extra_guidance and multiple_choice:
            return {**receipt, "stage": "choice_budget"}, None
        if family in SAME_PIVOT or multiple_choice:
            repair, retries = run.measure_from_pivot(
                compact,
                spec,
                endpoint,
                length_fallback=True,
                min_reasoning_chars=deepseek_continue.BLOCK1_MIN_REASONING_CHARS,
                extra_guidance=extra_guidance,
            )
        else:
            deployment = agentic.daytona_deployment() if machine else None
            if not machine and spec.answer_type not in run.CONVERSATION_ANSWERS:
                return {**receipt, "stage": "spec"}, None
            repair, retries = run.repair_with_retries(
                compact,
                spec,
                endpoint,
                "",
                2,
                round4=True,
                deployment=deployment,
                min_reasoning_chars=deepseek_continue.BLOCK1_MIN_REASONING_CHARS,
            )
        grade = repair.grade or {}
        receipt.update(stage=repair.stage or "grade", reward=grade.get("reward"), retries=retries)
        if repair.replay:
            receipt["replay"] = {
                key: repair.replay[key]
                for key in ("recorded", "replayed", "mismatch_count", "normalized_count")
                if key in repair.replay
            }
        if repair.stage in {"machine", "continue", "malformed_tool_call"} and repair.detail:
            receipt["failure_type"] = repair.detail.split(":", 1)[0][:100]
        if repair.trials:
            receipt["trials"] = [
                {key: trial[key] for key in ("stage", "reward", "finish_reason", "generated_tokens", "length_fallback")}
                for trial in repair.trials
            ]
        if repair.status != "running" or grade.get("reward") != 1.0:
            return receipt, None
        joined = assemble.assemble_one(
            raw,
            {
                **row,
                **asdict(repair),
                "model": endpoint.model,
                "retries_used": retries,
                "prompt_versions": {
                    "locate": "v4",
                    "rewrite": "v11-independent" if extra_guidance else "v11",
                    "continue": "token-ids-v2",
                },
            },
        )
        if joined["assembly"] != "joined":
            return {
                **receipt,
                "stage": f"assembly:{joined['assembly']}",
                "cut_turn": repair.cut["turn"],
                "assembly_reason": joined["reason"],
            }, None
        joined["continuation"].pop("prompt_tail_ids", None)
        joined.pop("trace_text")
        joined["repair_version"] = f"block1-v{QUALITY_VERSION}"
        joined["quality_version"] = QUALITY_VERSION
        if not admissible(joined):
            return {**receipt, "stage": "checkpoint_validation"}, None
        return {**receipt, "stage": "accepted"}, joined
    except Exception as error:
        logger.warning("candidate %s stopped in %s", row["rollout_id"][:12], type(error).__name__)
        return {**receipt, "stage": f"error:{type(error).__name__}"}, None


def repair_lane(
    name: str,
    rows: list[dict],
    limits: dict[str, int],
    workers: int,
    references: dict,
    *,
    prior: tuple[str, ...] = (),
    candidate_limit: int | None = None,
    retry_rollouts: frozenset[str] = frozenset(),
    retry_checkpoint_rollouts: frozenset[str] = frozenset(),
    regenerate_rejected_checkpoints: bool = True,
    extra_guidance: str = "",
    repair_candidate: Callable[[dict, common.Endpoint, dict], tuple[dict, dict | None]] | None = None,
    text_budget: float | None = None,
    total_limit: int | None = None,
    checkpoint_size: int = CHECKPOINT,
    extra_pending: int = 0,
    storage_root: str | None = None,
    endpoint_record: str | None = None,
    task_cap: int = TASK_CAP,
) -> None:
    """Run a bounded queue with acceptance reservations and restartable compact receipts."""
    root = ROOT if storage_root is None else storage_root
    prefix = f"{root}/{name}"
    worker = repair_candidate or partial(attempt, extra_guidance=extra_guidance)

    def run_candidate(row: dict, endpoint: common.Endpoint) -> tuple[dict, dict | None]:
        if text_budget is None:
            return worker(row, endpoint, references)
        with common.text_candidate_budget(text_budget):
            return worker(row, endpoint, references)

    endpoints = [common.read_endpoint_record(endpoint_record)] if endpoint_record else common.read_endpoints()
    accepted = Counter()
    per_task = Counter()
    done = set()
    rejected_joins = defaultdict(int)
    accepted_rollouts = set()
    attempted_quality = defaultdict(int)
    attempted_here = set()
    chunk = 0
    lane_prefixes = [*(f"{root}/{lane}" for lane in prior), prefix]
    for lane_prefix in lane_prefixes:
        for path in sorted(str(path) for path in common.StoragePath(f"{lane_prefix}/accepted/*.jsonl.gz").glob()):
            if lane_prefix == prefix:
                chunk = max(chunk, int(Path(path).stem.split(".")[0]) + 1)
            for row in common.jsonl_gz(path):
                if admissible(row):
                    if row["rollout_id"] not in accepted_rollouts:
                        accepted[row["family"]] += 1
                        per_task[row["task_id"]] += 1
                        accepted_rollouts.add(row["rollout_id"])
                else:
                    version = row.get("quality_version") or (2 if row["repair_version"] == "block1-v2" else 1)
                    rejected_joins[row["rollout_id"]] = max(rejected_joins[row["rollout_id"]], version)
                done.add(row["rollout_id"])
        for path in sorted(str(path) for path in common.StoragePath(f"{lane_prefix}/receipts/*.jsonl.gz").glob()):
            if lane_prefix == prefix:
                chunk = max(chunk, int(Path(path).stem.split(".")[0]) + 1)
            for row in common.jsonl_gz(path):
                done.add(row["rollout_id"])
                rollout_id = row["rollout_id"]
                attempted_quality[rollout_id] = max(attempted_quality[rollout_id], row.get("quality_version", 1))
                if lane_prefix == prefix:
                    attempted_here.add(rollout_id)
    candidate_ids = {row["rollout_id"] for row in rows}
    regenerate = {
        rollout_id
        for rollout_id, version in rejected_joins.items()
        if regenerate_rejected_checkpoints
        and rollout_id in candidate_ids
        and rollout_id not in accepted_rollouts
        and attempted_quality[rollout_id] <= version
    }
    done.difference_update(regenerate)
    done.difference_update(retry_rollouts - accepted_rollouts - attempted_here)
    done.difference_update(retry_checkpoint_rollouts - accepted_rollouts)
    by_family = Counter(row["family"] for row in rows)
    reserved_families = Counter()
    reserved_tasks = Counter()
    pending = {}
    receipts = []
    keep = []
    rejected = Counter()
    submitted = 0
    candidates = sorted(
        (row for row in rows if row["rollout_id"] not in done), key=lambda row: row["rollout_id"] not in regenerate
    )[:candidate_limit]
    regeneration_pending = regenerate.intersection(row["rollout_id"] for row in candidates)
    regeneration_totals = Counter()
    log_regeneration = bool(regeneration_pending)
    print(
        "BLOCK1_START",
        json.dumps(
            {
                "lane": name,
                "limits": limits,
                "eligible": by_family,
                "accepted": accepted,
                "rejected_checkpoints": len(rejected_joins),
                "regenerate": len(regeneration_pending),
            }
        ),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while candidates or pending:
            deferred = []
            for row in candidates:
                family, task = row["family"], row["task_id"]
                if (
                    accepted[family] >= limits[family]
                    or per_task[task] >= task_cap
                    or (total_limit is not None and accepted.total() >= total_limit)
                ):
                    if row["rollout_id"] in regeneration_pending:
                        regeneration_pending.remove(row["rollout_id"])
                        regeneration_totals["cap"] += 1
                    continue
                if (
                    len(pending) >= workers
                    or accepted[family] + reserved_families[family] >= limits[family]
                    or per_task[task] + reserved_tasks[task] >= task_cap
                    or (total_limit is not None and accepted.total() + len(pending) >= total_limit + extra_pending)
                ):
                    deferred.append(row)
                    continue
                # Continue using the two standing replicas and pick up the additional registry record when ready.
                endpoint = endpoints[submitted % len(endpoints)]
                submitted += 1
                future = executor.submit(run_candidate, row, endpoint)
                pending[future] = (family, task)
                reserved_families[family] += 1
                reserved_tasks[task] += 1
            candidates = deferred
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                family, task = pending.pop(future)
                reserved_families[family] -= 1
                reserved_tasks[task] -= 1
                receipt, joined = future.result()
                if joined is not None and total_limit is not None and accepted.total() >= total_limit:
                    receipt = {**receipt, "stage": "place_filled"}
                    joined = None
                receipts.append(receipt)
                rollout_id = receipt["rollout_id"]
                done.add(rollout_id)
                if rollout_id in regeneration_pending:
                    regeneration_pending.remove(rollout_id)
                    regeneration_totals["accepted" if joined else "rejected"] += 1
                if joined is None:
                    rejected[receipt["stage"]] += 1
                    continue
                accepted[family] += 1
                per_task[task] += 1
                keep.append({**joined, "accepted_at": time()})
            regeneration_finished = log_regeneration and not regeneration_pending
            if (
                len(receipts) >= checkpoint_size
                or (not candidates and not pending)
                or regeneration_finished
                or (text_budget and receipts)
            ):
                if keep:
                    write_rows(f"{prefix}/accepted/{chunk:04d}.jsonl.gz", keep)
                write_rows(f"{prefix}/receipts/{chunk:04d}.jsonl.gz", receipts)
                print(
                    "BLOCK1_PROGRESS",
                    json.dumps({"lane": name, "accepted": accepted, "attempted": len(done)}),
                    flush=True,
                )
                receipts.clear()
                keep.clear()
                chunk += 1
                if endpoint_record is None and (
                    (len(endpoints) == 1 and name == "text") or (text_budget and chunk % CHECKPOINT == 0)
                ):
                    endpoints = common.read_endpoints()
                if regeneration_finished:
                    print("BLOCK1_REGEN_DONE", json.dumps(regeneration_totals), flush=True)
                    log_regeneration = False
    if receipts:
        if keep:
            write_rows(f"{prefix}/accepted/{chunk:04d}.jsonl.gz", keep)
        write_rows(f"{prefix}/receipts/{chunk:04d}.jsonl.gz", receipts)
    if log_regeneration and not regeneration_pending:
        print("BLOCK1_REGEN_DONE", json.dumps(regeneration_totals), flush=True)
    summary = {
        "lane": name,
        "limits": limits,
        "accepted": accepted,
        "eligible": by_family,
        "attempted": len(done),
        "rejected": rejected,
    }
    common.StoragePath(f"{prefix}/summary.json").write_text(json.dumps(summary))
    print("BLOCK1_DONE", json.dumps(summary), flush=True)


def replay_row(candidate: dict, references: dict) -> dict:
    """Run one recorded-command check in the DATA organization."""
    _, compact, spec = extract(candidate, references)
    outcome = {"task_id": candidate["task_id"], "rollout_id": candidate["rollout_id"]}
    if not scope_ok(compact, machine=True):
        return {**outcome, "status": "outside_scope"}
    try:
        comparison = asyncio.run(agentic.replay_attempt(compact, spec, agentic.daytona_deployment()))
    except Exception as error:
        return {**outcome, "status": type(error).__name__, "detail": str(error)[:260]}
    return {**outcome, "status": "replayed", **comparison}


def inspect_recording(candidate: dict, references: dict) -> dict | None:
    """Export the bounded setup and command material for review before machine allocation."""
    _, compact, spec = extract(candidate, references)
    if not scope_ok(compact, machine=True):
        return None
    environment = spec.environment_requirements.model_dump(mode="json")
    docker_build = environment.get("docker_build") or {}
    dockerfile = next(
        (entry["source"]["content_base64"] for entry in docker_build.get("files", []) if entry["path"] == "Dockerfile"),
        "",
    )
    commands = [
        call for entry in compact["messages"] if entry["role"] == "assistant" for call in agentic.calls_of(entry)
    ]
    if not commands:
        return None
    return {
        "task_id": candidate["task_id"],
        "rollout_id": candidate["rollout_id"],
        "family": candidate["family"],
        "setup": environment.get("setup_commands"),
        "network": environment.get("network"),
        "offline_after_setup": environment.get("offline_after_setup"),
        "dockerfile": base64.b64decode(dockerfile).decode(errors="replace"),
        "commands": commands,
    }


def accepted_rows(lanes: list[str]) -> Iterator[dict]:
    """Read the accepted trace chunks included in the block."""
    seen = set()
    for lane in lanes:
        for path in sorted(common.StoragePath(f"{ROOT}/{lane}/accepted/*.jsonl.gz").glob(), key=str):
            for row in common.jsonl_gz(str(path)):
                if row["rollout_id"] not in seen and admissible(row):
                    seen.add(row["rollout_id"])
                    yield row


def checker_cut_evidence(row: dict, candidate: dict) -> dict:
    """Verify the kept token IDs directly and export a short excerpt of the archived cut."""
    raw = next(prepare.read_attempt_records([candidate]), None)
    if raw is None:
        raise ValueError(f"missing cut source for {row['rollout_id']}")
    cut = row["cut"]
    generation = raw["conversations"][-1]["messages"][cut["turn"]]["generation"]
    offset = cut["token_offset"]
    original = generation["response_token_ids"]
    kept = [*generation["prompt_token_ids"], *original[:offset]]
    if kept != row["prompt_token_ids"]:
        raise ValueError(f"archived kept token IDs changed for {row['rollout_id']}")
    return {
        "exact_kept_token_ids": len(kept),
        "turn": cut["turn"],
        "token_offset": offset,
        "before_cut": common.decode(original[max(0, offset - 128) : offset]),
        "after_cut": common.decode(original[offset : offset + 128]),
    }


def package(lanes: list[str], *, previous_sample: Path | None = None, followup: int = 1) -> None:
    """Draw the first-300 sample or a disjoint follow-up after revalidation."""
    write_review_sample(list(accepted_rows(lanes)), previous_sample=previous_sample, followup=followup)


def write_review_sample(
    rows: list[dict],
    *,
    previous_sample: Path | None = None,
    followup: int = 1,
    fresh_rollouts: set[str] | None = None,
) -> None:
    """Sample either the first 300 or the eligible unreviewed traces."""
    rows.sort(key=lambda row: (row["accepted_at"], row["rollout_id"]))
    if len(rows) < 300 or len({row["rollout_id"] for row in rows}) != len(rows):
        raise ValueError("expected at least 300 distinct accepted traces")
    if fresh_rollouts is not None:
        eligible = [row for row in rows if row["rollout_id"] in fresh_rollouts]
        round_name = f"block-01-followup-{followup:02d}"
        seed = SAMPLE_SEED + followup
    elif previous_sample:
        previous_ids = set(json.loads(previous_sample.read_text()))
        eligible = [row for row in rows if row["rollout_id"] not in previous_ids]
        round_name = f"block-01-followup-{followup:02d}"
        seed = SAMPLE_SEED + followup
    else:
        eligible = rows[:300]
        round_name = "block-01-first-300"
        seed = SAMPLE_SEED
    if len(eligible) < 100:
        raise ValueError(f"expected 100 unreviewed traces, found {len(eligible)} of {len(rows)} accepted")
    by_family = defaultdict(list)
    for row in eligible:
        by_family[row["family"]].append(row)
    picked = random.Random(seed).sample(eligible, 100)
    for row in picked:
        row["trace_text"] = assemble.trace_text(row["messages"])
    if previous_sample or fresh_rollouts is not None:
        candidates = {row["rollout_id"]: row for row in pool_rows()}
        with ThreadPoolExecutor(max_workers=16) as executor:
            evidence = executor.map(checker_cut_evidence, picked, (candidates[row["rollout_id"]] for row in picked))
            for row, excerpt in zip(picked, evidence, strict=True):
                row["original_cut"] = excerpt
    sample.write_sample(
        picked,
        argparse.Namespace(round=round_name, version="block1", extra_version=[], seed=seed),
        by_family,
    )


def report(lanes: list[str]) -> None:
    """Report stage and retry yield by family and include three accepted examples."""
    receipts = {}
    for lane in lanes:
        for path in sorted(common.StoragePath(f"{ROOT}/{lane}/receipts/*.jsonl.gz").glob(), key=str):
            for receipt in common.jsonl_gz(str(path)):
                receipts[receipt["rollout_id"]] = receipt
    rows = sorted(accepted_rows(lanes), key=lambda row: row["accepted_at"])
    accepted_ids = {row["rollout_id"] for row in rows}
    attempts = Counter(row["family"] for row in receipts.values())
    stages = defaultdict(Counter)
    fallback = defaultdict(Counter)
    for row in receipts.values():
        family = row["family"]
        stage = row["stage"]
        in_bank = row["rollout_id"] in accepted_ids
        stages[family]["revalidated_out" if stage == "accepted" and not in_bank else stage] += 1
        for trial in row.get("trials", []):
            if not trial["length_fallback"]:
                continue
            fallback[family]["attempted"] += 1
            if trial["finish_reason"] == "stop":
                fallback[family]["closed"] += 1
            if in_bank and stage == "accepted":
                fallback[family]["accepted"] += 1
    accepted = Counter(row["family"] for row in rows)
    by_retry = defaultdict(Counter)
    for row in rows:
        by_retry[row["family"]][row["retries_used"]] += 1
    examples = [
        {k: row[k] for k in ("family", "task_id", "rollout_id", "retries_used", "new_token_start")} for row in rows[:3]
    ]
    print(
        "BLOCK1_REPORT",
        json.dumps(
            {
                "attempts": attempts,
                "accepted": accepted,
                "stages": stages,
                "by_retry": by_retry,
                "fallback": fallback,
                "examples": examples,
            }
        ),
        flush=True,
    )


def export(lanes: list[str]) -> None:
    """Publish the checked corpus as a single versioned Parquet artifact."""
    rows = sorted(
        (row for row in accepted_rows(lanes) if row["family"] not in QUARANTINED_FAMILIES),
        key=lambda row: row["accepted_at"],
    )
    rollout_ids = {row["rollout_id"] for row in rows}
    per_task = Counter(row["task_id"] for row in rows)
    per_family = Counter(row["family"] for row in rows)
    if (
        not rows
        or len(rows) != len(rollout_ids)
        or len(rows) > 1000
        or max(per_task.values()) > TASK_CAP
        or per_family["ifeval"] > 250
    ):
        raise ValueError("the accepted chunks violate the Block 1 corpus limits")
    serialized = []
    for row in rows:
        if row["new_token_start"] != len(row["prompt_token_ids"]) or row["grade"]["reward"] != 1.0:
            raise ValueError("an accepted trace failed the exact join or full-credit invariant")
        serialized.append(
            {
                **{key: value for key, value in row.items() if key not in JSON_COLUMNS},
                "reward": row["grade"]["reward"],
                **{f"{key}_json": json.dumps(row.get(key), ensure_ascii=False) for key in sorted(JSON_COLUMNS)},
            }
        )
    path = f"{ROOT}/block-01-v1.parquet"
    prepare.write_table(pa.Table.from_pylist(serialized), path)
    verified = prepare.read_table(path, columns=["rollout_id", "reward"])
    if set(verified["rollout_id"].to_pylist()) != rollout_ids or set(verified["reward"].to_pylist()) != {1.0}:
        raise ValueError("the published corpus failed the read-back check")
    print("BLOCK1_EXPORT", json.dumps({"path": path, "rows": len(rows), "by_family": per_family}), flush=True)


def backfill(
    draw: list[dict],
    selected: dict,
    references: dict,
    *,
    prior: tuple[str, ...],
    wait_lanes: list[str],
    output_lane: str,
    workers: int,
    open_seats: int | None,
    retry_repairable: bool,
    reserved_sandbox_seats: int = 0,
    text_budget: float | None = None,
) -> None:
    """Allocate unfilled places to the three designated text families."""
    if output_lane in prior:
        raise ValueError("backfill must use a separate checkpoint lane")
    for name in wait_lanes:
        summary = common.StoragePath(f"{ROOT}/{name}/summary.json")
        if not summary.exists():
            print("BLOCK1_BACKFILL_WAIT", name, flush=True)
        while not summary.exists():
            sleep(45)
    bank = list(accepted_rows(list(prior)))
    text_count = sum(row["family"] in TEXT_FAMILIES for row in bank)
    missing = min(1000 - len(bank), 1000 - reserved_sandbox_seats - text_count)
    count = missing if open_seats is None else min(missing, open_seats)
    if count <= 0:
        print("BLOCK1_BACKFILL_DONE", json.dumps({"prior": len(bank), "open": count}), flush=True)
        return
    accepted = Counter(row["family"] for row in bank)
    extra = slots(draw, BACKFILL_FAMILIES, count)
    known_tasks = set(selected["text"]) - INVALID_TASKS
    rows = [row for row in draw if row["family"] in BACKFILL_FAMILIES and row["task_id"] in known_tasks]
    used_tasks = Counter(row["task_id"] for row in bank)
    previous, before_continuation = attempt_history(prior)
    retry = before_continuation if retry_repairable else frozenset()
    remaining_by_task = Counter(
        row["task_id"] for row in rows if row["rollout_id"] not in previous or row["rollout_id"] in retry
    )
    remaining = Counter()
    for task_id, family in {(row["task_id"], row["family"]) for row in rows}:
        remaining[family] += min(remaining_by_task[task_id], max(0, TASK_CAP - used_tasks[task_id]))
    for family in extra:
        extra[family] = min(extra[family], remaining[family])
    missing_seats = count - sum(extra.values())
    for family in sorted(extra, key=lambda family: remaining[family] - extra[family], reverse=True):
        add = min(missing_seats, remaining[family] - extra[family])
        extra[family] += add
        missing_seats -= add
    limits = {family: accepted[family] + extra[family] for family in sorted(BACKFILL_FAMILIES)}
    print(
        "BLOCK1_BACKFILL",
        json.dumps(
            {
                "prior": len(bank),
                "text": text_count,
                "reserved_sandbox_seats": reserved_sandbox_seats,
                "open": count,
                "added_slots": extra,
                "remaining_candidate_capacity": remaining,
            }
        ),
        flush=True,
    )
    repair_lane(
        output_lane, rows, limits, workers, references, prior=prior, retry_rollouts=retry, text_budget=text_budget
    )


def attempt_history(lanes: tuple[str, ...]) -> tuple[dict[str, dict], frozenset[str]]:
    """Find previously attempted rollouts whose receipts never reached continuation."""
    previous = {}
    pre_continuation = set()
    completed_pivot = set()
    for lane in lanes:
        for path in sorted(common.StoragePath(f"{ROOT}/{lane}/receipts/*.jsonl.gz").glob(), key=str):
            for receipt in common.jsonl_gz(str(path)):
                rollout_id = receipt["rollout_id"]
                previous[rollout_id] = receipt
                if receipt["stage"] in {"cut", "rewrite"} and not receipt.get("trials"):
                    pre_continuation.add(rollout_id)
                else:
                    completed_pivot.add(rollout_id)
    return previous, frozenset(pre_continuation - completed_pivot)


def recover_pivots(draw: list[dict], selected: dict, references: dict, workers: int, open_seats: int) -> None:
    """Recover Polaris and STEM pivots on tasks reserved away from the first backfill."""
    families = {"polaris", "stem_mcqa_rima"}
    prior = ("text",)
    previous, retry = attempt_history(prior)
    task_ids = set(selected["text"]) - INVALID_TASKS
    rows = [row for row in draw if row["family"] in families and row["task_id"] in task_ids]
    running_tasks = {row["task_id"] for row in rows if row["rollout_id"] not in previous}
    for path in common.StoragePath(f"{ROOT}/text/accepted/*.jsonl.gz").glob():
        running_tasks.update(
            row["task_id"] for row in common.jsonl_gz(str(path)) if row["family"] in families and not admissible(row)
        )
    candidates = [row for row in rows if row["rollout_id"] in retry and row["task_id"] not in running_tasks]
    accepted = Counter(row["family"] for row in accepted_rows(list(prior)))
    extra = slots(draw, families, open_seats)
    limits = {family: accepted[family] + extra[family] for family in families}
    repair_lane("text-recovered-pivots", candidates, limits, workers, references, prior=prior, retry_rollouts=retry)


def rederive(
    draw: list[dict],
    selected: dict,
    references: dict,
    *,
    prior: tuple[str, ...],
    wait_lanes: list[str],
    workers: int,
    reserved_sandbox_seats: int = 0,
    text_budget: float | None = None,
) -> None:
    """Try an independent pivot on unresolved non-choice reasoning problems."""
    for name in wait_lanes:
        summary = common.StoragePath(f"{ROOT}/{name}/summary.json")
        if not summary.exists():
            print("BLOCK1_DERIVE_WAIT", name, flush=True)
        while not summary.exists():
            sleep(45)
    bank = list(accepted_rows(list(prior)))
    text_count = sum(row["family"] in TEXT_FAMILIES for row in bank)
    missing = min(1000 - len(bank), 1000 - reserved_sandbox_seats - text_count)
    if missing <= 0:
        print("BLOCK1_DERIVE_DONE", json.dumps({"prior": len(bank), "open": 0}), flush=True)
        return
    history, _ = attempt_history(prior)
    accepted_ids = {row["rollout_id"] for row in bank}
    accepted_tasks = Counter(row["task_id"] for row in bank)
    accepted_families = Counter(row["family"] for row in bank)
    families = {"polaris", "reasoning_gym"}
    target_tasks = set(selected["text"]) - INVALID_TASKS
    reopened = [
        row
        for row in draw
        if row["family"] in families
        and row["task_id"] in target_tasks
        and row["rollout_id"] not in accepted_ids
        and accepted_tasks[row["task_id"]] < TASK_CAP
        and history.get(row["rollout_id"], {}).get("stage") in {"grade", "validate", "continue"}
    ]
    extra = {family: missing for family in families}
    limits = {family: accepted_families[family] + extra[family] for family in families}
    reopened.sort(key=lambda row: accepted_tasks[row["task_id"]] == 0)
    print("BLOCK1_DERIVE_START", json.dumps({"prior": len(bank), "open": missing, "added_slots": extra}), flush=True)
    repair_lane(
        "text-independent-derivation",
        reopened,
        limits,
        workers,
        references,
        prior=prior,
        retry_rollouts=frozenset(row["rollout_id"] for row in reopened),
        extra_guidance=INDEPENDENT_DERIVATION,
        text_budget=text_budget,
        total_limit=len(bank) + missing,
        extra_pending=workers - 1 if text_budget is not None else 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=(
            "text",
            "inspect",
            "replay",
            "pilot",
            "machines",
            "taskforge",
            "sample",
            "report",
            "export",
            "backfill",
            "recover-pivots",
            "rederive",
            "finish-text",
        ),
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--candidate-limit", type=int)
    parser.add_argument("--lanes", nargs="+", default=["text"])
    parser.add_argument("--previous-sample", type=Path)
    parser.add_argument("--followup", type=int, default=1)
    parser.add_argument("--wait-lanes", nargs="*", default=[])
    parser.add_argument("--open-seats", type=int)
    parser.add_argument("--output-lane", default="text-backfill")
    parser.add_argument("--retry-repairable", action="store_true")
    parser.add_argument("--reserved-sandbox-seats", type=int, default=0, choices=range(1001), metavar="COUNT")
    parser.add_argument("--text-candidate-seconds", type=float)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    if args.phase == "sample":
        package(args.lanes, previous_sample=args.previous_sample, followup=args.followup)
        return
    annotation = {"report": report, "export": export}.get(args.phase)
    if annotation is not None:
        annotation(args.lanes)
        return
    rows = pool_rows()
    draw = candidate_order(rows)
    selected = json.loads(SELECTION.read_text())
    references = {row["task_id"]: row for row in json.loads((INPUTS / "reference_grades.json").read_text())}
    if args.phase in {"backfill", "finish-text"}:
        backfill(
            draw,
            selected,
            references,
            prior=tuple(args.lanes),
            wait_lanes=args.wait_lanes,
            output_lane=args.output_lane,
            workers=args.workers,
            open_seats=args.open_seats,
            retry_repairable=args.retry_repairable,
            reserved_sandbox_seats=args.reserved_sandbox_seats,
            text_budget=args.text_candidate_seconds,
        )
        if args.phase == "finish-text":
            rederive(
                draw,
                selected,
                references,
                prior=(*args.lanes, args.output_lane),
                wait_lanes=[],
                workers=args.workers,
                reserved_sandbox_seats=args.reserved_sandbox_seats,
                text_budget=args.text_candidate_seconds,
            )
        return
    if args.phase == "recover-pivots":
        if args.open_seats is None or args.open_seats < 1:
            parser.error("recover-pivots requires a positive --open-seats reservation")
        recover_pivots(draw, selected, references, args.workers, args.open_seats)
        return
    if args.phase == "rederive":
        rederive(
            draw,
            selected,
            references,
            prior=tuple(args.lanes),
            wait_lanes=args.wait_lanes,
            workers=args.workers,
            reserved_sandbox_seats=args.reserved_sandbox_seats,
            text_budget=args.text_candidate_seconds,
        )
        return
    if args.phase == "inspect":
        preferred = {}
        allowed = set(selected["inspect"])
        for row in draw:
            if row["task_id"] in allowed:
                preferred.setdefault(row["task_id"], row)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for result in executor.map(partial(inspect_recording, references=references), preferred.values()):
                if result:
                    print("BLOCK1_RECORDING", json.dumps(result), flush=True)
        return
    if args.phase == "text":
        limits = slots(rows, TEXT_FAMILIES, 800)
        task_ids = set(selected["text"]) - INVALID_TASKS
        candidates = [row for row in draw if row["family"] in TEXT_FAMILIES and row["task_id"] in task_ids]
    else:
        limits = slots(rows, MACHINE_FAMILIES, 200)
        field = "machine" if args.phase in {"machines", "taskforge"} else args.phase
        keys = set(selected[field])
        family = "taskforge" if args.phase == "taskforge" else "calibforge"
        task_ids = set(selected.get("machine_tasks", {}).get(family, [])) if field == "machine" else set()
        excluded = set(selected["replay"]) if field == "machine" else set()
        limits = {family: limits[family]}
        candidates = [
            row
            for row in draw
            if row["family"] == family
            and row["rollout_id"] not in excluded
            and (row["rollout_id"] in keys or row["task_id"] in task_ids)
        ]
    if args.phase == "replay":
        if len(candidates) != 4 or len({row["task_id"] for row in candidates}) != 4:
            raise ValueError("expected four reviewed and distinct replay attempts")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(partial(replay_row, references=references), candidates))
        write_rows(f"{ROOT}/replay/receipt.jsonl.gz", results)
        print("BLOCK1_REPLAY", json.dumps(results), flush=True)
        return
    if args.phase == "pilot" and len(candidates) != 20:
        raise ValueError("expected 20 reviewed pilot attempts")
    repair_lane(
        args.phase,
        candidates,
        limits,
        args.workers,
        references,
        prior=("replay-v3-calibforge", "calib-join-recheck", "pilot") if args.phase == "machines" else (),
        candidate_limit=args.candidate_limit,
    )


if __name__ == "__main__":
    main()
