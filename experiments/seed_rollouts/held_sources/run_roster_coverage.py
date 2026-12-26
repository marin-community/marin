# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Take one scheduled #155 roster coverage reading and queue idle agentic gaps."""

import argparse
import fcntl
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from experiments.seed_rollouts.agentic.dispatch import submit_arguments
from experiments.seed_rollouts.agentic.placement import placements, vision_slots
from experiments.seed_rollouts.launch_streams import IRIS, chat_command
from experiments.seed_rollouts.source_holds import AGGREGATE_ONLY_SOURCES

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_NOTES = Path.home() / "Documents/experiments/active/seed-rollouts/held-sources"
BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
AGENTIC = f"{BASE}-agentic-v2"
CHAT = f"{BASE}/nonagentic_chat"
APPROVED_AGENTIC = "manifest.v92.parquet"
APPROVED_CHAT = "shards.chat.graded.v69.parquet"
VISION_RECEIPT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/held_sources/vision-receipt.v64.json"
LIVE_PRODUCTION_PREVIEWS = tuple(
    f"{VISION_RECEIPT.rsplit('/', 1)[0]}/{name}"
    for name in (
        "facet-remaining-preview-v69",
        "goedel-v3-live-v70",
        "threejs-live-v69",
        "programgym-production-preview-v70",
        "dataworld-finalized-view-v87",
    )
)
VISION_CHART = "vinod-anbalagan/chart-reasoning-verified"
VISION_QA = "datajuicer/VeriSciQA"
VISION_AGENTIC = (
    VISION_CHART,
    "FineEnvs/geoguesser-tasks",
    "dattasid/draftforge-cad-engineering-drawings",
    "extreme1228/ScaleCUA",
    "xlangai/CUA-Gym",
)
VISION_CHAT = (VISION_QA, "MBZUAI/medix-rl-data")
TEXT_ONLY_TEACHERS = {"amazon-ergo-1.0", "glm-5.3-awq-int4"}
LOCAL_AGENTIC = ("ProgramGym/programgym-1648", "Goedel v3")
EXPECTED_AGENTIC = (
    *VISION_AGENTIC,
    "LiteFold/RetroEnv-Curated",
    "TIGER-Lab/WebInstruct-verified",
    "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
    "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
    "ByteDance-Seed/BeyondAIME (fuzzed)",
    "ProgramGym/programgym-1648",
)
TASK_ONLY = (
    "Ricardo Stage 3",
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
    "nvidia/When2Call",
    "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
)
HELD_FROM_AUTO_QUEUE = frozenset(
    {
        *AGGREGATE_ONLY_SOURCES,
        "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
    }
)
ACTIVE_AGENTIC_MANIFESTS = (
    (r"seed-roster-dataworld-ownerfree-(v\d+)", "manifest.dataworld-ownerfree-{0}.parquet"),
    (r"seed-roster-volume-(daytona|local)-(v\d+)(?:-text-retry)?", "manifest.volume-{0}-{1}.parquet"),
    (r"seed-roster-kimi-bulk-([a-z0-9]+)-(\d+)", "manifest.kimi-bulk-{0}-{1}.parquet"),
    (r"seed-roster-wide-([a-z0-9]+)-(\d+)", "manifest.wide-{0}-{1}-{endpoint}.parquet"),
    (r"seed-agentic", "manifest.parquet"),
    (r"seed-roster-kimi-recovery-(daytona|local)-(v\d+)", "manifest.kimi-recovery-{0}-{1}.parquet"),
    (r"seed-held-(v(?:9|1[0-689]|2\d|3[0-6]))", "manifest.held-{0}.parquet"),
    (r"seed-roster-(v38|v42)-(\d)", "manifest.front-{0}-{1}.parquet"),
    (r"seed-roster-(v39|v40)", "manifest.front-{0}.parquet"),
    (r"seed-roster-kimi-v43-(\d)", "manifest.kimi-v43-{0}.parquet"),
    (r"seed-roster-gaprepair-v44", "manifest.gap-front-v44.parquet"),
    (r"seed-roster-(v\d+)-front", "manifest.front-{0}.parquet"),
    (r"seed-roster-(v\d+)-vision-front", "manifest.vision-front-{0}.parquet"),
    (r"seed-roster-v46-chart-front-(\d)", "manifest.chart-front-v46-{0}.parquet"),
    (r"seed-roster-gaprepair-(\d{8}-\d{6})", "manifest.gaps-{0}.parquet"),
    (r"seed-roster-gaprepair-local-(\d{8}-\d{6})", "manifest.local-gaps-{0}.parquet"),
)


def agentic_slots():
    slots = {(teacher, slot.stream): slot for teacher, placement in placements().items() for slot in placement.slots}
    slots.update({(teacher, slot.stream): slot for teacher, slot in vision_slots().values()})
    return slots


def active_agentic_flags(root, active):
    slots = {
        (slot.endpoint.rsplit("/", 1)[-1], str(stream)): teacher for (teacher, stream), slot in agentic_slots().items()
    }
    flags = []
    for job in active:
        match = re.fullmatch(r"/benfeuer/(.+)-(teacher-[a-z0-9-]+)-s(\d+)", job)
        if not match:
            continue
        prefix, endpoint, stream = match.groups()
        teacher = slots.get((endpoint, stream))
        if not teacher:
            continue
        for pattern, name in ACTIVE_AGENTIC_MANIFESTS:
            if binding := re.fullmatch(pattern, prefix):
                flags.extend(
                    (
                        "--agentic-active-slot",
                        f"{root}/{name.format(*binding.groups(), endpoint=endpoint)}",
                        teacher,
                        stream,
                    )
                )
                break
    return flags


def named_flags(flag, values):
    return [part for value in values for part in (flag, value)]


def iris_capture(*arguments, check=True):
    result = subprocess.run([*IRIS, *arguments], cwd=REPO, check=False, capture_output=True, text=True)
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result


def current_roots():
    roots = set()
    for state in ("running", "pending"):
        output = iris_capture("job", "list", "--prefix", "/benfeuer", "--state", state, "--limit", "1000").stdout
        roots.update(re.findall(r"^(/benfeuer/[A-Za-z0-9_.-]+)\s", output, flags=re.MULTILINE))
    return sorted(roots)


def drained_endpoints(notes: Path):
    holds = notes / "cutover-dispatch-holds.json"
    if not holds.exists():
        return frozenset()
    active = json.loads(holds.read_text())
    if not isinstance(active, dict) or any(not endpoint.startswith("/serve/teacher-") for endpoint in active):
        raise ValueError("Dispatch holds must be keyed by exact teacher endpoint names")
    return frozenset(active)


def released_vision_endpoints(notes: Path):
    version = int(VISION_RECEIPT.rsplit(".v", 1)[-1].removesuffix(".json"))
    endpoints = set()
    for path in notes.glob("vision-release.v*.json"):
        release_version = int(path.stem.rsplit(".v", 1)[-1])
        if release_version <= version:
            endpoints.update(json.loads(path.read_text())["routes"])
    return frozenset(endpoints)


def audit(notes: Path, agentic_manifest: str, chat_manifest: str, *, dry_run: bool) -> None:
    approved_manifest = f"{AGENTIC}/{agentic_manifest}"
    baseline = json.loads((notes / "roster-coverage-baseline-v75.json").read_text())["sources"]
    expected_agentic = sorted(set(baseline["agentic"]) | set(EXPECTED_AGENTIC))
    expected_chat = sorted(set(baseline["chat"]) | set(VISION_CHAT))
    active = [] if dry_run else current_roots()
    repairable = sorted(set(expected_agentic) - HELD_FROM_AUTO_QUEUE)
    chat_repairable = sorted(set(expected_chat) - HELD_FROM_AUTO_QUEUE)
    existing_repairs = [
        root
        for root in active
        if root.startswith(
            (
                "/benfeuer/seed-roster-gap-v38-",
                "/benfeuer/seed-roster-gaprepair-",
            )
        )
    ]
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    repair_manifest = f"{AGENTIC}/manifest.gaps-{stamp}.parquet"
    local_repair_manifest = f"{AGENTIC}/manifest.local-gaps-{stamp}.parquet"
    root_name = f"seed-roster-gapaudit-{stamp}"
    chat_manifest = f"{CHAT}/{chat_manifest}"
    command = (
        "job",
        "run",
        "--target-cluster",
        "cw-rno2a",
        "--enable-extra-resources",
        "--cpu",
        "4",
        "--memory",
        "16GB",
        "--disk",
        "20GB",
        "--priority",
        "interactive",
        "--tracking-category",
        "development",
        "--tracking-gh-issue",
        "https://github.com/marin-community/marin-logbooks/issues/155",
        "--description",
        "Scheduled source-teacher coverage audit",
        "--secret-behavior",
        "isolate",
        "--job-name",
        root_name,
        "--no-wait",
        "--",
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.seed_rollouts.agentic.coverage",
        "--agentic-manifest",
        approved_manifest,
        "--agentic-root",
        AGENTIC,
        *named_flags("--agentic-supplemental-rollouts", LIVE_PRODUCTION_PREVIEWS),
        "--agentic-source-shard-prefix",
        "ProgramGym/programgym-1648=v70-programgym-native-go-",
        "--chat-manifest",
        chat_manifest,
        "--chat-root",
        CHAT,
        "--teachers",
        *placements(),
        *named_flags("--active-root", active),
        *active_agentic_flags(AGENTIC, active),
        *named_flags(
            "--source-teacher",
            [
                f"{source}={teacher}"
                for source in (*VISION_AGENTIC, *VISION_CHAT)
                for teacher in placements()
                if teacher not in TEXT_ONLY_TEACHERS
            ],
        ),
        *named_flags("--expected-agentic", expected_agentic),
        *named_flags("--expected-chat", expected_chat),
        *named_flags("--ungraded-chat-source", TASK_ONLY),
        *named_flags("--auto-queue-source", repairable),
        "--repair-manifest",
        repair_manifest,
        "--local-repair-manifest",
        local_repair_manifest,
        *named_flags("--local-agentic-source", LOCAL_AGENTIC),
        *named_flags("--auto-queue-chat-source", chat_repairable),
        "--chat-repair-source-shard-prefix",
        "EnvCommons/ADME=v69-kimi-adme-caco2-direct-",
        "--chat-repair-prefix",
        f"auto-gap-{stamp}",
    )
    if dry_run:
        print(json.dumps([*IRIS, *command]))
        return
    submission = iris_capture(*command)
    root = submission.stdout.strip().splitlines()[-1]
    if root != f"/benfeuer/{root_name}":
        raise ValueError(f"Unexpected scheduled audit root {root!r}")
    print(f"Submitted {root}", flush=True)
    waiting = iris_capture("job", "wait", root, check=False)
    logs = iris_capture("job", "logs", root, "--substring", '"missing_cells"', "--max-lines", "1").stdout
    entries = [json.loads(line.split(" | ", 1)[1]) for line in logs.splitlines() if " | {" in line]
    if len(entries) != 1:
        raise RuntimeError(waiting.stderr.strip() or f"No coverage report from {root}")
    report = entries[0] | {"audit_root": root, "manifest": approved_manifest, "at": stamp, "launched": []}
    report["deferred_slots"] = []
    report["deferred_chat_slots"] = []
    vision = released_vision_endpoints(notes)
    for backend, manifest, requested in (
        ("daytona", repair_manifest, report["repair_slots"]),
        ("local", local_repair_manifest, report["local_repair_slots"]),
    ):
        paths = agentic_slots()
        held = drained_endpoints(notes)
        for tag in requested:
            teacher, _, stream = tag.rpartition(":")
            slot = paths[teacher, int(stream)]
            tail = f"-{slot.endpoint.rsplit('/', 1)[-1]}-s{slot.stream}"
            if slot.endpoint in held or any(root.endswith(tail) for root in existing_repairs):
                report["deferred_slots"].append(tag)
                continue
            if slot not in placements()[teacher].slots and slot.endpoint not in vision:
                report["deferred_slots"].append(tag)
                continue
            prefix = "seed-roster-gaprepair-local" if backend == "local" else "seed-roster-gaprepair"
            args = submit_arguments(
                teacher,
                slot,
                manifest,
                AGENTIC,
                backend=backend,
                job_prefix=f"{prefix}-{stamp}",
                concurrency_override=1 if backend == "local" else 2,
            )
            args.insert(2, "--no-sync")
            if slot.endpoint in vision:
                args.extend(("--vision-receipt", VISION_RECEIPT))
            result = subprocess.run(args, cwd=REPO, check=False, capture_output=True, text=True)
            name = result.stdout.rstrip().splitlines()[-1] if result.stdout.strip() else ""
            entry = {"mode": "agentic", "teacher": teacher, "backend": backend, "exit": result.returncode, "root": name}
            report["launched"].append(entry)
            print(json.dumps(entry), flush=True)
    for slot in report["chat_repair_slots"]:
        if slot.get("endpoint") in drained_endpoints(notes):
            report["deferred_chat_slots"].append(slot["slot"])
            continue
        if slot.get("driver") == "medix-native":
            command = [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "experiments.seed_rollouts.held_sources.run_medix_native_queue",
                chat_manifest,
                slot["slot"],
                slot["region"],
                slot["endpoint"],
                "--notes-dir",
                str(notes),
            ]
            with (notes / f"{slot['slot']}-medix.log").open("a") as output:
                subprocess.Popen(command, cwd=REPO, stdout=output, stderr=output, start_new_session=True)
            report["launched"].append(
                {
                    "root": f"/benfeuer/seedroll-chat-{slot['slot']}",
                    "source": "MBZUAI/medix-rl-data",
                    "teacher": slot["teacher"],
                }
            )
            continue
        args = chat_command(
            {
                "slot": slot["slot"],
                "region": slot["region"],
                "manifest": chat_manifest,
                "queue": f"{CHAT}/queues/{slot['slot']}.json",
                "corpus_root": f"{CHAT}/corpora",
                "archive_root": f"{CHAT}/archives",
                "rollout_root": f"{CHAT}/rollouts",
                "state_root": f"{CHAT}/state",
                "revision": f"coverage-{stamp}",
                "handoff": f"{CHAT}/{slot['slot']}-handoff.json",
            }
        )
        result = subprocess.run(args, cwd=REPO, check=False, capture_output=True, text=True)
        name = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        report["launched"].append(
            {"mode": "chat", "teacher": slot["teacher"], "slot": slot["slot"], "exit": result.returncode, "root": name}
        )
        print(json.dumps(report["launched"][-1]), flush=True)
    destination = notes / "latest-automatic-coverage.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    temporary.replace(destination)
    roots = [entry["root"] for entry in report["launched"] if entry.get("exit") == 0]
    if roots:
        with (notes / "automatic-repair-waits.log").open("a") as wait_log:
            for repair_root in roots:
                subprocess.Popen(
                    [*IRIS, "job", "wait", repair_root],
                    cwd=REPO,
                    stdin=subprocess.DEVNULL,
                    stdout=wait_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
    if report["missing_cells"]:
        raise SystemExit(f"{len(report['missing_cells'])} missing cells; see {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-dir", type=Path, default=DEFAULT_NOTES)
    parser.add_argument("--agentic-manifest", default=APPROVED_AGENTIC)
    parser.add_argument("--chat-manifest", default=APPROVED_CHAT)
    parser.add_argument("--dry-run", action="store_true", help="Print the audit submission without querying Iris.")
    args = parser.parse_args()
    if args.dry_run:
        audit(args.notes_dir, args.agentic_manifest, args.chat_manifest, dry_run=True)
        return
    with (args.notes_dir / "automatic-coverage.lock").open("a") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The roster coverage audit is already running") from None
        audit(args.notes_dir, args.agentic_manifest, args.chat_manifest, dry_run=False)


if __name__ == "__main__":
    main()
