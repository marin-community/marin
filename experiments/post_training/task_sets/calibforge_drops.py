# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Big Mochi CalibForge drop list from evidence.

Big Mochi runs CalibForge solvers offline after setup (#13479). A row leaves the
training set when its solve or its grader needs something the offline machine cannot
provide, and the release itself does not already exclude the row. Three classes: two
checked per row against the release's own bytes, and one from the audit's contract
findings:

- **grader installs at run time** (the original 724-row class): the archived grader's
  test code invokes ``pip``/``apt`` installs, ``unzip``, or network downloads that the
  image build does not serve. The producer bakes everything its parser sees in
  ``test.sh``, so the surviving members of this class are invisible to that parser:
  installs the test *code* runs itself.
- **prompt needs a tool or download that setup does not provide** (the original
  44-row class): the instruction tells the agent to install or build a tool from the
  verified-missing set, or to ``pip install`` a package, where the recipe's own setup
  does not provide it.
- **prompt contract mismatch**: the hidden test enforces a name, path or estimator
  the prompt never states, so a correct reading of the prompt fails. These rows come
  from the never-solved-task audit, each with the specific missing statement.

The published parquet format matches the other Big Mochi drop lists: one row per
dropped task, the TaskSpec JSON in a ``task_spec`` column, in source-row order.
"""

import argparse
import ast
import base64
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT, content_version, publish_once
from experiments.post_training.task_curation.selection import TRAIN_FILENAME
from experiments.post_training.task_sets import TASK_SETS_DIRECTORY
from experiments.post_training.task_sets.lock import lock_task_set

CALIBFORGE_DROP_PREFIX = "big-mochi-drops-calibforge"
BIG_MOCHI_RECIPES = ("big-mochi", "big-mochi-pilot")

CONTRACT_DROPS = MappingProxyType(
    {
        "contrastive_solver/software-engineering_20260513_204848_012": (
            "the tests import RateLimiter and RateLimitManager, but the prompt never names the classes"
        ),
        "contrastive_solver/data-processing_20260603_181444_001": (
            "the tests require support in source_systems and stripped title prefixes, while the prompt lists "
            "mainframe,crm,web and never mentions honorifics"
        ),
        "contrastive_solver/scientific-computing_20260611_210349_004": (
            "the test normalises by the exact spherical shell volume, a convention the prompt does not state"
        ),
        "contrastive_solver/debugging_20260604_144210_002": (
            "the grader executes dbread directly although the native archive ships it with mode 0644. "
            "The test also requires four rows, while the 32-byte payload fits four or eight rows "
            "and the prompt does not specify which header field is correct"
        ),
        "contrastive_solver/software-engineering_20260611_210349_005": (
            "the prompt's gcc command omits zlib and the native setup deliberately excludes it. "
            "The offline grader unconditionally links with -lz"
        ),
    }
)
"""Audited rows with a broken or underspecified prompt and grader contract."""

BASE_MISSING_TOOLS = frozenset({"gcc", "make", "g++", "clang", "unzip", "dnsmasq", "valgrind", "cmake", "xxd"})
"""Tools the digest-pinned base images ship without (verified in the pinned images);
a setup that apt-installs one covers it for its rows."""


def _install_targets_local(window: str) -> bool:
    """Whether every install target in the window is a local directory.

    The seeded grader venv (pip, setuptools, wheel, no build isolation) installs
    local packages offline; named requirements need an index.
    """
    after_install = re.split(r"\binstall\b", window, maxsplit=1)
    if len(after_install) != 2:
        return False
    tokens = [token for token in after_install[1].split() if not token.startswith("-")]
    targets = [token for token in tokens if "=" not in token or token.startswith("/")]
    return bool(targets) and all(token.startswith(("/", "./", ".")) for token in targets)


def _fetches_nonlocal(window: str) -> bool:
    """Whether the fetch window targets a host beyond the sandbox's own services."""
    urls = re.findall(r"https?://[^\s'\"]+", window)
    return bool(urls) and all(
        host.split(":")[0] not in ("localhost", "127.0.0.1")
        for url in urls
        for host in (url.split("://", 1)[1].split("/")[0].lower(),)
    )


_PROMPT_SYSTEM_INSTALL = re.compile(
    rf"(?:apt(?:-get)?\s+install|install[^.\n;]{{0,40}}\b(?:{"|".join(sorted(BASE_MISSING_TOOLS - {"make"}))})\b"
    rf"|build[^.\n;]{{0,60}}\bfrom source\b)",
    re.IGNORECASE,
)
"""Instruction text that requires installing or building one of the missing tools.

``make`` rides the build-from-source and apt forms: "make sure" and its kin must not
trip the bare-name alternative.
"""

_PROMPT_PIP_INSTALL = re.compile(r"`pip3? install\s+[A-Za-z_][A-Za-z0-9._-]*`")
"""Instruction text that requires installing a named package from an index, quoted as code."""

_PROVIDES_EQUIVALENTS = {
    "gcc": ("gcc", "build-essential"),
    "make": ("make", "build-essential"),
    "g++": ("g++", "build-essential"),
}
"""Setup packages that provide a tool without naming it."""

TEST_SOURCE_NAME = "test.source.sh"
"""The staged grader script whose needs the image build serves."""


@dataclass(frozen=True)
class DropReason:
    """One row's evidence for leaving the training set."""

    task_id: str
    check: str
    path: str
    evidence: str
    tools: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        fields = {"task_id": self.task_id, "check": self.check, "path": self.path, "evidence": self.evidence}
        if self.tools:
            fields["tools"] = list(self.tools)
        return fields


def _instruction(document: dict) -> str:
    return "\n".join(
        str(event.get("content"))
        for event in (document.get("context") or {}).get("events", [])
        if event.get("type") == "message"
    )


def _setup_provides(row: dict, tools: tuple[str, ...]) -> bool:
    """Whether the recipe's own setup apt-installs any of ``tools`` for this row."""
    wanted: list[str] = []
    for tool in tools:
        wanted.extend(_PROVIDES_EQUIVALENTS.get(tool, (tool,)))
    for resource in (row.get("resources") or {}).get("all", []):
        source = resource.get("source", {})
        if "initialize" not in resource.get("path", "") or "content_base64" not in source:
            continue
        script = base64.b64decode(source["content_base64"]).decode(errors="replace")
        if any(re.search(rf"install[^|;&]*\b{re.escape(tool)}\b", script) for tool in wanted):
            return True
    return False


def _verifier_files(document: dict) -> list[tuple[str, str]]:
    files = []
    for resource in (document.get("resources") or {}).get("verifier", []):
        source = resource.get("source", {})
        if "content_base64" in source:
            files.append(
                (resource.get("path", "?"), base64.b64decode(source["content_base64"]).decode(errors="replace"))
            )
    return files


def _verifier_test_code(document: dict) -> list[tuple[str, str]]:
    """The grader's Python test-code files: everything the ``test.sh`` parser does not own.

    ``test.sh``-level downloads are baked by construction — the producer serves every
    install it parses there and defers the rows it cannot. Installs the test *code*
    runs itself (``subprocess.run([sys.executable, "-m", "pip", ...])``) are invisible
    to that parser and survive into the release.
    """
    return [
        (path, content)
        for path, content in _verifier_files(document)
        if path.endswith(".py") and not path.endswith(TEST_SOURCE_NAME)
    ]


_INSTALLER_WINDOW = re.compile(r"\binstall\b")
_COMMAND_STRING = re.compile(r"^\s*(?:pip3?|uv pip|apt(?:-get)?|apt)\s+install\b")


def _grade_time_invocations(content: str) -> list[str]:
    """Install and download fragments in the test code's own subprocess invocations.

    String constants carry both argv lists (``["pip", "install", name]``) and shell
    strings (``"pip install -e /app/x"``). Comments, error-message strings and
    multi-line docstrings do not invoke anything and stay out.
    """
    hits: list[str] = []
    try:
        tree = ast.parse(content)
    except SyntaxError as error:
        raise ValueError(f"verifier test code does not parse: {error}") from error
    for node in ast.walk(tree):
        if isinstance(node, ast.List):
            tokens = [
                element.value
                for element in node.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
            for index, token in enumerate(tokens):
                low = token.lower()
                if low not in {"pip", "pip3", "apt", "apt-get", "unzip", "curl", "wget"}:
                    continue
                window = " ".join(tokens[index : index + 8])
                if low in {"curl", "wget"}:
                    if _fetches_nonlocal(window):
                        hits.append(window[:200])
                    continue
                if low == "unzip":
                    hits.append(window[:200])
                    continue
                if _INSTALLER_WINDOW.search(window) and not _install_targets_local(window):
                    hits.append(window[:200])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if "\n" in text or "failed" in text.lower():
                continue
            if _COMMAND_STRING.match(text) and not _install_targets_local(text):
                hits.append(text[:200])
    return hits


def classify(document: dict) -> list[DropReason]:
    """The drop reasons one released row raises, each with quoted evidence."""
    task_id = document["id"]
    reasons: list[DropReason] = []
    if task_id in CONTRACT_DROPS:
        reasons.append(
            DropReason(
                task_id=task_id,
                check="prompt_contract_mismatch",
                path="instruction",
                evidence=CONTRACT_DROPS[task_id],
            )
        )
    for path, content in _verifier_test_code(document):
        for fragment in _grade_time_invocations(content):
            reasons.append(
                DropReason(task_id=task_id, check="grader_installs_at_run_time", path=path, evidence=fragment[:200])
            )
    instruction = _instruction(document)
    for match in _PROMPT_PIP_INSTALL.finditer(instruction):
        reasons.append(
            DropReason(
                task_id=task_id,
                check="prompt_pip_install",
                path="instruction",
                evidence=instruction[max(0, match.start() - 60) : match.end() + 60].replace("\n", " ")[:200],
            )
        )
    for match in _PROMPT_SYSTEM_INSTALL.finditer(instruction):
        fragment = instruction[max(0, match.start() - 80) : match.end() + 80].replace("\n", " ")
        named = sorted(
            tool for tool in BASE_MISSING_TOOLS if re.search(rf"\b{re.escape(tool)}\b", fragment, re.IGNORECASE)
        ) or ["gcc", "make"]
        if _setup_provides(document, tuple(named)):
            continue
        reasons.append(
            DropReason(
                task_id=task_id,
                check="prompt_needs_missing_tool",
                path="instruction",
                evidence=fragment[:220],
                tools=tuple(named),
            )
        )
    return reasons


def build(release: Path, output: Path) -> None:
    """Write the drop parquet and print the per-row evidence for the release."""
    table = pq.read_table(release)
    rows = table.to_pylist()
    dropped: list[dict] = []
    evidence: list[DropReason] = []
    for row in rows:
        document = json.loads(row["task_spec"])
        reasons = classify(document)
        if reasons:
            dropped.append({"task_spec": row["task_spec"]})
            evidence.extend(reasons)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"task_spec": [row["task_spec"] for row in dropped]}), output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps({"dropped": len(dropped), "sha256": digest, "evidence": [r.as_dict() for r in evidence]}, indent=2))


def apply(drops_uri: str, drops_version: str, dropped: int, definition_directory: Path) -> None:
    """Point both Big Mochi definitions at the new drop list and set the full-recipe limit."""
    for name in BIG_MOCHI_RECIPES:
        path = definition_directory / f"{name}.json"
        document = json.loads(path.read_text())
        kept = [item for item in document["exclusions"] if CALIBFORGE_DROP_PREFIX not in item["uri"]]
        kept.append({"format": "task_spec", "rows": dropped, "uri": drops_uri, "version": drops_version})
        document["exclusions"] = kept
        if name == "big-mochi":
            released_rows = next(item["rows"] for item in document["released"] if item["family"] == "calibforge")
            # The full recipe takes every eligible task, as the pinned release's audit did.
            document["family_limits"]["calibforge"] = released_rows - dropped
        path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"{name}: calibforge limit {document['family_limits']['calibforge']}, drops {drops_version}")


def verify(previous_version: str, root: str, new_version: str, *, name: str = "big-mochi") -> None:
    """Assert the new selection keeps main's non-CalibForge rows exactly."""

    def retained_rows(version: str) -> dict[str, tuple[str, str]]:
        panel = StoragePath(root) / "rl-data" / "task-selection" / name / version / TRAIN_FILENAME
        rows: dict[str, tuple[str, str]] = {}
        # Through StoragePath: pyarrow's own S3 client misses the bucket's endpoint config.
        with panel.open() as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=256, columns=["task_spec", "family"]):
                for row in batch.to_pylist():
                    if row["family"] == "calibforge":
                        continue
                    task_spec = row["task_spec"]
                    task_id = json.loads(task_spec)["id"]
                    if task_id in rows:
                        raise ValueError(f"Duplicate non-CalibForge task in {version}: {task_id}")
                    rows[task_id] = (row["family"], hashlib.sha256(task_spec.encode()).hexdigest())
        return rows

    before, after = retained_rows(previous_version), retained_rows(new_version)
    if before != after:
        changed = [task_id for task_id in before.keys() & after.keys() if before[task_id] != after[task_id]]
        raise ValueError(
            "Non-CalibForge rows differ from main's lock: "
            f"missing={sorted(before.keys() - after.keys())[:5]} "
            f"extra={sorted(after.keys() - before.keys())[:5]} changed={sorted(changed)[:5]}"
        )
    print(json.dumps({"non_calibforge_rows": len(after), "identical_to_main": True}))


@dataclass(frozen=True)
class PublishedDrops:
    uri: str
    version: str
    rows: int
    sha256: str


def _publish_drops(repo: str, revision: str, day: date) -> PublishedDrops:
    """Build and publish immutable exclusions for the pinned release."""
    local = Path(hf_hub_download(repo, "tasks.parquet", repo_type="dataset", revision=revision))
    staging = Path("/tmp/calibforge-drops") / hashlib.sha256(local.read_bytes()).hexdigest()[:8]
    staging.mkdir(parents=True, exist_ok=True)
    path = staging / "drops.parquet"
    build(local, path)
    dropped_rows = pq.ParquetFile(path).metadata.num_rows
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    version = content_version({"sha256": digest}, day)
    root = StoragePath(CANONICAL_ARTIFACT_ROOT) / "rl-data" / "inputs" / CALIBFORGE_DROP_PREFIX / version
    publish_once(root, {path.name: contents})
    drops_uri = str(root / path.name)
    print(f"drop list: {drops_uri} rows={dropped_rows} sha256={digest}")
    return PublishedDrops(drops_uri, version, dropped_rows, digest)


def _write_receipt(receipt: dict, job_root: str) -> None:
    (StoragePath(job_root) / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def relock(repo: str, revision: str, previous_version: str, job_root: str, definitions: Path) -> None:
    """Build the drop list, repoint the definitions, relock both sets, verify, and receipt.

    Runs in-region: the CoreWeave cluster's own S3 access serves the drops upload, the
    selection panel builds and the receipt; the released rows come from Hugging Face
    under the ambient ``HF_TOKEN``.
    """
    release_uri = f"hf://datasets/{repo}@{revision}/tasks.parquet"
    for name in BIG_MOCHI_RECIPES:
        document = json.loads((definitions / f"{name}.json").read_text())
        release = next(item for item in document["released"] if item["family"] == "calibforge")
        if release["uri"] != release_uri:
            raise ValueError(f"{name} pins {release['uri']} but relock requested {release_uri}")
    day = datetime.now(UTC).date()
    drops = _publish_drops(repo, revision, day)
    apply(drops.uri, drops.version, drops.rows, definitions)
    built = {}
    attempts = 0
    while True:
        attempts += 1
        assert attempts <= 2, "the shortfall retry must converge in one pass"
        try:
            for name in BIG_MOCHI_RECIPES:
                lock = lock_task_set(name, (), directory=definitions, artifact_root=CANONICAL_ARTIFACT_ROOT, day=day)
                built[name] = lock.model_dump(mode="json", exclude_defaults=True)
                (StoragePath(job_root) / f"{name}.lock.json").write_text(
                    json.dumps(built[name], indent=2, sort_keys=True) + "\n"
                )
                print(f"{name}@{lock.version} rows={lock.rows}")
            break
        except ValueError as error:
            # Earlier drop lists and the holdout also remove released rows, so the
            # family quota cannot be derived from the release alone: set it to the
            # measured eligible count and rebuild once.
            shortfall = re.search(r"Selection shortfall for (\w+): requested \d+, eligible (\d+)", str(error))
            if name != "big-mochi" or shortfall is None or shortfall.group(1) != "calibforge":
                raise
            family, eligible = shortfall.group(1), int(shortfall.group(2))
            print(f"shortfall: {family} eligible {eligible}; setting the full recipe's quota and rebuilding once")
            # Only the full recipe takes every eligible task; the pilot keeps its
            # designed family quotas.
            path = definitions / "big-mochi.json"
            document = json.loads(path.read_text())
            document["family_limits"][family] = eligible
            path.write_text(json.dumps(document, indent=2) + "\n")

    new_version = built["big-mochi"]["version"]
    verify(previous_version, CANONICAL_ARTIFACT_ROOT, new_version)
    receipt = {
        "release": f"hf://datasets/{repo}@{revision}",
        "drops": asdict(drops),
        "locks": {name: {"version": built[name]["version"], "rows": built[name].get("rows")} for name in built},
        "previous_lock_version": previous_version,
        "non_calibforge_identical_to_main": True,
    }
    _write_receipt(receipt, job_root)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--release", type=Path, required=True, help="released tasks.parquet")
    build_parser.add_argument("--output", type=Path, required=True, help="drops.parquet destination")
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--drops-uri", required=True)
    apply_parser.add_argument("--drops-version", required=True)
    apply_parser.add_argument("--dropped", type=int, required=True)
    apply_parser.add_argument("--definitions", type=Path, default=TASK_SETS_DIRECTORY)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--previous-version", required=True, help="main's lock version")
    verify_parser.add_argument("--new-version", required=True, help="the rebuilt lock version")
    verify_parser.add_argument("--root", default=CANONICAL_ARTIFACT_ROOT)
    relock_parser = sub.add_parser("relock")
    relock_parser.add_argument("--repo", default="open-athena/calibforge-v4-rebuilt-taskcompendium-20261209")
    relock_parser.add_argument("--revision", required=True, help="the pinned release revision")
    relock_parser.add_argument("--previous-version", required=True, help="main's big-mochi lock version")
    relock_parser.add_argument("--job-root", required=True, help="S3 prefix for the receipt and locks")
    relock_parser.add_argument("--definitions", type=Path, default=TASK_SETS_DIRECTORY)
    args = parser.parse_args()
    if args.command == "build":
        build(args.release, args.output)
    elif args.command == "apply":
        apply(args.drops_uri, args.drops_version, args.dropped, args.definitions)
    elif args.command == "verify":
        verify(args.previous_version, args.root, args.new_version)
    else:
        relock(args.repo, args.revision, args.previous_version, args.job_root, args.definitions)


if __name__ == "__main__":
    main()
