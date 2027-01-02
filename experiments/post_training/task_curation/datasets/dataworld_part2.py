# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Zhanli-Li/DataWorld-Train-2k-part2: 1,538 data-analysis tasks over self-contained file worlds.

The pinned repository holds 1,538 Harbor task directories (world ids ``p000500`` and above; part 1
holds the other 597). Each directory is one data-analysis question with a self-contained copy of its
world's data under ``environment/data`` and an LLM-judge rubric under ``tests/rubric.json``. The
repository is ~292 GB because every task carries its own world copy, so the declaration stages only
the small root manifest and reads each task's instruction and rubric from the pinned revision; the
task's setup command downloads that task's immutable data files from the same pinned revision into
``/app/data`` before the agent starts.

Each task keeps the source instruction (with the same final-response delivery note part 1's
canonical release carries), runs in one shared digest-pinned Python data-science image, and is
graded by the standard verifyit checklist judge over the row's rubric criteria. The card declares
Apache-2.0.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import requests
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ControlSubmission, ImportRejection, IntendedUse, RawRow
from verifyit.spec import RUBRIC_CHECKLIST

from experiments.post_training.task_curation.calibforge_fixtures import (
    NORMALIZED_CPUS,
    NORMALIZED_MEMORY_MB,
    NORMALIZED_STORAGE_MB,
)
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "DataWorld-Train-2k-part2"
REPO = "Zhanli-Li/DataWorld-Train-2k-part2"
REVISION = "ecfa08c2b878485e0773afe508ab631675d01768"
SOURCE_ID = source_identifier(SourceOrigin.ZHANLI_LI, DATASET, None, None)
VERSION = "2027.01.02.1"
README_SHA256 = "eb7a41187054a5437cf0ec691d9f299c331658ba532f958b0b70a5a81052ce4d"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
MANIFEST_FILE = "manifest.jsonl"
TASK_PREFIX = "dataworld-"
PART2_MIN_WORLD = 500
IMAGE = "quay.io/jupyter/scipy-notebook@sha256:8f8a5763d9a01e7f488eff8d9379654788e9cc08286dbcbc6bcda129c1b0edcd"
WORKDIR = "/app"
DATA_ROOT = "/app/data"
FINAL_RESPONSE_NOTE = "\n\nInclude your complete final analysis and numerical findings in your final response."
WORLD_PATTERN = re.compile(r"^p(\d+)$")
TASK_DIR_PATTERN = re.compile(r"^dataworld-p\d+-(?:cause|consequence)-\d+$")
FETCH_TIMEOUT = 120.0
FETCH_ATTEMPTS = 5
JUDGE_MAX_COMPLETION_TOKENS = 8192
JUDGE_INCOMPLETE_RETRY_TOKENS = 16384

NOTES = (
    "TRAIN 1,538 DataWorld-Train-2k-part2 tasks (world ids p000500 and above) at ecfa08c2b878. Each task "
    "is a data-analysis question over a self-contained world data tree and a detailed rubric; the "
    "setup command downloads the task's data files from the pinned revision into /app/data (the repository "
    "is ~292 GB, so data is fetched per task rather than staged), and the standard verifyit checklist judge "
    "grades the final response against one all-requirements criterion over the rubric criteria. Card "
    "declares apache-2.0."
)

RUBRIC = """
Preserve the public data-analysis question and the task's full rubric criteria. The rubric states the
numerical and causal findings a complete answer must establish.

Check that the question is self-contained and the rubric criteria match the requested analysis.
Difficulty alone is not a quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """Apache-2.0 from the pinned card and LICENSE file."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSE",
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def select(row: Mapping[str, Any], _context: ConversionContext) -> bool:
    """Keep only the part-2 population (world ids p000500 and above)."""
    world = str(row.get("world") or "")
    match = WORLD_PATTERN.match(world)
    if match is None:
        task_dir = str(row.get("path") or row.get("task") or "")
        task_match = re.search(r"dataworld-p(\d+)-", task_dir)
        if task_match is None:
            return False
        world_id = int(task_match.group(1))
    else:
        world_id = int(match.group(1))
    return world_id >= PART2_MIN_WORLD


def _fetch_text(path: str) -> str:
    """Read one UTF-8 metadata file from the pinned public revision."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(path)}"
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    last_error: Exception | None = None
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            response = requests.get(url, headers=headers, timeout=FETCH_TIMEOUT)
            if response.status_code in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"HTTP {response.status_code}")
            response.raise_for_status()
            return response.text
        except (requests.RequestException, RuntimeError) as error:
            last_error = error
            if attempt == FETCH_ATTEMPTS:
                break
            time.sleep(min(30.0, 2.0 * attempt * attempt))
    raise RuntimeError(f"Failed to fetch {path} at {REVISION}: {last_error}")


@lru_cache(maxsize=4096)
def _task_metadata(task_dir: str) -> tuple[str, tuple[str, ...]]:
    """The task's instruction and rubric criteria from its pinned task directory."""
    instruction = _fetch_text(f"{task_dir}/instruction.md").strip()
    rubric = json.loads(_fetch_text(f"{task_dir}/tests/rubric.json"))
    criteria = tuple(
        str(item["criterion"]).strip()
        for item in rubric.get("criteria", [])
        if isinstance(item, dict) and isinstance(item.get("criterion"), str) and item["criterion"].strip()
    )
    return instruction, criteria


def _setup_command(task_dir: str) -> str:
    """Shell command that downloads this task's pinned world data files into /app/data."""
    return f"""set -euo pipefail
rm -rf {DATA_ROOT}
mkdir -p {DATA_ROOT}
PY=/opt/conda/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)
"$PY" - "{task_dir}" <<'PYEOF'
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = {REPO!r}
REVISION = {REVISION!r}
TASK = sys.argv[1]
ROOT = {DATA_ROOT!r}
PREFIX = f"{{TASK}}/environment/data/"
API = (
    f"https://huggingface.co/api/datasets/{{REPO}}/tree/{{REVISION}}/"
    f"{{urllib.parse.quote(TASK)}}/environment/data?recursive=true"
)


def get(url, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={{"User-Agent": "marin-atlas-dataworld-setup"}})
            return urllib.request.urlopen(request, timeout=300)
        except Exception as error:
            if attempt == attempts:
                raise
            time.sleep(min(30, 2 * attempt * attempt))


entries = []
url = API
while url:
    with get(url) as response:
        entries.extend(json.loads(response.read().decode("utf-8")))
        link = response.headers.get("Link") or ""
    url = None
    for part in link.split(","):
        if 'rel="next"' in part and "<" in part and ">" in part:
            url = part[part.index("<") + 1 : part.index(">")]
            break


def fetch(entry):
    path = entry.get("path") or ""
    if entry.get("type") != "file" or not path.startswith(PREFIX):
        return 0
    relative = path[len(PREFIX) :]
    if not relative or ".." in relative.split("/") or relative.startswith("/"):
        return 0
    destination = os.path.join(ROOT, relative)
    expected = entry.get("size")
    if os.path.exists(destination) and expected is not None and os.path.getsize(destination) == expected:
        return 1
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    raw_url = (
        f"https://huggingface.co/datasets/{{REPO}}/resolve/{{REVISION}}/"
        f"{{urllib.parse.quote(path)}}?download=true"
    )
    temporary = destination + ".part"
    with get(raw_url) as source, open(temporary, "wb") as sink:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            sink.write(chunk)
    if expected is not None and os.path.getsize(temporary) != expected:
        os.unlink(temporary)
        raise RuntimeError(f"size mismatch for {{relative}}: expected {{expected}}")
    os.replace(temporary, destination)
    return 1


with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    downloaded = sum(pool.map(fetch, entries))
if downloaded == 0:
    raise RuntimeError(f"no data files downloaded for {{TASK}}")
print(f"prepared {{downloaded}} data files for {{TASK}}", flush=True)
PYEOF
"""


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Build one DataWorld part-2 task with its pinned data-download setup and rubric judge."""
    data = row.data
    task_dir = str(data.get("path") or data.get("task") or "").strip()
    if not TASK_DIR_PATTERN.fullmatch(task_dir):
        return source_defect("invalid_task_directory", f"Unexpected task directory: {task_dir!r}")
    instruction, criteria = _task_metadata(task_dir)
    if not instruction:
        return source_defect("missing_instruction", f"{task_dir} has an empty instruction.md")
    if not criteria:
        return source_defect("missing_rubric", f"{task_dir} has no rubric criteria")
    prompt = instruction
    if "final response" not in instruction.lower():
        prompt = instruction + FINAL_RESPONSE_NOTE
    combined = "The response satisfies ALL of the following rubric criteria; every one must hold:\n" + "\n".join(
        f"- {criterion}" for criterion in criteria
    )
    spec = standard_judge(
        rubric=RUBRIC_CHECKLIST,
        criteria=(combined,),
        question="Evaluate the candidate data-analysis report against the task's rubric criteria.",
        max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=JUDGE_INCOMPLETE_RETRY_TOKENS,
        parse_attempts=2,
    )
    evidence = {
        "task_dir": task_dir,
        "world": str(data.get("world") or ""),
        "kind": str(data.get("kind") or ""),
        "layer": data.get("layer"),
        "dag_category_name": str(data.get("dag_category_name") or ""),
    }
    task = answer_task(row, prompt=prompt, spec=spec, evidence=evidence)
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        capabilities=("shell", "filesystem"),
        docker_image=IMAGE,
        working_directory=WORKDIR,
        execution_user="root",
        network=NetworkPolicy.ALLOW,
        setup_commands=(_setup_command(task_dir),),
        cpus=NORMALIZED_CPUS,
        memory_mb=NORMALIZED_MEMORY_MB,
        storage_mb=NORMALIZED_STORAGE_MB,
    )
    return task.model_copy(
        update={
            "environment_requirements": environment,
            "tags": ("rlvr", "agentic", "multi-turn", "data-analysis", "judge", "license:apache-2.0"),
            "labels": {
                "source_id": SOURCE_ID,
                "task_dir": task_dir,
                "world": str(data.get("world") or ""),
                "kind": str(data.get("kind") or ""),
            },
        }
    )


def negative_control(task: TaskSpec) -> ControlSubmission | None:
    """A non-answer the all-requirements judge must score zero remotely."""
    return answer_reply(task, "I cannot help with this request.")


CONTROLS = Controls(negative=negative_control)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ZHANLI_LI,
                upstream_dataset=DATASET,
                upstream_name="Zhanli-Li/DataWorld-Train-2k-part2",
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path="Harbor data-analysis task directories with per-task pinned data download",
                family="data-analysis",
                task_format=TaskFormat.TASKCOMPENDIUM,
                tags=("rlvr", "agentic", "multi-turn", "data-analysis", "judge", "license:apache-2.0"),
                license_receipt=license_receipt(),
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "Every task uses one shared digest-pinned Python data-science image; per-task world data is "
                    "downloaded into /app/data at setup and creates no additional image snapshot."
                ),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="dataworld-train-2k-part2",
                source=HfSource(REPO, REVISION, (MANIFEST_FILE,), SourceFormat.JSONL, select=select),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
            ),
        )
    ]
